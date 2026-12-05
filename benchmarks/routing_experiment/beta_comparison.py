"""Strict trace replay for a fixed-beta DP comparison, not a beta search."""

import asyncio
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from .cache_validation import read_records
from .inference_smoke import inspect_adapter, local_tokenizer, send_smoke_request, validate_tokens


def build_beta_plan(config, base_model, adapters, trace_file, tokenizer=None):
    config.validate()
    if config.workload_type != 'beta-comparison':
        raise ValueError('Expected beta-comparison workload')
    base = Path(base_model)
    model = json.loads((base / 'config.json').read_text())
    if (model.get('rms_norm_eps') != 1e-5 or model.get('max_position_embeddings') != 4096
            or model.get('intermediate_size') != 11008):
        raise ValueError('Beta comparison requires the prepared LLaMA-2-7B; set SLORA_REAL_MODEL')
    if len(adapters) != config.num_adapters:
        raise ValueError('Adapter mapping size differs from num_adapters')
    sources, mapping = {}, []
    for index, (_, alias) in enumerate(adapters):
        source = Path(re.sub(r'-\d+$', '', alias))
        rank = json.loads((source / 'adapter_config.json').read_text())['r']
        if rank not in (16, 64, 128) or (rank in sources and source != sources[rank]):
            raise ValueError('Use exactly one native template per rank 16/64/128')
        sources[rank] = source
        mapping.append(dict(adapter_id=index, adapter_dir=alias, rank=rank))
    if set(sources) != {16, 64, 128} or len({x['adapter_dir'] for x in mapping}) != len(mapping):
        raise ValueError('Missing rank or duplicated logical adapter in mapping')
    checks = [inspect_adapter(sources[r], base, 'meta-llama/Llama-2-7b-hf', r) for r in sorted(sources)]
    tokenizer = tokenizer or local_tokenizer(str(base))
    requests, seen, lengths = [], set(), {}
    for row in read_records(Path(trace_file)):
        for key in ('req_id', 'adapter_id', 'input_len', 'output_len'):
            if type(row[key]) is not int:
                raise ValueError(f'Trace {key} must be an integer')
        rid, aid, length, output = (row[k] for k in ('req_id', 'adapter_id', 'input_len', 'output_len'))
        arrival = row['req_time']
        if (rid in seen or not 0 <= aid < len(mapping) or length < 1 or output < 1
                or type(arrival) not in (int, float) or not math.isfinite(arrival)
                or not 0 <= arrival < config.duration
                or (requests and arrival < requests[-1]['req_time'])):
            raise ValueError('Invalid/duplicated trace request, adapter, length or arrival')
        seen.add(rid)
        if length not in lengths:
            lengths[length] = len(tokenizer.encode('Hello ' * length))
        actual = lengths[length]
        if actual < 1 or actual + output > 2048:
            raise ValueError('Actual tokenized request exceeds conservative 2048-token limit')
        requests.append(dict(trace_req_id=rid, req_time=arrival, nominal_input_len=length,
                             input_len=actual, output_len=output,
                             adapter_dir=mapping[aid]['adapter_dir'], rank=mapping[aid]['rank']))
    if len(requests) != config.duration * config.req_rate:
        raise ValueError('Trace request count does not match configured rate and duration')
    counts = Counter(row['rank'] for row in requests)
    if set(counts) != {16, 64, 128}:
        raise ValueError('Trace does not exercise all three ranks')
    root = Path(__file__).resolve().parents[2]
    source_paths = ['benchmarks/routing_experiment/beta_comparison.py',
                    'benchmarks/routing_experiment/inference_smoke.py',
                    'benchmarks/routing_experiment/config.py', 'benchmarks/routing_experiment/suite.py',
                    'benchmarks/run_routing_comparison.py', 'benchmarks/rank_profile/check_adapter.py',
                    'benchmarks/routing_experiment/runner.py', 'benchmarks/launch_server.py',
                    'benchmarks/exp_suite.py', 'slora/server/router/dp_manager.py',
                    'slora/server/router/gpu_worker.py', 'slora/server/router/req_queue.py',
                    'slora/server/router/rwpt.py', 'slora/models/peft/lora_unordered_batch_infer.py']
    # Beta and trial label are deliberately excluded; every other input must match across AB/BA.
    inputs = dict(trace_sha256=hashlib.sha256(Path(trace_file).read_bytes()).hexdigest(),
                  model_config_sha256=hashlib.sha256((base / 'config.json').read_bytes()).hexdigest(),
                  base_model=str(base), adapter_checks=checks, adapter_mapping=mapping,
                  gpu_ids=config.gpu_ids, num_workers=config.num_workers, num_token=config.num_token,
                  max_lora_ratio=config.max_lora_ratio, req_rate=config.req_rate, duration=config.duration,
                  routing_w1=config.routing_w1, routing_w2=config.routing_w2, routing_w3=config.routing_w3,
                  load_metric=config.load_metric, protocol='fresh-server-cold-cache-strict-sse-v1',
                  source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                 for name in source_paths})
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return dict(inputs=inputs, comparison_fingerprint=fingerprint, requests=requests,
                trace_file=str(trace_file), rank_request_counts=dict(counts),
                rank_prompt_tokens={rank: sum(r['input_len'] for r in requests if r['rank'] == rank)
                                    for rank in sorted(counts)},
                mapping_note='Logical adapter IDs cycle through configured templates; not an observed rank distribution',
                beta=config.profiled_rank_beta, workload_name=config.workload_name)


async def replay_beta_requests(host, plan):
    import aiohttp

    prefix = 'beta-' + uuid4().hex[:12]
    wall_start, started = time.time(), time.monotonic()

    async def send(session, row):
        case = dict(row, request_id=f'{prefix}-{row["trace_req_id"]}',
                    prompt='Hello ' * row['nominal_input_len'])
        # Special tokens/unfinished byte fragments may legitimately decode to empty text.
        record = await send_smoke_request(session, host, case, require_nonempty_text=False)
        record.pop('prompt')
        record.update(scheduled_at=wall_start + row['req_time'],
                      schedule_delay=record['sent_at'] - (wall_start + row['req_time']),
                      output_tokens=len(record['tokens']),
                      first_token_at=record['sent_at'] + record['ttft'] if record['ttft'] is not None else None)
        return record

    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(limit=0),
                                    timeout=aiohttp.ClientTimeout(total=3600, sock_connect=10)) as session:
        tasks = []
        for row in plan['requests']:
            delay = started + row['req_time'] - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(send(session, row)))
        records = await asyncio.gather(*tasks)
    return records, time.monotonic() - started


def _analyze_beta_replay(config, plan, records, routes, elapsed):
    errors = []
    planned = {r['trace_req_id']: r for r in plan['requests']}
    if (len(records) != len(planned) or {r['trace_req_id'] for r in records} != set(planned)
            or len({r['request_id'] for r in records}) != len(records)):
        errors.append('Client request coverage missing or duplicated')
    route_by_id = {r['request_id']: r for r in routes}
    if len(routes) != len(records) or len(route_by_id) != len(routes):
        errors.append('Routing coverage missing or duplicated')
    worker_counts = Counter()
    pressures = {wid: [] for wid in range(config.num_workers)}
    for record in records:
        if not record['success'] or record['output_tokens'] != record['output_len']:
            errors.append(f'{record["request_id"]}: {record.get("error", "failed/incomplete generation")}')
        else:
            try:
                validate_tokens(record['tokens'], record['output_len'], require_nonempty_text=False)
                if any(type(record[key]) not in (float, int) or not math.isfinite(record[key])
                       or record[key] < 0 for key in ('ttft', 'total_latency')):
                    raise ValueError('Invalid request timing')
                if record['ttft'] > record['total_latency']:
                    raise ValueError('TTFT exceeds total latency')
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f'{record["request_id"]}: {error}')
        expected = planned.get(record['trace_req_id'], {})
        if any(record.get(k) != expected.get(k) for k in ('adapter_dir', 'rank', 'input_len', 'output_len', 'req_time')):
            errors.append('Client request differs from the fixed trace plan')
        route = route_by_id.get(record['request_id'], {})
        wid = route.get('selected_worker')
        if type(wid) is not int or not 0 <= wid < config.num_workers:
            errors.append('Missing route or unexpected worker')
            continue
        worker_counts[wid] += 1
        if (route.get('adapter_dir') != record['adapter_dir']
                or route.get('prompt_len') != record['input_len']
                or route.get('profiled_rank_beta') != config.profiled_rank_beta
                or route.get('load_metric') != config.load_metric
                or any(route.get('routing_' + key) != getattr(config, 'routing_' + key)
                       for key in ('w1', 'w2', 'w3'))):
            errors.append('Actual route used different adapter, prompt length, beta or routing config')
        for worker in pressures:
            value = route.get('workers', {}).get(str(worker), {}).get('load_pressure')
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                errors.append('Missing/invalid worker pressure at routing time')
            else:
                pressures[worker].append(value)
    missing = [f'Worker {wid} received no routed requests' for wid in pressures if not worker_counts[wid]]
    success = [r for r in records if r['success']]
    time_bins = []
    for start in range(0, config.duration, 30):
        batch = [r for r in success if start <= r['req_time'] < start + 30]
        if batch:
            time_bins.append(dict(start_s=start, requests=len(batch),
                                  median_ttft_s=float(np.median([r['ttft'] for r in batch])),
                                  p90_ttft_s=float(np.percentile([r['ttft'] for r in batch], 90))))
    return dict(status='failed' if errors else ('incomplete' if missing else 'passed'),
                errors=errors, missing_coverage=missing, beta=config.profiled_rank_beta,
                workload_name=config.workload_name, comparison_fingerprint=plan['comparison_fingerprint'],
                completed_requests=len(success), total_requests=len(records), benchmark_time_s=elapsed,
                worker_request_counts=dict(worker_counts), ttft_time_bins=time_bins,
                schedule_delay_p90_s=float(np.percentile([r['schedule_delay'] for r in records], 90)) if records else None,
                pressure_at_route={wid: dict(p50=float(np.median(values)), p90=float(np.percentile(values, 90)),
                                            maximum=max(values)) for wid, values in pressures.items() if values},
                empty_or_whitespace_requests=sum(not r['generated_text'].strip() for r in success),
                near_saturation_assumed=False, allow_shared_gpu=False,
                note='Per-run protocol checks, not evidence that this offered load is near saturation')


def analyze_beta_replay(config, plan, records, routes, elapsed):
    try:
        return _analyze_beta_replay(config, plan, records, routes, elapsed)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return dict(status='failed', errors=[f'Malformed beta replay evidence: {error}'],
                    missing_coverage=[], beta=config.profiled_rank_beta)


def run_beta_comparison(runner, config):
    plan = runner._beta_comparison_plan
    if not plan or not runner._current_diagnostics_dir:
        raise ValueError('Beta comparison requires preflight and a fresh diagnostics directory')
    directory = Path(runner._current_diagnostics_dir)
    manifest = dict(config=asdict(config), plan=plan, gpu_preflight=runner._gpu_preflight,
                    client_instrumentation=dict(debug=runner.debug, validation_log=runner.validation_log),
                    performance_result=True, base_weight_identity_rechecked=False)
    path = directory / 'beta_comparison_manifest.json'
    path.write_text(json.dumps(manifest, indent=2))
    records, elapsed, runtime_error = [], 0.0, None
    try:
        manifest['cache_reset_confirmed'] = runner._reset_adapter_cache()
        path.write_text(json.dumps(manifest, indent=2))
        if not manifest['cache_reset_confirmed']:
            raise RuntimeError('Initial cache reset was not confirmed')
        records, elapsed = asyncio.run(replay_beta_requests(runner.server_host, plan))
    except Exception as error:
        runtime_error = f'{type(error).__name__}: {error}'
    runner._save_request_latency_trace(records, config, 'beta-' + uuid4().hex[:12])
    summary = analyze_beta_replay(config, plan, records,
                                  read_records(directory / 'route_decisions.jsonl'), elapsed)
    if runtime_error:
        summary['errors'].append(runtime_error)
        summary['status'] = 'failed'
    (directory / 'beta_comparison_summary.json').write_text(json.dumps(summary, indent=2))
    print(f'     Beta trace replay: {summary["status"]}; {directory / "beta_comparison_summary.json"}')
    if summary['status'] != 'passed':
        raise RuntimeError('Beta comparison failed/incomplete; inspect beta_comparison_summary.json')
    return runner._calculate_benchmark_stats(records, elapsed, config.req_rate)
