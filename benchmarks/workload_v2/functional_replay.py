"""Strict full-trace functionality validation, never a performance measurement."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from uuid import uuid4

from .audit import safe_path
from .common import (PROMPT_RECIPE, RANKS, VERSION, build_catalog, read_jsonl,
                     render_prompt, sha256, write_json, write_jsonl)
from ..routing_experiment.cache_validation import read_records
from ..routing_experiment.config import ExperimentConfig
from ..routing_experiment.gpu_validation import analyze_dispatch_evidence, wait_for_dispatch_drain
from ..routing_experiment.inference_smoke import (
    inspect_adapter, local_tokenizer, send_smoke_request, validate_decoded_text,
    validate_tokens, wait_valid_report)


DEFAULT_DATASET = Path(__file__).parent / 'outputs/azure_llama2_v2_release1'
DEFAULT_TRACE = 'traces/w00_seed2027_production_reference_6rps.jsonl'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_plan(dataset, trace_name, gpu_ids, allow_shared_gpu=False, tokenizer=None):
    dataset = Path(dataset).resolve()
    manifest_path = dataset / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads((dataset / 'audit_report.json').read_text())
    require(manifest['version'] == VERSION and manifest['prompt_recipe'] == PROMPT_RECIPE,
            'Unsupported dataset version/prompt recipe')
    require(audit.get('status') == 'passed' and audit.get('errors') == []
            and audit.get('warnings') == [] and audit.get('source_verified') is True
            and audit.get('manifest_sha256') == sha256(manifest_path), 'Missing/stale/failed dataset audit')
    for name, digest in manifest['file_sha256'].items():
        require(sha256(safe_path(dataset, name)) == digest, 'Dataset file changed: ' + name)
    matches = [entry for entry in manifest['traces'] if entry['trace_path'] == trace_name]
    require(len(matches) == 1, 'Select exactly one manifest trace_path')
    entry = matches[0]
    catalog = json.loads(safe_path(dataset, manifest['catalog_path']).read_text())
    require(catalog == build_catalog(manifest['catalog_seed']), 'Unexpected adapter catalog')
    checks = manifest['adapter_checks']
    sources = {check['rank']: str(Path(check['adapter_dir']).resolve()) for check in checks}
    require(len(checks) == len(sources) == 3 and set(sources) == set(RANKS), 'Missing native rank template')
    model = Path(manifest['tokenizer']['path']).resolve()
    for name, digest in manifest['tokenizer']['file_sha256'].items():
        require(sha256(model / name) == digest, 'Tokenizer/model config changed: ' + name)
    for check in checks:
        current = inspect_adapter(sources[check['rank']], model, 'meta-llama/Llama-2-7b-hf', check['rank'])
        require(all(current[key] == check[key] for key in ('rank', 'weight_sha256', 'config_sha256')),
                'Native adapter identity changed')
    tokenizer = tokenizer or local_tokenizer(str(model))
    config = ExperimentConfig(
        routing_strategy='adapter-aware', num_adapters=len(catalog), alpha=0.1,
        req_rate=entry['target_rps'], duration=entry['duration_s'], workload_type='trace',
        trace_file=str(safe_path(dataset, trace_name)), workload_name='workload-v2-functional-only',
        gpu_ids=gpu_ids, num_workers=len(gpu_ids.split(',')), num_token=15000,
        routing_w1=1.0, routing_w2=0.4, routing_w3=0.0, load_metric='rwpt_active',
        profiled_rank_beta=0.00954, allow_shared_gpu=allow_shared_gpu)
    config.validate()
    mapping = []
    for index, adapter in enumerate(catalog):
        rank = RANKS[index % len(RANKS)]
        require(adapter['adapter_id'] == index and adapter['rank'] == rank
                and adapter['alias_index'] == index // len(RANKS), 'Catalog differs from launcher alias order')
        mapping.append(dict(adapter_id=index, rank=rank,
                            adapter_dir=sources[rank] + '-' + str(adapter['alias_index'])))
    rows = read_jsonl(config.trace_file)
    require(len(rows) == entry['requests'] == manifest['request_count'], 'Trace request count mismatch')
    require(math.isclose(len(rows) / config.req_rate, config.duration, rel_tol=0, abs_tol=1e-9),
            'Wrong manifest replay duration')
    lengths, requests, seen, previous = {}, [], set(), -1.0
    for row in rows:
        require(all(type(row[key]) is int for key in ('req_id', 'adapter_id', 'rank', 'input_len', 'output_len')),
                'Noninteger trace identity/length')
        rid, aid, length, output, arrival = (row[key] for key in
                                           ('req_id', 'adapter_id', 'input_len', 'output_len', 'req_time'))
        require(rid not in seen and 0 <= aid < len(mapping) and row['rank'] == mapping[aid]['rank'],
                'Duplicate request/wrong adapter rank')
        require(row['prompt_recipe'] == PROMPT_RECIPE and length > 0 and output > 0
                and length + output <= manifest['max_total_tokens'], 'Invalid recipe or request length')
        require(type(arrival) in (int, float) and math.isfinite(arrival)
                and 0 <= arrival < config.duration and previous <= arrival, 'Invalid trace timing')
        seen.add(rid)
        previous = arrival
        if length not in lengths:
            lengths[length] = len(tokenizer.encode(render_prompt(length)))
        require(lengths[length] == length, 'Actual tokenizer input length differs from dataset')
        requests.append(dict(trace_req_id=rid, adapter_id=aid, rank=row['rank'], input_len=length,
                             output_len=output, req_time=arrival, adapter_dir=mapping[aid]['adapter_dir']))
    require(set(row['adapter_id'] for row in requests) == set(range(len(catalog))),
            'Selected trace does not exercise every catalog adapter')
    plan = dict(dataset_root=str(dataset), trace=entry, manifest_sha256=sha256(manifest_path),
                trace_sha256=manifest['file_sha256'][trace_name],
                catalog_sha256=manifest['file_sha256'][manifest['catalog_path']],
                prompt_recipe=PROMPT_RECIPE, base_model=str(model), adapter_sources=sources,
                adapter_mapping=mapping, requests=requests, input_lengths_checked=len(lengths),
                source_window=entry['window_id'], seed=entry['seed'], scenario=entry['scenario'],
                performance_result=False, full_trace_replayed=True, base_weight_identity_rechecked=False)
    return config, plan, tokenizer


async def replay(host, plan, records, timeout):
    import aiohttp

    prefix = 'trace-check-' + uuid4().hex[:12]
    started = time.monotonic()

    async def send(session, row):
        case = dict(row, request_id=prefix + '-' + str(row['trace_req_id']),
                    prompt=render_prompt(row['input_len']))
        record = await send_smoke_request(session, host, case, require_nonempty_text=False)
        record.pop('prompt', None)
        records.append(record)
        if len(records) % 120 == 0:
            print(f'     Completed {len(records)}/{len(plan["requests"])} trace requests', flush=True)

    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(limit=0),
                                    timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=10)) as session:
        tasks = []
        try:
            for row in plan['requests']:
                delay = started + row['req_time'] - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(send(session, row)))
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def worker_rows(directory, num_workers):
    for worker in range(num_workers):
        with (Path(directory) / f'worker_{worker}.jsonl').open() as handle:
            for line in handle:
                if line.endswith('\n'):
                    yield dict(json.loads(line), _log_worker_id=worker)


def analyze(config, plan, records, routes, workers, dispatch, tokenizer, reset_confirmed):
    errors, missing = [], []
    expected = {row['trace_req_id']: row for row in plan['requests']}
    by_id = {row['request_id']: row for row in records}
    route_by_id = {row['request_id']: row for row in routes}
    if (len(records) != len(expected) or len(by_id) != len(records)
            or Counter(row['trace_req_id'] for row in records) != Counter(expected.keys())):
        errors.append('Client trace coverage missing or duplicated')
    if len(routes) != len(by_id) or set(route_by_id) != set(by_id):
        errors.append('Routing coverage missing or duplicated')
    worker_counts, ranks, adapters = Counter(), Counter(), set()
    whitespace = 0
    for record in records:
        try:
            original = expected[record['trace_req_id']]
            require(all(record[key] == original[key] for key in original), 'Client changed trace request')
            require(record['success'], record.get('error', 'HTTP request failed'))
            validate_tokens(record['tokens'], original['output_len'], require_nonempty_text=False)
            validate_decoded_text(record['tokens'], tokenizer)
            require(all(type(record[key]) in (int, float) and math.isfinite(record[key])
                        and record[key] >= 0 for key in ('ttft', 'total_latency'))
                    and record['ttft'] <= record['total_latency'], 'Invalid request timing')
            whitespace += not record['generated_text'].strip()
            route = route_by_id[record['request_id']]
            wid = route['selected_worker']
            require(type(wid) is int and 0 <= wid < config.num_workers, 'Unexpected worker')
            require(route['adapter_dir'] == original['adapter_dir'] and route['prompt_len'] == original['input_len'],
                    'Router adapter/prompt differs from dataset')
            require(route['profiled_rank_beta'] == config.profiled_rank_beta
                    and route['load_metric'] == config.load_metric
                    and all(route['routing_' + key] == getattr(config, 'routing_' + key)
                            for key in ('w1', 'w2', 'w3')), 'Actual routing configuration changed')
            worker_counts[wid] += 1
            ranks[original['rank']] += 1
            adapters.add(original['adapter_id'])
        except (KeyError, ValueError, TypeError) as error:
            errors.append(f'{record.get("request_id")}: {error}')
    received, terminal = Counter(), Counter()
    for row in workers:
        wid = row.get('worker_id')
        require(type(wid) is int and 0 <= wid < config.num_workers, 'Invalid worker log ID')
        require(wid == row['_log_worker_id'], 'Worker ID differs from log filename')
        if row['event'] in ('received', 'terminal'):
            request_id = row['request_id']
            case = by_id.get(request_id)
            route = route_by_id.get(request_id, {})
            if case is None or route.get('selected_worker') != wid:
                errors.append('Worker received/terminated unknown or misrouted request')
                continue
            if row['event'] == 'received':
                received[request_id] += 1
                if any(row[key] != case[key] for key in ('rank', 'input_len', 'adapter_dir')):
                    errors.append('Worker received wrong rank, input length or adapter')
            else:
                terminal[request_id] += 1
                if not row['success']:
                    errors.append('Worker failed request generation')
        elif row['event'] == 'lifecycle':
            for group in row['requests'].values():
                for request in group:
                    case = by_id.get(request['request_id'])
                    route = route_by_id.get(request['request_id'], {})
                    if (case is None or route.get('selected_worker') != wid
                            or any(request[key] != case[key] for key in ('rank', 'input_len', 'adapter_dir'))):
                        errors.append('Lifecycle membership or original prompt/rank/adapter changed')
    expected_ids = Counter(by_id.keys())
    if received != expected_ids or terminal != expected_ids:
        errors.append('Worker receive/terminal coverage missing or duplicated')
    if not reset_confirmed:
        errors.append('Initial cache reset was not confirmed')
    for wid in range(config.num_workers):
        if not worker_counts[wid]:
            missing.append(f'Worker {wid} received no requests')
    if set(ranks) != set(RANKS) or len(adapters) != config.num_adapters:
        missing.append('Successful rank/adapter coverage is incomplete')
    errors.extend(dispatch['errors'])
    missing.extend(dispatch['missing_coverage'])
    return dict(status='failed' if errors else ('incomplete' if missing else 'passed'), errors=errors,
                missing_coverage=missing, completed_requests=sum(row['success'] for row in records),
                planned_requests=len(expected), checked_requests=len(records), rank_request_counts=dict(ranks),
                active_adapter_count=len(adapters), worker_request_counts=dict(worker_counts),
                whitespace_only_requests=whitespace,
                warnings=['Synthetic-prompt whitespace/empty output is not a semantic quality pass'] if whitespace else [],
                performance_result=False, full_trace_replayed=True, allow_shared_gpu=config.allow_shared_gpu,
                text_decode_checked=True, dispatch=dispatch,
                numerical_scope='Finite sampled-token logprobs and decoding; not full-logit equivalence')


def run(config, plan, tokenizer, output_dir, timeout=600, runner_factory=None):
    from ..routing_experiment.runner import ExperimentRunner

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    source_files = ['benchmarks/workload_v2/functional_replay.py', 'benchmarks/workload_v2/common.py',
                    'benchmarks/trace.py', 'benchmarks/launch_server.py', 'benchmarks/exp_suite.py',
                    'benchmarks/routing_experiment/runner.py', 'benchmarks/routing_experiment/inference_smoke.py',
                    'benchmarks/routing_experiment/gpu_validation.py', 'slora/server/router/gpu_worker.py',
                    'slora/server/router/dp_manager.py', 'slora/server/router/dispatch_tracker.py']
    manifest = dict(config=asdict(config), plan=plan, performance_result=False, python_executable=sys.executable,
                    source_sha256={name: sha256(root / name) for name in source_files})
    write_json(output / 'functional_replay_manifest.json', manifest)
    old_handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    runner = (runner_factory or ExperimentRunner)(output_dir=str(output), benchmarks_dir=str(root / 'benchmarks'),
                                                 validation_log=True, allow_shared_gpu=config.allow_shared_gpu)

    def interrupted(number, frame):
        raise KeyboardInterrupt(f'Interrupted by signal {number}')

    for number in old_handlers:
        signal.signal(number, interrupted)
    environment = dict(SLORA_REAL_MODEL=plan['base_model'], TOKENIZERS_PARALLELISM='false',
                       SLORA_REAL_ADAPTER_DIRS=':'.join(plan['adapter_sources'][rank] for rank in RANKS),
                       PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', ''),
                       PYTHONPATH=str(root) + (os.pathsep + os.environ['PYTHONPATH']
                                              if os.environ.get('PYTHONPATH') else ''))
    old_environment = {key: os.environ.get(key) for key in environment}
    records, reset = [], False
    summary = dict(status='failed', errors=[], performance_result=False)
    try:
        os.environ.update(environment)
        runner._start_server(config)
        manifest['gpu_preflight'] = runner._gpu_preflight
        manifest['diagnostics_dir'] = str(runner._current_diagnostics_dir)
        write_json(output / 'functional_replay_manifest.json', manifest)
        runner._wait_for_server()
        require(runner._update_routing_config(w1=config.routing_w1, w2=config.routing_w2,
                w3=config.routing_w3, load_metric=config.load_metric, reset_stats=True), 'Routing update failed')
        directory = runner._current_diagnostics_dir
        require(runner._reset_adapter_cache(), 'Cache reset failed')
        wait_valid_report(directory, timeout, empty=True, num_workers=config.num_workers)
        reset = True
        asyncio.run(replay(runner.server_host, plan, records, timeout))
        wait_for_dispatch_drain(directory, len(plan['requests']), config.num_workers, timeout=timeout)
        wait_valid_report(directory, timeout, num_workers=config.num_workers)
        dispatch = analyze_dispatch_evidence(directory, len(plan['requests']), config.num_workers)
        summary = analyze(config, plan, records, read_records(directory / 'route_decisions.jsonl'),
                          worker_rows(directory, config.num_workers), dispatch, tokenizer, reset)
    except (Exception, KeyboardInterrupt) as error:
        summary = dict(status='failed', errors=[f'{type(error).__name__}: {error}'], performance_result=False,
                       completed_requests=sum(row['success'] for row in records),
                       planned_requests=len(plan['requests']), reset_confirmed=reset)
    finally:
        try:
            write_jsonl(output / 'request_records.jsonl', sorted(records, key=lambda row: row['trace_req_id']))
            write_json(output / 'functional_replay_summary.json', summary)
        finally:
            try:
                runner._stop_server()
            finally:
                runner._local_http.close()
                for number, handler in old_handlers.items():
                    signal.signal(number, handler)
                for key, value in old_environment.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print('Summary: ' + str(output / 'functional_replay_summary.json'), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--trace', default=DEFAULT_TRACE)
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--allow-shared-gpu', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--dry-run', action='store_true', help='Validate all inputs on CPU; do not start a server')
    args = parser.parse_args(argv)
    if not args.dry_run and args.output_dir is None:
        parser.error('--output-dir is required unless --dry-run is used')
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error('--request-timeout must be finite and positive')
    config, plan, tokenizer = build_plan(args.dataset, args.trace, args.gpu_ids, args.allow_shared_gpu)
    print(json.dumps(dict(trace=plan['trace'], config=asdict(config), performance_result=False,
                          input_lengths_checked=plan['input_lengths_checked']), indent=2), flush=True)
    if args.dry_run:
        print('CPU preflight passed; no GPU initialized or experiment started.', flush=True)
        return 0
    summary = run(config, plan, tokenizer, args.output_dir, args.request_timeout)
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
