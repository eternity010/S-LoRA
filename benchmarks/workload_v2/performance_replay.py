"""Workload-v2 CPU preflight and managed, strictly checked performance replay."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np

from slora.utils.model_utils import get_model_config, resolve_request_limits
from . import functional_replay
from .common import render_prompt, sha256
from ..routing_experiment.inference_smoke import validate_decoded_text, validate_tokens


PROTOCOL = 'workload-v2-performance-client-v1'
STAGE = 'client-core-only'
PREFILL_BATCH_BUDGET = 8192


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prepare_plan(dataset, trace_name, gpu_ids='0,1', *, routing_strategy='adapter-aware',
                 load_metric='rwpt_active', beta=0.00954, w1=1.0, w2=0.4, w3=0.0,
                 num_token=15000, routing_capacity=None, resource_routing_mode='off',
                 replication_mode='off', cpu_adapter_cache=False, tokenizer=None):
    require(type(cpu_adapter_cache) is bool, 'cpu_adapter_cache must be boolean')
    for name, value in dict(beta=beta, w1=w1, w2=w2, w3=w3).items():
        require(finite(value) and value >= 0, f'{name} must be finite and nonnegative')
    require(type(num_token) is int and num_token > 0, 'num_token must be a positive integer')
    require(routing_capacity is None or (finite(routing_capacity) and routing_capacity > 0),
            'routing_capacity must be positive when supplied')
    require(resource_routing_mode in ('off', 'guard', 'tiered'),
            f'Invalid resource_routing_mode: {resource_routing_mode}')
    require(resource_routing_mode == 'off' or routing_strategy == 'adapter-aware',
            'resource_routing_mode requires routing_strategy="adapter-aware"')
    require(replication_mode in ('off', 'conflict', 'popularity', 'dlora'),
            f'Invalid replication_mode: {replication_mode}')
    require(replication_mode == 'off' or routing_strategy == 'adapter-aware',
            'replication_mode requires routing_strategy="adapter-aware"')
    config, functional, tokenizer = functional_replay.build_plan(
        dataset, trace_name, gpu_ids, allow_shared_gpu=False, tokenizer=tokenizer)
    manifest_path = Path(dataset) / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    require(sha256(manifest_path) == functional['manifest_sha256'], 'Manifest changed during preflight')
    config = replace(config, routing_strategy=routing_strategy, load_metric=load_metric,
                     profiled_rank_beta=beta, routing_w1=w1, routing_w2=w2, routing_w3=w3,
                     num_token=num_token, routing_capacity=routing_capacity,
                     resource_routing_mode=resource_routing_mode,
                     replication_mode=replication_mode,
                     alpha=manifest.get('within_rank_alpha', 1.0),
                     workload_name='workload-v2-performance-prepared')
    config.validate()
    plan = dict(functional)
    plan.pop('full_trace_replayed')
    root = Path(__file__).resolve().parents[2]
    sources = ['benchmarks/workload_v2/performance_replay.py',
               'benchmarks/workload_v2/functional_replay.py', 'benchmarks/workload_v2/common.py',
               'benchmarks/routing_experiment/config.py', 'benchmarks/routing_experiment/inference_smoke.py',
               'benchmarks/rank_profile/check_adapter.py', 'slora/utils/model_utils.py']
    model_config = get_model_config(plan['base_model'])
    input_limit, total_limit = resolve_request_limits(model_config, config.num_token)
    batch_budget = max(total_limit, min(PREFILL_BATCH_BUDGET, config.num_token - 1))
    startup = dict(cpu_adapter_cache=cpu_adapter_cache, batch_max_tokens=batch_budget)
    identity = dict(manifest_sha256=plan['manifest_sha256'], trace_sha256=plan['trace_sha256'],
                    catalog_sha256=plan['catalog_sha256'], config=asdict(config), protocol=PROTOCOL,
                    tokenizer=manifest['tokenizer'], adapter_checks=manifest['adapter_checks'],
                    request_limits=dict(input=input_limit, total=min(total_limit, manifest['max_total_tokens'])),
                    request_plan_sha256=json_digest(plan['requests']), startup=startup,
                    client_source_sha256={name: sha256(root / name) for name in sources})
    plan.update(protocol=PROTOCOL, stage=STAGE, performance_result=False, planned_full_trace=True,
                cpu_preflight_passed=True, validation_log_required=False, identity=identity, startup=startup,
                request_plan_sha256=identity['request_plan_sha256'], input_fingerprint=json_digest(identity))
    validate_plan(plan)
    return config, plan, tokenizer


def validate_plan(plan):
    require(plan.get('protocol') == PROTOCOL and plan.get('cpu_preflight_passed') is True,
            'Expected a CPU-prepared performance-client plan')
    rows, trace = plan['requests'], plan['trace']
    require(plan.get('request_plan_sha256') == json_digest(rows), 'Prepared request plan changed')
    if 'identity' in plan:
        require(plan['identity']['request_plan_sha256'] == plan['request_plan_sha256']
                and plan.get('input_fingerprint') == json_digest(plan['identity']), 'Input identity changed')
        require(plan.get('startup', {}) == plan['identity'].get('startup', {}), 'Startup identity changed')
        require(plan.get('routing_shadow') == plan['identity'].get('routing_shadow'), 'Shadow identity changed')
        require(plan.get('batch_diagnostics') == plan['identity'].get('batch_diagnostics'), 'Batch diagnostic identity changed')
        require(plan.get('batch_forecast') == plan['identity'].get('batch_forecast'), 'Batch forecast identity changed')
        require(plan.get('resource_shadow') == plan['identity'].get('resource_shadow'), 'Resource shadow identity changed')
    require(type(plan.get('startup', {}).get('cpu_adapter_cache', False)) is bool,
            'cpu_adapter_cache must be boolean')
    duration = trace['duration_s']
    require(finite(duration) and duration > 0 and len(rows) == trace['requests'] > 0,
            'Invalid replay window or request count')
    require(finite(trace['target_rps']) and trace['target_rps'] > 0
            and math.isclose(len(rows) / duration, trace['target_rps'], rel_tol=1e-12),
            'Offered rate differs from trace count/duration')
    limits = plan.get('identity', {}).get('request_limits', {'input': 2048, 'total': 2048})
    seen, previous = set(), -1.0
    for row in rows:
        require(type(row['trace_req_id']) is int and row['trace_req_id'] >= 0
                and row['trace_req_id'] not in seen, 'Invalid or duplicate trace request ID')
        seen.add(row['trace_req_id'])
        require(finite(row['req_time']) and previous <= row['req_time'] < duration
                and row['req_time'] >= 0, 'Invalid or reordered arrival')
        previous = row['req_time']
        require(all(type(row[key]) is int and row[key] > 0 for key in ('input_len', 'output_len', 'rank'))
                and row['input_len'] <= limits['input']
                and row['input_len'] + row['output_len'] <= limits['total'], 'Invalid request length/rank')
        require(type(row['adapter_id']) is int and row['adapter_id'] >= 0
                and isinstance(row['adapter_dir'], str) and row['adapter_dir'], 'Invalid adapter identity')


def prepare_w2_sweep(config, plan, values):
    """Derive trial identities while keeping requests, beta and resources fixed."""
    validate_plan(plan)
    require(config.routing_strategy == 'adapter-aware', 'w2 sweeps require adapter-aware routing')
    require(plan['identity']['config'] == asdict(config), 'Config differs from CPU plan')
    require(len(values) >= 2 and all(finite(v) and v >= 0 for v in values),
            'Provide at least two finite nonnegative w2 values')
    require(len(set(values)) == len(values), 'Duplicate w2 values; repeat a sweep as a separate batch')
    trials = []
    for value in values:
        selected = replace(config, routing_w2=value)
        selected.validate()
        identity = dict(plan['identity'], config=asdict(selected))
        trial = dict(plan, identity=identity, input_fingerprint=json_digest(identity))
        validate_plan(trial)
        trials.append((selected, trial))
    return trials


def check_event(event, index, output_len, vocab_size=32000):
    require(isinstance(event, dict) and isinstance(event.get('token'), dict), 'Malformed token event')
    token, finished = event['token'], event.get('finished')
    require(type(token.get('id')) is int and 0 <= token['id'] < vocab_size, 'Invalid token ID')
    require(finite(token.get('logprob')), 'Missing/nonfinite sampled-token logprob')
    require(isinstance(token.get('text'), str), 'Missing token text')
    require(type(finished) in (bool, int) and finished in (0, 1), 'Invalid/aborted terminal flag')
    require(index < output_len and bool(finished) == (index == output_len - 1),
            'Too many tokens or early/missing terminal flag')


async def send_request(session, host, row, prompt, request_id, replay_start, *, record_sink=None):
    sent = time.monotonic() - replay_start
    record = dict(row, request_id=request_id, scheduled_s=row['req_time'], sent_s=sent,
                  send_delay_s=max(0.0, sent - row['req_time']), first_token_s=None, finished_s=None,
                  ttft_s=None, latency_s=None, http_status=None, success=False, error=None, tokens=[])
    if record_sink is not None:
        record_sink.append(record)
    body = dict(req_id=request_id, lora_dir=row['adapter_dir'], inputs=prompt,
                parameters=dict(do_sample=False, ignore_eos=True, max_new_tokens=row['output_len']))
    try:
        async with session.post(host.rstrip('/') + '/generate_stream', json=body, allow_redirects=False) as response:
            record['http_status'] = response.status
            response.raise_for_status()
            require(200 <= response.status < 300, 'Unexpected HTTP redirect/status')
            require(response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower() == 'text/event-stream',
                    'Expected native SSE Content-Type')
            pending = None
            async for line in response.content:
                require(line.endswith(b'\n'), 'Truncated SSE line')
                if not line.strip(b'\r\n'):
                    if pending is not None:
                        received = time.monotonic() - replay_start
                        if record['first_token_s'] is None:
                            record['first_token_s'] = received
                            record['ttft_s'] = received - sent
                        record['tokens'].append(pending)
                        pending = None
                elif line.startswith(b'data:'):
                    # The native endpoint emits one JSON data line per blank-delimited SSE event.
                    require(pending is None, 'Multiple data lines in a native token event')
                    event = json.loads(line[5:].strip())
                    check_event(event, len(record['tokens']), row['output_len'])
                    token = event['token']
                    pending = dict(token={key: token[key] for key in ('id', 'text', 'logprob')},
                                   finished=event['finished'])
                elif not line.startswith((b':', b'event:', b'id:', b'retry:')):
                    raise ValueError('Unexpected native SSE field')
            require(pending is None, 'EOF before SSE event delimiter')
            require(len(record['tokens']) == row['output_len'], 'EOF before all requested tokens')
            record['success'] = True
    except asyncio.CancelledError:
        record['error'] = 'CancelledError: request cancelled'
        raise
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {error}'
    finally:
        record['finished_s'] = time.monotonic() - replay_start
        record['latency_s'] = record['finished_s'] - sent
    return record


async def wait_until(deadline):
    while True:
        delay = deadline - time.monotonic()
        if delay <= 0:
            return
        await asyncio.sleep(delay)


async def replay_requests(host, plan, *, timeout_s=600, records=None):
    """Replay against an existing endpoint. Caller owns server/GPU/exclusivity checks."""
    import aiohttp

    validate_plan(plan)
    require(finite(timeout_s) and timeout_s > 0, 'timeout_s must be finite and positive')
    require(isinstance(host, str) and host.startswith(('http://', 'https://')), 'Expected an HTTP endpoint')
    records = [] if records is None else records
    require(isinstance(records, list) and not records, 'Output record buffer must be an empty list')
    # Prepare text outside the measured window; no tokenization or disk writes inside replay.
    prompts = {length: render_prompt(length) for length in {row['input_len'] for row in plan['requests']}}
    prefix = 'perf-' + uuid4().hex
    # Keep idle client sockets below uvicorn's 5s default keep-alive timeout to avoid reuse races.
    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2.0),
                                    timeout=aiohttp.ClientTimeout(total=timeout_s, sock_connect=min(10, timeout_s))) as session:
        wall_start = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()

        async def send(row):
            await send_request(session, host, row, prompts[row['input_len']],
                               prefix + '-' + str(row['trace_req_id']), started, record_sink=records)

        tasks = []
        try:
            for row in plan['requests']:
                await wait_until(started + row['req_time'])
                tasks.append(asyncio.create_task(send(row)))
            await asyncio.gather(*tasks)
            await wait_until(started + plan['trace']['duration_s'])
            elapsed = time.monotonic() - started
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return dict(records=sorted(records, key=lambda row: row['trace_req_id']), elapsed_s=elapsed,
                replay_start_utc=wall_start, protocol=PROTOCOL, stage=STAGE, performance_result=False)


def summarize(plan, records, elapsed_s, tokenizer, *, max_transport_failures=0):
    """Validate after drain and calculate diagnostic metrics, not formal-run eligibility."""
    validate_plan(plan)
    expected = {row['trace_req_id']: row for row in plan['requests']}
    require(isinstance(records, list) and all(isinstance(row, dict) for row in records),
            'Expected a list of request record objects')
    trace_ids = Counter(row.get('trace_req_id') for row in records if type(row.get('trace_req_id')) is int)
    request_ids = Counter(row.get('request_id') for row in records if isinstance(row.get('request_id'), str))
    errors, transport_errors, accepted, send_delays = [], [], [], []
    if (len(records) != len(expected) or trace_ids != Counter(expected.keys())
            or sum(request_ids.values()) != len(records) or any(count != 1 for count in request_ids.values())):
        errors.append('Missing, duplicate or unknown client request records')
    valid_elapsed = finite(elapsed_s) and elapsed_s >= plan['trace']['duration_s']
    if not valid_elapsed:
        errors.append('Elapsed time must include the full offered window and final drain')
    whitespace = 0
    for record in records:
        try:
            rid = record['trace_req_id']
            require(type(rid) is int and rid in expected and trace_ids[rid] == 1, 'Unknown/duplicate trace request')
            require(isinstance(record['request_id'], str) and record['request_id']
                    and request_ids[record['request_id']] == 1, 'Invalid/duplicate runtime request ID')
            require(all(record.get(key) == value for key, value in expected[rid].items()),
                    'Actual request differs from trace plan')
            require(all(type(record.get(key)) is int for key in ('adapter_id', 'rank', 'input_len', 'output_len')),
                    'Request identity/length types changed')
            for key in ('scheduled_s', 'sent_s', 'send_delay_s'):
                require(finite(record[key]) and record[key] >= 0, 'Invalid client timing: ' + key)
            require(record['scheduled_s'] == expected[rid]['req_time']
                    and record['sent_s'] >= record['scheduled_s']
                    and math.isclose(record['send_delay_s'], record['sent_s'] - record['scheduled_s'],
                                     rel_tol=1e-9, abs_tol=1e-9), 'Scheduling delta mismatch')
            send_delays.append(record['send_delay_s'])
            error = record.get('error')
            if (record['success'] is False and isinstance(error, str)
                    and error.startswith(('ServerDisconnectedError:', 'ClientOSError:'))
                    and record['http_status'] is None and record['tokens'] == []
                    and record['first_token_s'] is None and record['ttft_s'] is None):
                require(valid_elapsed and finite(record['finished_s'])
                        and record['sent_s'] <= record['finished_s'] <= elapsed_s + 1e-9
                        and finite(record['latency_s']) and record['latency_s'] >= 0
                        and math.isclose(record['latency_s'], record['finished_s'] - record['sent_s'],
                                         rel_tol=1e-9, abs_tol=1e-9), 'Invalid failed request timing')
                transport_errors.append(f'{record["request_id"]}: {error}')
                continue
            require(record['success'] is True and record['error'] is None, error or 'Request failed')
            require(type(record['http_status']) is int and 200 <= record['http_status'] < 300, 'HTTP request failed')
            validate_tokens(record['tokens'], expected[rid]['output_len'], require_nonempty_text=False)
            validate_decoded_text(record['tokens'], tokenizer)
            for key in ('scheduled_s', 'sent_s', 'send_delay_s', 'first_token_s', 'finished_s', 'ttft_s', 'latency_s'):
                require(finite(record[key]) and record[key] >= 0, 'Invalid client timing: ' + key)
            require(record['scheduled_s'] == expected[rid]['req_time']
                    and record['sent_s'] >= record['scheduled_s']
                    and record['sent_s'] <= record['first_token_s'] <= record['finished_s'], 'Timing order mismatch')
            for key, wanted in (
                    ('send_delay_s', record['sent_s'] - record['scheduled_s']),
                    ('ttft_s', record['first_token_s'] - record['sent_s']),
                    ('latency_s', record['finished_s'] - record['sent_s'])):
                require(math.isclose(record[key], wanted, rel_tol=1e-9, abs_tol=1e-9), 'Timing delta mismatch')
            require(valid_elapsed and record['finished_s'] <= elapsed_s + 1e-9, 'Request extends beyond recorded drain')
            whitespace += not ''.join(event['token']['text'] for event in record['tokens']).strip()
            accepted.append(record)
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f'{record.get("request_id")}: {error}')
    metrics = dict(benchmark_time_s=elapsed_s if valid_elapsed else None,
                   throughput_rps=len(accepted) / elapsed_s if valid_elapsed else None)
    for label, key in (('latency', 'latency_s'), ('ttft', 'ttft_s'), ('send_delay', 'send_delay_s')):
        values = send_delays if label == 'send_delay' else [row[key] for row in accepted]
        metrics['avg_' + label + '_s'] = float(np.mean(values)) if values else None
        for percentile in (50, 90, 95, 99):
            metrics[f'p{percentile}_{label}_s'] = float(np.percentile(values, percentile, method='linear')) if values else None
    status = 'passed'
    if errors or len(transport_errors) > max_transport_failures or not accepted:
        status = 'failed'
    elif transport_errors:
        status = 'degraded'
    return dict(status=status, errors=errors + transport_errors, stage=STAGE, performance_result=False,
                total_requests=len(expected), completed_requests=len(accepted),
                failed_requests=len(expected) - len(accepted), observed_records=len(records),
                schedule_delay_samples=len(send_delays),
                metrics=metrics, empty_or_whitespace_requests=whitespace,
                warnings=['Empty/whitespace output is not a semantic quality pass'] if whitespace else [],
                metric_definitions=dict(version='client-metrics-v1', time_unit='s', throughput_unit='req/s',
                    latency='send to successful response EOF', ttft='send to first valid complete SSE token event',
                    benchmark_time='full offered window plus final response drain; no startup/post-hoc decoding',
                    throughput='validated successes divided by benchmark_time',
                    percentiles='linear interpolation, successful requests only',
                    send_delay='POST coroutine start minus scheduled arrival; valid unique attempts including failures'),
                limitations=['No GPU exclusivity, server config, cache reset or routing receipt checked at this stage',
                             'Client-side event parsing has overhead; not pure GPU timing',
                             'No warmup trimming, retries or automatic database registration'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=functional_replay.DEFAULT_DATASET)
    parser.add_argument('--trace', default=functional_replay.DEFAULT_TRACE)
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--routing-strategy', choices=('round-robin', 'adapter-aware'), default='adapter-aware')
    parser.add_argument('--load-metric', choices=('queue_length', 'active_requests', 'token_count', 'token_count_active', 'rwpt', 'rwpt_active'),
                        default='rwpt_active')
    parser.add_argument('--beta', type=float, default=0.00954)
    parser.add_argument('--w1', type=float, default=1.0)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--w2', type=float, default=0.4)
    weights.add_argument('--w2-values', type=float, nargs='+',
                         help='Sequential w2 trials on one server; reset stats/cache between trials')
    parser.add_argument('--w3', type=float, default=0.0)
    parser.add_argument('--num-token', type=int, default=15000)
    parser.add_argument('--routing-capacity', type=float, default=None,
                        help='Calibrated RWPT pressure capacity; legacy default uses batch_max_tokens')
    parser.add_argument('--resource-routing-mode', choices=('off', 'guard', 'tiered'), default='off',
                        help='Production unified-pool admission-risk routing mode (default: off)')
    parser.add_argument('--replication-mode', choices=('off', 'conflict', 'popularity', 'dlora'), default='off',
                        help='Production dynamic LoRA replication mode: off (default), conflict, popularity (QPS baseline), or dlora (dLoRA-style baseline)')
    parser.add_argument('--cpu-adapter-cache', action='store_true',
                        help='Experimental CPU weight preparation reuse; default off, falls back on cache errors')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='CPU preflight only; no server or GPU calls')
    mode.add_argument('--run', action='store_true', help='Launch a fresh exclusive-GPU performance run')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--output-dir', type=Path, help='Must not already exist')
    output.add_argument('--output-root', type=Path, default=Path('/home/hzheng/rankflow-results/runs'))
    parser.add_argument('--host', choices=('127.0.0.1', 'localhost'), default='127.0.0.1')
    parser.add_argument('--port', type=int, default=38000)
    parser.add_argument('--startup-timeout', type=float, default=4200)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--drain-timeout', type=float, default=60)
    parser.add_argument('--gpu-poll-interval', type=float, default=5)
    args = parser.parse_args(argv)
    config, plan, tokenizer = prepare_plan(args.dataset, args.trace, args.gpu_ids,
        routing_strategy=args.routing_strategy, load_metric=args.load_metric, beta=args.beta,
        w1=args.w1, w2=args.w2_values[0] if args.w2_values else args.w2,
        w3=args.w3, num_token=args.num_token, routing_capacity=args.routing_capacity,
        resource_routing_mode=args.resource_routing_mode,
        replication_mode=args.replication_mode,
        cpu_adapter_cache=args.cpu_adapter_cache)
    trials = prepare_w2_sweep(config, plan, args.w2_values) if args.w2_values else None
    if args.run:
        from .performance_run import run
        _, exit_code = run(config, plan, tokenizer, output_dir=args.output_dir, output_root=args.output_root,
            host=args.host, port=args.port, startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout, drain_timeout=args.drain_timeout,
            gpu_poll_interval=args.gpu_poll_interval,
            **({'w2_values': args.w2_values} if trials is not None else {}))
        return exit_code
    report = dict(status='cpu_preflight_passed', stage=STAGE, config=asdict(config),
                          trace=plan['trace'], startup=plan['startup'], input_lengths_checked=plan['input_lengths_checked'],
                          input_fingerprint=plan['input_fingerprint'], performance_result=False,
                          server_started=False, gpu_environment_checked=False,
                          dataset_registered_automatically=False)
    if trials is not None:
        report['w2_sweep'] = dict(protocol='managed-w2-sweep-v1',
            cache_protocol='reused-server-reset-adapter-cache',
            trials=[dict(w2=c.routing_w2, input_fingerprint=p['input_fingerprint'],
                         request_plan_sha256=p['request_plan_sha256']) for c, p in trials])
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
