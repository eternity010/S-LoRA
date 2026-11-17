"""Diagnostic trace replay of actual prefill batching; not a performance measurement."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from slora.server.router.prefill_diagnostics import PROTOCOL
from slora.server.router.rwpt import rank_weighted_prompt_tokens
from . import functional_replay
from .common import sha256
from .performance_replay import finite, json_digest, prepare_plan, require, validate_plan


def prepare(dataset, trace, gpu_ids='0,1', *, beta=.00954, w2=.4, num_token=15000,
            cpu_adapter_cache=False, tokenizer=None):
    config, plan, tokenizer = prepare_plan(dataset, trace, gpu_ids, beta=beta, w2=w2,
        num_token=num_token, cpu_adapter_cache=cpu_adapter_cache, tokenizer=tokenizer)
    settings = dict(protocol=PROTOCOL, beta=beta, timing='model_rpc_prefill_wall', scope='all_prefill_batches')
    root = Path(__file__).resolve().parents[2]
    sources = dict(plan['identity']['client_source_sha256'])
    for name in ('benchmarks/workload_v2/batch_diagnostics.py', 'slora/server/router/prefill_diagnostics.py'):
        sources[name] = sha256(root / name)
    identity = dict(plan['identity'], batch_diagnostics=settings, client_source_sha256=sources)
    plan.update(batch_diagnostics=settings, identity=identity, input_fingerprint=json_digest(identity))
    validate_plan(plan)
    return config, plan, tokenizer


def read_headers(directory, config, settings, run_id, owned_pids=None, serving_limits=None):
    directory = Path(directory)
    require({p.name for p in directory.glob('worker_*.jsonl')}
            == {f'worker_{i}.jsonl' for i in range(config.num_workers)}, 'Missing/extra Worker batch logs')
    headers, pids = {}, set()
    gpu_ids = [int(g) for g in config.gpu_ids.split(',')]
    for wid in range(config.num_workers):
        with (directory / f'worker_{wid}.jsonl').open() as handle:
            header = json.loads(next(handle))
        require(header.get('event') == 'header' and header.get('sequence') == 0
                and header.get('protocol') == PROTOCOL and header.get('settings') == settings
                and header.get('worker_id') == wid and header.get('run_id') == run_id
                and header.get('gpu_id') == gpu_ids[wid], 'Worker batch diagnostic identity differs')
        pid = header.get('pid')
        require(type(pid) is int and pid > 0 and pid not in pids
                and (owned_pids is None or str(pid) in owned_pids), 'Batch log is not from an owned unique Worker')
        pids.add(pid)
        backend = header.get('backend', {})
        require(backend.get('world_size') == 1 and backend.get('num_token') == config.num_token
                and type(backend.get('max_req_total_len')) is int and backend['max_req_total_len'] >= 2048
                and type(backend.get('batch_max_tokens')) is int and backend['batch_max_tokens'] > 0,
                'Unsupported Worker batch diagnostic backend')
        if serving_limits is not None:
            require(all(backend.get(key) == serving_limits.get(key)
                        for key in ('max_req_total_len', 'batch_max_tokens')),
                    'Worker batch limits differ from actual service receipt')
        headers[str(wid)] = header
    return headers


def analyze(directory, config, plan, records, headers, worker_counts):
    import numpy as np

    current = read_headers(directory, config, plan['batch_diagnostics'], next(iter(headers.values()))['run_id'])
    require(current == headers, 'Worker batch headers changed during replay')
    expected = {r['request_id']: r for r in records}
    require(len(expected) == len(records) == len(plan['requests']) and all(r['success'] for r in records),
            'Client coverage is incomplete/duplicated/failed')
    planned = {r['trace_req_id']:r for r in plan['requests']}
    require(Counter(r['trace_req_id'] for r in records) == Counter(planned.keys())
            and all(all(r[key] == planned[r['trace_req_id']][key]
                        for key in ('adapter_dir','input_len','rank','output_len','req_time')) for r in records),
            'Client requests differ from the frozen trace plan')
    seen, request_counts, batches, timings = set(), Counter(), [], []
    groups = {name:defaultdict(lambda: dict(batches=0, requests=0, raw_prompt_tokens=0, rpc_wall_ms=0.))
              for name in ('single_vs_multi', 'branch', 'max_input_len', 'rank_mix',
                           'prompt_length_uniformity', 'microbenchmark_shape_scope')}
    size_hist, unique_hist = Counter(), Counter()
    for wid in range(config.num_workers):
        with (Path(directory) / f'worker_{wid}.jsonl').open() as handle:
            next(handle)
            for seq, line in enumerate(handle, 1):
                row = json.loads(line)
                require(row.get('event') == 'prefill' and row.get('sequence') == seq
                        and row.get('worker_id') == wid, 'Invalid batch event ordering')
                requests = row['requests']
                require(requests and row['batch_size'] == len(requests), 'Invalid prefill membership')
                for request in requests:
                    rid = request['request_id']
                    require(rid in expected and rid not in seen, 'Missing/extra/duplicate prefill request')
                    require(all(request[k] == expected[rid][k] for k in ('adapter_dir', 'input_len', 'rank')),
                            'Prefill request differs from the trace replay')
                    seen.add(rid)
                    request_counts[str(wid)] += 1
                lengths = [r['input_len'] for r in requests]
                ranks = Counter(r['rank'] for r in requests)
                total, maximum, size = sum(lengths), max(lengths), len(requests)
                distinct = len({r['adapter_dir'] for r in requests})
                branch = 'triton_prefill' if size >= 2 and maximum >= 200 and max(ranks) >= 64 else 'bgmv'
                require(row['total_prompt_tokens'] == total and row['min_input_len'] == min(lengths)
                        and row['max_input_len'] == maximum and row['max_rank'] == max(ranks)
                        and row['distinct_adapters'] == distinct and row['branch_from_dimensions'] == branch
                        and row['rwpt'] == sum(rank_weighted_prompt_tokens(r['input_len'], r['rank'], config.profiled_rank_beta)
                                               for r in requests), 'Recorded batch shape/branch/workload differs')
                require(total <= headers[str(wid)]['backend']['batch_max_tokens'], 'Batch exceeds actual prefill limit')
                wall = row['model_rpc_prefill_wall_ms']
                require(finite(wall) and wall > 0 and finite(row['timestamp']), 'Invalid prefill wall timing')
                length_bin = ('lt200' if maximum < 200 else '200-511' if maximum < 512
                              else '512-1023' if maximum < 1024 else 'ge1024')
                uniform = min(lengths) == maximum
                inside = size in (1, 2) and uniform and maximum in (256, 512) and distinct == size
                labels = dict(single_vs_multi='single' if size == 1 else 'multi', branch=branch,
                    max_input_len=length_bin, rank_mix=','.join(f'{r}:{n}' for r,n in sorted(ranks.items())),
                    prompt_length_uniformity='uniform' if uniform else 'heterogeneous',
                    microbenchmark_shape_scope='inside' if inside else 'outside')
                for name, label in labels.items():
                    entry = groups[name][label]
                    entry['batches'] += 1
                    entry['requests'] += size
                    entry['raw_prompt_tokens'] += total
                    entry['rpc_wall_ms'] += wall
                size_hist[str(size)] += 1
                unique_hist[str(distinct)] += 1
                timings.append(wall)
                batches.append(row)
    require(seen == set(expected), 'Prefill batches do not cover all successful replay requests')
    require(all(request_counts[str(i)] == worker_counts[str(i)] for i in range(config.num_workers)),
            'Worker prefill membership differs from Router dispatch counts')
    require(batches, 'No real prefill batches observed')
    total_time = sum(timings)
    for values in groups.values():
        for entry in values.values():
            entry.update(batch_share=entry['batches']/len(batches), request_share=entry['requests']/len(records),
                         rpc_time_share=entry['rpc_wall_ms']/total_time)
    return dict(status='passed', protocol=PROTOCOL, performance_result=False, requests=len(records),
        prefill_batches=len(batches), mean_batch_size=len(records)/len(batches),
        worker_request_counts={str(i):request_counts[str(i)] for i in range(config.num_workers)},
        batch_size_histogram=dict(sorted(size_hist.items(), key=lambda p:int(p[0]))),
        distinct_adapters_histogram=dict(sorted(unique_hist.items(), key=lambda p:int(p[0]))),
        groups={k:dict(v) for k,v in groups.items()}, model_rpc_prefill_wall_ms=dict(
            sum=total_time, median=float(np.median(timings)), p90=float(np.percentile(timings,90))),
        limitations=['Batch composition is observed under an instrumented RWPT replay, not a counterfactual',
            'Branch labels follow runtime dimensions/source rules, not a traced CUDA kernel inventory',
            'Wall time includes engine construction, GPU forward, sampling and host/device transfers',
            'No extra CUDA barrier/events; wall time is not the engine CUDA interval of the microbenchmark',
            'Microbenchmark shape match does not imply equal cache residency, memory layout or execution cost',
            'Logging can perturb batching; summed Worker time is not global elapsed or the critical path',
            'Only prefill is observed; no decode, remaining active work, universal beta/C or performance gain is inferred'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=functional_replay.DEFAULT_DATASET)
    parser.add_argument('--trace', default='traces/w01_seed2027_production_reference_8rps.jsonl')
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--beta', type=float, default=.00954)
    parser.add_argument('--w2', type=float, default=.4)
    parser.add_argument('--num-token', type=int, default=15000)
    parser.add_argument('--cpu-adapter-cache', action='store_true')
    parser.add_argument('--output-root', type=Path, default=Path('/home/hzheng/rankflow-results/diagnostics'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    config, plan, tokenizer = prepare(args.dataset, args.trace, args.gpu_ids, beta=args.beta, w2=args.w2,
        num_token=args.num_token, cpu_adapter_cache=args.cpu_adapter_cache)
    if args.run:
        from .performance_run import run
        return run(config, plan, tokenizer, output_root=args.output_root)[1]
    print(json.dumps(dict(status='cpu_preflight_passed', trace=plan['trace'], settings=plan['batch_diagnostics'],
        performance_result=False, server_started=False, gpu_environment_checked=False,
        input_fingerprint=plan['input_fingerprint']), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
