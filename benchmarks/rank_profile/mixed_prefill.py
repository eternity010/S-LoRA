"""Fixed-batch, warmed prefill cost diagnostics; never a routing performance run."""

import argparse
from collections import Counter
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from uuid import uuid4

from .check_adapter import inspect_adapter
from ..workload_v2.common import render_prompt, sha256
from ..workload_v2.performance_replay import finite, json_digest, require
from ..workload_v2.performance_run import atomic_write, git_identity, GPUObserver, utc_now
from slora.server.router.rwpt import rank_weighted_prompt_tokens


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = 'fixed-batch-prefill-cost-v1'
RANKS = (16, 64, 128)
PAIRS = ((16, 16), (64, 64), (128, 128), (16, 64), (16, 128), (64, 128))
DEFAULT_MODEL = Path('/disk14T_2/hzheng/models/llama2-7b-nousresearch')
DEFAULT_ADAPTERS = Path('/disk14T_2/hzheng/models/llama2-adapters')
SOURCES = ('benchmarks/rank_profile/mixed_prefill.py', 'benchmarks/rank_profile/mixed_prefill_worker.py',
    'benchmarks/rank_profile/check_adapter.py', 'benchmarks/routing_experiment/runner.py',
    'benchmarks/workload_v2/performance_run.py', 'benchmarks/workload_v2/performance_replay.py',
    'benchmarks/workload_v2/common.py', 'slora/server/router/model_infer/model_rpc.py',
    'slora/server/router/model_infer/infer_batch.py', 'slora/server/router/model_infer/infer_adapter.py',
    'slora/server/router/model_infer/post_process.py', 'slora/models/peft/lora_unordered_batch_infer.py',
    'slora/models/peft/triton_kernel/lora/lora_prefill.py', 'slora/models/peft/lora_adapter.py',
    'slora/models/peft/cpu_adapter_cache.py', 'slora/server/input_params.py', 'slora/server/router/rwpt.py',
    'slora/common/mem_allocator.py', 'slora/common/configs/config.py', 'slora/common/basemodel/basemodel.py',
    'slora/models/llama/model.py', 'slora/models/llama2/model.py',
    'slora/models/llama2/layer_infer/transformer_layer_infer.py',
    'slora/models/peft/layer_weights/lora_layer_weight.py', 'slora/models/peft/layer_weights/hf_load_utils.py',
    'slora/server/io_struct.py', 'slora/server/sampling_params.py')


def prepare(model=DEFAULT_MODEL, adapter_root=DEFAULT_ADAPTERS, *, gpu_id=0,
            lengths=(256, 512), beta=.00954, warmups=5, repetitions=20, seed=2027,
            num_token=15000, batch_max_tokens=3072, cpu_adapter_cache=False, tokenizer=None,
            batch_sizes=(2,)):
    require(type(gpu_id) is int and gpu_id >= 0, 'gpu_id must be a physical nonnegative index')
    require(finite(beta) and beta >= 0, 'beta must be finite and nonnegative')
    require(type(warmups) is int and warmups >= 2 and type(repetitions) is int and repetitions >= 5,
            'Use at least two warmups and five measured repetitions')
    require(type(seed) is int and type(cpu_adapter_cache) is bool, 'Invalid seed/cache option')
    require(batch_sizes and len(set(batch_sizes)) == len(batch_sizes)
            and all(type(b) is int and b in (1, 2) for b in batch_sizes), 'Use distinct batch sizes 1 and/or 2')
    require(lengths and len(set(lengths)) == len(lengths)
            and all(type(n) is int and 2 <= n < 2048 for n in lengths), 'Invalid prompt lengths')
    require(len(lengths) >= 2, 'Two distinct lengths are needed for equal-parameter scale fits')
    require(type(num_token) is int and type(batch_max_tokens) is int
            and num_token > 0 and batch_max_tokens > 0, 'Invalid token limits')
    require(all(max(batch_sizes) * n <= batch_max_tokens for n in lengths), 'A fixed batch exceeds the batch token limit')
    model, adapter_root = Path(model).resolve(), Path(adapter_root).resolve()
    cfg = json.loads((model / 'config.json').read_text())
    require(cfg.get('rms_norm_eps') == 1e-5 and cfg.get('max_position_embeddings') == 4096,
            'Expected the prepared LLaMA-2-7B configuration')
    checks = [inspect_adapter(adapter_root / f'rank{r}', model, 'meta-llama/Llama-2-7b-hf', r) for r in RANKS]
    if tokenizer is None:
        from slora.server.tokenizer import get_tokenizer
        tokenizer = get_tokenizer(str(model), local_files_only=True)
    prompts = {str(n): list(tokenizer.encode(render_prompt(n))) for n in sorted(lengths)}
    require(all(len(ids) == int(n) and all(type(i) is int and 0 <= i < 32000 for i in ids)
                for n, ids in prompts.items()), 'Actual tokenizer lengths/IDs differ')
    aliases = {str(r): [str(adapter_root / f'rank{r}') + f'-{i}' for i in range(2)] for r in RANKS}
    resident = {alias: r * 4 for r in RANKS for alias in aliases[str(r)]}
    require(sum(resident.values()) < int(.2 * num_token)
            and sum(resident.values()) + max(lengths) * max(batch_sizes) < num_token, 'Insufficient resident/KV pool budget')
    cases = []
    for batch_size in sorted(batch_sizes):
        for n in sorted(lengths):
            for ranks in (PAIRS if batch_size == 2 else [(r,) for r in RANKS]):
                counters, dirs = Counter(), []
                for r in ranks:
                    dirs.append(aliases[str(r)][counters[r]])
                    counters[r] += 1
                cases.append(dict(case_id=f'b{batch_size}-l{n}-r' + '-'.join(map(str, ranks)), ranks=list(ranks),
                    adapter_dirs=dirs, input_len=n, batch_size=batch_size, raw_tokens=n * batch_size,
                    rwpt=sum(rank_weighted_prompt_tokens(n, r, beta) for r in ranks),
                    split=('single_reference' if batch_size == 1 else
                           'pure_training' if ranks[0] == ranks[1] else 'mixed_holdout')))
    hashes = {str(model / name): sha256(model / name) for name in
        ('config.json', 'tokenizer.model', 'tokenizer.json', 'tokenizer_config.json',
         'special_tokens_map.json', 'model.safetensors.index.json') if (model / name).is_file()}
    for check in checks:
        directory = Path(check['adapter_dir'])
        hashes[str(directory / 'adapter_config.json')] = check['config_sha256']
        hashes.update({str(directory / name): digest for name, digest in check['weight_sha256'].items()})
    hashes.update({str(p): sha256(p) for p in (ROOT / 'slora').glob('_kernels*.so')})
    plan = dict(protocol=PROTOCOL, model=str(model), adapter_root=str(adapter_root), gpu_id=gpu_id,
        beta=beta, warmups=warmups, repetitions=repetitions, seed=seed, prompts=prompts,
        batch_sizes=sorted(batch_sizes),
        cases=cases, aliases=aliases, resident_cells=resident, asset_checks=checks, asset_sha256=hashes,
        num_token=num_token, batch_max_tokens=batch_max_tokens, max_req_total_len=2048,
        max_lora_ratio=.2, cpu_adapter_cache=cpu_adapter_cache,
        source_sha256={name: sha256(ROOT / name) for name in SOURCES},
        base_weight_identity_rechecked=False, performance_result=False)
    plan['fingerprint'] = json_digest(plan)
    return plan


def validate_plan(plan):
    require(plan['protocol'] == PROTOCOL and plan['fingerprint'] == json_digest(
        {k: v for k, v in plan.items() if k != 'fingerprint'}), 'Diagnostic plan changed')
    for name, digest in plan['asset_sha256'].items():
        require(sha256(name) == digest, 'Asset changed: ' + name)
    for name, digest in plan['source_sha256'].items():
        require(sha256(ROOT / name) == digest, 'Source changed: ' + name)


def schedule(plan):
    rng = random.Random(plan['seed'])
    for phase, count in [('warmup', plan['warmups']), ('measured', plan['repetitions'])]:
        for repetition in range(count):
            cases = list(plan['cases'])
            rng.shuffle(cases)
            for case in cases:
                order = list(range(case['batch_size']))
                rng.shuffle(order)
                yield phase, repetition, case, order


def analyze(plan, rows):
    import numpy as np

    expected = {(phase, rep, case['case_id']): (case, order)
                for phase, rep, case, order in schedule(plan)}
    seen, ids, cells = set(), set(), {c['case_id']: [] for c in plan['cases']}
    for row in rows:
        key = (row['phase'], row['repetition'], row['case_id'])
        require(key in expected and key not in seen, 'Unexpected/duplicate batch sample')
        seen.add(key)
        case, order = expected[key]
        batch_size = case['batch_size']
        require(row['rank_order'] == [case['ranks'][i] for i in order]
                and row['adapter_order'] == [case['adapter_dirs'][i] for i in order]
                and row['batch_size'] == batch_size and row['input_lengths'] == [case['input_len']] * batch_size
                and row['total_tokens'] == case['raw_tokens'], 'Actual batch differs from fixed plan')
        branch = ('triton_prefill' if batch_size >= 2 and case['input_len'] >= 200
                  and max(case['ranks']) >= 64 else 'bgmv')
        require(row['runtime_max_rank'] == max(case['ranks'])
                and row['runtime_max_input_len'] == case['input_len']
                and row['branch_from_runtime_dimensions'] == branch, 'Runtime engine dimensions differ')
        require(len(row['request_ids']) == batch_size and len(set(row['request_ids'])) == batch_size
                and not ids.intersection(row['request_ids']), 'Duplicate/missing inference request IDs')
        ids.update(row['request_ids'])
        require(row['resident_before'] == row['resident_after'] == plan['resident_cells'], 'Residency changed')
        expected_free = plan['num_token'] - sum(plan['resident_cells'].values())
        require(row['free_cells_before'] == row['free_cells_after'] == expected_free, 'KV cleanup failed')
        require(all(finite(row[k]) and row[k] > 0 for k in
                    ('engine_cuda_ms', 'engine_wall_ms', 'prefill_wall_ms', 'init_batch_wall_ms', 'cleanup_wall_ms')),
                'Invalid timing sample')
        require(row['prefill_wall_ms'] >= row['engine_wall_ms'], 'Invalid nested wall timing')
        require(len(row['output_tokens']) == batch_size and all(type(t['id']) is int and 0 <= t['id'] < 32000
                and finite(t['logprob']) for t in row['output_tokens']), 'Invalid first-token outputs')
        if row['phase'] == 'measured':
            cells[case['case_id']].append(row)
    require(seen == set(expected), 'Incomplete warmup/measured batch coverage')
    summaries = []
    for case in plan['cases']:
        samples = cells[case['case_id']]
        cuda = [r['engine_cuda_ms'] for r in samples]
        median = float(np.median(cuda))
        summaries.append(dict(case, samples=len(samples), engine_cuda_median_ms=median,
            engine_cuda_p10_ms=float(np.percentile(cuda, 10)), engine_cuda_p90_ms=float(np.percentile(cuda, 90)),
            engine_cuda_cv=float(np.std(cuda) / np.mean(cuda)),
            prefill_wall_median_ms=float(np.median([r['prefill_wall_ms'] for r in samples])),
            raw_tokens_per_engine_second=case['raw_tokens'] * 1000 / median,
            rwpt_per_engine_second=case['rwpt'] * 1000 / median))
    training = [c for c in summaries if c['split'] == 'pure_training']
    holdout = [c for c in summaries if c['split'] == 'mixed_holdout']
    fits = {}
    for name, feature in ([('tc', 'raw_tokens'), ('rwpt', 'rwpt')] if holdout else []):
        x = np.array([[1., c[feature]] for c in training])
        y = np.array([c['engine_cuda_median_ms'] for c in training])
        coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        require(rank == 2, 'Rank-deficient scale fit')
        predictions = [dict(case_id=c['case_id'], observed_ms=c['engine_cuda_median_ms'],
            predicted_ms=float(coefficients @ [1., c[feature]])) for c in holdout]
        for p in predictions:
            p['absolute_error_ms'] = abs(p['predicted_ms'] - p['observed_ms'])
            p['absolute_percentage_error'] = p['absolute_error_ms'] / p['observed_ms'] * 100
        fits[name] = dict(intercept_ms=float(coefficients[0]), ms_per_work_unit=float(coefficients[1]),
            fitted_parameters=2, holdout_mae_ms=float(np.mean([p['absolute_error_ms'] for p in predictions])),
            holdout_mape_pct=float(np.mean([p['absolute_percentage_error'] for p in predictions])),
            nonpositive_predictions=sum(p['predicted_ms'] <= 0 for p in predictions), holdout=predictions)
    report = dict(status='passed', performance_result=False, samples=len(rows),
        measured_batches=sum(len(v) for v in cells.values()), cases=summaries, scale_fits=fits,
        beta_fitted=False, beta=plan['beta'], routing_capacity_updated=False,
        limitations=['Explicit ModelRpcServer batches, not queue admission or end-to-end routing',
            'CUDA event interval includes launch gaps/internal synchronization, not a sum of kernel durations',
            'Engine timing excludes adapter loading, batch initialization, engine construction and token sampling',
            'Only two-request prefill; no decode, long-lived active pressure or universal GPU capacity claim',
            'Repeated samples are within one process/session; no cross-session significance claim'])
    if any(c['batch_size'] == 1 for c in summaries):
        report['limitations'][3] = 'Only selected one/two-request prefill; no decode, active pressure or universal capacity claim'
        lookup = {(tuple(c['ranks']), c['input_len']): c for c in summaries}
        report['scale_fit_batch_size'] = 2 if fits else None
        report['batch_size_comparison'] = [dict(rank=r, input_len=n,
            single_cuda_median_ms=lookup[((r,), n)]['engine_cuda_median_ms'],
            double_cuda_median_ms=lookup[((r, r), n)]['engine_cuda_median_ms'],
            double_to_single_batch_time_ratio=(lookup[((r, r), n)]['engine_cuda_median_ms']
                                               / lookup[((r,), n)]['engine_cuda_median_ms']))
            for r in RANKS for n in sorted(map(int, plan['prompts']))
            if ((r,), n) in lookup and ((r, r), n) in lookup]
    return report


def run(plan, *, output_root, runner_factory=None, observer_factory=None, popen=subprocess.Popen,
        startup_timeout=4200, measurement_timeout=1800):
    from ..routing_experiment.runner import ExperimentRunner

    validate_plan(plan)
    require(startup_timeout > 0 and measurement_timeout > 0, 'Timeouts must be positive')
    run_id = 'mixed-prefill-' + uuid4().hex
    output = Path(output_root).resolve() / run_id
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(run_id=run_id, status='running', diagnostic_result=False, performance_result=False,
                   errors=[], cleanup_confirmed=False)
    manifest = dict(run_id=run_id, protocol=PROTOCOL, created_at=utc_now(), git=git_identity(), plan=plan,
        packages={name: importlib.metadata.version(name) for name in ('torch', 'triton', 'transformers', 'numpy')},
        gpu_monitor_scope='after model/residency ready, through final sample; sampled not reserved')
    atomic_write(output / 'plan.json', plan)
    atomic_write(output / 'manifest.json', manifest)
    atomic_write(output / 'summary.json', summary)
    print('Results: ' + str(output) + '\nWorker log: ' + str(output / 'worker.log'), flush=True)
    runner, observer = None, None
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Signal ' + str(signum))
    try:
        runner = (runner_factory or ExperimentRunner)(output_dir=str(output))
        for sig in handlers:
            signal.signal(sig, interrupted)
        runner._acquire_runtime_lock()
        manifest['gpu_preflight'] = runner._check_gpu_availability(str(plan['gpu_id']))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(plan['gpu_id']), TOKENIZERS_PARALLELISM='false',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            SLORA_CPU_ADAPTER_CACHE='1' if plan['cpu_adapter_cache'] else '0')
        for key in ('SLORA_PERFORMANCE_RUN_ID', 'SLORA_ROUTING_SHADOW', 'SLORA_VALIDATION_DIR',
                    'SLORA_ROUTING_DEBUG_FILE', 'SLORA_CACHE_VALIDATION'):
            env.pop(key, None)
        runner.server_log = (output / 'worker.log').open('w')
        runner._current_log_file = output / 'worker.log'
        runner.server_process = popen([sys.executable, '-u', '-m', 'benchmarks.rank_profile.mixed_prefill_worker',
            '--plan', str(output / 'plan.json')], cwd=ROOT, env=env, stdout=runner.server_log,
            stderr=subprocess.STDOUT, start_new_session=True)
        runner._server_pgid = runner.server_process.pid
        started, ready_at, next_sample = time.monotonic(), None, 0.
        while True:
            require(runner.server_process.poll() is None, 'Diagnostic worker exited; inspect worker.log')
            stamp = json.loads((output / 'worker_status.json').read_text()) if (output / 'worker_status.json').exists() else {}
            if stamp.get('status') == 'failed':
                raise RuntimeError(stamp.get('error', 'Worker failed'))
            if stamp.get('status') in ('ready', 'measuring', 'completed') and ready_at is None:
                require(stamp.get('fingerprint') == plan['fingerprint']
                        and stamp.get('registered_adapter_cells') == plan['resident_cells'],
                        'Worker initialization receipt differs from the prepared plan')
                require(all(stamp.get('input_params', {}).get(key) == value for key, value in
                    dict(max_total_token_num=plan['num_token'], batch_max_tokens=plan['batch_max_tokens'],
                         max_req_total_len=2048, max_lora_ratio=.2, swap=True, no_kernel=False,
                         no_lora=False, bmm=False, no_mem_pool=False).items()), 'Wrong Worker backend configuration')
                observer = (observer_factory or GPUObserver)(str(plan['gpu_id']), runner._server_pgid)
                ready_at = time.monotonic()
            if observer is not None and time.monotonic() >= next_sample:
                observer.sample()
                next_sample = time.monotonic() + 5
            if stamp.get('status') == 'completed':
                require(observer is not None, 'Missing GPU ownership observations')
                observer.sample()
                rows = [json.loads(line) for line in (output / 'measurements.jsonl').open()]
                report = analyze(plan, rows)
                validate_plan(plan)
                atomic_write(output / 'analysis.json', report)
                atomic_write(output / 'release.json', dict(release=True))
                require(runner.server_process.wait(timeout=20) == 0, 'Worker did not exit successfully')
                summary.update(status='completed', measured_batches=report['measured_batches'],
                    holdout_mape_pct={k:v['holdout_mape_pct'] for k,v in report['scale_fits'].items()})
                break
            limit = startup_timeout if ready_at is None else measurement_timeout
            origin = started if ready_at is None else ready_at
            if time.monotonic() - origin > limit:
                raise TimeoutError('Diagnostic worker startup/measurement timed out')
            time.sleep(.2)
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed')
        summary['errors'].append(f'{type(error).__name__}: {error}')
    finally:
        if runner is not None:
            try:
                runner._stop_server()
                summary['cleanup_confirmed'] = True
            except Exception as error:
                summary.update(status='failed')
                summary['errors'].append('Cleanup failed: ' + str(error))
            finally:
                try:
                    runner._local_http.close()
                except Exception as error:
                    summary.update(status='failed')
                    summary['errors'].append('HTTP session cleanup failed: ' + str(error))
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        summary.update(finished_at=utc_now(), diagnostic_result=summary['status'] == 'completed' and summary['cleanup_confirmed'])
        manifest['gpu_inventory'] = observer.inventory if observer is not None else []
        atomic_write(output / 'gpu_observations.json', observer.samples if observer is not None else [])
        manifest['artifacts'] = {p.name: dict(sha256=sha256(p), size_bytes=p.stat().st_size)
            for p in (output/'worker.log', output/'worker_status.json', output/'measurements.jsonl', output/'analysis.json') if p.is_file()}
        atomic_write(output / 'manifest.json', manifest)
        atomic_write(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary, 0 if summary['diagnostic_result'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--adapter-root', type=Path, default=DEFAULT_ADAPTERS)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--prompt-lengths', type=int, nargs='+', default=[256, 512])
    parser.add_argument('--batch-sizes', type=int, nargs='+', choices=[1, 2], default=[2],
                        help='Include single-request references with 1 2; default remains two requests')
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--beta', type=float, default=.00954)
    parser.add_argument('--num-token', type=int, default=15000)
    parser.add_argument('--batch-max-tokens', type=int, default=3072)
    parser.add_argument('--cpu-adapter-cache', action='store_true')
    parser.add_argument('--output-root', type=Path, default=Path('/home/hzheng/rankflow-results/diagnostics'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    plan = prepare(args.model, args.adapter_root, gpu_id=args.gpu_id, lengths=args.prompt_lengths,
        beta=args.beta, warmups=args.warmups, repetitions=args.repetitions, seed=args.seed,
        num_token=args.num_token, batch_max_tokens=args.batch_max_tokens, cpu_adapter_cache=args.cpu_adapter_cache,
        batch_sizes=args.batch_sizes)
    if args.run:
        return run(plan, output_root=args.output_root)[1]
    print(json.dumps(dict(status='cpu_preflight_passed', gpu_initialized=False, server_started=False,
        performance_result=False, cases=plan['cases'], resident_cells=sum(plan['resident_cells'].values()),
        warmup_batches=len(plan['cases']) * plan['warmups'], measured_batches=len(plan['cases']) * plan['repetitions'],
        beta=plan['beta'], fingerprint=plan['fingerprint']), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
