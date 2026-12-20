"""Short, one-server pressure sweep for homogeneous routing-capacity calibration."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

from .common import read_jsonl, write_jsonl
from .performance_replay import prepare_plan
from ..routing_experiment.runner import ExperimentRunner


ROOT = Path(__file__).resolve().parents[2]


def make_phase_trace(source_trace, output, *, rate, duration_s):
    if rate <= 0:
        raise ValueError(f'rate must be positive, got {rate}')
    if duration_s <= 0:
        raise ValueError(f'duration_s must be positive, got {duration_s}')
    source = read_jsonl(source_trace)
    count = max(1, int(round(rate * duration_s)))
    if count > len(source):
        raise ValueError(
            f'Requested {count} requests (rate={rate}, duration_s={duration_s}) '
            f'exceeds source trace length {len(source)}'
        )
    rows = source[:count]
    start_time = float(rows[0]['req_time'])
    end_time = float(rows[-1]['req_time'])
    slice_span = end_time - start_time
    target_span = float(duration_s) * (count - 1) / count if count > 1 else 0.0
    phase = []
    for index, row in enumerate(rows):
        if count == 1:
            req_time = 0.0
        elif slice_span > 0:
            req_time = (float(row['req_time']) - start_time) / slice_span * target_span
        else:
            req_time = float(index) * float(duration_s) / count
        phase.append(dict(row, req_id=index, req_time=req_time))
    write_jsonl(output, phase)
    return phase


def phase_pressure(sample_file):
    values = []
    with Path(sample_file).open() as handle:
        for line in handle:
            stats = json.loads(line)
            workers = (stats.get('performance_snapshot') or {}).get('workers', {})
            pressures = [sum(worker.get(name, 0) for name in (
                'pending_prefill_tokens', 'prefilling_rwpt_tokens', 'active_rwpt_tokens'))
                         for worker in workers.values()]
            if pressures:
                values.append(max(pressures))
    if not values:
        raise ValueError(f'No worker RWPT samples in {sample_file}')
    values.sort()
    index = (len(values) - 1) * .95
    lower, upper = int(index), min(int(index) + 1, len(values) - 1)
    pressure = values[lower] + (values[upper] - values[lower]) * (index - lower)
    return dict(pressure_rwpt=float(pressure), samples=len(values),
                pressure_p50_rwpt=float(values[int((len(values) - 1) * .5)]),
                pressure_max_rwpt=float(values[-1]))


def run_sweep(dataset, trace_name, output, gpu_ids, rates, *, warmup_s=15, measure_s=45,
              beta=.00954, w1=1., w2=.4, num_token=15000, cpu_adapter_cache=True,
              sample_interval_s=0.5):
    if sample_interval_s <= 0:
        raise ValueError(f'sample_interval_s must be positive, got {sample_interval_s}')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    phases_dir = output / 'phases'
    phases_dir.mkdir()
    sample_file = output / 'capacity_samples_live.jsonl'
    sample_file.touch()
    old_environment = {key: os.environ.get(key) for key in
                       ('SLORA_CAPACITY_SAMPLES', 'SLORA_CAPACITY_SAMPLE_INTERVAL_S',
                        'SLORA_PERFORMANCE_RUN_ID',
                        'SLORA_REAL_MODEL', 'SLORA_REAL_ADAPTER_DIRS',
                        'SLORA_REPLAY_BATCH_MAX_TOKENS', 'SLORA_CPU_ADAPTER_CACHE')}
    os.environ['SLORA_CAPACITY_SAMPLES'] = str(sample_file)
    os.environ['SLORA_CAPACITY_SAMPLE_INTERVAL_S'] = str(sample_interval_s)
    os.environ['SLORA_PERFORMANCE_RUN_ID'] = 'capacity-sweep-' + output.name
    os.environ['SLORA_CPU_ADAPTER_CACHE'] = '1' if cpu_adapter_cache else '0'
    manifest = json.loads((Path(dataset) / 'dataset_manifest.json').read_text())
    os.environ['SLORA_REAL_MODEL'] = manifest['tokenizer']['path']
    os.environ['SLORA_REAL_ADAPTER_DIRS'] = os.pathsep.join(
        check['adapter_dir'] for check in manifest['adapter_checks'])
    config, plan, tokenizer = prepare_plan(dataset, trace_name, gpu_ids,
        routing_strategy='round-robin', load_metric='rwpt_active', beta=beta,
        w1=w1, w2=w2, num_token=num_token, cpu_adapter_cache=cpu_adapter_cache)
    batch_budget = plan.get('startup', {}).get('batch_max_tokens')
    if batch_budget is not None:
        os.environ['SLORA_REPLAY_BATCH_MAX_TOKENS'] = str(batch_budget)
    source_trace = Path(dataset).resolve() / trace_name
    # The managed runner owns startup/cleanup; phase traces are short copies of
    # the frozen source trace and do not change the source dataset.
    runner = ExperimentRunner(output_dir=str(output), benchmarks_dir=str(ROOT / 'benchmarks'))
    phases = []
    try:
        for index, rate in enumerate(rates):
            if index > 0:
                if not runner._reset_adapter_cache():
                    raise RuntimeError('Adapter cache reset did not complete between calibration phases')
            warmup_trace = phases_dir / f'phase_{rate:g}rps.warmup.jsonl'
            phase_trace = phases_dir / f'phase_{rate:g}rps.jsonl'
            warmup_rows = make_phase_trace(source_trace, warmup_trace, rate=rate, duration_s=warmup_s)
            rows = make_phase_trace(source_trace, phase_trace, rate=rate, duration_s=measure_s)
            warmup_config = replace(config, trace_file=str(warmup_trace), req_rate=float(rate),
                duration=int(warmup_s), workload_name=f'capacity-sweep-{rate:g}rps-warmup')
            phase_config = replace(config, trace_file=str(phase_trace), req_rate=float(rate),
                duration=int(measure_s), workload_name=f'capacity-sweep-{rate:g}rps')
            runner.run_single_experiment(warmup_config, start_server=index == 0,
                                         stop_server=False, reset_cache=False)
            sample_file.write_text('')
            result = runner.run_single_experiment(phase_config, start_server=False,
                                                  stop_server=False, reset_cache=False)
            phase_sample = phases_dir / f'phase_{rate:g}rps.samples.jsonl'
            phase_sample.write_text(sample_file.read_text())
            sample_file.write_text('')
            pressure = phase_pressure(phase_sample)
            point = dict(pressure, p90_ttft_ms=float(result.p90_first_token_latency * 1000),
                         throughput_rps=float(result.throughput), rate=rate)
            phases.append(dict(rate=rate, requests=len(rows), result=result.__dict__,
                point=point, samples=str(phase_sample.relative_to(output)),
                warmup_requests=len(warmup_rows), warmup_s=warmup_s, measure_s=measure_s))
    finally:
        runner._stop_server()
        for key, value in old_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    (output / 'phase_points.json').write_text(json.dumps(
        [phase['point'] for phase in phases], indent=2, sort_keys=True) + '\n')
    (output / 'phase_results.json').write_text(json.dumps(phases, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='completed', output=str(output),
                          num_token=num_token, batch_max_tokens=batch_budget,
                          phases=phases), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--trace', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-ids', default='1,2')
    parser.add_argument('--rates', nargs='+', type=float, default=[6, 8, 9, 10])
    parser.add_argument('--warmup-seconds', type=int, default=15)
    parser.add_argument('--measure-seconds', type=int, default=45)
    parser.add_argument('--beta', type=float, default=.00954)
    parser.add_argument('--w1', type=float, default=1.)
    parser.add_argument('--w2', type=float, default=.4)
    parser.add_argument('--num-token', type=int, default=15000)
    parser.add_argument('--sample-interval-seconds', type=float, default=0.5)
    args = parser.parse_args(argv)
    run_sweep(args.dataset, args.trace, args.output, args.gpu_ids, args.rates,
              warmup_s=args.warmup_seconds, measure_s=args.measure_seconds,
              beta=args.beta, w1=args.w1, w2=args.w2, num_token=args.num_token,
              sample_interval_s=args.sample_interval_seconds)


if __name__ == '__main__':
    main()
