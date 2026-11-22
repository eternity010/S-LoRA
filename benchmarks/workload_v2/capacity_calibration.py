"""Fit a routing-capacity profile from controlled RWPT pressure observations.

This module intentionally does not use batch_max_tokens as routing capacity. A
calibration runner records pressure points and latency/queue observations; this
module detects the saturation knee and emits an auditable profile.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PROTOCOL = 'routing-capacity-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _fit(x, y):
    design = np.column_stack((np.ones(len(x)), x))
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    require(rank == 2, 'Capacity calibration segment is rank deficient')
    prediction = design @ coefficients
    return float(coefficients[0]), float(coefficients[1]), float(np.sum((y - prediction) ** 2))


def fit_capacity(points, *, safety_factor=0.9):
    """Return an effective RWPT capacity from sorted pressure observations.

    Each point must contain ``pressure_rwpt`` and ``p90_ttft_ms``. The selected
    split minimizes a two-segment least-squares error. The emitted capacity is
    the intersection of the two fitted lines, conservatively reduced by the
    safety factor.
    """
    require(type(points) is list and len(points) >= 4, 'At least four pressure points are required')
    require(type(safety_factor) in (int, float) and math.isfinite(safety_factor)
            and 0 < safety_factor < 1, 'safety_factor must be between zero and one')
    normalized = []
    for point in points:
        x = point.get('pressure_rwpt')
        y = point.get('p90_ttft_ms')
        require(type(x) in (int, float) and math.isfinite(x) and x > 0,
                'pressure_rwpt must be positive and finite')
        require(type(y) in (int, float) and math.isfinite(y) and y > 0,
                'p90_ttft_ms must be positive and finite')
        normalized.append(dict(point, pressure_rwpt=float(x), p90_ttft_ms=float(y)))
    normalized.sort(key=lambda row: row['pressure_rwpt'])
    require(len({row['pressure_rwpt'] for row in normalized}) == len(normalized),
            'Pressure points must be unique')
    x = np.asarray([row['pressure_rwpt'] for row in normalized], dtype=float)
    y = np.asarray([row['p90_ttft_ms'] for row in normalized], dtype=float)
    candidates = []
    for split in range(2, len(x) - 1):
        left = _fit(x[:split], y[:split])
        right = _fit(x[split:], y[split:])
        denominator = right[1] - left[1]
        intersection = ((left[0] - right[0]) / denominator
                        if abs(denominator) > 1e-12 else float(x[split - 1]))
        if not math.isfinite(intersection) or intersection <= x[1] or intersection >= x[-2]:
            intersection = float(x[split - 1])
        candidates.append(dict(split=split, intersection_rwpt=intersection,
            left_intercept_ms=left[0], left_slope_ms_per_rwpt=left[1],
            right_intercept_ms=right[0], right_slope_ms_per_rwpt=right[1],
            slope_gain_ms_per_rwpt=right[1] - left[1], sse=left[2] + right[2]))
    selected = min(candidates, key=lambda row: (row['sse'], -row['slope_gain_ms_per_rwpt']))
    knee = selected['intersection_rwpt']
    return dict(protocol=PROTOCOL, method='two_segment_ttft_knee_v1',
        points=normalized, selected_split=selected['split'],
        knee_rwpt=float(knee), safety_factor=float(safety_factor),
        capacity_rwpt=float(knee * safety_factor),
        fit=dict(selected),
        knee_supported=selected['slope_gain_ms_per_rwpt'] > 0,
        note='Capacity is an effective routing pressure limit, not a batch or memory limit.')


def fit_last_stable(points, *, ttft_tolerance=.20, consecutive_violations=2):
    """Choose the last observed pressure within a simple TTFT safety band."""
    require(type(points) is list and len(points) >= 3, 'At least three pressure points are required')
    require(type(ttft_tolerance) in (int, float) and math.isfinite(ttft_tolerance)
            and ttft_tolerance > 0, 'ttft_tolerance must be positive')
    require(type(consecutive_violations) is int and consecutive_violations >= 2,
            'At least two consecutive violations are required')
    ordered = sorted(points, key=lambda row: row['pressure_rwpt'])
    values = [float(row['p90_ttft_ms']) for row in ordered]
    baseline = float(np.median(values[:2]))
    limit = baseline * (1.0 + ttft_tolerance)
    violations = [value > limit for value in values]
    first_confirmed = None
    for index in range(len(violations) - consecutive_violations + 1):
        if all(violations[index:index + consecutive_violations]):
            first_confirmed = index
            break
    stable = ordered if first_confirmed is None else ordered[:first_confirmed]
    require(stable, 'No stable pressure point before confirmed overload')
    capacity = float(stable[-1]['pressure_rwpt'])
    return dict(protocol=PROTOCOL, method='last_stable_pressure_v1', points=ordered,
        baseline_p90_ttft_ms=baseline, ttft_tolerance=float(ttft_tolerance),
        ttft_limit_ms=limit, consecutive_violations=consecutive_violations,
        capacity_rwpt=capacity, first_confirmed_overload_index=first_confirmed,
        overload_confirmed=first_confirmed is not None,
        note='Capacity is the last observed pressure within the predeclared TTFT safety band.')


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_profile(points, *, gpu, model, beta, batch_max_tokens, num_token,
                  worker_id='0', safety_factor=.9):
    fitted = fit_capacity(points, safety_factor=safety_factor)
    return dict(protocol=PROTOCOL, created_at_utc=datetime.now(timezone.utc).isoformat(),
        gpu=gpu, model=model, beta=beta, batch_max_tokens=batch_max_tokens,
        num_token=num_token, workers={str(worker_id): fitted},
        identity=dict(gpu=gpu, model=model, beta=beta,
                      batch_max_tokens=batch_max_tokens, num_token=num_token))


def points_from_mixed_prefill(run_dir, *, timing='prefill_wall_ms', beta=None):
    """Convert measured mixed-prefill cases into calibration observations.

    This is a prefill-only calibration layer. It deliberately labels the output
    so it cannot be confused with an end-to-end queue/TTFT capacity profile.
    """
    run_dir = Path(run_dir)
    plan = json.loads((run_dir / 'plan.json').read_text())
    beta = plan['beta'] if beta is None else beta
    require(timing in ('prefill_wall_ms', 'engine_wall_ms', 'engine_cuda_ms'),
            'Unsupported mixed-prefill timing field')
    groups = {}
    with (run_dir / 'measurements.jsonl').open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get('phase') != 'measured':
                continue
            pressure = sum(n * (1 + beta * r)
                           for n, r in zip(row['input_lengths'], row['rank_order']))
            key = (row['batch_size'], tuple(sorted(row['rank_order'])),
                   tuple(row['input_lengths']))
            groups.setdefault(key, []).append(float(row[timing]))
    require(groups, 'No measured mixed-prefill rows found')
    points = []
    for (batch_size, ranks, lengths), values in sorted(groups.items()):
        points.append(dict(pressure_rwpt=float(sum(n * (1 + beta * r)
                                                   for n, r in zip(lengths, ranks))),
                           p90_ttft_ms=float(np.percentile(values, 90)),
                           timing_field=timing, batch_size=batch_size,
                           ranks=list(ranks), input_lengths=list(lengths), samples=len(values)))
    return dict(protocol='routing-capacity-prefill-observations-v1', source_run=str(run_dir),
                beta=beta, timing=timing, scope='fixed-batch-prefill-only', points=points,
                note='Prefill-only points do not establish queue or end-to-end capacity.')


def points_from_replay(run_dir, samples_path):
    """Build one end-to-end pressure point from a managed replay.

    The server-side samples must be captured with SLORA_CAPACITY_SAMPLES. The
    pressure coordinate is the P95 of the maximum worker RWPT-active load; the
    response coordinate is the replay P90 TTFT. Multiple pressure runs are then
    combined before fitting the knee.
    """
    run_dir, samples_path = Path(run_dir), Path(samples_path)
    summary = json.loads((run_dir / 'summary.json').read_text())
    metrics = summary.get('metrics') or summary.get('client', {}).get('metrics') or {}
    ttft = metrics.get('p90_ttft_s')
    require(type(ttft) in (int, float) and math.isfinite(ttft) and ttft > 0,
            'Replay summary lacks a valid p90_ttft_s')
    pressures = []
    with samples_path.open() as handle:
        for line in handle:
            stats = json.loads(line)
            snapshot = stats.get('performance_snapshot') or {}
            workers = snapshot.get('workers', {})
            values = []
            for worker in workers.values():
                values.append(sum(worker.get(name, 0) for name in (
                    'pending_prefill_tokens', 'prefilling_rwpt_tokens', 'active_rwpt_tokens')))
            if values:
                pressures.append(max(values))
    require(pressures, 'Capacity sample file contains no worker RWPT observations')
    return dict(pressure_rwpt=float(np.percentile(pressures, 95)),
        p90_ttft_ms=float(ttft * 1000), source_run=str(run_dir),
        sample_count=len(pressures), pressure_p50_rwpt=float(np.percentile(pressures, 50)),
        pressure_max_rwpt=float(max(pressures)), throughput_rps=metrics.get('throughput_rps'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--points', type=Path,
                        help='JSON or JSONL pressure observations')
    source.add_argument('--from-mixed-prefill', type=Path,
                        help='Convert a completed mixed-prefill run into observations')
    source.add_argument('--from-replay', type=Path,
                        help='Convert a completed managed replay into one pressure point')
    source.add_argument('--replay-manifest', type=Path,
                        help='JSON list of {run_dir, samples} replay observations')
    parser.add_argument('--samples', type=Path,
                        help='Server sample JSONL used with --from-replay')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--beta', type=float, required=True)
    parser.add_argument('--batch-max-tokens', type=int, required=True)
    parser.add_argument('--num-token', type=int, required=True)
    parser.add_argument('--worker-id', default='0')
    parser.add_argument('--safety-factor', type=float, default=.9)
    parser.add_argument('--method', choices=('last-stable', 'two-segment'), default='last-stable')
    parser.add_argument('--ttft-tolerance', type=float, default=.20)
    parser.add_argument('--consecutive-violations', type=int, default=2)
    args = parser.parse_args(argv)
    observation_scope = None
    if args.from_mixed_prefill is not None:
        raw = points_from_mixed_prefill(args.from_mixed_prefill)
        points = raw['points']
        observation_scope = raw['scope']
    elif args.from_replay is not None:
        require(args.samples is not None, '--samples is required with --from-replay')
        raw = points_from_replay(args.from_replay, args.samples)
        points = [raw]
        observation_scope = 'managed-replay-rwpt-active-v1'
    elif args.replay_manifest is not None:
        entries = json.loads(args.replay_manifest.read_text())
        require(type(entries) is list and len(entries) >= 4, 'At least four replay observations are required')
        points = [points_from_replay(Path(entry['run_dir']), Path(entry['samples']))
                  for entry in entries]
        observation_scope = 'managed-replay-rwpt-active-v1'
    else:
        raw = json.loads(args.points.read_text())
        points = raw['points'] if isinstance(raw, dict) and 'points' in raw else raw
    if args.method == 'last-stable':
        fitted = fit_last_stable(points, ttft_tolerance=args.ttft_tolerance,
                                 consecutive_violations=args.consecutive_violations)
    else:
        fitted = fit_capacity(points, safety_factor=args.safety_factor)
    profile = dict(protocol=PROTOCOL, created_at_utc=datetime.now(timezone.utc).isoformat(),
        gpu=args.gpu, model=args.model, beta=args.beta,
        batch_max_tokens=args.batch_max_tokens, num_token=args.num_token,
        workers={str(args.worker_id): fitted},
        identity=dict(gpu=args.gpu, model=args.model, beta=args.beta,
                      batch_max_tokens=args.batch_max_tokens, num_token=args.num_token))
    source_path = (args.points if args.points is not None else
                   args.from_mixed_prefill / 'plan.json' if args.from_mixed_prefill is not None else
                   args.from_replay / 'summary.json' if args.from_replay is not None else
                   args.replay_manifest)
    profile['source'] = dict(path=str(source_path.resolve()), sha256=_sha256(source_path))
    if args.from_mixed_prefill is not None:
        profile['calibration_scope'] = observation_scope
        profile['warning'] = 'Prefill-only profile; do not use as end-to-end production capacity without queue/TTFT validation.'
    elif args.from_replay is not None:
        profile['calibration_scope'] = observation_scope
    elif args.replay_manifest is not None:
        profile['calibration_scope'] = observation_scope
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, sort_keys=True) + '\n')
    selected = profile['workers'][str(args.worker_id)]
    print(json.dumps(dict(status='passed', output=str(args.output),
                          method=selected['method'],
                          capacity_rwpt=selected['capacity_rwpt'],
                          overload_confirmed=selected.get('overload_confirmed')), indent=2))


if __name__ == '__main__':
    main()
