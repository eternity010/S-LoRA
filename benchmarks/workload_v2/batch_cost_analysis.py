"""Offline, time-held-out TC/RWPT comparison on validated real prefill batches."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from .batch_diagnostics import analyze as validate_batches, read_headers
from .common import read_jsonl, sha256, write_json, write_jsonl
from .performance_replay import finite, require, validate_plan


PROTOCOL = 'real-prefill-cost-analysis-v1'
TRAIN_FRACTION = 2 / 3
MIN_TRAIN, MIN_HOLDOUT = 30, 15
FEATURES = {'tc': 'total_prompt_tokens', 'rwpt': 'rwpt'}
STRATA = {
    'all': lambda r: True,
    'single': lambda r: r['batch_size'] == 1,
    'multi': lambda r: r['batch_size'] > 1,
    'bgmv': lambda r: r['branch_from_dimensions'] == 'bgmv',
    'triton_prefill': lambda r: r['branch_from_dimensions'] == 'triton_prefill',
}


def load_run(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    require(manifest.get('protocol') == 'managed-prefill-batch-diagnostics-v1'
            and summary.get('run_id') == manifest['run_id']
            and summary.get('status') == 'completed' and summary.get('diagnostic_result') is True
            and summary.get('performance_result') is False and summary.get('cleanup_confirmed') is True
            and summary.get('validation_status') == 'passed' and summary.get('errors') == [],
            'Expected a completed, validated diagnostic run')
    plan = manifest['plan']
    validate_plan(plan)
    config = SimpleNamespace(**plan['identity']['config'])
    root = Path(__file__).resolve().parents[2]
    require(manifest['source_sha256'], 'Missing original source identity')
    for name, digest in manifest['source_sha256'].items():
        require(sha256(root / name) == digest, 'Original diagnostic source changed: ' + name)
    require(manifest['batch_artifacts'], 'Missing original diagnostic artifact hashes')
    for name, identity in manifest['batch_artifacts'].items():
        path = directory / name
        require(sha256(path) == identity['sha256'] and path.stat().st_size == identity['size_bytes'],
                'Original diagnostic artifact changed: ' + name)
    records = read_jsonl(directory / 'request_records.jsonl')
    receipts = json.loads((directory / 'server_receipts.json').read_text())
    headers = read_headers(directory / 'prefill_batches', config, plan['batch_diagnostics'],
        manifest['run_id'], serving_limits=receipts['before']['performance_snapshot']['serving_limits'])
    require(headers == receipts['batch_headers'], 'Saved Worker headers differ')
    rebuilt = validate_batches(directory / 'prefill_batches', config, plan, records, headers,
                               receipts['after']['worker_request_counts'])
    require(rebuilt == json.loads((directory / 'batch_diagnostics_summary.json').read_text()),
            'Offline batch validation differs from the original summary')
    observations = json.loads((directory / 'gpu_observations.json').read_text())
    require(observations and all(s['errors'] == [] and all(p['owned'] for p in s['processes'])
                                for s in observations), 'Invalid GPU ownership evidence')
    for header in headers.values():
        require(any(p['pid'] == header['pid'] and int(p['gpu_id']) == header['gpu_id']
                    for sample in observations for p in sample['processes']), 'Unobserved Worker identity')
    rows = []
    for wid in range(config.num_workers):
        rows.extend(read_jsonl(directory / 'prefill_batches' / f'worker_{wid}.jsonl')[1:])
    started = datetime.fromisoformat(manifest['replay_start_utc'])
    require(started.utcoffset() is not None, 'Replay start must include a timezone')
    inputs = ['manifest.json', 'summary.json', 'server_receipts.json', 'request_records.jsonl',
              'gpu_observations.json', 'batch_diagnostics_summary.json']
    inputs += [f'prefill_batches/worker_{wid}.jsonl' for wid in range(config.num_workers)]
    provenance = dict(run_id=manifest['run_id'], directory=str(directory),
        input_fingerprint=plan['input_fingerprint'],
        input_sha256={name: sha256(directory / name) for name in inputs},
        verified_original_source_files=len(manifest['source_sha256']),
        gpu_observations=len(observations), beta=config.profiled_rank_beta)
    return rows, started.timestamp(), plan['trace']['duration_s'], provenance


def split_batches(rows, replay_start, duration):
    require(finite(replay_start) and finite(duration) and duration > 0 and rows,
            'Invalid replay interval or empty batches')
    cutoff = replay_start + duration * TRAIN_FRACTION
    training, holdout, crossing, seen = [], [], [], set()
    for row in sorted(rows, key=lambda r: (r['timestamp'], r['worker_id'], r['sequence'])):
        key = (row['worker_id'], row['sequence'])
        require(key not in seen, 'Duplicate Worker batch sequence')
        seen.add(key)
        wall, end = row['model_rpc_prefill_wall_ms'], row['timestamp']
        require(finite(wall) and wall > 0 and finite(end)
                and all(finite(row[f]) and row[f] > 0 for f in FEATURES.values()),
                'Invalid batch timing or workload')
        # The log records completion wall time, not an independent start timestamp.
        start = end - wall / 1000
        require(start >= replay_start - .001, 'Batch precedes replay start')
        if end <= cutoff:
            training.append(row)
        elif start >= cutoff:
            holdout.append(row)
        else:
            crossing.append(row)
    return training, holdout, crossing, cutoff


def fit_line(rows, feature):
    x = np.asarray([r[feature] for r in rows], dtype=float)
    y = np.asarray([r['model_rpc_prefill_wall_ms'] for r in rows], dtype=float)
    scale = float(np.mean(x))
    design = np.column_stack((np.ones(len(x)), x / scale))
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 2:
        return dict(status='insufficient_feature_variation')
    return dict(status='fitted', intercept_ms=float(coefficients[0]),
                ms_per_work_unit=float(coefficients[1] / scale), fitted_parameters=2,
                training_feature_min=float(x.min()), training_feature_max=float(x.max()))


def error_metrics(observed, predicted):
    observed, predicted = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    require(observed.size and observed.shape == predicted.shape
            and np.isfinite(observed).all() and np.isfinite(predicted).all()
            and (observed > 0).all(), 'Invalid predictions or observations')
    errors = predicted - observed
    absolute = np.abs(errors)
    ape = 100 * absolute / observed
    variance = float(np.sum((observed - np.mean(observed)) ** 2))
    return dict(batches=len(observed), mae_ms=float(np.mean(absolute)),
        rmse_ms=float(np.sqrt(np.mean(errors ** 2))), mape_pct=float(np.mean(ape)),
        median_ape_pct=float(np.median(ape)), p90_ape_pct=float(np.percentile(ape, 90)),
        wape_pct=float(100 * np.sum(absolute) / np.sum(observed)), bias_ms=float(np.mean(errors)),
        r2=float(1 - np.sum(errors ** 2) / variance) if variance else None,
        nonpositive_predictions=int(np.sum(predicted <= 0)))


def evaluate(rows, feature, fit):
    predictions = [dict(worker_id=r['worker_id'], sequence=r['sequence'],
        observed_ms=r['model_rpc_prefill_wall_ms'],
        predicted_ms=fit['intercept_ms'] + fit['ms_per_work_unit'] * r[feature],
        batch_size=r['batch_size'], max_input_len=r['max_input_len'],
        branch=r['branch_from_dimensions'],
        rank_mix=','.join(f'{k}:{v}' for k, v in sorted(Counter(q['rank'] for q in r['requests']).items())))
        for r in rows]
    metrics = error_metrics([p['observed_ms'] for p in predictions], [p['predicted_ms'] for p in predictions])
    metrics['outside_training_feature_range'] = sum(not fit['training_feature_min'] <= r[feature]
        <= fit['training_feature_max'] for r in rows)
    by_worker = {}
    for wid in sorted({p['worker_id'] for p in predictions}):
        selected = [p for p in predictions if p['worker_id'] == wid]
        by_worker[str(wid)] = error_metrics([p['observed_ms'] for p in selected], [p['predicted_ms'] for p in selected])
    return metrics, by_worker, predictions


def composition(rows):
    return dict(batches=len(rows), requests=sum(r['batch_size'] for r in rows),
        ranks=dict(sorted(Counter(q['rank'] for r in rows for q in r['requests']).items())),
        batch_sizes=dict(sorted(Counter(r['batch_size'] for r in rows).items())),
        branches=dict(Counter(r['branch_from_dimensions'] for r in rows)))


def analyze(rows, replay_start, duration):
    training, holdout, crossing, cutoff = split_batches(rows, replay_start, duration)
    strata, predictions = {}, []
    for name, predicate in STRATA.items():
        train, test = [r for r in training if predicate(r)], [r for r in holdout if predicate(r)]
        entry = dict(training=composition(train), holdout=composition(test), models={})
        strata[name] = entry
        if len(train) < MIN_TRAIN or len(test) < MIN_HOLDOUT:
            entry['status'] = 'insufficient_samples'
            continue
        for model, feature in FEATURES.items():
            fit = fit_line(train, feature)
            entry['models'][model] = fit
            if fit['status'] != 'fitted':
                continue
            metrics, workers, predicted = evaluate(test, feature, fit)
            fit.update(holdout=metrics, holdout_by_worker=workers)
            predictions.extend(dict(p, stratum=name, model=model) for p in predicted)
        entry['status'] = ('compared' if all(m['status'] == 'fitted' for m in entry['models'].values())
                           else 'insufficient_feature_variation')
    require(strata['all']['status'] == 'compared', 'Insufficient data for the pooled comparison')
    return dict(protocol=PROTOCOL, status='completed', performance_result=False,
        beta_fitted=False, capacity_updated=False, routing_updated=False,
        target='model_rpc_prefill_wall_ms',
        method=dict(models={k:f'intercept + slope * {v}' for k,v in FEATURES.items()},
            fitting='unweighted ordinary least squares; beta frozen from the source run',
            training_fraction_of_offered_window=TRAIN_FRACTION, cutoff_utc_seconds=cutoff,
            replay_start_utc_seconds=replay_start, offered_duration_s=duration,
            min_training_batches=MIN_TRAIN, min_holdout_batches=MIN_HOLDOUT,
            split='training ends by cutoff; holdout starts at/after cutoff; crossing batches excluded',
            stratum_fits='Each stratum refits two parameters on its training batches only; groups overlap'),
        coverage=dict(training=composition(training), holdout=composition(holdout),
            excluded_crossing=composition(crossing)), strata=strata,
        limitations=['One instrumented RWPT trajectory/session, not an independent workload or hardware validation',
            'Holdout has not fitted coefficients, but its data has already informed this exploratory analysis',
            'Observed RPC wall time includes engine construction, sampling and transfers, not only GPU kernels',
            'Logging and other host-side activity can change timings and batch composition',
            'Batch start is approximated from completion timestamp minus measured duration',
            'Errors are per batch; separate stratum/Worker groups overlap and are not additive',
            'No confidence intervals or independent repetitions; no causal rank-overhead conclusion',
            'Prefill time prediction does not validate decode pressure, routing quality or end-to-end gains',
            'No beta search, new capacity estimate, parameter update or database registration']), predictions


def markdown(report):
    lines = ['# Real Prefill Cost Analysis', '',
        f"Source run: `{report['provenance']['run_id']}`; beta={report['provenance']['beta']} (not fitted).", '',
        'First two thirds of the offered time window train each model; the remaining interval and drain are held out.',
        'Both models use two parameters. Each row is independently fitted on its own training subset.', '',
        '| Stratum | Train / Test batches | TC MAPE | RWPT MAPE | TC MAE (ms) | RWPT MAE (ms) |',
        '|---|---:|---:|---:|---:|---:|']
    for name, entry in report['strata'].items():
        counts = f"{entry['training']['batches']} / {entry['holdout']['batches']}"
        if entry['status'] != 'compared':
            lines.append(f"| {name} | {counts} | {entry['status']} | | | |")
            continue
        tc, rwpt = [entry['models'][key]['holdout'] for key in ('tc','rwpt')]
        lines.append(f"| {name} | {counts} | {tc['mape_pct']:.2f}% | {rwpt['mape_pct']:.2f}% | "
                     f"{tc['mae_ms']:.2f} | {rwpt['mae_ms']:.2f} |")
    lines += ['', 'This is an exploratory prefill diagnostic, not a routing performance result.', '', '## Limitations', '']
    lines += ['- ' + limitation for limitation in report['limitations']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    rows, start, duration, provenance = load_run(args.run_dir)
    report, predictions = analyze(rows, start, duration)
    report['provenance'] = dict(provenance, analysis_source_sha256=sha256(__file__))
    output = (args.output_dir or args.run_dir / 'analyses' / ('prefill-cost-' + uuid4().hex)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'analysis.json', report)
    write_jsonl(output / 'holdout_predictions.jsonl', predictions)
    (output / 'report.md').write_text(markdown(report))
    require(all(sha256(args.run_dir / name) == digest for name,digest in provenance['input_sha256'].items()),
            'Original evidence changed during offline analysis')
    print(f'Offline analysis: {output}\n' + markdown(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
