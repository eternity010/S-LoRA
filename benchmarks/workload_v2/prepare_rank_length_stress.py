"""Prepare a controlled rank/length stress trace from a frozen workload-v2 dataset.

The source request timing and lengths are preserved. Only the rank/adapter labels
are reassigned so that higher-rank requests occupy longer input-length quantiles.
This is a mechanism-sensitivity workload, not a production-distribution claim.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import shutil

from .common import RANKS, VERSION, build_catalog, read_jsonl, sha256, trace_statistics, write_json, write_jsonl


def require(condition, message):
    if not condition:
        raise ValueError(message)


def allocate(total, weights):
    raw = [total * weight / sum(weights) for weight in weights]
    result = [int(value) for value in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - result[i]), i))
    for index in order[:total - sum(result)]:
        result[index] += 1
    return result


def stress_labels(rows, catalog, seed, window_id, rank_weights=(71, 467, 351)):
    """Assign fixed rank quotas monotonically by input length, then hot adapters."""
    quotas = dict(zip(RANKS, allocate(len(rows), rank_weights)))
    ordered = sorted(range(len(rows)), key=lambda i: (rows[i]['input_len'], rows[i]['req_id']))
    rank_by_index = {}
    cursor = 0
    for rank in RANKS:
        for index in ordered[cursor:cursor + quotas[rank]]:
            rank_by_index[index] = rank
        cursor += quotas[rank]

    labels = {}
    rng = random.Random(f'{VERSION}/rank-length-stress/{window_id}/{seed}')
    for rank in RANKS:
        indexes = [i for i, value in rank_by_index.items() if value == rank]
        rng.shuffle(indexes)
        group = sorted((row for row in catalog if row['rank'] == rank),
                       key=lambda row: row['popularity_order'])
        counts = allocate(len(indexes), [1 / row['popularity_order'] for row in group])
        cursor = 0
        for adapter, count in zip(group, counts):
            for index in indexes[cursor:cursor + count]:
                labels[index] = adapter['adapter_id']
            cursor += count
    require(len(labels) == len(rows), 'Stress label assignment is incomplete')
    return [labels[i] for i in range(len(rows))]


def prepare(source_dataset, output, *, windows=('w00',), seeds=(2027,), rates=(9,),
            scenario='rank_length_stress'):
    source_dataset = Path(source_dataset).resolve()
    output = Path(output).resolve()
    require(not output.exists(), f'Refusing to overwrite dataset directory: {output}')
    source_manifest = json.loads((source_dataset / 'dataset_manifest.json').read_text())
    require(source_manifest['version'] == VERSION, 'Unsupported source workload version')
    source_audit = json.loads((source_dataset / 'audit_report.json').read_text())
    require(source_audit.get('status') == 'passed', 'Source dataset audit must pass first')
    catalog = json.loads((source_dataset / source_manifest['catalog_path']).read_text())
    require(catalog == build_catalog(source_manifest['catalog_seed']), 'Source catalog differs from frozen catalog')
    output.mkdir(parents=True)
    for name in ('base_windows', 'traces', 'statistics'):
        (output / name).mkdir()
    write_json(output / 'adapter_catalog.json', catalog)

    source_windows = {entry['window_id']: entry for entry in source_manifest['windows']}
    source_traces = {(entry['window_id'], entry['seed'], entry['scenario'], entry['target_rps']): entry
                     for entry in source_manifest['traces']}
    traces, index_rows = [], []
    for window_id in windows:
        window = source_windows.get(window_id)
        require(window is not None, f'Unknown source window: {window_id}')
        base = read_jsonl(source_dataset / window['path'])
        base_path = output / 'base_windows' / f'{window_id}.jsonl'
        shutil.copyfile(source_dataset / window['path'], base_path)
        for seed in seeds:
            for rate in rates:
                require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0,
                        'Rates must be positive and finite')
                labels = stress_labels(base, catalog, seed, window_id)
                duration = len(base) / rate
                rows = []
                for row, adapter_id in zip(base, labels):
                    adapter = catalog[adapter_id]
                    rows.append(dict(row,
                        req_time=(row['source_elapsed_us'] - window['start_us']) /
                                 window['source_span_us'] * duration,
                        adapter_id=adapter_id, rank=adapter['rank']))
                stem = f'{window_id}_seed{seed}_{scenario}_{rate:g}rps'
                trace_path = output / 'traces' / f'{stem}.jsonl'
                stats_path = output / 'statistics' / f'{stem}.json'
                stats = trace_statistics(rows, catalog, duration)
                write_jsonl(trace_path, rows)
                write_json(stats_path, stats)
                traces.append(dict(window_id=window_id, seed=seed, scenario=scenario,
                    target_rps=rate, duration_s=duration, requests=len(rows),
                    time_scale=duration / (window['source_span_us'] / 1e6),
                    trace_path=str(trace_path.relative_to(output)),
                    statistics_path=str(stats_path.relative_to(output))))
                index_rows.append(dict(trace=trace_path.name, window=window_id, seed=seed,
                    scenario=scenario, rps=rate, duration_s=duration, requests=len(rows),
                    rank16=stats['rank']['16']['requests'], rank64=stats['rank']['64']['requests'],
                    rank128=stats['rank']['128']['requests'], active_adapters=stats['active_adapters'],
                    top1_share=stats['top1_share'], adjacent_same_adapter=stats['adjacent_same_adapter'],
                    iat_cv=stats['interarrival_s']['cv']))

    import csv
    with (output / 'dataset_index.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)

    copied_windows = []
    for window_id in windows:
        source_window = source_windows[window_id]
        copied_windows.append(dict(source_window, path=f'base_windows/{window_id}.jsonl'))
    manifest = dict(source_manifest,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        windows=copied_windows,
        traces=traces, rates=list(rates), seeds=list(seeds),
        rank_weights=dict(rank_length_stress={16: 71, 64: 467, 128: 351}),
        scenario_definition=dict(name=scenario, type='controlled_rank_length_stress',
            rank_assignment='low_input_to_low_rank_high_input_to_high_rank',
            source_dataset=str(source_dataset),
            note='Preserves source timing and lengths; not a production rank distribution.'))
    manifest['file_sha256'] = {}
    for path in [output / 'adapter_catalog.json', output / 'dataset_index.csv',
                 *(output / 'base_windows').glob('*'),
                 *(output / 'traces').glob('*'), *(output / 'statistics').glob('*')]:
        manifest['file_sha256'][str(path.relative_to(output))] = sha256(path)
    write_json(output / 'dataset_manifest.json', manifest)
    audit_report = dict(status='passed', errors=[], warnings=[], source_verified=True,
        dataset_type='controlled_rank_length_stress', gpu_experiment_run=False,
        source_dataset=str(source_dataset), trace_count=len(traces),
        total_trace_records=sum(t['requests'] for t in traces),
        rank_request_counts=dict(Counter(row['rank'] for rows in [
            [dict(x) for x in read_jsonl(output / traces[0]['trace_path'])]
        ] for row in rows)))
    audit_report['manifest_sha256'] = sha256(output / 'dataset_manifest.json')
    write_json(output / 'audit_report.json', audit_report)
    print(json.dumps(dict(status='passed', output=str(output), traces=[t['trace_path'] for t in traces],
                          rank_counts=audit_report['rank_request_counts']), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows', nargs='+', default=['w00'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[2027])
    parser.add_argument('--rates', nargs='+', type=float, default=[9])
    args = parser.parse_args(argv)
    prepare(args.source_dataset, args.output, windows=args.windows, seeds=args.seeds, rates=args.rates)


if __name__ == '__main__':
    main()
