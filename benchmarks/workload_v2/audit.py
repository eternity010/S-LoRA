"""Audit provenance, source extraction, exact lengths and cross-variant invariants on CPU."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from .common import (PROMPT_RECIPE, RANKS, SCENARIOS, VERSION, assign_labels, build_catalog,
                     read_jsonl, render_prompt, sha256, trace_statistics, write_json)
from .generate import elapsed_us, parse_timestamp


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(root, relative):
    path = (root / relative).resolve()
    require(root.resolve() in path.parents, f'Unsafe artifact path: {relative}')
    return path


def verify_source(source, manifest, bases):
    require(sha256(source) == manifest['source']['local_sha256'], 'Original CSV SHA-256 mismatch')
    remaining = {r['source_csv_line']: r for rows in bases.values() for r in rows}
    windows = sorted(manifest['windows'], key=lambda w: w['start_us'])
    index, origin = 0, None
    with Path(source).open(newline='') as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            timestamp = parse_timestamp(raw['TIMESTAMP'])
            origin = origin or timestamp
            offset = elapsed_us(timestamp, origin)
            while index < len(windows) and (offset >= windows[index]['end_us_exclusive']
                                           or reader.line_num > windows[index]['last_source_csv_line']):
                index += 1
            if index == len(windows):
                break
            if offset < windows[index]['start_us']:
                continue
            context, generated = int(raw['ContextTokens']), int(raw['GeneratedTokens'])
            valid = context >= 1 and generated >= 1 and context + generated <= manifest['max_total_tokens']
            if not valid:
                require(reader.line_num not in remaining, 'Invalid source row included in base fragment')
                continue
            expected = remaining.pop(reader.line_num, None)
            require(expected is not None, f'Valid source row was skipped at CSV line {reader.line_num}')
            require((expected['source_timestamp'], expected['input_len'], expected['output_len'],
                     expected['source_elapsed_us']) == (raw['TIMESTAMP'], context, generated, offset),
                    f'Source row changed at CSV line {reader.line_num}')
    require(not remaining, 'Selected source rows were not found in the original CSV')


def verify_assets(manifest, lengths, tokenizer):
    model = Path(manifest['tokenizer']['path'])
    for name, digest in manifest['tokenizer']['file_sha256'].items():
        require(sha256(model / name) == digest, f'Tokenizer file changed: {name}')
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, use_fast=True)
    for length in sorted(lengths):
        require(len(tokenizer.encode(render_prompt(length))) == length, f'Wrong actual prompt length: {length}')
    require(len(manifest['adapter_checks']) == 3
            and {check['rank'] for check in manifest['adapter_checks']} == set(RANKS), 'Missing adapter identities')
    for check in manifest['adapter_checks']:
        require(check.get('weight_sha256') and check.get('config_sha256'), 'Missing adapter file hashes')
        adapter = Path(check['adapter_dir'])
        for name, digest in check['weight_sha256'].items():
            require(sha256(adapter / name) == digest, f'Adapter weight changed: {name}')
        require(sha256(adapter / 'adapter_config.json') == check['config_sha256'], 'Adapter config changed')


def _audit(root, source_override=None, tokenizer=None):
    root = Path(root)
    manifest = json.loads((root / 'dataset_manifest.json').read_text())
    require(manifest['version'] == VERSION, 'Unsupported dataset version')
    require(manifest['prompt_recipe'] == PROMPT_RECIPE, 'Unsupported prompt recipe')
    require(manifest['within_rank_alpha'] == 1.0, 'Unexpected within-rank alpha')
    for name, digest in manifest['file_sha256'].items():
        require(sha256(safe_path(root, name)) == digest, f'Artifact SHA-256 mismatch: {name}')
    catalog = json.loads(safe_path(root, manifest['catalog_path']).read_text())
    require(catalog == build_catalog(manifest['catalog_seed']), 'Adapter catalog/heat ordering differs')
    require(Counter(r['rank'] for r in catalog) == {16: 34, 64: 33, 128: 33}, 'Invalid adapter counts')
    source = Path(source_override or manifest['source']['path'])
    if manifest.get('dataset_type') in ('controlled_rank_burst_v1', 'controlled_rank_burst_8s_v1',
                                        'controlled_rank_burst_8s_all_long_v1',
                                        'controlled_rank_burst_8s_extended_short_v1'):
        from .prepare_rank_burst import verify_dataset
        return verify_dataset(root, manifest, catalog, source, tokenizer)
    if manifest.get('dataset_type') == 'controlled_rank_burst_paired_300s_v1':
        from .prepare_paired_bursts import verify_dataset
        return verify_dataset(root, manifest, catalog, source, tokenizer)
    if manifest.get('dataset_type') == 'controlled_rank_burst_recovery_300s_v1':
        from .prepare_burst_recovery import verify_dataset
        return verify_dataset(root, manifest, catalog, source, tokenizer)
    if manifest.get('dataset_type') == 'controlled_hetero_rank_burst_200s_v1':
        from .prepare_hetero_rank_burst import verify_dataset
        return verify_dataset(root, manifest, catalog, source, tokenizer)
    require(manifest['rank_weights'] == {name: list(values) for name, values in SCENARIOS.items()},
            'Scenario definitions differ from the versioned specification')
    base_rows, lengths, last_end = {}, set(), -1
    for window in manifest['windows']:
        rows = read_jsonl(safe_path(root, window['path']))
        require(len(rows) == manifest['request_count'], 'Wrong base fragment size')
        require([r['req_id'] for r in rows] == list(range(len(rows))), 'Base request IDs not consecutive')
        require(window['start_us'] == round(window['offset_s'] * 1000000), 'Window offset mismatch')
        require(window['start_us'] >= last_end, 'Source fragments overlap')
        require(window['source_span_us'] == window['end_us_exclusive'] - window['start_us'] > 0,
                'Invalid source window span')
        require(window['end_us_exclusive'] == rows[-1]['source_elapsed_us'] + 1, 'Wrong source end rule')
        require(window['last_source_csv_line'] == rows[-1]['source_csv_line'], 'Wrong source row boundary')
        last_end = window['end_us_exclusive']
        previous = -1
        for row in rows:
            require(all(type(row[k]) is int for k in ('req_id', 'source_csv_line', 'source_elapsed_us',
                        'input_len', 'output_len', 'source_context_tokens')), 'Noninteger base field')
            require(row['source_csv_line'] > previous, 'Duplicated or reordered source rows')
            previous = row['source_csv_line']
            require(row['source_context_tokens'] == row['input_len'] >= 1 and row['output_len'] >= 1,
                    'Source lengths were clipped or changed')
            require(row['input_len'] + row['output_len'] <= manifest['max_total_tokens'], 'Overlong request')
            require(window['start_us'] <= row['source_elapsed_us'] < window['end_us_exclusive'],
                    'Source timestamp outside its fragment')
            require(row['prompt_recipe'] == PROMPT_RECIPE, 'Wrong prompt recipe')
            lengths.add(row['input_len'])
        base_rows[window['window_id']] = rows
    print('Auditing original CSV identity and selected source rows...', flush=True)
    verify_source(source, manifest, base_rows)
    verify_assets(manifest, lengths, tokenizer)
    expected = {(w['window_id'], seed, scenario, rate) for w in manifest['windows']
                for seed in manifest['seeds'] for scenario in SCENARIOS for rate in manifest['rates']}
    actual, scenario_counts, adjacent_ranges = set(), {}, {}
    for entry in manifest['traces']:
        key = (entry['window_id'], entry['seed'], entry['scenario'], entry['target_rps'])
        require(key in expected and key not in actual, 'Missing/duplicate or unexpected trace variant')
        actual.add(key)
        window = next(w for w in manifest['windows'] if w['window_id'] == entry['window_id'])
        rows = read_jsonl(safe_path(root, entry['trace_path']))
        base = base_rows[entry['window_id']]
        labels = assign_labels(len(base), catalog, entry['scenario'], entry['seed'], entry['window_id'])
        duration = len(base) / entry['target_rps']
        require(entry['requests'] == len(base) == len(rows), 'Wrong trace request count')
        require(math.isclose(entry['duration_s'], duration, rel_tol=0, abs_tol=1e-9), 'Wrong replay duration')
        require(math.isclose(entry['time_scale'], duration / (window['source_span_us'] / 1e6),
                             rel_tol=1e-12), 'Wrong global time scale')
        previous = -1.0
        for row, original, aid in zip(rows, base, labels):
            require(all(row.get(k) == v for k, v in original.items()), 'Request shape/source changed across variants')
            require(row['adapter_id'] == aid and row['rank'] == catalog[aid]['rank'], 'Wrong rank/adapter label')
            wanted = (original['source_elapsed_us'] - window['start_us']) / window['source_span_us'] * duration
            require(math.isfinite(row['req_time']) and previous <= row['req_time'] < duration
                    and math.isclose(row['req_time'], wanted, rel_tol=0, abs_tol=1e-9),
                    'Arrival order/relative burst structure changed')
            previous = row['req_time']
        stats = trace_statistics(rows, catalog, duration)
        saved = json.loads(safe_path(root, entry['statistics_path']).read_text())
        require(stats == saved, 'Stored statistics differ from actual trace')
        scenario_counts[entry['scenario']] = {r: stats['rank'][str(r)]['requests'] for r in RANKS}
        adjacent_ranges.setdefault(entry['scenario'], []).append(stats['adjacent_same_adapter'])
    require(actual == expected, 'Not all requested variants were generated')
    with (root / 'dataset_index.csv').open(newline='') as handle:
        index = list(csv.DictReader(handle))
    require(len(index) == len(expected), 'Wrong dataset index row count')
    require({row['trace'] for row in index} == {Path(e['trace_path']).name for e in manifest['traces']},
            'Dataset index lists incorrect trace files')
    warnings = [f'Generator/auditor source has changed since build: {name}'
                for name, digest in manifest['generator_source_sha256'].items()
                if not (Path(__file__).parent / name).is_file() or sha256(Path(__file__).parent / name) != digest]
    return dict(status='passed', errors=[], warnings=warnings, source_verified=True,
                trace_count=len(actual), total_trace_records=len(actual) * manifest['request_count'],
                base_windows=len(base_rows), request_count_per_trace=manifest['request_count'],
                prompt_lengths_checked=len(lengths), scenario_rank_request_counts=scenario_counts,
                adjacent_same_adapter_range={name: [min(values), max(values)] for name, values in adjacent_ranges.items()},
                manifest_sha256=sha256(root / 'dataset_manifest.json'), gpu_experiment_run=False)


def audit(root, source_override=None, tokenizer=None):
    try:
        return _audit(root, source_override, tokenizer)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        return dict(status='failed', errors=[f'{type(error).__name__}: {error}'], gpu_experiment_run=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--source-csv', type=Path, help='Relocated original CSV; SHA-256 must match')
    parser.add_argument('--report', type=Path, help='Default: dataset/audit_report.json')
    args = parser.parse_args()
    report = audit(args.dataset, args.source_csv)
    write_json(args.report or args.dataset / 'audit_report.json', report)
    print(json.dumps(report, indent=2))
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
