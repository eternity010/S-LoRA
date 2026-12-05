"""Prepare fixed and irregular 300-second timelines for one rank-burst workload."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from itertools import accumulate, islice
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .audit import audit, require, safe_path, verify_assets
from .common import (PROMPT_RECIPE, VERSION, build_catalog, read_jsonl, sha256,
                     trace_statistics, write_json, write_jsonl)
from .generate import elapsed_us, extract_windows, parse_timestamp
from .prepare_rank_burst import (CATALOG_PATH, EXTENDED_SHORT_RECIPE, MAX_LONG_INPUT,
                                MAX_TOTAL_TOKENS, MIN_LONG_INPUT, REPLACEMENT_INPUT_RANGES,
                                merge_cycles, schedule)


RECIPE = 'controlled_rank_burst_paired_300s_v1'
MODES = ('fixed', 'irregular')
REQUESTS, DURATION, TARGET_RPS = 1800, 300, 6
CYCLES = 12
LENGTH_ROWS = 50_000
CLOCK_OFFSET_S = 86_400
REGULAR_WIDTHS = [12, *([16, 8] * CYCLES)]
LENGTH_RANGES = {
    'medium': REPLACEMENT_INPUT_RANGES[EXTENDED_SHORT_RECIPE],
    'heavy': (MIN_LONG_INPUT, MAX_LONG_INPUT),
}
DEFINITION = dict(cycles=CYCLES, warmup_requests=72, quiet_requests=64, burst_requests=80,
    heavy_requests_per_burst=40, regular_widths_s=REGULAR_WIDTHS,
    irregular_quiet_range_s=[12, 20], irregular_burst_range_s=[7, 10],
    irregular_quiet_total_s=192, irregular_burst_total_s=96, azure_clock_weight=0.5,
    azure_clock_offset_s=CLOCK_OFFSET_S, length_source_rows=LENGTH_ROWS,
    input_length_ranges={name: list(bounds) for name, bounds in LENGTH_RANGES.items()},
    output_length_range=[1, 96],
    label_rule='Reuse the 8s adapter and role quotas twice, shuffle within phases, mark first-use probes only',
    length_rule='Sample distinct Azure input/output pairs independently of the clock')


def request_phases(catalog, seed):
    base = merge_cycles(schedule(catalog))
    warmup = [row for row in base if row['role'] == 'warmup']
    blocks = defaultdict(list)
    for row in base:
        if row['burst_id'] is not None:
            blocks[row['burst_id'], row['role'] == 'background'].append(row)
    require(len(warmup) * 2 == DEFINITION['warmup_requests'], 'Unexpected reference warmup size')
    phases = [('warmup', warmup * 2)]
    order_rng = Random(seed)
    for cycle_id in range(CYCLES):
        base_cycle = cycle_id % 6
        for kind, quiet in (('quiet', True), ('burst', False)):
            rows = blocks[base_cycle, quiet].copy()
            require(len(rows) == DEFINITION[f'{kind}_requests'], f'Unexpected reference {kind} size')
            if kind == 'burst':
                require(sum(row['role'] == 'heavy' for row in rows) == DEFINITION['heavy_requests_per_burst'],
                        'Unexpected reference heavy request count')
            order_rng.shuffle(rows)
            phases.append((kind, rows))
    return phases


def sample_lengths(source, seed):
    pools = {name: [] for name in LENGTH_RANGES}
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        require({'TIMESTAMP', 'ContextTokens', 'GeneratedTokens'} <= set(reader.fieldnames or []),
                'Source CSV is missing required Azure LLM columns')
        origin = None
        for raw in islice(reader, LENGTH_ROWS):
            origin = origin or parse_timestamp(raw['TIMESTAMP'])
            length, output = int(raw['ContextTokens']), int(raw['GeneratedTokens'])
            if not (1 <= output <= 96 and length + output <= MAX_TOTAL_TOKENS):
                continue
            for name, (lower, upper) in LENGTH_RANGES.items():
                if lower <= length <= upper:
                    pools[name].append(dict(source_csv_line=reader.line_num, source_timestamp=raw['TIMESTAMP'],
                        source_elapsed_us=elapsed_us(parse_timestamp(raw['TIMESTAMP']), origin),
                        source_context_tokens=length, input_len=length, output_len=output, prompt_recipe=PROMPT_RECIPE))
                    break
    rng = Random(f'{VERSION}/{RECIPE}/lengths/{seed}')
    quotas = {'heavy': CYCLES * 40, 'medium': REQUESTS - CYCLES * 40}
    require(all(len(pools[name]) >= count for name, count in quotas.items()), 'Not enough Azure length samples')
    return {name: iter(rng.sample(pools[name], count)) for name, count in quotas.items()}


def build_requests(source, catalog, seed):
    lengths = sample_lengths(source, seed)
    phases = []
    seen = set()
    req_id = 0
    for index, (kind, block) in enumerate(request_phases(catalog, seed)):
        phase = []
        for template in block:
            aid, role = template['adapter_id'], template['role']
            if role == 'probe' and aid in seen:
                role = 'light'
            seen.add(aid)
            sample = next(lengths['heavy' if role == 'heavy' else 'medium'])
            phase.append(dict(req_id=req_id, adapter_id=aid, rank=template['rank'], role=role,
                phase=kind, burst_id=(index - 1) // 2 if index else None, **sample))
            req_id += 1
        phases.append(phase)
    require(req_id == REQUESTS and len(seen) == len(catalog), 'Incorrect request count or adapter coverage')
    require(len({row['source_csv_line'] for phase in phases for row in phase}) == REQUESTS,
            'Reused an Azure length sample')
    return phases


def irregular_widths(seed):
    rng = Random(seed)

    def draw(low, high, total):
        for _ in range(10_000):
            widths = [rng.randint(low, high) for _ in range(CYCLES)]
            if sum(widths) == total:
                return widths
        raise ValueError('Could not draw phase widths with the specified total')

    quiet = draw(12, 20, 192)
    burst = draw(7, 10, 96)
    return [12, *(width for pair in zip(quiet, burst) for width in pair)]


def timeline(phases, widths, clock=None):
    rows, segments = [], []
    start_s = 0
    for index, (phase, width) in enumerate(zip(phases, widths)):
        count, offset = len(phase), len(rows)
        use_clock = clock is not None and index > 0
        if use_clock:
            first, end = clock[offset], clock[offset + count]
            require(end > first, 'Azure clock segment has zero duration')
        for i, row in enumerate(phase):
            relative = i / count
            if use_clock:
                relative = (relative + (clock[offset + i] - first) / (end - first)) / 2
            arrival = round((start_s + relative * width) * 1_000_000) / 1_000_000
            rows.append(dict(row, req_time=arrival))
        require(rows[-1]['req_time'] < start_s + width, 'Request escaped its phase')
        segments.append(dict(kind=phase[0]['phase'], burst_id=phase[0]['burst_id'],
                             start_s=start_s, duration_s=width, requests=count))
        start_s += width
    require(start_s == DURATION and len(rows) == REQUESTS, 'Wrong timeline length or request count')
    require(all(left['req_time'] < right['req_time'] for left, right in zip(rows, rows[1:])),
            'Timeline does not preserve strict request order')
    return rows, segments


def statistics(rows, catalog):
    result = trace_statistics(rows, catalog, DURATION)
    times = [round(row['req_time'] * 1_000_000) for row in rows]
    prefix = [0, *accumulate(row['input_len'] for row in rows)]
    result['input_tokens_per_second'] = prefix[-1] / DURATION
    result['role_counts'] = dict(Counter(row['role'] for row in rows))
    result['rolling_peaks'] = {}
    for seconds in (1, 8):
        ends = [bisect_left(times, start + seconds * 1_000_000) for start in times]
        result['rolling_peaks'][str(seconds)] = dict(
            requests=max(end - start for start, end in enumerate(ends)),
            input_tokens_per_second=max(prefix[end] - prefix[start] for start, end in enumerate(ends)) / seconds)
    return result


def build_pair(source, catalog, seed):
    phases = build_requests(source, catalog, seed)
    window, = extract_windows(source, [CLOCK_OFFSET_S], REQUESTS + 1, MAX_TOTAL_TOKENS, 900)
    clock = [row['source_elapsed_us'] for row in window['rows']]
    clock_meta = {key: window[key] for key in ('source_origin', 'start_us', 'end_us_exclusive',
                                              'source_span_us', 'last_source_csv_line', 'filter_statistics')}
    clock_meta['first_source_csv_line'] = window['rows'][0]['source_csv_line']
    result = []
    for mode in MODES:
        if mode == 'fixed':
            rows, segments = timeline(phases, REGULAR_WIDTHS)
        else:
            rows, segments = timeline(phases, irregular_widths(seed), clock)
        scenario = f'rank_burst_300s_{mode}'
        stem = f'w00_seed{seed}_{scenario}_{TARGET_RPS}rps'
        entry = dict(window_id='w00', seed=seed, scenario=scenario, target_rps=TARGET_RPS,
                     duration_s=DURATION, requests=REQUESTS, phases=segments,
                     trace_path=f'traces/{stem}.jsonl', statistics_path=f'statistics/{stem}.json')
        result.append((entry, rows, statistics(rows, catalog)))
    return result, clock_meta


def verify_dataset(root, manifest, catalog, source, tokenizer):
    require(manifest['scenario_definition'] == DEFINITION and manifest['catalog_path'] == CATALOG_PATH
            and manifest['request_count'] == REQUESTS and manifest['max_total_tokens'] == MAX_TOTAL_TOKENS,
            'Paired burst dataset metadata differs from the recipe')
    require(sha256(source) == manifest['source']['local_sha256'], 'Original CSV SHA-256 mismatch')
    seed = manifest['traces'][0]['seed']
    require(type(seed) is int, 'Invalid trace seed')
    pair, clock_meta = build_pair(source, catalog, seed)
    require(manifest['clock_source'] == clock_meta, 'Azure clock provenance differs')
    require(manifest['traces'] == [entry for entry, _, _ in pair], 'Incorrect paired trace definitions')
    expected_paths = {CATALOG_PATH}
    for entry, rows, stats in pair:
        expected_paths.update((entry['trace_path'], entry['statistics_path']))
        require(read_jsonl(safe_path(root, entry['trace_path'])) == rows,
                f"{entry['scenario']} request identities, lengths or timing differ from the recipe")
        require(json.loads(safe_path(root, entry['statistics_path']).read_text()) == stats,
                f"{entry['scenario']} statistics differ from the trace")
    require(set(manifest['file_sha256']) == expected_paths, 'Incorrect paired artifact hashes')
    lengths = {row['input_len'] for row in pair[0][1]}
    verify_assets(manifest, lengths, tokenizer)
    return dict(status='passed', errors=[], warnings=[], source_verified=True, trace_count=len(pair),
                request_count_per_trace=REQUESTS, total_trace_records=REQUESTS * len(pair),
                unique_azure_length_rows=REQUESTS, prompt_lengths_checked=len(lengths),
                paired_fields_verified=True, role_counts=pair[0][2]['role_counts'],
                rolling_peaks={entry['scenario']: stats['rolling_peaks'] for entry, _, stats in pair},
                gpu_experiment_run=False, manifest_sha256=sha256(root / 'dataset_manifest.json'))


def prepare(reference_dataset, output, *, seed=2027, tokenizer=None):
    reference_dataset, output = Path(reference_dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    reference_path = reference_dataset / 'dataset_manifest.json'
    reference = json.loads(reference_path.read_text())
    reference_audit = json.loads((reference_dataset / 'audit_report.json').read_text())
    reference_hash = sha256(reference_path)
    require(reference['dataset_type'] == EXTENDED_SHORT_RECIPE and reference['version'] == VERSION
            and reference['prompt_recipe'] == PROMPT_RECIPE, 'Expected an extended-short reference dataset')
    require(reference_audit['status'] == 'passed' and reference_audit['source_verified'] is True
            and reference_audit['manifest_sha256'] == reference_hash, 'Reference audit is stale')
    manifest = {key: reference[key] for key in ('version', 'prompt_recipe', 'tokenizer', 'adapter_checks',
                                                'catalog_seed', 'within_rank_alpha', 'source')}
    catalog = build_catalog(manifest['catalog_seed'])
    pair, clock_meta = build_pair(Path(manifest['source']['path']), catalog, seed)
    manifest.update(dataset_type=RECIPE, created_at_utc=datetime.now(timezone.utc).isoformat(),
        reference_dataset_manifest_sha256=reference_hash, scenario_definition=DEFINITION,
        catalog_path=CATALOG_PATH, max_total_tokens=MAX_TOTAL_TOKENS, request_count=REQUESTS,
        clock_source=clock_meta, traces=[entry for entry, _, _ in pair])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.paired-bursts-', dir=output.parent) as temporary:
        staged = Path(temporary) / 'dataset'
        (staged / 'traces').mkdir(parents=True)
        (staged / 'statistics').mkdir()
        paths = [CATALOG_PATH]
        write_json(staged / CATALOG_PATH, catalog)
        for entry, rows, stats in pair:
            write_jsonl(staged / entry['trace_path'], rows)
            write_json(staged / entry['statistics_path'], stats)
            paths.extend((entry['trace_path'], entry['statistics_path']))
        manifest['file_sha256'] = {path: sha256(staged / path) for path in paths}
        write_json(staged / 'dataset_manifest.json', manifest)
        report = audit(staged, tokenizer=tokenizer)
        require(report['status'] == 'passed', f"Paired burst audit failed: {report['errors']}")
        write_json(staged / 'audit_report.json', report)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return dict(report, output=str(output), traces=[entry['trace_path'] for entry, _, _ in pair])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dataset', type=Path, required=True, help='Audited extended-short reference')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2027)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dataset, args.output, seed=args.seed), indent=2))


if __name__ == '__main__':
    main()
