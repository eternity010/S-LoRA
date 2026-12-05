"""Build a controlled rank-burst trace using unmodified Azure token-length pairs."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import cycle, islice
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .audit import audit, require, safe_path, verify_assets
from .common import PROMPT_RECIPE, VERSION, build_catalog, read_jsonl, sha256, trace_statistics, write_json, write_jsonl
from .generate import elapsed_us, parse_timestamp


RECIPE = 'controlled_rank_burst_v1'
LONG_BURST_RECIPE = 'controlled_rank_burst_8s_v1'
ALL_LONG_RECIPE = 'controlled_rank_burst_8s_all_long_v1'
EXTENDED_SHORT_RECIPE = 'controlled_rank_burst_8s_extended_short_v1'
SCENARIO = 'rank_burst'
SOURCE_ROWS = 10_000
REPLACEMENT_SOURCE_ROWS = 2_000_000
MIN_LONG_INPUT, MAX_LONG_INPUT = 2048, 3500
REPLACEMENT_INPUT_RANGES = {
    ALL_LONG_RECIPE: (MIN_LONG_INPUT, MAX_LONG_INPUT),
    EXTENDED_SHORT_RECIPE: (1256, 1768),
}
MAX_TOTAL_TOKENS = 4096
WARMUP_SECONDS = 6
CYCLES = 12
QUIET_SECONDS = 8
BURST_SECONDS = 4
QUIET_RPS = 4
BURST_RPS = 10
TARGET_RPS = 6
DURATION = WARMUP_SECONDS + CYCLES * (QUIET_SECONDS + BURST_SECONDS)
BURST_PATTERN = ('heavy', 'heavy', 'light', 'heavy', 'heavy', 'light', 'heavy', 'light', 'probe', 'light')
CATALOG_PATH = 'adapter_catalog.json'
SCENARIO_DEFINITION = dict(source_sample_rows=SOURCE_ROWS, warmup_seconds=WARMUP_SECONDS,
    cycles=CYCLES, quiet_seconds=QUIET_SECONDS, burst_seconds=BURST_SECONDS,
    quiet_rps=QUIET_RPS, burst_rps=BURST_RPS,
    arrival_rule='Constructed arrival schedule with first-use short probes',
    label_rule='Constructed adapter labels using the existing rank templates')
LONG_BURST_DEFINITION = dict(SCENARIO_DEFINITION, cycles=CYCLES // 2,
    quiet_seconds=2 * QUIET_SECONDS, burst_seconds=2 * BURST_SECONDS,
    arrival_rule='Merge adjacent v1 cycles: both quiet blocks followed by both burst blocks')
ALL_LONG_DEFINITION = dict(LONG_BURST_DEFINITION, replacement_source_rows=REPLACEMENT_SOURCE_ROWS,
    input_length_range=[MIN_LONG_INPUT, MAX_LONG_INPUT],
    length_rule='Replace short inputs with distinct Azure rows of the same output length. Roles are inherited.')
EXTENDED_SHORT_DEFINITION = dict(LONG_BURST_DEFINITION, replacement_source_rows=REPLACEMENT_SOURCE_ROWS,
    replacement_input_length_range=list(REPLACEMENT_INPUT_RANGES[EXTENDED_SHORT_RECIPE]),
    length_rule=ALL_LONG_DEFINITION['length_rule'])
RECIPES = {
    RECIPE: (SCENARIO, SCENARIO_DEFINITION),
    LONG_BURST_RECIPE: (f'{SCENARIO}_8s', LONG_BURST_DEFINITION),
    ALL_LONG_RECIPE: (f'{SCENARIO}_8s_all_long', ALL_LONG_DEFINITION),
    EXTENDED_SHORT_RECIPE: (f'{SCENARIO}_8s_extended_short', EXTENDED_SHORT_DEFINITION),
}


def schedule(catalog):
    groups = {
        rank: [row['adapter_id'] for row in sorted(catalog, key=lambda row: row['popularity_order'])
               if row['rank'] == rank]
        for rank in (16, 64, 128)
    }
    heavy = groups[128][:2]
    light = [groups[16][0], groups[64][0], groups[16][1], groups[64][1]]
    probe_count = CYCLES * BURST_SECONDS
    probes = [aid for pair in zip(groups[16][2:], groups[64][2:]) for aid in pair][:probe_count]
    require(len(probes) == probe_count, 'Catalog has too few first-use probe adapters')
    coverage = sorted(set(range(len(catalog))) - set(heavy + light + probes))
    heavy_ids, light_ids, probe_ids = cycle(heavy), cycle(light), iter(probes)

    rows = []

    def add(arrival, aid, role, burst_id):
        rows.append(dict(req_id=len(rows), req_time=arrival, adapter_id=aid, rank=catalog[aid]['rank'],
                         role=role, burst_id=burst_id))

    for i, aid in enumerate(islice(cycle([heavy[0], light[0], heavy[1], *light[1:]]), WARMUP_SECONDS * TARGET_RPS)):
        add(i / TARGET_RPS, aid, 'warmup', None)
    for burst_id in range(CYCLES):
        start = WARMUP_SECONDS + burst_id * (QUIET_SECONDS + BURST_SECONDS)
        background = dict(zip(range(4, QUIET_SECONDS * QUIET_RPS, 8), coverage[burst_id::CYCLES]))
        for i in range(QUIET_SECONDS * QUIET_RPS):
            aid = background[i] if i in background else next(light_ids)
            add(start + i / QUIET_RPS, aid, 'background', burst_id)
        pools = {'heavy': heavy_ids, 'light': light_ids, 'probe': probe_ids}
        for i, role in enumerate(BURST_PATTERN * BURST_SECONDS):
            add(start + QUIET_SECONDS + i / BURST_RPS, next(pools[role]), role, burst_id)
    require(len(rows) == DURATION * TARGET_RPS, 'Schedule differs from the target rate')
    require({row['adapter_id'] for row in rows} == set(range(len(catalog))), 'Incomplete adapter coverage')
    return rows


def build_rows(source, catalog, seed):
    rows = schedule(catalog)
    pools = {'long': [], 'short': []}
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        require({'TIMESTAMP', 'ContextTokens', 'GeneratedTokens'} <= set(reader.fieldnames or []),
                'Source CSV is missing required Azure LLM columns')
        origin = None
        for raw in islice(reader, SOURCE_ROWS):
            length, output = int(raw['ContextTokens']), int(raw['GeneratedTokens'])
            timestamp = parse_timestamp(raw['TIMESTAMP'])
            origin = origin or timestamp
            if not (1 <= output <= 96 and length + output <= MAX_TOTAL_TOKENS):
                continue
            if MIN_LONG_INPUT <= length <= MAX_LONG_INPUT:
                pool = pools['long']
            elif 256 <= length <= 768:
                pool = pools['short']
            else:
                continue
            pool.append(dict(source_csv_line=reader.line_num, source_timestamp=raw['TIMESTAMP'],
                             source_elapsed_us=elapsed_us(timestamp, origin), source_context_tokens=length,
                             input_len=length, output_len=output, prompt_recipe=PROMPT_RECIPE))
    long_count = sum(row['role'] == 'heavy' for row in rows)
    needed = {'long': long_count, 'short': len(rows) - long_count}
    rng = random.Random(f'{VERSION}/{RECIPE}/lengths/{seed}')
    samples = {}
    for name, count in needed.items():
        require(len(pools[name]) >= count, f'Not enough {name} request pairs in source CSV')
        samples[name] = iter(rng.sample(pools[name], count))
    return [dict(row, **next(samples['long' if row['role'] == 'heavy' else 'short'])) for row in rows]


def merge_cycles(rows):
    merged = []
    for row in rows:
        burst_id = row['burst_id']
        if burst_id is None:
            merged.append(row.copy())
            continue
        # In a pair of cycles, swap the first burst and the second quiet block.
        shift = 0
        if row['role'] == 'background' and burst_id % 2 == 1:
            shift = -BURST_SECONDS
        elif row['role'] != 'background' and burst_id % 2 == 0:
            shift = QUIET_SECONDS
        merged.append(dict(row, req_time=row['req_time'] + shift, burst_id=burst_id // 2))
    return sorted(merged, key=lambda row: row['req_time'])


def replace_short_inputs(rows, source, seed, recipe):
    min_input, max_input = REPLACEMENT_INPUT_RANGES[recipe]
    needed = Counter(row['output_len'] for row in rows if row['input_len'] < MIN_LONG_INPUT)
    used = {row['source_csv_line'] for row in rows}
    candidates, seen = defaultdict(list), Counter()
    rng = random.Random(f'{VERSION}/{recipe}/lengths/{seed}')
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        origin = None
        for raw in islice(reader, REPLACEMENT_SOURCE_ROWS):
            origin = origin or parse_timestamp(raw['TIMESTAMP'])
            length, output = int(raw['ContextTokens']), int(raw['GeneratedTokens'])
            if not (output in needed and min_input <= length <= max_input
                    and length + output <= MAX_TOTAL_TOKENS and reader.line_num not in used):
                continue
            # Bound memory while sampling without replacement within each output length.
            seen[output] += 1
            sample = candidates[output]
            candidate = (reader.line_num, raw['TIMESTAMP'], length)
            if len(sample) < needed[output]:
                sample.append(candidate)
            else:
                index = rng.randrange(seen[output])
                if index < needed[output]:
                    sample[index] = candidate

    for output, count in sorted(needed.items()):
        require(len(candidates[output]) == count, f'Not enough long Azure rows for output_len={output}')
        rng.shuffle(candidates[output])
    replacements = []
    for row in rows:
        if row['input_len'] >= MIN_LONG_INPUT:
            replacements.append(row)
            continue
        line, timestamp, length = candidates[row['output_len']].pop()
        replacements.append(dict(row, source_csv_line=line, source_timestamp=timestamp,
            source_elapsed_us=elapsed_us(parse_timestamp(timestamp), origin), source_context_tokens=length,
            input_len=length))
    return replacements


def trace_entry(seed, count, recipe=RECIPE):
    scenario, _ = RECIPES[recipe]
    stem = f'w00_seed{seed}_{scenario}_{TARGET_RPS}rps'
    return dict(window_id='w00', seed=seed, scenario=scenario, target_rps=TARGET_RPS,
                duration_s=DURATION, requests=count, trace_path=f'traces/{stem}.jsonl',
                statistics_path=f'statistics/{stem}.json')


def statistics(rows, catalog):
    stats = trace_statistics(rows, catalog, DURATION)
    stats['role_counts'] = dict(Counter(row['role'] for row in rows))
    stats['input_tokens_per_second'] = sum(row['input_len'] for row in rows) / DURATION
    return stats


def trace_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update((json.dumps(row, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
    return digest.hexdigest()


def verify_dataset(root, manifest, catalog, source, tokenizer):
    entry, = manifest['traces']
    recipe = manifest['dataset_type']
    _, definition = RECIPES[recipe]
    require(manifest['catalog_path'] == CATALOG_PATH and manifest['max_total_tokens'] == MAX_TOTAL_TOKENS,
            'Rank-burst catalog or token limit differs from the recipe')
    require(manifest['scenario_definition'] == definition, 'Rank-burst recipe metadata changed')
    require(sha256(source) == manifest['source']['local_sha256'], 'Original CSV SHA-256 mismatch')
    require(type(entry['seed']) is int, 'Invalid rank-burst seed')
    rows = build_rows(source, catalog, entry['seed'])
    if recipe == LONG_BURST_RECIPE:
        require(trace_digest(rows) == manifest['source_trace_sha256'], 'Original rank-burst trace hash differs')
        rows = merge_cycles(rows)
    elif recipe in REPLACEMENT_INPUT_RANGES:
        rows = merge_cycles(rows)
        require(trace_digest(rows) == manifest['source_trace_sha256'], 'Original 8s rank-burst trace hash differs')
        rows = replace_short_inputs(rows, source, entry['seed'], recipe)
    require(entry == trace_entry(entry['seed'], len(rows), recipe) and manifest['request_count'] == len(rows),
            'Rank-burst trace entry differs from the recipe')
    require(set(manifest['file_sha256']) == {CATALOG_PATH, entry['trace_path'], entry['statistics_path']},
            'Rank-burst artifact hashes are incomplete')
    require(read_jsonl(safe_path(root, entry['trace_path'])) == rows,
            'Rank-burst arrivals, labels or source length pairs differ from the recipe')
    stats = statistics(rows, catalog)
    require(json.loads(safe_path(root, entry['statistics_path']).read_text()) == stats,
            'Rank-burst statistics differ from the trace')
    seen, first_use_probes = set(), 0
    for row in rows:
        aid = row['adapter_id']
        if row['role'] == 'probe':
            require(aid not in seen, 'Rank-burst probe adapter was requested earlier in the trace')
            first_use_probes += 1
        seen.add(aid)
    require(first_use_probes == CYCLES * BURST_SECONDS, 'Wrong number of first-use probes')
    lengths = {row['input_len'] for row in rows}
    verify_assets(manifest, lengths, tokenizer)
    return dict(status='passed', errors=[], warnings=[], source_verified=True, trace_count=1,
                total_trace_records=len(rows), request_count_per_trace=len(rows),
                prompt_lengths_checked=len(lengths), role_counts=stats['role_counts'],
                first_use_probes=first_use_probes,
                input_tokens_per_second=stats['input_tokens_per_second'], gpu_experiment_run=False,
                manifest_sha256=sha256(root / 'dataset_manifest.json'))


def prepare(source_dataset, output, *, seed=None, merge_burst_pairs=False, all_long=False,
            extend_short=False, tokenizer=None):
    require(sum((merge_burst_pairs, all_long, extend_short)) <= 1, 'Choose a single rank-burst variant')
    source_dataset, output = Path(source_dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    source_manifest_path = source_dataset / 'dataset_manifest.json'
    parent = json.loads(source_manifest_path.read_text())
    parent_audit = json.loads((source_dataset / 'audit_report.json').read_text())
    require(parent['version'] == VERSION and parent['prompt_recipe'] == PROMPT_RECIPE,
            'Unsupported source dataset version or prompt recipe')
    require(parent_audit['status'] == 'passed' and parent_audit['source_verified'] is True
            and parent_audit['manifest_sha256'] == sha256(source_manifest_path), 'Source dataset audit is stale')
    catalog = build_catalog(parent['catalog_seed'])
    manifest = {key: parent[key] for key in ('version', 'prompt_recipe', 'tokenizer', 'adapter_checks',
                                             'catalog_seed', 'within_rank_alpha', 'source')}
    recipe = RECIPE
    if merge_burst_pairs:
        recipe = LONG_BURST_RECIPE
    elif all_long:
        recipe = ALL_LONG_RECIPE
    elif extend_short:
        recipe = EXTENDED_SHORT_RECIPE
    if recipe != RECIPE:
        parent_recipe = RECIPE if merge_burst_pairs else LONG_BURST_RECIPE
        require(parent.get('dataset_type') == parent_recipe, f'Variant requires an audited {parent_recipe} dataset')
        parent_entry, = parent['traces']
        require(seed is None or seed == parent_entry['seed'], 'Derived trace must keep the source seed')
        seed = parent_entry['seed']
        parent_trace = parent_entry['trace_path']
        path = safe_path(source_dataset, parent_trace)
        digest = sha256(path)
        require(digest == parent['file_sha256'][parent_trace], 'Source rank-burst trace SHA-256 mismatch')
        manifest['source_trace_sha256'] = digest
        source_rows = read_jsonl(path)
        if recipe in REPLACEMENT_INPUT_RANGES:
            rows = replace_short_inputs(source_rows, Path(parent['source']['path']), seed, recipe)
        else:
            rows = merge_cycles(source_rows)
    else:
        seed = 2027 if seed is None else seed
        rows = build_rows(Path(parent['source']['path']), catalog, seed)
    entry = trace_entry(seed, len(rows), recipe)
    manifest.update(dataset_type=recipe, created_at_utc=datetime.now(timezone.utc).isoformat(),
                    source_dataset_manifest_sha256=parent_audit['manifest_sha256'],
                    catalog_path=CATALOG_PATH, max_total_tokens=MAX_TOTAL_TOKENS, request_count=len(rows),
                    traces=[entry], scenario_definition=RECIPES[recipe][1])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.rank-burst-', dir=output.parent) as temporary:
        staged = Path(temporary) / 'dataset'
        (staged / 'traces').mkdir(parents=True)
        (staged / 'statistics').mkdir()
        write_json(staged / CATALOG_PATH, catalog)
        write_jsonl(staged / entry['trace_path'], rows)
        write_json(staged / entry['statistics_path'], statistics(rows, catalog))
        manifest['file_sha256'] = {name: sha256(staged / name) for name in
                                   (CATALOG_PATH, entry['trace_path'], entry['statistics_path'])}
        write_json(staged / 'dataset_manifest.json', manifest)
        report = audit(staged, tokenizer=tokenizer)
        require(report['status'] == 'passed', f"Rank-burst audit failed: {report['errors']}")
        write_json(staged / 'audit_report.json', report)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return dict(report, output=str(output), trace=entry['trace_path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, help='Default: 2027 for v1, inherited for derived variants')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--merge-burst-pairs', action='store_true',
                         help='Build 8-second bursts from the requests in an audited v1 rank-burst dataset')
    variant.add_argument('--all-long', action='store_true',
                         help='Replace short inputs in an audited 8-second burst dataset')
    variant.add_argument('--extend-short', action='store_true',
                         help='Replace short inputs with 1256-1768 token inputs in an audited 8-second burst dataset')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dataset, args.output, seed=args.seed,
                             merge_burst_pairs=args.merge_burst_pairs, all_long=args.all_long,
                             extend_short=args.extend_short), indent=2))


if __name__ == '__main__':
    main()
