"""Prepare a 200-second heterogeneous rank-burst recovery dataset from unmodified Azure rows."""

import argparse
from bisect import bisect_left
from collections import Counter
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
from .generate import elapsed_us, parse_timestamp


RECIPE = 'controlled_hetero_rank_burst_200s_v1'
SCENARIO = 'hetero_rank_burst_200s'
CATALOG_PATH = 'adapter_catalog.json'
MAX_TOTAL_TOKENS = 4096
SOURCE_SCAN_ROWS = 250_000
SEEDS = (2027, 2028, 2029)
WARMUP = (8, 40)
CYCLES = 8
BURST = (8, 64)
RECOVERY = (16, 56)
SPECIALIST_PER_BURST = 26
EXTRACTION_PER_BURST = BURST[1] - SPECIALIST_PER_BURST
DURATION = WARMUP[0] + CYCLES * (BURST[0] + RECOVERY[0])
REQUESTS = WARMUP[1] + CYCLES * (BURST[1] + RECOVERY[1])
TARGET_RPS = REQUESTS // DURATION

POOLS_SPEC = {
    'specialist_r128': dict(input_range=[900, 1350], output_range=[120, 260]),
    'extraction_r16': dict(input_range=[1250, 1750], output_range=[8, 32]),
    'background': dict(input_range=[300, 750], output_range=[8, 48]),
}

DEFINITION = dict(
    cycles=CYCLES,
    warmup_seconds=WARMUP[0],
    warmup_requests=WARMUP[1],
    burst_seconds=BURST[0],
    burst_requests=BURST[1],
    recovery_seconds=RECOVERY[0],
    recovery_requests=RECOVERY[1],
    specialist_r128_per_burst=SPECIALIST_PER_BURST,
    extraction_r16_per_burst=EXTRACTION_PER_BURST,
    source_scan_rows=SOURCE_SCAN_ROWS,
    pools=POOLS_SPEC,
    seeds=list(SEEDS),
    anti_confounder_rule='specialist_r128 burst prompts are strictly shorter in raw input_len than extraction_r16',
)


def load_source_pools(source):
    pools = {name: [] for name in POOLS_SPEC}
    with Path(source).open(newline='') as handle:
        reader = csv.DictReader(handle)
        require({'TIMESTAMP', 'ContextTokens', 'GeneratedTokens'} <= set(reader.fieldnames or []),
                'Source CSV is missing required Azure LLM columns')
        origin = None
        for raw in islice(reader, SOURCE_SCAN_ROWS):
            timestamp = parse_timestamp(raw['TIMESTAMP'])
            origin = origin or timestamp
            length, output = int(raw['ContextTokens']), int(raw['GeneratedTokens'])
            if not (1 <= length and 1 <= output and length + output <= MAX_TOTAL_TOKENS):
                continue
            item = dict(
                source_csv_line=reader.line_num,
                source_timestamp=raw['TIMESTAMP'],
                source_elapsed_us=elapsed_us(timestamp, origin),
                source_context_tokens=length,
                input_len=length,
                output_len=output,
                prompt_recipe=PROMPT_RECIPE,
            )
            for name, bounds in POOLS_SPEC.items():
                in_lo, in_hi = bounds['input_range']
                out_lo, out_hi = bounds['output_range']
                if in_lo <= length <= in_hi and out_lo <= output <= out_hi:
                    pools[name].append(item)
                    break
    return pools


def statistics(rows, catalog):
    result = trace_statistics(rows, catalog, DURATION)
    times = [round(row['req_time'] * 1_000_000) for row in rows]
    prefix = [0, *accumulate(row['input_len'] for row in rows)]
    result['input_tokens_per_second'] = prefix[-1] / DURATION
    result['role_counts'] = dict(Counter(row['role'] for row in rows))
    sp_in = [r['input_len'] for r in rows if r['role'] == 'specialist_r128']
    ex_in = [r['input_len'] for r in rows if r['role'] == 'extraction_r16']
    result['burst_mean_input_len'] = dict(
        specialist_r128=sum(sp_in) / len(sp_in),
        extraction_r16=sum(ex_in) / len(ex_in),
    )
    result['rolling_peaks'] = {}
    for seconds in (1, 8):
        ends = [bisect_left(times, start + seconds * 1_000_000) for start in times]
        result['rolling_peaks'][str(seconds)] = dict(
            requests=max(end - start for start, end in enumerate(ends)),
            input_tokens_per_second=max(prefix[end] - prefix[start] for start, end in enumerate(ends)) / seconds,
        )
    return result


def build_trace(pools, catalog, seed):
    rng = Random(f'{VERSION}/{RECIPE}/{seed}')
    needed_sp = CYCLES * SPECIALIST_PER_BURST
    needed_ex = CYCLES * EXTRACTION_PER_BURST
    needed_bg = WARMUP[1] + CYCLES * RECOVERY[1]
    require(len(pools['specialist_r128']) >= needed_sp, 'Insufficient specialist_r128 Azure rows')
    require(len(pools['extraction_r16']) >= needed_ex, 'Insufficient extraction_r16 Azure rows')
    require(len(pools['background']) >= needed_bg, 'Insufficient background Azure rows')

    sp_samples = rng.sample(pools['specialist_r128'], needed_sp)
    ex_samples = rng.sample(pools['extraction_r16'], needed_ex)
    bg_samples = rng.sample(pools['background'], needed_bg)

    ranks_map = {row['adapter_id']: row['rank'] for row in catalog}
    r128_ads = [row['adapter_id'] for row in catalog if row['rank'] == 128]
    r16_ads = [row['adapter_id'] for row in catalog if row['rank'] == 16]
    r64_ads = [row['adapter_id'] for row in catalog if row['rank'] == 64]

    rows, segments = [], []
    start_s = 0
    bg_idx = 0

    # Warmup phase
    w_sec, w_cnt = WARMUP
    segments.append(dict(kind='warmup', burst_id=None, start_s=start_s, duration_s=w_sec, requests=w_cnt))
    for i in range(w_cnt):
        aid = r64_ads[i % len(r64_ads)]
        sample = bg_samples[bg_idx]
        bg_idx += 1
        rows.append(dict(
            sample,
            req_id=len(rows),
            req_time=round(start_s + i * w_sec / w_cnt, 6),
            phase='warmup',
            role='warmup',
            burst_id=None,
            adapter_id=aid,
            rank=ranks_map[aid],
        ))
    start_s += w_sec

    b_sec, b_cnt = BURST
    r_sec, r_cnt = RECOVERY
    primary_quota = int(SPECIALIST_PER_BURST * 0.75)

    for cyc in range(CYCLES):
        cyc_128 = [r128_ads[(cyc * 4 + j) % len(r128_ads)] for j in range(2)]
        cyc_16 = [r16_ads[(cyc * 9 + j) % len(r16_ads)] for j in range(20)]
        burst_items = []
        for k in range(SPECIALIST_PER_BURST):
            aid = cyc_128[0] if k < primary_quota else cyc_128[1]
            burst_items.append((aid, 'specialist_r128', sp_samples[cyc * SPECIALIST_PER_BURST + k]))
        for k in range(EXTRACTION_PER_BURST):
            aid = cyc_16[k % len(cyc_16)]
            burst_items.append((aid, 'extraction_r16', ex_samples[cyc * EXTRACTION_PER_BURST + k]))
        rng.shuffle(burst_items)

        segments.append(dict(kind='burst', burst_id=cyc, start_s=start_s, duration_s=b_sec, requests=b_cnt))
        for i, (aid, role, sample) in enumerate(burst_items):
            rows.append(dict(
                sample,
                req_id=len(rows),
                req_time=round(start_s + i * b_sec / b_cnt, 6),
                phase='burst',
                role=role,
                burst_id=cyc,
                adapter_id=aid,
                rank=ranks_map[aid],
            ))
        start_s += b_sec

        segments.append(dict(kind='recovery', burst_id=cyc, start_s=start_s, duration_s=r_sec, requests=r_cnt))
        for i in range(r_cnt):
            if cyc == 0 and i < len(r128_ads):
                aid = r128_ads[i]
            elif cyc == 1 and i < len(r16_ads):
                aid = r16_ads[i]
            else:
                aid = r64_ads[(i % 8) if i % 2 == 0 else (i % len(r64_ads))]
            sample = bg_samples[bg_idx]
            bg_idx += 1
            rows.append(dict(
                sample,
                req_id=len(rows),
                req_time=round(start_s + i * r_sec / r_cnt, 6),
                phase='recovery',
                role='background',
                burst_id=cyc,
                adapter_id=aid,
                rank=ranks_map[aid],
            ))
        start_s += r_sec

    require(start_s == DURATION and len(rows) == REQUESTS, 'Unexpected duration or request count')
    require({row['adapter_id'] for row in rows} == set(range(len(catalog))),
            'Trace must exercise all 100 catalog adapters')
    require(len({row['source_csv_line'] for row in rows}) == REQUESTS,
            'Trace reused a source Azure CSV row')
    stats = statistics(rows, catalog)
    require(stats['burst_mean_input_len']['specialist_r128'] < stats['burst_mean_input_len']['extraction_r16'],
            'Anti-confounder invariant violated: specialist_r128 must have shorter raw input_len than extraction_r16')

    stem = f'w00_seed{seed}_{SCENARIO}_{TARGET_RPS}rps'
    entry = dict(
        window_id='w00',
        seed=seed,
        scenario=SCENARIO,
        target_rps=TARGET_RPS,
        duration_s=DURATION,
        requests=REQUESTS,
        phases=segments,
        trace_path=f'traces/{stem}.jsonl',
        statistics_path=f'statistics/{stem}.json',
    )
    return entry, rows, stats


def build_all_traces(source, catalog, seeds=SEEDS):
    pools = load_source_pools(source)
    return [build_trace(pools, catalog, seed) for seed in seeds]


def verify_dataset(root, manifest, catalog, source, tokenizer):
    require(
        manifest['scenario_definition'] == DEFINITION
        and manifest['catalog_path'] == CATALOG_PATH
        and manifest['request_count'] == REQUESTS
        and manifest['max_total_tokens'] == MAX_TOTAL_TOKENS,
        'Hetero rank-burst dataset metadata differs from the recipe',
    )
    require(sha256(source) == manifest['source']['local_sha256'], 'Original CSV SHA-256 mismatch')
    built = build_all_traces(source, catalog, manifest['scenario_definition']['seeds'])
    require(manifest['traces'] == [entry for entry, _, _ in built], 'Trace definitions differ from recipe')

    expected_paths = {CATALOG_PATH}
    lengths = set()
    for entry, rows, stats in built:
        expected_paths.update((entry['trace_path'], entry['statistics_path']))
        require(read_jsonl(safe_path(root, entry['trace_path'])) == rows,
                f"{entry['trace_path']} differs from recipe")
        require(json.loads(safe_path(root, entry['statistics_path']).read_text()) == stats,
                f"{entry['statistics_path']} differs from trace")
        lengths.update(row['input_len'] for row in rows)
    require(set(manifest['file_sha256']) == expected_paths, 'Incorrect artifact SHA-256 table')
    verify_assets(manifest, lengths, tokenizer)
    return dict(
        status='passed',
        errors=[],
        warnings=[],
        source_verified=True,
        trace_count=len(built),
        request_count_per_trace=REQUESTS,
        total_trace_records=REQUESTS * len(built),
        unique_azure_length_rows_per_trace=REQUESTS,
        prompt_lengths_checked=len(lengths),
        role_counts=built[0][2]['role_counts'],
        burst_mean_input_len={str(entry['seed']): stats['burst_mean_input_len'] for entry, _, stats in built},
        rolling_peaks={str(entry['seed']): stats['rolling_peaks'] for entry, _, stats in built},
        gpu_experiment_run=False,
        manifest_sha256=sha256(root / 'dataset_manifest.json'),
    )


def prepare(reference_dataset, output, *, tokenizer=None):
    reference_dataset, output = Path(reference_dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    reference_path = reference_dataset / 'dataset_manifest.json'
    reference = json.loads(reference_path.read_text())
    reference_audit = json.loads((reference_dataset / 'audit_report.json').read_text())
    reference_hash = sha256(reference_path)
    require(reference['version'] == VERSION and reference['prompt_recipe'] == PROMPT_RECIPE,
            'Incompatible reference dataset version/prompt recipe')
    require(
        reference_audit['status'] == 'passed'
        and reference_audit['source_verified'] is True
        and reference_audit['manifest_sha256'] == reference_hash,
        'Reference dataset audit is stale or failed',
    )
    manifest = {
        key: reference[key]
        for key in ('version', 'prompt_recipe', 'tokenizer', 'adapter_checks',
                    'catalog_seed', 'within_rank_alpha', 'source')
    }
    catalog = build_catalog(manifest['catalog_seed'])
    built = build_all_traces(Path(manifest['source']['path']), catalog, SEEDS)
    manifest.update(
        dataset_type=RECIPE,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        reference_dataset_manifest_sha256=reference_hash,
        scenario_definition=DEFINITION,
        catalog_path=CATALOG_PATH,
        max_total_tokens=MAX_TOTAL_TOKENS,
        request_count=REQUESTS,
        traces=[entry for entry, _, _ in built],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.hetero-rank-burst-', dir=output.parent) as temporary:
        staged = Path(temporary) / 'dataset'
        (staged / 'traces').mkdir(parents=True)
        (staged / 'statistics').mkdir()
        paths = [CATALOG_PATH]
        write_json(staged / CATALOG_PATH, catalog)
        for entry, rows, stats in built:
            write_jsonl(staged / entry['trace_path'], rows)
            write_json(staged / entry['statistics_path'], stats)
            paths.extend((entry['trace_path'], entry['statistics_path']))
        manifest['file_sha256'] = {path: sha256(staged / path) for path in paths}
        write_json(staged / 'dataset_manifest.json', manifest)
        report = audit(staged, tokenizer=tokenizer)
        require(report['status'] == 'passed', f"Hetero rank-burst audit failed: {report['errors']}")
        write_json(staged / 'audit_report.json', report)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return dict(report, output=str(output), traces=[entry['trace_path'] for entry, _, _ in built])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--source-dataset',
        type=Path,
        default=Path(__file__).parent / 'outputs/azure_llama2_v2_release1',
        help='Audited reference dataset providing source CSV and adapter/tokenizer metadata',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path(__file__).parent / 'outputs/azure_llama2_v2_hetero_rank_burst_200s',
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dataset, args.output), indent=2))


if __name__ == '__main__':
    main()
