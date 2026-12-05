"""Prepare a fixed 300-second burst trace with a recovery interval after each burst."""

import argparse
from datetime import datetime, timezone
from itertools import groupby
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from . import prepare_paired_bursts as reference_bursts
from .audit import audit, require, safe_path, verify_assets
from .common import VERSION, assign_labels, build_catalog, read_jsonl, sha256, write_json, write_jsonl


RECIPE = 'controlled_rank_burst_recovery_300s_v1'
SCENARIO = 'rank_burst_recovery_300s_fixed'
POPULARITY = 'production_reference'
CYCLES = 9
WARMUP = (12, 72)
BURST = (8, 80)
RECOVERY = (24, 64)
HEAVY_PER_BURST = 40
DURATION = WARMUP[0] + CYCLES * (BURST[0] + RECOVERY[0])
REQUESTS = WARMUP[1] + CYCLES * (BURST[1] + RECOVERY[1])
CATALOG_PATH = reference_bursts.CATALOG_PATH
DEFINITION = dict(cycles=CYCLES, warmup_seconds=WARMUP[0], warmup_requests=WARMUP[1],
    burst_seconds=BURST[0], burst_requests=BURST[1], recovery_seconds=RECOVERY[0],
    recovery_requests=RECOVERY[1], heavy_requests_per_burst=HEAVY_PER_BURST,
    adapter_popularity=POPULARITY, length_samples='First nine cycles from the original fixed timeline')


def build_trace(reference_phases, catalog, seed):
    phases = [(reference_phases[0], 'warmup', WARMUP)]
    for cycle in range(CYCLES):
        quiet, burst = reference_phases[2 * cycle + 1:2 * cycle + 3]
        require(sum(row['role'] == 'heavy' for row in burst) == HEAVY_PER_BURST,
                'Unexpected heavy request count in reference burst')
        phases.extend(((burst, 'burst', BURST), (quiet, 'recovery', RECOVERY)))

    labels = assign_labels(REQUESTS, catalog, POPULARITY, seed, 'w00')
    ranks = {adapter['adapter_id']: adapter['rank'] for adapter in catalog}
    require(set(labels) == set(ranks), 'Popularity quotas must exercise every adapter')
    high_rank = [aid for aid in labels if ranks[aid] == 128]
    low_rank = [aid for aid in labels if ranks[aid] != 128]
    heavy_count = CYCLES * HEAVY_PER_BURST
    light_count = CYCLES * (BURST[1] - HEAVY_PER_BURST)
    require(len(high_rank) >= heavy_count and len(low_rank) >= light_count,
            'Popularity quotas cannot fill the burst roles')
    remaining = high_rank[heavy_count:] + low_rank[light_count:]
    Random(f'{VERSION}/{RECIPE}/background/{seed}').shuffle(remaining)
    heavy_labels = iter(high_rank[:heavy_count])
    light_labels = iter(low_rank[:light_count])
    background_labels = iter(remaining)

    rows, segments = [], []
    start = 0
    for samples, kind, (width, count) in phases:
        require(len(samples) == count, f'Unexpected reference request count for {kind}')
        burst_id = samples[0]['burst_id']
        segments.append(dict(kind=kind, burst_id=burst_id, start_s=start, duration_s=width, requests=count))
        for index, sample in enumerate(samples):
            if kind != 'burst':
                role = 'warmup' if kind == 'warmup' else 'background'
                aid = next(background_labels)
            elif sample['role'] == 'heavy':
                role, aid = 'heavy', next(heavy_labels)
            else:
                role, aid = 'light', next(light_labels)
            rows.append(dict(sample, reference_req_id=sample['req_id'], req_id=len(rows),
                req_time=round(start + index * width / count, 6), phase=kind, role=role,
                adapter_id=aid, rank=ranks[aid]))
        start += width

    target_rps = REQUESTS / DURATION
    stem = f'w00_seed{seed}_{SCENARIO}_{target_rps:g}rps'
    entry = dict(window_id='w00', seed=seed, scenario=SCENARIO, target_rps=target_rps,
        duration_s=DURATION, requests=REQUESTS, phases=segments,
        trace_path=f'traces/{stem}.jsonl', statistics_path=f'statistics/{stem}.json')
    return entry, rows


def verify_dataset(root, manifest, catalog, source, tokenizer):
    require(manifest['scenario_definition'] == DEFINITION and manifest['catalog_path'] == CATALOG_PATH
            and manifest['request_count'] == REQUESTS
            and manifest['max_total_tokens'] == reference_bursts.MAX_TOTAL_TOKENS,
            'Burst recovery dataset metadata differs from the recipe')
    require(sha256(source) == manifest['source']['local_sha256'], 'Original CSV SHA-256 mismatch')
    seed = manifest['traces'][0]['seed']
    require(type(seed) is int, 'Invalid trace seed')
    phases = reference_bursts.build_requests(source, catalog, seed)
    entry, rows = build_trace(phases, catalog, seed)
    require(manifest['traces'] == [entry], 'Incorrect burst recovery trace definition')
    require(set(manifest['file_sha256']) == {CATALOG_PATH, entry['trace_path'], entry['statistics_path']},
            'Incorrect burst recovery artifact paths')
    require(read_jsonl(safe_path(root, entry['trace_path'])) == rows,
            'Burst recovery request timings, labels or source lengths differ from the recipe')
    stats = reference_bursts.statistics(rows, catalog)
    require(json.loads(safe_path(root, entry['statistics_path']).read_text()) == stats,
            'Burst recovery statistics differ from the trace')
    lengths = {row['input_len'] for row in rows}
    verify_assets(manifest, lengths, tokenizer)
    return dict(status='passed', errors=[], warnings=[], source_verified=True, trace_count=1,
        request_count_per_trace=REQUESTS, total_trace_records=REQUESTS,
        unique_azure_length_rows=len({row['source_csv_line'] for row in rows}),
        prompt_lengths_checked=len(lengths), role_counts=stats['role_counts'],
        rolling_peaks=stats['rolling_peaks'], gpu_experiment_run=False,
        manifest_sha256=sha256(root / 'dataset_manifest.json'))


def prepare(source_dataset, output, *, tokenizer=None):
    source_dataset, output = Path(source_dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    reference_path = source_dataset / 'dataset_manifest.json'
    reference = json.loads(reference_path.read_text())
    reference_hash = sha256(reference_path)
    reference_audit = json.loads((source_dataset / 'audit_report.json').read_text())
    require(reference['dataset_type'] == reference_bursts.RECIPE, 'Expected a paired burst dataset')
    require(reference_audit['status'] == 'passed' and reference_audit['source_verified'] is True
            and reference_audit['manifest_sha256'] == reference_hash, 'Reference audit is stale')
    fixed, = [entry for entry in reference['traces'] if entry['scenario'] == 'rank_burst_300s_fixed']
    trace_name = fixed['trace_path']
    trace_path = safe_path(source_dataset, trace_name)
    trace_hash = sha256(trace_path)
    require(trace_hash == reference['file_sha256'][trace_name], 'Reference trace checksum mismatch')
    phase_groups = groupby(read_jsonl(trace_path), key=lambda row: (row['phase'], row['burst_id']))
    phases = [list(group) for _, group in phase_groups]
    catalog = build_catalog(reference['catalog_seed'])
    entry, rows = build_trace(phases, catalog, fixed['seed'])
    manifest = {key: reference[key] for key in ('version', 'prompt_recipe', 'tokenizer', 'adapter_checks',
                                                'catalog_seed', 'within_rank_alpha', 'source', 'max_total_tokens')}
    manifest.update(dataset_type=RECIPE, created_at_utc=datetime.now(timezone.utc).isoformat(),
        reference_dataset_manifest_sha256=reference_hash, source_trace_sha256=trace_hash,
        scenario_definition=DEFINITION, catalog_path=CATALOG_PATH, request_count=REQUESTS, traces=[entry])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.burst-recovery-', dir=output.parent) as temporary:
        staged = Path(temporary) / 'dataset'
        (staged / 'traces').mkdir(parents=True)
        (staged / 'statistics').mkdir()
        write_json(staged / CATALOG_PATH, catalog)
        write_jsonl(staged / entry['trace_path'], rows)
        write_json(staged / entry['statistics_path'], reference_bursts.statistics(rows, catalog))
        paths = (CATALOG_PATH, entry['trace_path'], entry['statistics_path'])
        manifest['file_sha256'] = {path: sha256(staged / path) for path in paths}
        write_json(staged / 'dataset_manifest.json', manifest)
        report = audit(staged, tokenizer=tokenizer)
        require(report['status'] == 'passed', f"Burst recovery audit failed: {report['errors']}")
        write_json(staged / 'audit_report.json', report)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return dict(report, output=str(output), trace=entry['trace_path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dataset', type=Path, required=True, help='Audited paired burst dataset')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dataset, args.output), indent=2))


if __name__ == '__main__':
    main()
