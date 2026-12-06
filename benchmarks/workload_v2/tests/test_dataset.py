"""CPU-only tests for extraction, allocation, provenance and replay recipes."""

import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.trace import load_jsonl_trace_requests
from benchmarks.workload_v2 import prepare_burst_recovery, prepare_hetero_rank_burst, prepare_paired_bursts
from benchmarks.workload_v2.audit import audit, verify_source
from benchmarks.workload_v2.common import (PROMPT_RECIPE, RANKS, SCENARIOS, VERSION, allocate, assign_labels,
    build_catalog, read_jsonl, render_prompt, sha256, trace_statistics, write_json, write_jsonl)
from benchmarks.workload_v2.generate import extract_windows, generate
from benchmarks.workload_v2.prepare_rank_burst import prepare as prepare_rank_burst


class Tokenizer:
    def encode(self, text):
        if not text:
            return [1]
        if text == 'a':
            return [1, 2]
        return [1, 3] + [2] * text.count(' a')


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / 'source.csv'
    origin = datetime(2024, 5, 12, tzinfo=timezone.utc)
    with source.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['TIMESTAMP', 'ContextTokens', 'GeneratedTokens'])
        writer.writeheader()
        for i in range(720):
            writer.writerow(dict(TIMESTAMP=(origin + timedelta(seconds=i // 4,
                microseconds=(i % 4) * 100000)).isoformat(),
                ContextTokens=100 if i % 11 == 0 else 3 + i % 20, GeneratedTokens=1 + i % 7))
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (model / 'tokenizer.json').write_text('{}')
    checks = []
    for rank in RANKS:
        adapter = tmp_path / f'rank{rank}'
        adapter.mkdir()
        (adapter / 'adapter_config.json').write_text(json.dumps(dict(r=rank)))
        (adapter / 'adapter_model.bin').write_bytes(f'test-fixture-{rank}'.encode())
        checks.append(dict(rank=rank, adapter_dir=str(adapter),
            config_sha256=sha256(adapter / 'adapter_config.json'),
            weight_sha256={'adapter_model.bin': sha256(adapter / 'adapter_model.bin')}))
    args = SimpleNamespace(source_csv=source, tokenizer=model, adapter_root=tmp_path,
        output=tmp_path / 'dataset', requests=60, offsets=[0, 60, 120], rates=[6, 8, 10],
        seeds=[2027, 2028], catalog_seed=2027, max_total_tokens=64, max_window_seconds=30)
    return args, checks


@pytest.fixture
def dataset(inputs):
    args, checks = inputs
    manifest = generate(args, Tokenizer(), checks)
    return args, manifest


@pytest.mark.parametrize('total,weights,expected', [
    (1440, (8, 2, 1), [1047, 262, 131]), (1440, (1, 1, 1), [480, 480, 480]),
    (1440, (71, 467, 351), [115, 756, 569]), (2, (1, 1, 1), [1, 1, 0]),
    (0, (1, 1), [0, 0]), (3, (0, 1), [0, 3])])
def test_largest_remainder_exact_quotas(total, weights, expected):
    assert allocate(total, weights) == expected


@pytest.mark.parametrize('total,weights', [(-1, [1]), (3, []), (3, [0, 0]),
                                          (3, [float('nan')]), (3, [-1, 2]), (3, [float('inf')])])
def test_invalid_quotas(total, weights):
    with pytest.raises(ValueError):
        allocate(total, weights)


def test_catalog_and_seeded_labels_keep_counts_not_fixed_gaps():
    catalog = build_catalog(2027)
    assert Counter(row['rank'] for row in catalog) == {16: 34, 64: 33, 128: 33}
    assert catalog == build_catalog(2027) and catalog != build_catalog(2028)
    for scenario in SCENARIOS:
        a = assign_labels(1440, catalog, scenario, 2027, 'w00')
        b = assign_labels(1440, catalog, scenario, 2028, 'w00')
        assert a == assign_labels(1440, catalog, scenario, 2027, 'w00')
        assert a != b and Counter(a) == Counter(b)
        assert Counter(catalog[aid]['rank'] for aid in a) == dict(zip(RANKS, allocate(1440, SCENARIOS[scenario])))
        hottest = Counter(a).most_common(1)[0][0]
        indices = [i for i, aid in enumerate(a) if aid == hottest]
        assert len({b - a for a, b in zip(indices, indices[1:])}) > 1


@pytest.mark.parametrize('length', [1, 2, 3, 4, 7, 256, 1024, 2047])
def test_prompt_recipe_has_exact_target_length(length):
    assert len(Tokenizer().encode(render_prompt(length))) == length


def test_full_dataset_audit_and_cross_variant_invariants(dataset):
    args, manifest = dataset
    report = audit(args.output, tokenizer=Tokenizer())
    assert report['status'] == 'passed', report
    assert report['trace_count'] == 54 and report['total_trace_records'] == 3240
    assert report['source_verified'] and not report['gpu_experiment_run']
    entries = [e for e in manifest['traces'] if e['window_id'] == 'w00' and e['seed'] == 2027
               and e['scenario'] == 'production_reference']
    files = [read_jsonl(args.output / e['trace_path']) for e in entries]
    assert files[0] != files[1]
    assert [{k: v for k, v in r.items() if k != 'req_time'} for r in files[0]] == [
        {k: v for k, v in r.items() if k != 'req_time'} for r in files[1]]
    assert manifest['windows'][0]['filter_statistics']['discarded_fraction'] > 0


def test_same_timestamp_cut_is_bounded_by_source_row(inputs):
    args, _ = inputs
    start = '2024-05-12T00:00:00+00:00'
    with args.source_csv.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['TIMESTAMP', 'ContextTokens', 'GeneratedTokens'])
        for _ in range(4):
            writer.writerow([start, 4, 2])
    windows = extract_windows(args.source_csv, [0], 3, 64, 30)
    assert [r['source_csv_line'] for r in windows[0]['rows']] == [2, 3, 4]
    verify_source(args.source_csv, dict(source=dict(local_sha256=sha256(args.source_csv)),
        windows=windows, max_total_tokens=64), {'w00': windows[0]['rows']})


@pytest.mark.parametrize('damage', ['missing_window', 'overlap', 'unsorted'])
def test_source_selection_errors_are_not_silent(inputs, damage):
    args, _ = inputs
    offsets = [10000] if damage == 'missing_window' else [0, 1]
    if damage == 'unsorted':
        with args.source_csv.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        rows[1], rows[20] = rows[20], rows[1]
        with args.source_csv.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        offsets = [0]
    with pytest.raises(ValueError):
        extract_windows(args.source_csv, offsets, 60, 64, 30)


def test_existing_dataset_is_never_overwritten(dataset, inputs):
    args, _ = dataset
    original = (args.output / 'dataset_manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        generate(args, Tokenizer(), inputs[1])
    assert (args.output / 'dataset_manifest.json').read_bytes() == original


@pytest.fixture
def rank_burst_dataset(inputs, tmp_path):
    args, checks = inputs
    args.offsets, args.rates, args.seeds, args.requests = [0], [6], [2027], 30
    origin = datetime(2024, 5, 12, tzinfo=timezone.utc)
    with args.source_csv.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['TIMESTAMP', 'ContextTokens', 'GeneratedTokens'])
        for i in range(12_800):
            length = (16, 256 + i % 513, 2048 + i % 1000, 1256 + i % 513)[i % 4]
            writer.writerow([(origin + timedelta(milliseconds=100 * i)).isoformat(), length, 1 + (i // 4) % 96])
    generate(args, Tokenizer(), checks)
    write_json(args.output / 'audit_report.json', audit(args.output, tokenizer=Tokenizer()))

    output = tmp_path / 'rank-burst'
    report = prepare_rank_burst(args.output, output, tokenizer=Tokenizer())
    return args.output, output, report


def test_rank_burst_audits_source_pairs_and_first_use_probes(rank_burst_dataset):
    source, output, report = rank_burst_dataset
    assert report['status'] == 'passed'
    assert audit(output, tokenizer=Tokenizer())['manifest_sha256'] == report['manifest_sha256']
    path = output / report['trace']
    rows = read_jsonl(path)
    assert len(rows) == 900 and len({row['source_csv_line'] for row in rows}) == 900
    assert len({row['adapter_id'] for row in rows}) == 100
    assert report['role_counts']['heavy'] == 240 and report['role_counts']['probe'] == 48
    seen = set()
    for row in rows:
        if row['role'] == 'probe':
            assert row['adapter_id'] not in seen
            assert row['rank'] in (16, 64) and row['input_len'] <= 768
        if row['role'] == 'heavy':
            assert row['rank'] == 128 and 2048 <= row['input_len'] <= 3500
        seen.add(row['adapter_id'])
    with pytest.raises(FileExistsError):
        prepare_rank_burst(source, output, tokenizer=Tokenizer())

    rows[0]['output_len'] += 1
    write_jsonl(path, rows)
    manifest_path = output / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['file_sha256'][report['trace']] = sha256(path)
    write_json(manifest_path, manifest)
    assert audit(output, tokenizer=Tokenizer())['status'] == 'failed'


def test_rank_burst_pair_merge_preserves_requests_and_extends_peak(rank_burst_dataset, tmp_path):
    _, source, source_report = rank_burst_dataset
    output = tmp_path / 'rank-burst-8s'
    original_path = source / source_report['trace']
    original = read_jsonl(original_path)
    report = prepare_rank_burst(source, output, merge_burst_pairs=True, tokenizer=Tokenizer())
    path = output / report['trace']
    rows = read_jsonl(path)
    manifest_path = output / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['source_trace_sha256'] == sha256(original_path)
    assert manifest['traces'][0]['duration_s'] == 150
    assert manifest['traces'][0]['target_rps'] == 6
    assert report['first_use_probes'] == 48
    assert rows[:36] == original[:36]
    assert len(rows) == len(original) == 900
    assert [row['req_time'] for row in rows] == sorted(row['req_time'] for row in rows)
    assert Counter(int(row['req_time']) for row in rows) == dict(enumerate([6] * 6 + ([4] * 16 + [10] * 8) * 6))
    assert Counter(row['burst_id'] for row in rows[36:]) == {i: 144 for i in range(6)}

    by_id = {row['req_id']: row for row in original}
    seen = set()
    for row in rows:
        before = by_id.pop(row['req_id'])
        assert row == dict(before, req_time=row['req_time'], burst_id=row['burst_id'])
        if row['burst_id'] is not None:
            assert row['burst_id'] == before['burst_id'] // 2
        if row['role'] == 'probe':
            assert row['adapter_id'] not in seen
        seen.add(row['adapter_id'])
    assert not by_id
    assert audit(output, tokenizer=Tokenizer())['status'] == 'passed'

    rows[36]['req_time'] += 0.01
    write_jsonl(path, rows)
    manifest['file_sha256'][report['trace']] = sha256(path)
    write_json(manifest_path, manifest)
    assert audit(output, tokenizer=Tokenizer())['status'] == 'failed'


@pytest.mark.parametrize('variant, replacement_range', [
    ('all_long', (2048, 3500)), ('extend_short', (1256, 1768)),
])
def test_rank_burst_replacement_preserves_schedule_and_output_lengths(
        rank_burst_dataset, tmp_path, variant, replacement_range):
    _, source, _ = rank_burst_dataset
    mixed = tmp_path / 'rank-burst-8s'
    mixed_report = prepare_rank_burst(source, mixed, merge_burst_pairs=True, tokenizer=Tokenizer())
    output = tmp_path / variant
    report = prepare_rank_burst(mixed, output, tokenizer=Tokenizer(), **{variant: True})
    original = read_jsonl(mixed / mixed_report['trace'])
    path = output / report['trace']
    rows = read_jsonl(path)
    assert report['status'] == 'passed' and report['first_use_probes'] == 48
    assert len(rows) == len(original) == 900
    assert len({row['source_csv_line'] for row in rows}) == len(rows)
    keys = ('req_id', 'req_time', 'burst_id', 'role', 'rank', 'adapter_id', 'output_len', 'prompt_recipe')
    for before, after in zip(original, rows):
        assert all(before[key] == after[key] for key in keys)
        if before['input_len'] >= 2048:
            assert before == after
        else:
            assert replacement_range[0] <= after['input_len'] <= replacement_range[1]

    rows[0]['output_len'] += 1
    write_jsonl(path, rows)
    manifest_path = output / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['file_sha256'][report['trace']] = sha256(path)
    write_json(manifest_path, manifest)
    assert audit(output, tokenizer=Tokenizer())['status'] == 'failed'


def test_paired_burst_timelines_change_only_arrival_times(rank_burst_dataset, tmp_path, monkeypatch):
    _, source, _ = rank_burst_dataset
    mixed = tmp_path / 'rank-burst-8s'
    prepare_rank_burst(source, mixed, merge_burst_pairs=True, tokenizer=Tokenizer())
    reference = tmp_path / 'extended-short'
    prepare_rank_burst(mixed, reference, extend_short=True, tokenizer=Tokenizer())
    monkeypatch.setattr(prepare_paired_bursts, 'CLOCK_OFFSET_S', 0)
    monkeypatch.setitem(prepare_paired_bursts.DEFINITION, 'azure_clock_offset_s', 0)
    output = tmp_path / 'paired-bursts'
    report = prepare_paired_bursts.prepare(reference, output, tokenizer=Tokenizer())
    fixed_path, irregular_path = (output / path for path in report['traces'])
    fixed, irregular = read_jsonl(fixed_path), read_jsonl(irregular_path)
    assert report['status'] == 'passed' and len(fixed) == len(irregular) == 1800
    assert len({row['source_csv_line'] for row in fixed}) == 1800
    assert sum(row['role'] == 'probe' for row in fixed) == 48
    assert [r['req_id'] for r in fixed] == list(range(1800))
    assert all(a == dict(b, req_time=a['req_time']) for a, b in zip(fixed, irregular))
    assert fixed[:72] == irregular[:72] and fixed[72:] != irregular[72:]
    assert all(0 <= row['req_time'] < 300 for row in irregular)
    assert Counter(int(row['req_time']) for row in fixed) == dict(enumerate([6] * 12 + ([4] * 16 + [10] * 8) * 12))
    assert audit(output, tokenizer=Tokenizer())['status'] == 'passed'

    irregular[73]['output_len'] += 1
    write_jsonl(irregular_path, irregular)
    manifest_path = output / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['file_sha256'][report['traces'][1]] = sha256(irregular_path)
    write_json(manifest_path, manifest)
    assert audit(output, tokenizer=Tokenizer())['status'] == 'failed'


def test_burst_recovery_reuses_lengths_and_release1_popularity(rank_burst_dataset, tmp_path, monkeypatch):
    _, source, _ = rank_burst_dataset
    mixed, extended = tmp_path / 'mixed', tmp_path / 'extended'
    prepare_rank_burst(source, mixed, merge_burst_pairs=True, tokenizer=Tokenizer())
    prepare_rank_burst(mixed, extended, extend_short=True, tokenizer=Tokenizer())
    monkeypatch.setattr(prepare_paired_bursts, 'CLOCK_OFFSET_S', 0)
    monkeypatch.setitem(prepare_paired_bursts.DEFINITION, 'azure_clock_offset_s', 0)
    parent, output = tmp_path / 'paired', tmp_path / 'recovery'
    paired = prepare_paired_bursts.prepare(extended, parent, tokenizer=Tokenizer())
    report = prepare_burst_recovery.prepare(parent, output, tokenizer=Tokenizer())
    path = output / report['trace']
    rows, original = read_jsonl(path), read_jsonl(parent / paired['traces'][0])
    manifest_path = output / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    entry, = manifest['traces']
    assert report['source_verified'] and report['unique_azure_length_rows'] == 1368
    assert (entry['duration_s'], entry['target_rps'], len(rows)) == (300, 4.56, 1368)
    assert [row['req_id'] for row in rows] == list(range(1368))
    assert sorted(row['reference_req_id'] for row in rows) == list(range(1368))
    assert [phase['kind'] for phase in entry['phases']] == ['warmup'] + ['burst', 'recovery'] * 9
    assert entry['phases'][-1] == dict(kind='recovery', burst_id=8, start_s=276, duration_s=24, requests=64)
    for row in rows:
        before = original[row['reference_req_id']]
        assert all(row[key] == before[key] for key in ('input_len', 'output_len', 'source_csv_line'))
        if row['phase'] == 'burst':
            assert (row['rank'] == 128) == (row['role'] == 'heavy')
    assert report['role_counts']['heavy'] == 360
    counts = Counter(row['adapter_id'] for row in rows)
    expected = assign_labels(1368, build_catalog(manifest['catalog_seed']), 'production_reference', 2027, 'w00')
    assert counts == Counter(expected) and len(counts) == 100
    assert audit(output, tokenizer=Tokenizer())['status'] == 'passed'

    rows[72]['req_time'] += .025
    write_jsonl(path, rows)
    manifest['file_sha256'][report['trace']] = sha256(path)
    write_json(manifest_path, manifest)
    assert audit(output, tokenizer=Tokenizer())['status'] == 'failed'


def test_hetero_rank_burst_enforces_anti_confounder_and_audit(inputs, tmp_path):
    args, checks = inputs
    source = tmp_path / 'hetero_source.csv'
    origin = datetime(2024, 5, 12, tzinfo=timezone.utc)
    with source.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['TIMESTAMP', 'ContextTokens', 'GeneratedTokens'])
        writer.writeheader()
        for i in range(1800):
            ts = (origin + timedelta(milliseconds=i * 100)).isoformat()
            if i < 400:
                writer.writerow(dict(TIMESTAMP=ts, ContextTokens=950 + (i % 350), GeneratedTokens=130 + (i % 120)))
            elif i < 900:
                writer.writerow(dict(TIMESTAMP=ts, ContextTokens=1280 + (i % 420), GeneratedTokens=10 + (i % 20)))
            else:
                writer.writerow(dict(TIMESTAMP=ts, ContextTokens=320 + (i % 380), GeneratedTokens=10 + (i % 35)))

    ref_dir = tmp_path / 'ref'
    ref_dir.mkdir()
    catalog = build_catalog(2027)
    write_json(ref_dir / 'adapter_catalog.json', catalog)
    ref_manifest = dict(
        version=VERSION,
        prompt_recipe=PROMPT_RECIPE,
        within_rank_alpha=1.0,
        catalog_seed=2027,
        catalog_path='adapter_catalog.json',
        tokenizer=dict(path=str(args.tokenizer), file_sha256={
            'config.json': sha256(args.tokenizer / 'config.json'),
            'tokenizer.json': sha256(args.tokenizer / 'tokenizer.json'),
        }),
        adapter_checks=checks,
        source=dict(path=str(source), local_sha256=sha256(source)),
        file_sha256={'adapter_catalog.json': sha256(ref_dir / 'adapter_catalog.json')},
    )
    write_json(ref_dir / 'dataset_manifest.json', ref_manifest)
    write_json(ref_dir / 'audit_report.json', dict(
        status='passed', errors=[], warnings=[], source_verified=True,
        manifest_sha256=sha256(ref_dir / 'dataset_manifest.json'),
    ))

    output = tmp_path / 'hetero_out'
    report = prepare_hetero_rank_burst.prepare(ref_dir, output, tokenizer=Tokenizer())
    assert report['status'] == 'passed' and report['trace_count'] == 3
    for seed_key, means in report['burst_mean_input_len'].items():
        assert means['specialist_r128'] < means['extraction_r16']
    trace_rel = report['traces'][0]
    rows = read_jsonl(output / trace_rel)
    assert len(rows) == 1000
    assert {r['adapter_id'] for r in rows} == set(range(100))
    assert len({r['source_csv_line'] for r in rows}) == 1000

    # Tampering a length fails audit even if file_sha256 is recomputed
    rows[50]['output_len'] += 1
    write_jsonl(output / trace_rel, rows)
    manifest_path = output / 'dataset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['file_sha256'][trace_rel] = sha256(output / trace_rel)
    write_json(manifest_path, manifest)
    assert audit(output, tokenizer=Tokenizer())['status'] == 'failed'


@pytest.mark.parametrize('damage', ['checksum', 'source', 'label', 'time', 'length', 'catalog',
                                   'statistics', 'unsafe_path', 'variants', 'source_gap', 'recipe'])
def test_corruption_cannot_pass_even_if_artifact_hash_is_updated(dataset, damage):
    args, manifest = dataset
    entry = manifest['traces'][0]
    changed = None
    if damage in ('checksum', 'label', 'time', 'length', 'recipe'):
        changed = entry['trace_path']
        rows = read_jsonl(args.output / changed)
        if damage in ('checksum', 'label'):
            rows[0]['adapter_id'] = (rows[0]['adapter_id'] + 1) % 100
        elif damage == 'time':
            rows[0]['req_time'] += .01
        elif damage == 'length':
            rows[0]['input_len'] += 1
        else:
            rows[0]['prompt_recipe'] = 'unknown'
        write_jsonl(args.output / changed, rows)
    elif damage == 'source':
        with args.source_csv.open('a') as handle:
            handle.write('2024-05-13T00:00:00+00:00,4,2\n')
    elif damage == 'catalog':
        changed = manifest['catalog_path']
        catalog = json.loads((args.output / changed).read_text())
        catalog[0]['rank'] = 128
        write_json(args.output / changed, catalog)
    elif damage == 'statistics':
        changed = entry['statistics_path']
        stats = json.loads((args.output / changed).read_text())
        stats['top1_share'] = 1
        write_json(args.output / changed, stats)
    elif damage == 'unsafe_path':
        manifest['file_sha256']['../outside'] = '0' * 64
    elif damage == 'variants':
        manifest['traces'].pop()
    else:
        changed = manifest['windows'][0]['path']
        rows = read_jsonl(args.output / changed)
        rows[0]['source_csv_line'] += 1
        write_jsonl(args.output / changed, rows)
    if changed and damage != 'checksum':
        manifest['file_sha256'][changed] = sha256(args.output / changed)
    write_json(args.output / 'dataset_manifest.json', manifest)
    assert audit(args.output, tokenizer=Tokenizer())['status'] == 'failed'


def test_relocated_identical_source_is_accepted(dataset, tmp_path):
    args, _ = dataset
    relocated = tmp_path / 'relocated.csv'
    relocated.write_bytes(args.source_csv.read_bytes())
    assert audit(args.output, source_override=relocated, tokenizer=Tokenizer())['status'] == 'passed'


def test_trace_loader_uses_recipe_but_keeps_legacy_behavior(dataset):
    args, manifest = dataset
    trace = args.output / manifest['traces'][0]['trace_path']
    catalog = build_catalog(2027)
    adapters = [('model', f'{row["template"]}-{row["alias_index"]}') for row in catalog]
    loaded = load_jsonl_trace_requests(trace, 'model', adapters)
    assert all(len(Tokenizer().encode(r.prompt)) == r.prompt_len for r in loaded)
    assert loaded[0].prompt == render_prompt(loaded[0].prompt_len)
    rows = read_jsonl(trace)
    for row in rows:
        row.pop('prompt_recipe')
    legacy = args.output / 'legacy-test.jsonl'
    write_jsonl(legacy, rows)
    assert load_jsonl_trace_requests(legacy, 'model', adapters)[0].prompt == 'Hello ' * rows[0]['input_len']
    rows[0]['prompt_recipe'] = 'unsupported'
    write_jsonl(legacy, rows)
    with pytest.raises(ValueError, match='unsupported prompt_recipe'):
        load_jsonl_trace_requests(legacy, 'model', adapters)


def test_cli_invalid_dataset_is_nonzero_and_saves_report(tmp_path):
    root = Path(__file__).resolve().parents[3]
    report = tmp_path / 'report.json'
    result = subprocess.run([sys.executable, '-m', 'benchmarks.workload_v2.audit',
        str(tmp_path / 'absent'), '--report', str(report)], cwd=root, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1
    assert json.loads(report.read_text())['status'] == 'failed'
