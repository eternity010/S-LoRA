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
from benchmarks.workload_v2.audit import audit, verify_source
from benchmarks.workload_v2.common import (PROMPT_RECIPE, RANKS, SCENARIOS, allocate, assign_labels,
    build_catalog, read_jsonl, render_prompt, sha256, trace_statistics, write_json, write_jsonl)
from benchmarks.workload_v2.generate import extract_windows, generate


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
