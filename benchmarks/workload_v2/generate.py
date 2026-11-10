"""Extract consecutive source requests and build versioned rank/popularity scenarios."""

import argparse
import csv
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .common import (PROMPT_RECIPE, RANKS, SCENARIOS, VERSION, assign_labels, build_catalog,
                     numeric_summary, render_prompt, sha256, trace_statistics, write_json, write_jsonl)


def elapsed_us(timestamp, origin):
    delta = timestamp - origin
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


def parse_timestamp(value):
    timestamp = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    if timestamp.tzinfo is None:
        raise ValueError('Source timestamps must include a timezone')
    return timestamp


def extract_windows(source, offsets, count, max_total, max_window_seconds):
    offsets_us = [round(value * 1000000) for value in offsets]
    windows, current, previous = [], None, None
    with Path(source).open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'TIMESTAMP', 'ContextTokens', 'GeneratedTokens'} <= set(reader.fieldnames or []):
            raise ValueError('Source CSV is missing required Azure LLM columns')
        origin = None
        for raw in reader:
            timestamp = parse_timestamp(raw['TIMESTAMP'])
            origin = origin or timestamp
            offset = elapsed_us(timestamp, origin)
            if previous is not None and offset < previous:
                raise ValueError(f'Unsorted source timestamp at CSV line {reader.line_num}')
            previous = offset
            index = len(windows)
            if index == len(offsets_us):
                break
            start = offsets_us[index]
            if offset < start:
                continue
            if offset - start >= max_window_seconds * 1000000:
                raise ValueError(f'Not enough valid requests within window at {offsets[index]}s')
            if current is None:
                current = dict(window_id=f'w{index:02d}', offset_s=offsets[index], start_us=start,
                               source_origin=origin.isoformat(), rows=[], rejected=Counter(),
                               before_input=[], before_output=[])
            context, generated = int(raw['ContextTokens']), int(raw['GeneratedTokens'])
            current['before_input'].append(context)
            current['before_output'].append(generated)
            reason = ('nonpositive_length' if context < 1 or generated < 1 else
                      'total_tokens_exceed_limit' if context + generated > max_total else None)
            if reason:
                current['rejected'][reason] += 1
                continue
            current['rows'].append(dict(req_id=len(current['rows']), source_csv_line=reader.line_num,
                source_timestamp=raw['TIMESTAMP'], source_elapsed_us=offset,
                source_context_tokens=context, input_len=context, output_len=generated,
                prompt_recipe=PROMPT_RECIPE))
            if len(current['rows']) == count:
                current['end_us_exclusive'] = offset + 1
                current['last_source_csv_line'] = reader.line_num
                if index + 1 < len(offsets_us) and offset >= offsets_us[index + 1]:
                    raise ValueError('Source fragments overlap; increase the offsets')
                current['source_span_us'] = offset + 1 - start
                current['filter_statistics'] = dict(
                    scanned=len(current['before_input']), accepted=count,
                    rejected=dict(current['rejected']),
                    discarded_fraction=1 - count / len(current['before_input']),
                    before_input=numeric_summary(current.pop('before_input')),
                    before_output=numeric_summary(current.pop('before_output')),
                    after_input=numeric_summary([r['input_len'] for r in current['rows']]),
                    after_output=numeric_summary([r['output_len'] for r in current['rows']]))
                current.pop('rejected')
                windows.append(current)
                print(f'Extracted {current["window_id"]}: {count} requests, offset={offsets[index]}s, '
                      f'source span={current["source_span_us"] / 1e6:.3f}s', flush=True)
                current = None
                if len(windows) == len(offsets_us):
                    break
    if len(windows) != len(offsets):
        raise ValueError('Source CSV ended before all requested fragments were extracted')
    return windows


def validate_arguments(args):
    if args.requests < 1 or args.max_total_tokens < 2:
        raise ValueError('Positive request count and total token limit >= 2 required')
    if (not args.offsets or any(not math.isfinite(x) or x < 0 for x in args.offsets)
            or args.offsets != sorted(set(args.offsets))):
        raise ValueError('Offsets must be distinct, ascending and nonnegative')
    if (not args.rates or len(set(args.rates)) != len(args.rates)
            or any(not math.isfinite(x) or x <= 0 for x in args.rates)):
        raise ValueError('Rates must be distinct, finite and positive')
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Seeds must be distinct')
    if not math.isfinite(args.max_window_seconds) or args.max_window_seconds <= 0:
        raise ValueError('max-window-seconds must be positive and finite')
    if Path(args.output).exists():
        raise FileExistsError(f'Refusing to overwrite dataset directory: {args.output}')


def generate(args, tokenizer=None, adapter_checks=None):
    validate_arguments(args)
    from transformers import AutoTokenizer

    source, model, output = Path(args.source_csv).resolve(), Path(args.tokenizer).resolve(), Path(args.output)
    if adapter_checks is None:
        from ..rank_profile.check_adapter import inspect_adapter
        adapter_checks = [inspect_adapter(Path(args.adapter_root) / f'rank{rank}', model,
                                         'meta-llama/Llama-2-7b-hf', rank) for rank in RANKS]
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(str(model), local_files_only=True, use_fast=True)
    print('Hashing original CSV (read-only)...', flush=True)
    source_signature = (source.stat().st_size, source.stat().st_mtime_ns)
    source_digest = sha256(source)
    windows = extract_windows(source, args.offsets, args.requests, args.max_total_tokens, args.max_window_seconds)
    if (source.stat().st_size, source.stat().st_mtime_ns) != source_signature:
        raise ValueError('Source CSV changed during generation')
    lengths = sorted({row['input_len'] for window in windows for row in window['rows']})
    for length in lengths:
        if len(tokenizer.encode(render_prompt(length))) != length:
            raise ValueError(f'Tokenizer does not match {PROMPT_RECIPE} at length {length}')
    catalog = build_catalog(args.catalog_seed)
    output.mkdir(parents=True, exist_ok=False)
    for directory in ('base_windows', 'traces', 'statistics'):
        (output / directory).mkdir()
    files = {}

    def remember(path):
        files[str(Path(path).relative_to(output))] = sha256(path)

    catalog_path = output / 'adapter_catalog.json'
    write_json(catalog_path, catalog)
    remember(catalog_path)
    entries, base_entries, index_rows = [], [], []
    for window in windows:
        base_path = output / 'base_windows' / f'{window["window_id"]}.jsonl'
        write_jsonl(base_path, window['rows'])
        remember(base_path)
        base_entries.append(dict({k: v for k, v in window.items() if k != 'rows'}, path=str(base_path.relative_to(output))))
        for seed in args.seeds:
            for scenario in SCENARIOS:
                labels = assign_labels(args.requests, catalog, scenario, seed, window['window_id'])
                for rate in args.rates:
                    duration = args.requests / rate
                    stem = f'{window["window_id"]}_seed{seed}_{scenario}_{rate:g}rps'
                    rows = [dict(row, req_time=(row['source_elapsed_us'] - window['start_us']) /
                                 window['source_span_us'] * duration, adapter_id=aid,
                                 rank=catalog[aid]['rank']) for row, aid in zip(window['rows'], labels)]
                    trace_path = output / 'traces' / f'{stem}.jsonl'
                    stats_path = output / 'statistics' / f'{stem}.json'
                    stats = trace_statistics(rows, catalog, duration)
                    write_jsonl(trace_path, rows)
                    write_json(stats_path, stats)
                    remember(trace_path)
                    remember(stats_path)
                    entries.append(dict(window_id=window['window_id'], seed=seed, scenario=scenario,
                        target_rps=rate, duration_s=duration, requests=args.requests,
                        time_scale=duration / (window['source_span_us'] / 1e6),
                        trace_path=str(trace_path.relative_to(output)), statistics_path=str(stats_path.relative_to(output))))
                    index_rows.append(dict(trace=trace_path.name, window=window['window_id'], seed=seed,
                        scenario=scenario, rps=rate, duration_s=duration, requests=args.requests,
                        rank16=stats['rank']['16']['requests'], rank64=stats['rank']['64']['requests'],
                        rank128=stats['rank']['128']['requests'], active_adapters=stats['active_adapters'],
                        top1_share=stats['top1_share'], adjacent_same_adapter=stats['adjacent_same_adapter'],
                        iat_cv=stats['interarrival_s']['cv']))
        print(f'Built all variants of {window["window_id"]}', flush=True)
    index_path = output / 'dataset_index.csv'
    with index_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    remember(index_path)
    tokenizer_files = [model / name for name in ('tokenizer.json', 'tokenizer.model',
                        'tokenizer_config.json', 'special_tokens_map.json', 'config.json') if (model / name).is_file()]
    manifest = dict(version=VERSION, created_at_utc=datetime.now(timezone.utc).isoformat(),
        source=dict(path=str(source), bytes=source.stat().st_size, local_sha256=source_digest,
                    url='https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md',
                    description='Azure LLM 2024 conversation trace; source CSV not copied or modified'),
        extraction='First N valid consecutive requests after each offset; no per-second sampling',
        source_window_end_rule='Last selected CSV row inclusive; exposure end timestamp plus one microsecond',
        request_count=args.requests, max_total_tokens=args.max_total_tokens,
        rates=args.rates, seeds=args.seeds, catalog_seed=args.catalog_seed,
        within_rank_alpha=1.0, label_model='Largest-remainder quotas followed by seeded global shuffle',
        rank_weights=SCENARIOS,
        rank_reference=dict(url='https://arxiv.org/html/2511.22880v1#S5.SS5', figure=15,
                            published_request_percent={8: 7.8, 16: 7.1, 32: 3.2, 64: 46.7, 128: 35.1},
                            note='Three-rank renormalized scenario, not a reproduction of the production trace'),
        prompt_recipe=PROMPT_RECIPE, tokenizer=dict(path=str(model), class_name=type(tokenizer).__name__,
                    file_sha256={path.name: sha256(path) for path in tokenizer_files}),
        adapter_checks=adapter_checks, catalog_path='adapter_catalog.json', windows=base_entries,
        traces=entries, file_sha256=files,
        generator_source_sha256={path.name: sha256(path) for path in Path(__file__).parent.glob('*.py')},
        python_version=platform.python_version(),
        limitations=['Constructed LoRA identities/ranks, not original Azure tenant labels',
                     '100 logical adapters backed by 3 weight templates',
                     'Independent shuffled labels do not recover real tenant temporal correlation',
                     'Length filtering changes the original population; see per-window filter statistics',
                     'No GPU experiment or routing performance conclusion is part of this dataset'])
    write_json(output / 'dataset_manifest.json', manifest)
    print(f'Saved {len(entries)} traces to {output}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-csv', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--adapter-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=1440)
    parser.add_argument('--offsets', type=float, nargs='+', default=[0, 3600, 86400])
    parser.add_argument('--rates', type=float, nargs='+', default=[6, 8, 10])
    parser.add_argument('--seeds', type=int, nargs='+', default=[2027, 2028, 2029])
    parser.add_argument('--catalog-seed', type=int, default=2027)
    parser.add_argument('--max-total-tokens', type=int, default=2048)
    parser.add_argument('--max-window-seconds', type=float, default=900)
    args = parser.parse_args()
    generate(args)


if __name__ == '__main__':
    main()
