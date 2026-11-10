"""Versioned workload recipes and deterministic allocation, shared with replay."""

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np


VERSION = 'rankflow-workload-v2.1'
PROMPT_RECIPE = 'rankflow_exact_a_v1'
RANKS = (16, 64, 128)
SCENARIOS = {
    'low_rank_hot': (8, 2, 1),
    'balanced': (1, 1, 1),
    # Figure 15's rounded request shares, restricted to the three available ranks.
    'production_reference': (71, 467, 351),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    with Path(path).open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def render_prompt(tokens):
    if type(tokens) is not int or tokens < 1:
        raise ValueError('Prompt token count must be a positive integer')
    if tokens == 1:
        return ''
    if tokens == 2:
        return 'a'
    return ' a' * (tokens - 2)


def allocate(total, weights):
    if type(total) is not int or total < 0 or not weights:
        raise ValueError('Expected a nonnegative integer total and nonempty weights')
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError('Weights must be finite, nonnegative and have positive sum')
    raw = [total * w / sum(weights) for w in weights]
    result = [math.floor(value) for value in raw]
    order = sorted(range(len(weights)), key=lambda i: (-(raw[i] - result[i]), i))
    for i in order[:total - sum(result)]:
        result[i] += 1
    return result


def build_catalog(seed):
    catalog = [dict(adapter_id=i, rank=RANKS[i % 3], alias_index=i // 3,
                    logical_name=f'r{RANKS[i % 3]}_a{i // 3:02d}',
                    template=f'rank{RANKS[i % 3]}') for i in range(100)]
    rng = random.Random(f'{VERSION}/catalog/{seed}')
    for rank in RANKS:
        group = [row for row in catalog if row['rank'] == rank]
        rng.shuffle(group)
        for position, row in enumerate(group, 1):
            row['popularity_order'] = position
    return catalog


def assign_labels(total, catalog, scenario, seed, window_id):
    quotas = dict(zip(RANKS, allocate(total, SCENARIOS[scenario])))
    labels = []
    for rank in RANKS:
        group = sorted((r for r in catalog if r['rank'] == rank), key=lambda r: r['popularity_order'])
        counts = allocate(quotas[rank], [1 / row['popularity_order'] for row in group])
        for row, count in zip(group, counts):
            labels.extend([row['adapter_id']] * count)
    random.Random(f'{VERSION}/labels/{window_id}/{seed}/{scenario}').shuffle(labels)
    return labels


def numeric_summary(values):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return dict(count=0, minimum=None, maximum=None, mean=None, p50=None, p90=None, p99=None, cv=None)
    mean = float(np.mean(array))
    return dict(count=len(array), minimum=float(np.min(array)), maximum=float(np.max(array)),
                mean=mean, p50=float(np.median(array)), p90=float(np.percentile(array, 90)),
                p99=float(np.percentile(array, 99)), cv=float(np.std(array) / mean) if mean > 0 else None)


def trace_statistics(rows, catalog, duration):
    by_id = {r['adapter_id']: r for r in catalog}
    counts = Counter(r['adapter_id'] for r in rows)
    ordered = sorted(counts.values(), reverse=True)
    ids = [r['adapter_id'] for r in rows]
    times = np.array([r['req_time'] for r in rows])
    gaps, positions, seen, reuse = [], {}, set(), []
    for i, aid in enumerate(ids):
        if aid in positions:
            previous = positions[aid]
            gaps.append(i - previous)
            reuse.append(len(set(ids[previous + 1:i])))
        positions[aid] = i
        seen.add(aid)
    seconds = Counter(int(time) for time in times)
    second_histogram = Counter(seconds.values())
    if math.ceil(duration) > len(seconds):
        second_histogram[0] = math.ceil(duration) - len(seconds)
    n = len(rows)
    ranks = {}
    for rank in RANKS:
        group = [r for r in rows if by_id[r['adapter_id']]['rank'] == rank]
        ranks[str(rank)] = dict(requests=len(group), share=len(group) / n,
                                 input_tokens=sum(r['input_len'] for r in group),
                                 output_tokens=sum(r['output_len'] for r in group))
    return dict(requests=n, duration_s=duration, offered_rps=n / duration, rank=ranks,
                input_tokens=numeric_summary([r['input_len'] for r in rows]),
                output_tokens=numeric_summary([r['output_len'] for r in rows]),
                input_output_correlation=float(np.corrcoef([r['input_len'] for r in rows],
                    [r['output_len'] for r in rows])[0, 1]) if len({r['input_len'] for r in rows}) > 1
                    and len({r['output_len'] for r in rows}) > 1 else None,
                active_adapters=len(seen), adapter_request_counts={str(i): counts[i] for i in sorted(by_id)},
                top1_share=sum(ordered[:1]) / n, top5_share=sum(ordered[:5]) / n,
                top10_share=sum(ordered[:10]) / n,
                adjacent_same_adapter=sum(a == b for a, b in zip(ids, ids[1:])) / (n - 1) if n > 1 else None,
                iid_adjacent_reference=sum((count / n) ** 2 for count in counts.values()),
                shuffled_quota_adjacent_expectation=sum(count * (count - 1) for count in counts.values()) /
                    (n * (n - 1)) if n > 1 else None,
                same_adapter_position_gap=numeric_summary(gaps),
                reuse_distance_distinct_adapters=numeric_summary(reuse),
                interarrival_s=numeric_summary(np.diff(times)),
                requests_per_second_histogram={str(k): v for k, v in sorted(second_histogram.items())})
