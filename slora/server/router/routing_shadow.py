"""Opt-in, same-snapshot TC/RWPT diagnostics; never dispatch a second request."""

from collections import Counter
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import time

from .worker_state import RoutingConfig, WorkerState


PROTOCOL = 'routing-shadow-v1'
ENVIRONMENT = 'SLORA_ROUTING_SHADOW'
METRICS = ('token_count_active', 'rwpt_active')


def validate_settings(settings, config):
    if (settings.get('protocol') != PROTOCOL or config.strategy != 'adapter-aware'
            or config.load_metric not in METRICS or config.w3 != 0):
        raise ValueError('Routing shadow requires adapter-aware TC/RWPT Active with w3=0')
    for key in ('tc_w2', 'rwpt_w2', 'max_report_age_s'):
        value = settings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid routing shadow setting: ' + key)
    expected = settings['tc_w2' if config.load_metric == METRICS[0] else 'rwpt_w2']
    if (config.load_metric != settings['actual_metric'] or config.w2 != expected or config.w1 != settings['w1']
            or config.profiled_rank_beta != settings['beta']):
        raise ValueError('Actual weights/beta differ from the shadow comparison policy')


def capture(router, request, tracker):
    """Called without an await, before selection and before reserving this request."""
    states = {}
    for wid, state in router.worker_states.items():
        entries = tuple(tracker.pending[wid].values())
        if len(entries) != state.optimistic_request_count:
            raise ValueError('Published state and dispatch ledger differ')
        raw = sum(entry.raw_tokens for entry in entries)
        rwpt = sum(entry.rwpt_tokens for entry in entries)
        if (state.optimistic_raw_tokens != (raw if router.config.load_metric == METRICS[0] else 0)
                or state.optimistic_prefill_tokens != (rwpt if router.config.load_metric == METRICS[1] else 0)):
            raise ValueError('Published optimistic contribution differs from dispatch ledger')
        # The live state includes only the currently selected metric's reservations.
        states[str(wid)] = replace(state, cached_adapters=set(state.cached_adapters),
            top_k_rwpt_adapters=list(state.top_k_rwpt_adapters),
            pending_raw_tokens=state.pending_raw_tokens - state.optimistic_raw_tokens + raw,
            pending_prefill_tokens=state.pending_prefill_tokens - state.optimistic_prefill_tokens + rwpt,
            optimistic_raw_tokens=raw, optimistic_prefill_tokens=rwpt).to_dict()
    return dict(protocol=PROTOCOL, request_id=request.get('request_id'),
        adapter_dir=request.get('adapter_dir', ''), prompt_len=len(request['prompt_ids']),
        request_rank=router.get_adapter_rank(request.get('adapter_dir', '')),
        captured_at=time.time(), snapshot_point='before_selection_and_reservation',
        capacity=router.capacity_for_metric(), config=asdict(router.config),
        worker_order=list(router.worker_states),
        routing_epoch=tracker.epoch, workers=states, hot_before=router.stats.hot_adapter_redistributions)


def evaluate(snapshot, settings):
    """Reuse the production scorer on detached states, not select_worker or live config."""
    from .adapter_aware_router import AdapterAwareRouter

    config = RoutingConfig(**snapshot['config'])
    validate_settings(settings, config)
    capacity = snapshot['capacity']
    expected_capacity = (config.rwpt_capacity if config.load_metric in ('rwpt', 'rwpt_active')
                         else float(config.batch_max_tokens))
    if (type(capacity) not in (int, float) or not math.isfinite(capacity)
            or capacity <= 0 or capacity != expected_capacity):
        raise ValueError('Invalid shadow capacity')
    order = snapshot['worker_order']
    if (not order or len(set(order)) != len(order)
            or set(map(str, order)) != set(snapshot['workers'])):
        raise ValueError('Invalid shadow worker order')
    # calculate_score only reads these fields for the supported w3=0 policies.
    view = object.__new__(AdapterAwareRouter)
    view._capacity = capacity
    view.worker_states = {wid: WorkerState.from_dict(snapshot['workers'][str(wid)]) for wid in order}
    healthy = [wid for wid in order if view.worker_states[wid].is_healthy]
    candidates = [wid for wid in healthy if view.worker_states[wid].queue_length < config.max_queue_length]
    queue_fallback = bool(healthy) and not candidates
    candidates = candidates or healthy
    exclusions = []
    if not healthy:
        exclusions.append('no_healthy_workers')
    if snapshot.get('hot_selected'):
        exclusions.append('hot_adapter_round_robin')
    for wid in candidates:
        state = view.worker_states[wid]
        if not state.cache_state_valid:
            exclusions.append('unknown_cache')
        if state.routing_epoch != snapshot['routing_epoch']:
            exclusions.append('wrong_report_epoch')
        if (state.report_seq <= 0 or state.worker_report_time <= 0
                or not 0 <= snapshot['captured_at'] - state.worker_report_time <= settings['max_report_age_s']):
            exclusions.append('missing_or_stale_report')
        if any(type(getattr(state, key)) is not int or getattr(state, key) < 0
               for key in ('queue_length', 'pending_raw_tokens', 'pending_prefill_tokens',
                           'prefilling_raw_tokens', 'prefilling_rwpt_tokens',
                           'current_batch_prompt_tokens', 'active_rwpt_tokens')):
            raise ValueError('Invalid load counter in shadow snapshot')
    policies = {}
    for metric, weight in zip(METRICS, (settings['tc_w2'], settings['rwpt_w2'])):
        view.config = replace(config, load_metric=metric, w2=weight)
        metric_capacity = view.capacity_for_metric(metric)
        workers = {}
        for wid in candidates:
            state = view.worker_states[wid]
            load = (state.pending_raw_tokens + state.prefilling_raw_tokens + state.current_batch_prompt_tokens
                    if metric == METRICS[0] else
                    state.pending_prefill_tokens + state.prefilling_rwpt_tokens + state.active_rwpt_tokens)
            bonus = config.w1 if state.has_adapter(snapshot['adapter_dir']) else 0.0
            workers[str(wid)] = dict(load=load, pressure=load / metric_capacity,
                load_penalty=weight * (load / metric_capacity), cache_bonus=bonus,
                score=view.calculate_score(wid, snapshot['adapter_dir']))
        ranked = sorted(candidates, key=lambda wid: (-workers[str(wid)]['score'],
                                                     view.worker_states[wid].queue_length))
        load_only = sorted(candidates, key=lambda wid: (workers[str(wid)]['load_penalty'],
                                                        view.worker_states[wid].queue_length))
        policies[metric] = dict(w2=weight, selected_worker=ranked[0] if ranked else None,
            load_only_worker=load_only[0] if load_only else None,
            score_margin=(workers[str(ranked[0])]['score'] - workers[str(ranked[1])]['score']
                          if len(ranked) > 1 else None), workers=workers)
    actual_prediction = policies[config.load_metric]['selected_worker']
    agrees = actual_prediction == snapshot.get('actual_worker') if candidates and not snapshot.get('hot_selected') else None
    tc, rwpt = (policies[metric] for metric in METRICS)
    disagreement = tc['selected_worker'] != rwpt['selected_worker'] if candidates else None
    load_disagreement = tc['load_only_worker'] != rwpt['load_only_worker'] if candidates else None
    return dict(candidates=candidates, queue_limit_fallback=queue_fallback,
        exclusion_reasons=sorted(set(exclusions)), comparable=not exclusions,
        actual_policy_agrees=agrees, policies=policies, choice_disagrees=disagreement,
        load_only_choice_disagrees=load_disagreement,
        cache_masks_load_disagreement=bool(load_disagreement and not disagreement))


class RoutingShadowRecorder:
    def __init__(self, path, settings, router):
        validate_settings(settings, router.config)
        self.path, self.settings = Path(path), settings
        # Never truncate evidence belonging to an earlier server.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('x'):
            pass
        self.sequence = 0

    @classmethod
    def from_environment(cls, router):
        value = os.environ.get(ENVIRONMENT)
        if not value:
            return None
        options = json.loads(value)
        return cls(options['path'], options['settings'], router)

    def write(self, record):
        self.sequence += 1
        record = dict(record, sequence=self.sequence)
        with self.path.open('a') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')

    def record(self, snapshot, router, worker_id, attempt, started):
        snapshot.update(actual_worker=worker_id, attempt=attempt,
            hot_selected=router.stats.hot_adapter_redistributions != snapshot.pop('hot_before'))
        result = evaluate(snapshot, self.settings)
        self.write(dict(snapshot, comparison=result, compute_elapsed_s=time.perf_counter() - started))


def analyze(path, records, settings):
    """Validate full request coverage and recompute comparisons from saved snapshots."""
    expected = {row['request_id']: row for row in records}
    if len(expected) != len(records):
        raise ValueError('Duplicate client request IDs')
    counts = Counter(dict.fromkeys(('decisions', 'comparable_decisions', 'multi_candidate_decisions',
        'choice_disagrees', 'load_only_choice_disagrees', 'cache_masks_load_disagreement'), 0))
    exclusions, seen = Counter(), set()
    for sequence, line in enumerate(Path(path).open(), 1):
        row = json.loads(line)
        rid = row.get('request_id')
        if (row.get('protocol') != PROTOCOL or row.get('sequence') != sequence
                or rid not in expected or rid in seen or row.get('attempt') != 0):
            raise ValueError('Shadow request missing/duplicated/retried or malformed')
        seen.add(rid)
        case = expected[rid]
        if (row.get('adapter_dir') != case['adapter_dir'] or row.get('prompt_len') != case['input_len']
                or row.get('request_rank') != case['rank']
                or row.get('snapshot_point') != 'before_selection_and_reservation'):
            raise ValueError('Shadow request differs from replay')
        result = evaluate(row, settings)
        if result != row.get('comparison') or result['actual_policy_agrees'] is False:
            raise ValueError('Shadow comparison differs from production selection or saved evidence')
        counts['decisions'] += 1
        if result['comparable']:
            counts['comparable_decisions'] += 1
            if len(result['candidates']) >= 2:
                counts['multi_candidate_decisions'] += 1
                for name in ('choice_disagrees', 'load_only_choice_disagrees', 'cache_masks_load_disagreement'):
                    counts[name] += int(result[name])
        else:
            exclusions.update(result['exclusion_reasons'])
    if seen != set(expected):
        raise ValueError('Shadow decisions do not cover all replay requests')
    denominator = counts['multi_candidate_decisions']
    return dict(protocol=PROTOCOL, status='passed' if denominator else 'incomplete',
        performance_result=False, counts=dict(counts), exclusion_reasons=dict(exclusions),
        choice_disagreement_rate=counts['choice_disagrees'] / denominator if denominator else None,
        load_only_disagreement_rate=counts['load_only_choice_disagrees'] / denominator if denominator else None,
        denominator='comparable decisions with at least two eligible workers',
        limitations=['Both policies see states produced by the actually executed policy',
                    'No unselected-worker latency or counterfactual performance is measured',
                    'Per-request capture/scoring/file I/O perturbs timing; not a performance result'])
