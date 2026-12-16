"""Production unified-pool admission-risk routing guard (zero disk I/O)."""

from collections import Counter
import logging
import time
from types import SimpleNamespace

from .batch_forecast import request_metadata, validate_request
from .resource_shadow import require, worker_metadata


PROTOCOL = 'resource-routing-v1'
RESOURCE_ROUTING_MODES = ('off', 'guard', 'tiered')
DEFAULT_MAX_REQUESTS = 256
DEFAULT_MAX_REPORT_AGE_S = 0.5
DEFAULT_TIGHT_DEFICIT_MARGIN_CELLS = 1024
DEFAULT_EMERGENCY_DEFICIT_CELLS = 2048
DEFAULT_EMERGENCY_HEADROOM_CELLS = 1536
DEFAULT_CACHE_BREAK_COOLDOWN_S = 2.0

logger = logging.getLogger(__name__)


def validate_mode(mode, routing_config=None):
    require(mode in RESOURCE_ROUTING_MODES, f'Invalid resource_routing_mode: {mode}')
    if mode != 'off' and routing_config is not None:
        require(routing_config.strategy == 'adapter-aware',
                'resource_routing_mode requires routing_strategy="adapter-aware"')


def worker_resource_snapshot(worker, *, max_requests=DEFAULT_MAX_REQUESTS):
    """Capture local unified-pool counters on the Worker without RPC, CUDA sync, or disk I/O."""
    base = dict(protocol=PROTOCOL, valid=False)
    try:
        lock = worker._adapter_memory_lock
        if lock is not None and lock.locked():
            return dict(base, reason='memory_preparation_in_progress')
        resident = worker.resident_adapter_cells
        if resident is None:
            return dict(base, reason='unknown_residency')
        client = worker.model_rpc
        require(client.use_rpc is False and client.world_size == 1, 'Only local world_size=1 is supported')
        require(not any(getattr(worker.args, flag, False) for flag in ('no_lora', 'bmm', 'no_mem_pool')),
                'Only native pooled LoRA is supported')
        server = client.model
        allocator = server.infer_adapter.mem_manager
        require(allocator is server.model.mem_manager, 'KV and adapters do not share an allocator')
        total, free = allocator.tot_size, allocator.can_use_mem_size
        require(type(total) is int and type(free) is int and total > 0 and 0 <= free <= total
                and allocator.cache_size == total, 'Unsupported/invalid unified pool counters')
        resident = dict(resident)
        require(all(isinstance(a, str) and type(c) is int and c > 0 for a, c in resident.items())
                and sum(resident.values()) <= total - free, 'Residency exceeds actual allocated cells')
        groups = dict(
            waiting=worker.req_queue.waiting_req_list,
            active=worker.current_batch.reqs if worker.current_batch else [],
            prefilling=worker.prefilling_batch.reqs if worker.prefilling_batch else [],
        )
        count = sum(map(len, groups.values()))
        if count > max_requests:
            return dict(base, reason='truncated_requests')
        groups = {name: [worker_metadata(worker, req) for req in reqs] for name, reqs in groups.items()}
        if any(r['finished'] or r['aborted'] or r['output_count'] >= r['max_output_len']
               for reqs in groups.values() for r in reqs):
            return dict(base, reason='request_transition')
        require(all(r['adapter_dir'] in resident for name in ('active', 'prefilling') for r in groups[name]),
                'Executing adapter missing from verified residency')
        now = time.time()
        adapter = server.infer_adapter
        protected = {a for a, n in adapter.current_request_count.items() if n > 0}
        protected.update(a for a, expiry in adapter.protected_replicas.items() if expiry > now)
        resident_cells = sum(resident.values())
        return dict(
            base,
            valid=True,
            requests=groups,
            resident_adapter_cells=resident,
            protected_adapters=sorted(protected & set(resident)),
            total_cells=total,
            available_cells=free,
            resident_cells=resident_cells,
            kv_live_cells=total - free - resident_cells,
            limits=dict(
                max_total_tokens=worker.req_queue.max_total_tokens,
                batch_max_tokens=worker.req_queue.batch_max_tokens,
                running_max_req_size=worker.req_queue.running_max_req_size,
            ),
        )
    except Exception as error:
        return dict(base, reason='unsupported_or_invalid_pool', detail=str(error)[:160])


def evaluate_worker_risk(state, pending_entries, request, *, epoch, captured_at,
                         max_requests=DEFAULT_MAX_REQUESTS, max_report_age_s=DEFAULT_MAX_REPORT_AGE_S):
    """Evaluate unified-pool admission risk directly from live WorkerState and DispatchTracker."""
    unknown = lambda reason: dict(status='unknown', reason=reason)
    if (state.routing_epoch != epoch or state.report_seq <= 0
            or type(state.ack_dispatch_seq) is not int):
        return unknown('missing_or_wrong_report')
    age = captured_at - state.worker_report_time
    if not 0 <= age <= max_report_age_s:
        return unknown('stale_report')
    observed = state.resource_snapshot
    if not observed or observed.get('protocol') != PROTOCOL:
        return unknown('missing_resource_snapshot')
    if not observed.get('valid'):
        return unknown(observed.get('reason', 'invalid_resource_snapshot'))
    if not state.cache_state_valid:
        return unknown('unknown_cache')

    groups = observed['requests']
    require(
        len(groups['waiting']) == state.waiting_request_count
        and len(groups['active']) == state.current_batch_size
        and len(groups['prefilling']) == state.prefilling_request_count,
        'Resource membership counters differ',
    )
    known = [r for name in ('active', 'prefilling', 'waiting') for r in groups[name]]
    for r in known:
        validate_request(r)
        require(type(r.get('dispatch_seq')) is int and 0 < r['dispatch_seq'] <= state.ack_dispatch_seq,
                'Resource membership is not covered by the report watermark')

    previous = state.ack_dispatch_seq
    for seq, entry in pending_entries.items():
        require(type(seq) is int and seq > previous, 'Invalid pending order/watermark')
        previous = seq
        if entry.uncertain or entry.batch_request is None:
            return unknown('uncertain_or_missing_pending_metadata')
        validate_request(entry.batch_request)
        known.append(entry.batch_request)

    validate_request(request)
    if len(known) + 1 > max_requests:
        return unknown('too_many_known_requests')
    ids = [r['request_id'] for r in known] + [request['request_id']]
    require(len(set(ids)) == len(ids), 'Duplicate resource request membership')
    if any(r['finished'] or r['aborted'] or r['output_count'] >= r['max_output_len'] for r in known):
        return unknown('request_transition')

    resident = observed['resident_adapter_cells']
    total, free = observed['total_cells'], observed['available_cells']
    require(
        type(total) is int and type(free) is int and total > 0 and 0 <= free <= total
        and observed['limits']['max_total_tokens'] == total
        and all(type(c) is int and c > 0 for c in resident.values())
        and set(resident) == set(state.cached_adapters)
        and observed['resident_cells'] == sum(resident.values())
        and observed['kv_live_cells'] == total - free - sum(resident.values()) >= 0,
        'Invalid resource pool/residency counters',
    )
    all_requests = known + [request]
    ranks = {r['adapter_dir']: r['rank'] for r in all_requests}
    require(
        all(r['rank'] == ranks[r['adapter_dir']] for r in all_requests)
        and all(resident[a] == 4 * ranks[a] for a in ranks if a in resident),
        'Adapter rank/cell layout differs from native QKVO reservation',
    )

    from .req_queue import ReqQueue
    from ..io_struct import Batch

    def detached(r):
        return SimpleNamespace(**r, output_ids=range(r['output_count']))

    active = [detached(r) for r in known if r['output_count']]
    queued = [r for r in known if not r['output_count']] + [request]
    queue = ReqQueue(**observed['limits'])
    budgets = []
    queue.validation_callback = lambda event, **fields: budgets.append(fields)
    queue._validation_batch_input_tokens = 0
    queue._init_cache_list(
        Batch('resource-routing', active) if active else None,
        ranks,
        resident_adapter_cells=dict(resident),
    )
    for row in queued:
        queue._can_add_new_req(detached(row), ranks)
    budget = budgets[-1]
    peak = max(budget['kv_peak'], observed['kv_live_cells'])
    required = set(ranks) | set(observed['protected_adapters'])
    require(set(observed['protected_adapters']) <= set(resident), 'Unknown protected adapter')
    reclaimable = sum(c for a, c in resident.items() if a not in required)
    retained_budget = budget['kv_budget']
    reclaimed_budget = retained_budget + reclaimable
    slots_ok = len(all_requests) <= observed['limits']['running_max_req_size']
    level = (0 if slots_ok and peak < retained_budget else
             1 if slots_ok and peak < reclaimed_budget else 2)
    return dict(
        status=('lower', 'eviction_dependent', 'higher')[level],
        level=level,
        known_requests_after=len(all_requests),
        kv_peak_budget=peak,
        kv_budget_keep_cache=retained_budget,
        kv_budget_max_reclaim=reclaimed_budget,
        reclaim_deficit=peak - reclaimed_budget,
        retain_deficit=peak - retained_budget,
        retain_headroom=retained_budget - peak,
        reclaimable_cells_upper_bound=reclaimable,
        concurrency_allowed=slots_ok,
        report_age_s=age,
    )


class ResourceRoutingController:
    """In-memory admission-risk controller for AdapterAwareRouter."""

    def __init__(self, mode, router, *, max_requests=DEFAULT_MAX_REQUESTS,
                 max_report_age_s=DEFAULT_MAX_REPORT_AGE_S,
                 cache_preserving=True,
                 tight_deficit_margin_cells=DEFAULT_TIGHT_DEFICIT_MARGIN_CELLS,
                 emergency_deficit_cells=DEFAULT_EMERGENCY_DEFICIT_CELLS,
                 emergency_headroom_cells=DEFAULT_EMERGENCY_HEADROOM_CELLS,
                 cache_break_cooldown_s=DEFAULT_CACHE_BREAK_COOLDOWN_S):
        validate_mode(mode, router.config)
        require(mode != 'off', 'ResourceRoutingController should only be created when mode != "off"')
        require(type(max_requests) is int and 1 <= max_requests <= 1024, 'Invalid max_requests')
        require(0 < max_report_age_s <= 5, 'Invalid max_report_age_s')
        require(type(cache_preserving) is bool, 'cache_preserving must be boolean')
        require(type(tight_deficit_margin_cells) is int and tight_deficit_margin_cells >= 0,
                'Invalid tight_deficit_margin_cells')
        require(type(emergency_deficit_cells) is int and emergency_deficit_cells >= 0,
                'Invalid emergency_deficit_cells')
        require(type(emergency_headroom_cells) is int and emergency_headroom_cells >= 0,
                'Invalid emergency_headroom_cells')
        require(type(cache_break_cooldown_s) in (int, float) and cache_break_cooldown_s >= 0,
                'Invalid cache_break_cooldown_s')
        self.mode = mode
        self.max_requests = max_requests
        self.max_report_age_s = max_report_age_s
        self.cache_preserving = cache_preserving
        self.tight_deficit_margin_cells = tight_deficit_margin_cells
        self.emergency_deficit_cells = emergency_deficit_cells
        self.emergency_headroom_cells = emergency_headroom_cells
        self.cache_break_cooldown_s = float(cache_break_cooldown_s)
        self.reset_stats()

    def reset_stats(self):
        self.evaluations = 0
        self.comparable_decisions = 0
        self.actionable_decisions = 0
        self.applied_switches = 0
        self.same_cache_switches = 0
        self.tight_deficit_switches = 0
        self.cache_break_switches = 0
        self.blocked_cache_breaks = 0
        self.fallback_counts = Counter()
        self.unknown_reason_counts = Counter()
        self.switch_transitions = Counter()
        self.switch_reasons = Counter()
        self._last_cache_break_at = {}
        self.last_decision = None

    def get_stats(self):
        return dict(
            protocol=PROTOCOL,
            mode=self.mode,
            cache_preserving=self.cache_preserving,
            max_requests=self.max_requests,
            max_report_age_s=self.max_report_age_s,
            tight_deficit_margin_cells=self.tight_deficit_margin_cells,
            emergency_deficit_cells=self.emergency_deficit_cells,
            emergency_headroom_cells=self.emergency_headroom_cells,
            cache_break_cooldown_s=self.cache_break_cooldown_s,
            evaluations=self.evaluations,
            comparable_decisions=self.comparable_decisions,
            comparable_coverage=(self.comparable_decisions / self.evaluations if self.evaluations else 0.0),
            actionable_decisions=self.actionable_decisions,
            actionable_coverage=(self.actionable_decisions / self.evaluations if self.evaluations else 0.0),
            applied_switches=self.applied_switches,
            same_cache_switches=self.same_cache_switches,
            tight_deficit_switches=self.tight_deficit_switches,
            cache_break_switches=self.cache_break_switches,
            blocked_cache_breaks=self.blocked_cache_breaks,
            fallback_counts=dict(self.fallback_counts),
            unknown_reason_counts=dict(self.unknown_reason_counts),
            switch_transitions=dict(self.switch_transitions),
            switch_reasons=dict(self.switch_reasons),
        )

    def refine_worker(self, request, baseline, ranked_candidates, router, tracker):
        """Select a lower-risk Worker from ranked_candidates, falling back to baseline on any uncertainty."""
        self.evaluations += 1
        self.last_decision = dict(
            baseline=baseline,
            selected=baseline,
            reason=None,
            risks=None,
            mem_conflict_targets=[],
        )
        if not ranked_candidates or not any(
                router.worker_states[wid].queue_length < router.config.max_queue_length
                for wid in ranked_candidates):
            self.fallback_counts['queue_limit_or_no_candidates'] += 1
            return baseline

        adapter_dir = request.get('adapter_dir')
        incoming = request_metadata(request, router.get_adapter_rank(adapter_dir))
        captured_at = time.time()
        risks = {}
        for wid in ranked_candidates:
            state = router.worker_states[wid]
            entries = tracker.pending[wid]
            require(
                state.optimistic_request_count == len(entries)
                and state.optimistic_prefill_tokens == sum(r.rwpt_tokens for r in entries.values()),
                'Resource routing and causal dispatch ledger differ',
            )
            risks[wid] = evaluate_worker_risk(
                state,
                entries,
                incoming,
                epoch=tracker.epoch,
                captured_at=captured_at,
                max_requests=self.max_requests,
                max_report_age_s=self.max_report_age_s,
            )

        unknowns = [risks[wid]['reason'] for wid in ranked_candidates if risks[wid]['status'] == 'unknown']
        if unknowns:
            for reason in unknowns:
                self.unknown_reason_counts[reason] += 1
            self.fallback_counts['unknown_resource_state'] += 1
            self.last_decision['risks'] = risks
            return baseline

        self.comparable_decisions += 1
        self.last_decision['risks'] = risks
        min_level = min(risks[wid]['level'] for wid in ranked_candidates)
        base_risk = risks[baseline]

        if not self.cache_preserving:
            if min_level == 2:
                self.fallback_counts['all_budgets_tight'] += 1
                return baseline
            self.actionable_decisions += 1
            selected = baseline
            if self.mode == 'guard':
                if base_risk['status'] == 'higher' and min_level == 0:
                    selected = next(wid for wid in ranked_candidates if risks[wid]['level'] == 0)
            elif self.mode == 'tiered':
                if min_level < base_risk['level']:
                    selected = next(wid for wid in ranked_candidates if risks[wid]['level'] == min_level)
            if selected != baseline:
                self.applied_switches += 1
                transition = f"{base_risk['status']}->{risks[selected]['status']}"
                self.switch_transitions[transition] += 1
                self.switch_reasons['legacy_risk_tier'] += 1
            return selected

        has_map = {
            wid: bool(adapter_dir and router.worker_states[wid].has_adapter(adapter_dir))
            for wid in ranked_candidates
        }
        base_has = has_map[baseline]
        same_or_better = [wid for wid in ranked_candidates if (not base_has) or has_map[wid]]
        min_same_level = min(risks[wid]['level'] for wid in same_or_better)

        selected = baseline
        reason = None

        # 1. Cache-preserving switches (0->0, 1->1, or 0->1): zero cache-hit loss.
        # In guard mode, align strictly with real S-LoRA ReqQueue._can_add_new_req (which checks
        # peak < retained_budget without on-demand eviction): level >= 1 stalls admission and
        # retain_deficit = peak - retained_budget measures true admission deficit; only level == 0
        # guarantees non-stalling admission (never switch into eviction_dependent).
        if self.mode == 'guard':
            if base_risk['level'] >= 1 and min_same_level == 0:
                selected = next(wid for wid in same_or_better if risks[wid]['level'] == 0)
                reason = 'same_cache_risk_tier'
        elif self.mode == 'tiered':
            if min_same_level < base_risk['level']:
                selected = next(wid for wid in same_or_better if risks[wid]['level'] == min_same_level)
                reason = 'same_cache_risk_tier'

        tight_level_min = 1 if self.mode == 'guard' else 2
        deficit_key = 'retain_deficit' if self.mode == 'guard' else 'reclaim_deficit'

        if selected == baseline and base_risk['level'] >= tight_level_min:
            tight_cands = [
                wid for wid in same_or_better
                if wid != baseline
                and risks[wid]['concurrency_allowed']
                and (base_risk[deficit_key] - risks[wid][deficit_key] >= self.tight_deficit_margin_cells)
            ]
            if tight_cands:
                selected = min(
                    tight_cands,
                    key=lambda wid: (risks[wid][deficit_key], ranked_candidates.index(wid)),
                )
                reason = 'same_cache_tight_deficit'

        # 2. Emergency cache-breaking spillover (1->0): only on severe stall + target keep-cache headroom + cooldown.
        mem_conflict_targets = []
        if selected == baseline and base_has and base_risk['level'] >= tight_level_min:
            cold_lower = [wid for wid in ranked_candidates if not has_map[wid] and risks[wid]['level'] == 0]
            if cold_lower:
                eligible = [
                    wid for wid in cold_lower
                    if base_risk[deficit_key] >= self.emergency_deficit_cells
                    and risks[wid]['retain_headroom'] >= self.emergency_headroom_cells
                    and (captured_at - self._last_cache_break_at.get(wid, -1e9)) >= self.cache_break_cooldown_s
                ]
                if eligible:
                    selected = eligible[0]
                    reason = 'emergency_cache_break'
                    self._last_cache_break_at[selected] = captured_at
                else:
                    self.blocked_cache_breaks += 1
                    mem_conflict_targets = list(cold_lower)

        self.last_decision['selected'] = selected
        self.last_decision['reason'] = reason
        self.last_decision['mem_conflict_targets'] = mem_conflict_targets

        if min_level >= tight_level_min and selected == baseline:
            self.fallback_counts['all_budgets_tight'] += 1
            return baseline

        self.actionable_decisions += 1
        if selected != baseline:
            self.applied_switches += 1
            if reason == 'emergency_cache_break':
                self.cache_break_switches += 1
            else:
                self.same_cache_switches += 1
                if reason == 'same_cache_tight_deficit':
                    self.tight_deficit_switches += 1
            transition = f"{base_risk['status']}->{risks[selected]['status']}"
            self.switch_transitions[transition] += 1
            self.switch_reasons[reason] += 1
        return selected
