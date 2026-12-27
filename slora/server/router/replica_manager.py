"""Conflict-driven, unified-pool budget-aware LoRA replication controller (Layer 3).

Implements sections 6.2-6.6 of docs/research/routing-coupled-lora-replication.md:
- 6.2: Event-driven 4.0s sliding-window conflict ledger combining Layer 1 compute
       Affinity-Trap score gaps (beyond deadband) and Layer 2 memory-guard
       blocked cache breaks into a unified [0, 1.0] conflict score (no exponential decay).
- 6.3: Sublinear VRAM-penalized priority ranking (alpha=0.5, RWPT_ref=C, auto r_min),
       dispatching at most one preload per decision while allowing smaller eligible
       adapters to fit remaining replica sub-budget.
- 6.4: 4-gate target-GPU health check (freshness, Worker-aligned post-preload KV
       headroom, target prefill compute load <= 1.0 with compute-only delta_L guard,
       and strict non-preemptive protected replica sub-budget) plus multi-GPU
       bottleneck health selection with zero-singleton-loss preference.
- 6.6: All finalized default parameters, mode validation, and zero-disk-I/O statistics.
"""

from collections import Counter, defaultdict, deque
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple


PROTOCOL = 'conflict-replication-v1'
REPLICATION_MODES = ('off', 'conflict', 'popularity', 'dlora')

# 6.6 finalized default parameters
DEFAULT_WINDOW_S = 4.0
DEFAULT_POPULARITY_MIN_COUNT = 4  # 1.0 req/s in 4.0s sliding window (QPS popularity baseline)
# dLoRA-Style baseline defaults (EngineManager.migration_schedule & find_best_lora_weight_schedule)
DEFAULT_DLORA_DEMAND_WINDOW_S = 10.0
DEFAULT_DLORA_REBALANCE_INTERVAL_S = 4.0
DEFAULT_DLORA_KV_UTIL_THRESHOLD = 0.90
DEFAULT_DLORA_REQ_IMBALANCE_THRESHOLD = 4.0
DEFAULT_COMPUTE_DEADBAND = 0.4
DEFAULT_MEM_CONFLICT_WEIGHT = 1.0
DEFAULT_MIN_CONFLICT_COUNT = 2
DEFAULT_TRIGGER_SCORE_THRESHOLD = 1.5
DEFAULT_COOLDOWN_S = 3.0

DEFAULT_SIZE_PENALTY_ALPHA = 0.5
DEFAULT_TARGET_PREFILL_LOAD_MAX = 1.0
DEFAULT_KV_HEADROOM_CELLS = 2048
DEFAULT_SINGLETON_MIN_IDLE_SEC = 4.0
DEFAULT_ZERO_SINGLETON_LOSS_BONUS = 1.15
DEFAULT_MAX_REPORT_AGE_S = 0.5

DEFAULT_MAX_REPLICAS = 2
DEFAULT_MAX_REPLICA_LORA_RATIO = 0.35
DEFAULT_PROTECTION_SEC = 8.0
DEFAULT_INFLIGHT_TIMEOUT_S = 2.0
DEFAULT_RWPT_EMA_ALPHA = 0.3


def validate_replication_mode(mode: str, routing_strategy: Optional[str] = None) -> None:
    if mode not in REPLICATION_MODES:
        raise ValueError(f'Invalid replication_mode: {mode} (expected one of {REPLICATION_MODES})')
    if mode != 'off' and routing_strategy is not None and routing_strategy != 'adapter-aware':
        raise ValueError('replication_mode requires routing_strategy="adapter-aware"')


def compute_snapshot_active_peak_kv_cells(resource_snapshot: dict) -> int:
    """Compute future peak KV cells for active + prefilling requests from a worker snapshot.

    Matches ReqQueue._can_add_new_req and GPUWorker._compute_active_peak_kv_cells.
    """
    if not resource_snapshot or not resource_snapshot.get('valid'):
        return 0
    kv_live = max(0, int(resource_snapshot.get('kv_live_cells', 0) or 0))
    groups = resource_snapshot.get('requests') or {}
    entries: List[Tuple[int, int]] = []
    seen_ids: Set[str] = set()
    for group_name in ('active', 'prefilling'):
        for req in groups.get(group_name) or ():
            if req.get('finished') or req.get('aborted'):
                continue
            req_id = req.get('request_id')
            if req_id is not None:
                if req_id in seen_ids:
                    continue
                seen_ids.add(req_id)
            input_len = int(req.get('input_len', 0) or 0)
            out_len = int(req.get('output_count', 0) or 0)
            max_out = int(req.get('max_output_len', 0) or 0)
            if out_len == 0:
                has_run = input_len + 1
                left_out = max(0, max_out - 1)
            else:
                has_run = input_len + out_len
                left_out = max(0, max_out - out_len - 1)
            entries.append((has_run, left_out))
    if not entries:
        return kv_live
    entries.sort(key=lambda item: -item[1])
    cum_run = 0
    peak = kv_live
    for idx, (has_run, left_out) in enumerate(entries, start=1):
        cum_run += has_run
        candidate = left_out * idx + cum_run
        if candidate > peak:
            peak = candidate
    return int(peak)


class ConflictReplicaController:
    """In-memory, event-driven conflict replication controller for AdapterAwareRouter."""

    def __init__(
        self,
        num_workers: int,
        *,
        mode: str = 'conflict',
        routing_capacity: float = 8993.4,
        w1: float = 1.0,
        w2: float = 0.4,
        max_lora_ratio: Optional[float] = 0.2,
        lora_ranks: Optional[Dict[str, int]] = None,
        window_s: float = DEFAULT_WINDOW_S,
        compute_deadband: float = DEFAULT_COMPUTE_DEADBAND,
        mem_conflict_weight: float = DEFAULT_MEM_CONFLICT_WEIGHT,
        min_conflict_count: int = DEFAULT_MIN_CONFLICT_COUNT,
        trigger_score_threshold: float = DEFAULT_TRIGGER_SCORE_THRESHOLD,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        size_penalty_alpha: float = DEFAULT_SIZE_PENALTY_ALPHA,
        target_prefill_load_max: float = DEFAULT_TARGET_PREFILL_LOAD_MAX,
        kv_headroom_cells: int = DEFAULT_KV_HEADROOM_CELLS,
        worker_kv_headroom_cells: Optional[int] = None,
        singleton_min_idle_sec: float = DEFAULT_SINGLETON_MIN_IDLE_SEC,
        zero_singleton_loss_bonus: float = DEFAULT_ZERO_SINGLETON_LOSS_BONUS,
        max_report_age_s: float = DEFAULT_MAX_REPORT_AGE_S,
        max_replicas: int = DEFAULT_MAX_REPLICAS,
        max_replica_lora_ratio: float = DEFAULT_MAX_REPLICA_LORA_RATIO,
        protection_sec: float = DEFAULT_PROTECTION_SEC,
        inflight_timeout_s: float = DEFAULT_INFLIGHT_TIMEOUT_S,
        popularity_min_count: int = DEFAULT_POPULARITY_MIN_COUNT,
        dlora_demand_window_s: float = DEFAULT_DLORA_DEMAND_WINDOW_S,
        dlora_rebalance_interval_s: float = DEFAULT_DLORA_REBALANCE_INTERVAL_S,
        dlora_kv_util_threshold: float = DEFAULT_DLORA_KV_UTIL_THRESHOLD,
        dlora_req_imbalance_threshold: float = DEFAULT_DLORA_REQ_IMBALANCE_THRESHOLD,
    ):
        validate_replication_mode(mode)
        if mode == 'off':
            raise ValueError('ConflictReplicaController should only be created when mode != "off"')
        if num_workers < 1:
            raise ValueError(f'Invalid num_workers: {num_workers}')
        if routing_capacity <= 0:
            raise ValueError(f'Invalid routing_capacity: {routing_capacity}')
        if window_s <= 0:
            raise ValueError(f'Invalid window_s: {window_s}')
        if min_conflict_count < 1:
            raise ValueError(f'Invalid min_conflict_count: {min_conflict_count}')
        if trigger_score_threshold <= 0:
            raise ValueError(f'Invalid trigger_score_threshold: {trigger_score_threshold}')
        if target_prefill_load_max <= 0:
            raise ValueError(f'Invalid target_prefill_load_max: {target_prefill_load_max}')
        if kv_headroom_cells < 0:
            raise ValueError(f'Invalid kv_headroom_cells: {kv_headroom_cells}')
        if worker_kv_headroom_cells is not None and (
            worker_kv_headroom_cells < 0 or worker_kv_headroom_cells > kv_headroom_cells
        ):
            raise ValueError(
                f'Invalid worker_kv_headroom_cells: {worker_kv_headroom_cells} '
                f'(must be in [0, {kv_headroom_cells}])'
            )
        if singleton_min_idle_sec < 0:
            raise ValueError(f'Invalid singleton_min_idle_sec: {singleton_min_idle_sec}')
        if not (0.0 < max_replica_lora_ratio <= 1.0):
            raise ValueError(f'Invalid max_replica_lora_ratio: {max_replica_lora_ratio}')
        if protection_sec < 0:
            raise ValueError(f'Invalid protection_sec: {protection_sec}')
        if popularity_min_count < 1:
            raise ValueError(f'Invalid popularity_min_count: {popularity_min_count}')
        if dlora_demand_window_s <= 0:
            raise ValueError(f'Invalid dlora_demand_window_s: {dlora_demand_window_s}')
        if dlora_rebalance_interval_s < 0:
            raise ValueError(f'Invalid dlora_rebalance_interval_s: {dlora_rebalance_interval_s}')
        if not (0.0 < dlora_kv_util_threshold <= 1.0):
            raise ValueError(f'Invalid dlora_kv_util_threshold: {dlora_kv_util_threshold}')
        if dlora_req_imbalance_threshold <= 0:
            raise ValueError(f'Invalid dlora_req_imbalance_threshold: {dlora_req_imbalance_threshold}')

        self.mode = mode
        self.num_workers = int(num_workers)
        self.routing_capacity = float(routing_capacity)
        self.w1 = float(w1)
        self.w2 = float(w2)
        self.max_lora_ratio = float(max_lora_ratio) if (max_lora_ratio is not None and max_lora_ratio > 0) else None
        self.lora_ranks: Dict[str, int] = dict(lora_ranks or {})
        self.min_rank: int = self._resolve_min_rank(self.lora_ranks)

        self.window_s = float(window_s)
        self.compute_deadband = float(compute_deadband)
        self.mem_conflict_weight = float(mem_conflict_weight)
        self.min_conflict_count = int(min_conflict_count)
        self.trigger_score_threshold = float(trigger_score_threshold)
        self.cooldown_s = float(cooldown_s)

        self.size_penalty_alpha = float(size_penalty_alpha)
        self.target_prefill_load_max = float(target_prefill_load_max)
        self.kv_headroom_cells = int(kv_headroom_cells)
        self.worker_kv_headroom_cells = (
            int(worker_kv_headroom_cells)
            if worker_kv_headroom_cells is not None
            else (self.kv_headroom_cells // 2)
        )
        self.singleton_min_idle_sec = float(singleton_min_idle_sec)
        self.zero_singleton_loss_bonus = float(zero_singleton_loss_bonus)
        self.max_report_age_s = float(max_report_age_s)

        self.max_replicas = min(self.num_workers, max(1, int(max_replicas)))
        self.max_replica_lora_ratio = float(max_replica_lora_ratio)
        self.protection_sec = float(protection_sec)
        self.inflight_timeout_s = float(inflight_timeout_s)
        self.popularity_min_count = int(popularity_min_count)
        self.dlora_demand_window_s = float(dlora_demand_window_s)
        self.dlora_rebalance_interval_s = float(dlora_rebalance_interval_s)
        self.dlora_kv_util_threshold = float(dlora_kv_util_threshold)
        self.dlora_req_imbalance_threshold = float(dlora_req_imbalance_threshold)

        self.reset_stats()

    @staticmethod
    def _resolve_min_rank(lora_ranks: Dict[str, int]) -> int:
        positive = [int(r) for r in lora_ranks.values() if r is not None and int(r) > 0]
        return min(positive) if positive else 16

    def update_config(
        self,
        w1: Optional[float] = None,
        w2: Optional[float] = None,
        routing_capacity: Optional[float] = None,
    ) -> None:
        if w1 is not None:
            self.w1 = float(w1)
        if w2 is not None:
            self.w2 = float(w2)
        if routing_capacity is not None and routing_capacity > 0:
            self.routing_capacity = float(routing_capacity)

    def reset_stats(self) -> None:
        self._conflicts: Dict[Tuple[str, int], deque] = {}
        self._arrivals: Dict[str, deque] = {}
        self._cooldown_until: Dict[Tuple[str, int], float] = {}
        self._adapter_rwpt_ema: Dict[str, float] = {}
        self._inflight_preloads: Dict[Tuple[str, int], float] = {}
        self._protected_replicas: Dict[int, Dict[str, Tuple[float, int]]] = defaultdict(dict)

        self.evaluations = 0
        self.conflict_events = 0
        self.compute_conflict_events = 0
        self.mem_conflict_events = 0
        self.triggered_candidates = 0
        self.dispatched_preloads = 0
        self.dispatched_with_mem_conflict = 0
        self.dispatched_compute_only = 0
        self.dispatched_zero_singleton_loss = 0
        self.dispatched_by_rank: Counter = Counter()
        self.dispatched_by_worker: Counter = Counter()
        self.skip_reasons: Counter = Counter()
        self.inflight_expired_count = 0
        self.dlora_kv_triggers = 0
        self.dlora_req_triggers = 0
        self._last_dlora_rebalance_at = -1e9

    def get_stats(self) -> dict:
        stats = {
            'protocol': PROTOCOL,
            'mode': self.mode,
            'window_s': self.window_s,
            'compute_deadband': self.compute_deadband,
            'min_conflict_count': self.min_conflict_count,
            'trigger_score_threshold': self.trigger_score_threshold,
            'cooldown_s': self.cooldown_s,
            'size_penalty_alpha': self.size_penalty_alpha,
            'target_prefill_load_max': self.target_prefill_load_max,
            'kv_headroom_cells': self.kv_headroom_cells,
            'worker_kv_headroom_cells': self.worker_kv_headroom_cells,
            'singleton_min_idle_sec': self.singleton_min_idle_sec,
            'max_replicas': self.max_replicas,
            'max_replica_lora_ratio': self.max_replica_lora_ratio,
            'protection_sec': self.protection_sec,
            'evaluations': self.evaluations,
            'conflict_events': self.conflict_events,
            'compute_conflict_events': self.compute_conflict_events,
            'mem_conflict_events': self.mem_conflict_events,
            'triggered_candidates': self.triggered_candidates,
            'dispatched_preloads': self.dispatched_preloads,
            'dispatched_with_mem_conflict': self.dispatched_with_mem_conflict,
            'dispatched_compute_only': self.dispatched_compute_only,
            'dispatched_zero_singleton_loss': self.dispatched_zero_singleton_loss,
            'dispatched_by_rank': {str(k): v for k, v in sorted(self.dispatched_by_rank.items())},
            'dispatched_by_worker': {str(k): v for k, v in sorted(self.dispatched_by_worker.items())},
            'skip_reasons': dict(self.skip_reasons),
            'inflight_expired_count': self.inflight_expired_count,
        }
        if self.mode == 'popularity':
            stats['popularity_min_count'] = self.popularity_min_count
            stats['popularity_qps_threshold'] = self.popularity_min_count / self.window_s
        elif self.mode == 'dlora':
            stats['dlora_demand_window_s'] = self.dlora_demand_window_s
            stats['dlora_rebalance_interval_s'] = self.dlora_rebalance_interval_s
            stats['dlora_kv_util_threshold'] = self.dlora_kv_util_threshold
            stats['dlora_req_imbalance_threshold'] = self.dlora_req_imbalance_threshold
            stats['dlora_kv_triggers'] = self.dlora_kv_triggers
            stats['dlora_req_triggers'] = self.dlora_req_triggers
        return stats

    def _get_rank(self, adapter_dir: str) -> int:
        rank = self.lora_ranks.get(adapter_dir)
        if rank is not None and int(rank) > 0:
            return int(rank)
        return self.min_rank

    def _worker_total_load(self, state) -> float:
        total_rwpt = (
            float(getattr(state, 'pending_prefill_tokens', 0) or 0)
            + float(getattr(state, 'prefilling_rwpt_tokens', 0) or 0)
            + float(getattr(state, 'active_rwpt_tokens', 0) or 0)
        )
        return total_rwpt / self.routing_capacity

    def _worker_prefill_load(self, state) -> float:
        prefill_rwpt = (
            float(getattr(state, 'pending_prefill_tokens', 0) or 0)
            + float(getattr(state, 'prefilling_rwpt_tokens', 0) or 0)
        )
        return prefill_rwpt / self.routing_capacity

    def _sync_tracking(self, worker_states: dict, now: float) -> None:
        # 1. Clear completed or timed-out in-flight preloads
        for key, dispatched_at in list(self._inflight_preloads.items()):
            ad, wid = key
            state = worker_states.get(wid)
            if state is not None and state.has_adapter(ad):
                del self._inflight_preloads[key]
            elif (now - dispatched_at) >= self.inflight_timeout_s:
                del self._inflight_preloads[key]
                self.inflight_expired_count += 1
                # If the worker never reported the adapter after timeout, release reserved sub-budget
                self._protected_replicas[wid].pop(ad, None)

        # 2. Prune expired protected-replica reservations
        for wid, entries in list(self._protected_replicas.items()):
            for ad, (expire_at, _cells) in list(entries.items()):
                if now >= expire_at:
                    del entries[ad]

    def notify_preload_result(
        self,
        adapter_dir: str,
        worker_id: int,
        *,
        success: bool,
        now: Optional[float] = None,
    ) -> None:
        """Optional feedback hook when a preload result or send failure is known immediately."""
        now = time.time() if now is None else float(now)
        self._inflight_preloads.pop((adapter_dir, worker_id), None)
        if not success:
            self._protected_replicas[worker_id].pop(adapter_dir, None)
            self._cooldown_until[(adapter_dir, worker_id)] = max(
                self._cooldown_until.get((adapter_dir, worker_id), 0.0),
                now + self.cooldown_s,
            )

    def _check_target_health(
        self,
        adapter_dir: str,
        target_wid: int,
        *,
        has_mem_conflict: bool,
        cached_workers: Set[int],
        worker_states: dict,
        adapter_to_workers: dict,
        resource_risks: Optional[dict],
        now: float,
    ) -> Tuple[Optional[dict], Optional[str]]:
        """Run Section 6.4 4-gate target-GPU health check & compute bottleneck Health(j)."""
        target_state = worker_states.get(target_wid)
        if target_state is None or not getattr(target_state, 'is_healthy', True):
            return None, 'target_unhealthy'

        # Gate 1: Freshness & valid cache state & not already resident/inflight
        if not getattr(target_state, 'cache_state_valid', True):
            return None, 'target_unknown_cache'
        if target_state.has_adapter(adapter_dir):
            return None, 'already_resident'
        if (adapter_dir, target_wid) in self._inflight_preloads:
            return None, 'already_inflight'
        report_time = float(getattr(target_state, 'worker_report_time', 0.0) or 0.0)
        if report_time > 0.0:
            age = now - report_time
            if age < 0.0 or age > self.max_report_age_s:
                return None, 'stale_report'

        rank = self._get_rank(adapter_dir)
        adapter_cells = 4 * rank

        # Gate 2: Memory health (aligned 1:1 with Worker eviction inside max_lora_cells;
        # strict >= kv_headroom_cells prevents replicating long-decoding adapters onto KV-tight
        # short-job GPUs where incoming heavy requests would cause KV Head-of-Line blocking).
        if resource_risks is not None and target_wid in resource_risks:
            risk = resource_risks[target_wid]
            status = risk.get('status')
            if status == 'higher':
                return None, 'target_memory_higher'
            if status == 'unknown':
                return None, 'target_memory_unknown'

        snap = getattr(target_state, 'resource_snapshot', None)
        max_lora_cells: Optional[int] = None
        resident_cells = 0
        resident_by_dir: Dict[str, int] = {}
        worker_protected: Set[str] = set()
        router_protected = {
            ad for ad, (exp, _c) in self._protected_replicas[target_wid].items() if exp > now
        }

        if snap is not None:
            if not snap.get('valid'):
                return None, 'invalid_resource_snapshot'
            total_cells = int(snap['total_cells'])
            resident_cells = int(snap['resident_cells'])
            resident_by_dir = snap.get('resident_adapter_cells') or {}
            worker_protected = set(snap.get('protected_adapters') or ())
            active_peak_kv = compute_snapshot_active_peak_kv_cells(snap)
            if self.max_lora_ratio is not None:
                max_lora_cells = int(total_cells * self.max_lora_ratio)
            else:
                max_lora_cells = total_cells
            if adapter_cells > max_lora_cells:
                return None, 'exceeds_lora_budget'
            post_lora_cells = min(max_lora_cells, resident_cells + adapter_cells)
            kv_headroom = total_cells - active_peak_kv - post_lora_cells
            if kv_headroom < self.kv_headroom_cells:
                return None, 'insufficient_kv_headroom'
            kv_cap = max(1, total_cells - max_lora_cells)
            h_mem = min(1.0, max(0.0, kv_headroom / kv_cap))
        else:
            pool_used_ratio = float(getattr(target_state, 'pool_used_ratio', 0.0) or 0.0)
            if pool_used_ratio >= 0.85:
                return None, 'insufficient_kv_headroom'
            h_mem = max(0.0, min(1.0, 1.0 - pool_used_ratio))
            kv_headroom = None

        # Gate 3: Compute health (L_prefill_j <= 1.0; compute-only trigger also checks live delta_L > deadband)
        l_prefill = self._worker_prefill_load(target_state)
        if l_prefill > self.target_prefill_load_max:
            return None, 'target_prefill_overloaded'

        if not has_mem_conflict:
            src_loads = [
                self._worker_total_load(worker_states[w])
                for w in cached_workers
                if w in worker_states
            ]
            if not src_loads:
                return None, 'no_cached_source'
            if (min(src_loads) - self._worker_total_load(target_state)) <= self.compute_deadband:
                return None, 'compute_gap_resolved'

        # Gate 4: Protected replica sub-budget cap (strict non-preemption during protection_sec)
        max_protected_replica_cells: Optional[int] = None
        if max_lora_cells is not None:
            max_protected_replica_cells = int(max_lora_cells * self.max_replica_lora_ratio)
            used_protected_cells = sum(
                cells for _ad, (exp, cells) in self._protected_replicas[target_wid].items() if exp > now
            )
            if used_protected_cells + adapter_cells > max_protected_replica_cells:
                return None, 'replica_budget_full'

        # Multi-GPU bottleneck health score Health(j) + zero-singleton-loss preference
        h_comp = max(0.0, min(1.0, 1.0 - l_prefill / self.target_prefill_load_max))
        health = min(h_comp, h_mem)

        redundant_adapters = sorted(
            ad for ad, ws in adapter_to_workers.items()
            if target_wid in ws and len(ws) >= 2
        )
        zero_singleton_loss = False
        if max_lora_cells is not None:
            lora_free_slack = max(0, max_lora_cells - resident_cells)
            hard_protected = worker_protected | router_protected
            redundant_evictable_cells = sum(
                int(resident_by_dir.get(ad, 4 * self._get_rank(ad)))
                for ad in redundant_adapters
                if ad not in hard_protected
            )
            zero_singleton_loss = (lora_free_slack + redundant_evictable_cells) >= adapter_cells

        target_score = health * (self.zero_singleton_loss_bonus if zero_singleton_loss else 1.0)
        return {
            'target_wid': target_wid,
            'health': health,
            'target_score': target_score,
            'h_comp': h_comp,
            'h_mem': h_mem,
            'l_prefill': l_prefill,
            'kv_headroom': kv_headroom,
            'zero_singleton_loss': zero_singleton_loss,
            'redundant_adapters': redundant_adapters,
            'max_protected_replica_cells': max_protected_replica_cells,
            'adapter_cells': adapter_cells,
            'rank': rank,
        }, None

    def _record_popularity_decision(
        self,
        *,
        adapter_dir: str,
        worker_states: dict,
        adapter_to_workers: dict,
        now: float,
    ) -> Optional[dict]:
        """Naive QPS/popularity-driven replication baseline (controlled ablation vs 'conflict').

        Shares the exact same 4.0s sliding window, 3.0s cooldown, 8.0s protection,
        max_replicas=2, max_lora_ratio, max_replica_lora_ratio=0.35, and 2.2ms async
        Worker preload primitive, while stripping out the 3 conflict-replication innovations:
        1) Triggers purely on raw request frequency (>= popularity_min_count in window_s),
           ignoring routing load conflict and Layer 2 memory-guard blocks;
        2) Ranks candidates strictly by raw arrival count (rank- and RWPT-agnostic);
        3) Places onto the lowest-load uncached GPU without KV-headroom gating
           (kv_headroom_cells=0), without 4s hot-singleton protection (0.0), and
           without cross-GPU redundancy eviction hints.
        """
        cutoff = now - self.window_s
        arr = self._arrivals.get(adapter_dir)
        if arr is None:
            arr = deque()
            self._arrivals[adapter_dir] = arr
        arr.append(now)

        best_per_adapter: Dict[str, dict] = {}
        for cand_ad in list(self._arrivals.keys()):
            win = self._arrivals[cand_ad]
            while win and win[0] < cutoff:
                win.popleft()
            if not win:
                del self._arrivals[cand_ad]
                continue

            count = len(win)
            if count < self.popularity_min_count:
                continue

            cand_cached = set(adapter_to_workers.get(cand_ad, set()))
            cand_inflight = {w for (a, w) in self._inflight_preloads if a == cand_ad}
            if len(cand_cached) == 0 or len(cand_cached | cand_inflight) >= self.max_replicas:
                continue

            rank = self._get_rank(cand_ad)
            adapter_cells = 4 * rank
            latest_ts = win[-1]

            for target_wid, target_state in worker_states.items():
                if target_wid in cand_cached or (cand_ad, target_wid) in self._inflight_preloads:
                    continue
                if now < self._cooldown_until.get((cand_ad, target_wid), 0.0):
                    continue

                self.triggered_candidates += 1

                if not getattr(target_state, 'is_healthy', True):
                    self.skip_reasons['target_unhealthy'] += 1
                    continue
                if not getattr(target_state, 'cache_state_valid', True):
                    self.skip_reasons['target_unknown_cache'] += 1
                    continue
                if target_state.has_adapter(cand_ad):
                    self.skip_reasons['already_resident'] += 1
                    continue
                report_time = float(getattr(target_state, 'worker_report_time', 0.0) or 0.0)
                if report_time > 0.0:
                    age = now - report_time
                    if age < 0.0 or age > self.max_report_age_s:
                        self.skip_reasons['stale_report'] += 1
                        continue

                snap = getattr(target_state, 'resource_snapshot', None)
                max_protected_replica_cells: Optional[int] = None
                if snap is not None and snap.get('valid'):
                    total_cells = int(snap['total_cells'])
                    max_lora_cells = (
                        int(total_cells * self.max_lora_ratio)
                        if self.max_lora_ratio is not None
                        else total_cells
                    )
                    if adapter_cells > max_lora_cells:
                        self.skip_reasons['exceeds_lora_budget'] += 1
                        continue
                    max_protected_replica_cells = int(max_lora_cells * self.max_replica_lora_ratio)
                    used_protected_cells = sum(
                        cells
                        for _ad, (exp, cells) in self._protected_replicas[target_wid].items()
                        if exp > now
                    )
                    if used_protected_cells + adapter_cells > max_protected_replica_cells:
                        self.skip_reasons['replica_budget_full'] += 1
                        continue

                target_load = self._worker_total_load(target_state)
                candidate = {
                    'adapter_dir': cand_ad,
                    'worker_id': target_wid,
                    'count': count,
                    'latest_ts': latest_ts,
                    'target_load': target_load,
                    'rank': rank,
                    'adapter_cells': adapter_cells,
                    'max_protected_replica_cells': max_protected_replica_cells,
                }
                existing = best_per_adapter.get(cand_ad)
                if existing is None or (
                    -candidate['target_load'], -candidate['worker_id']
                ) > (
                    -existing['target_load'], -existing['worker_id']
                ):
                    best_per_adapter[cand_ad] = candidate

        if not best_per_adapter:
            return None

        winner = max(
            best_per_adapter.values(),
            key=lambda c: (c['count'], c['latest_ts'], -c['target_load'], -c['worker_id']),
        )
        win_ad = winner['adapter_dir']
        win_wid = winner['worker_id']
        win_key = (win_ad, win_wid)

        self._inflight_preloads[win_key] = now
        self._protected_replicas[win_wid][win_ad] = (
            now + self.protection_sec,
            winner['adapter_cells'],
        )
        self._cooldown_until[win_key] = now + self.cooldown_s
        self._arrivals.pop(win_ad, None)

        self.dispatched_preloads += 1
        self.dispatched_by_rank[winner['rank']] += 1
        self.dispatched_by_worker[win_wid] += 1

        return {
            'worker_id': win_wid,
            'adapter_dir': win_ad,
            'protection_sec': self.protection_sec,
            'redundant_adapters': None,
            'max_lora_ratio': self.max_lora_ratio,
            'kv_headroom_cells': 0,
            'max_protected_replica_cells': winner['max_protected_replica_cells'],
            'allow_non_redundant_eviction': True,
            'singleton_min_idle_sec': 0.0,
            'priority': float(winner['count']),
            'health': max(0.0, 1.0 - winner['target_load']),
            'target_score': -winner['target_load'],
            'zero_singleton_loss': False,
            'window_count': winner['count'],
            'window_score': float(winner['count']),
            'has_mem_conflict': False,
            'rank': winner['rank'],
        }

    @staticmethod
    def _worker_pool_ratio(state) -> float:
        """Return unified pool utilization ratio in [0, 1] for coarse dLoRA 90% KV trigger."""
        ratio = float(getattr(state, 'pool_used_ratio', 0.0) or 0.0)
        snap = getattr(state, 'resource_snapshot', None)
        if snap is not None and snap.get('valid'):
            total_cells = int(snap.get('total_cells', 0) or 0)
            if total_cells > 0:
                kv_live = max(0, int(snap.get('kv_live_cells', 0) or 0))
                res_cells = max(0, int(snap.get('resident_cells', 0) or 0))
                snap_ratio = (kv_live + res_cells) / total_cells
                ratio = max(ratio, snap_ratio)
        return max(0.0, min(1.0, ratio))

    def _record_dlora_decision(
        self,
        *,
        adapter_dir: str,
        worker_states: dict,
        adapter_to_workers: dict,
        now: float,
    ) -> Optional[dict]:
        """dLoRA-Style replication baseline (OSDI'24 EngineManager orchestration).

        Faithfully mirrors two mechanisms from dLoRA's EngineManager:
        1. Dual imbalance trigger (`migration_schedule`): fires when either
           (a) max worker pool utilization >= 90% while another worker < 90%, or
           (b) max worker active+waiting request count exceeds cluster mean by
               >= dlora_req_imbalance_threshold.
        2. Demand-proportional replica allocation (`find_best_lora_weight_schedule`):
           among adapters cached on the overloaded source worker (with < max_replicas),
           selects the adapter with the largest request-share vs replica-share deficit
           (pure request counts, rank-blind, no RWPT, no KV-headroom or 4s singleton guard),
           and preloads it onto the least-loaded target worker.
        """
        # 1. Maintain sliding-window request-count demand distribution (rank-blind)
        arr = self._arrivals.get(adapter_dir)
        if arr is None:
            arr = deque()
            self._arrivals[adapter_dir] = arr
        arr.append(now)

        cutoff = now - self.dlora_demand_window_s
        total_arrivals = 0
        for cand_ad in list(self._arrivals.keys()):
            win = self._arrivals[cand_ad]
            while win and win[0] < cutoff:
                win.popleft()
            if not win:
                del self._arrivals[cand_ad]
            else:
                total_arrivals += len(win)

        if total_arrivals == 0:
            return None

        # Global periodic rebalance cadence (mirrors dLoRA EngineManager.run_loop interval)
        if (now - self._last_dlora_rebalance_at) < self.dlora_rebalance_interval_s:
            return None

        healthy_states = {
            wid: st for wid, st in worker_states.items()
            if st is not None and getattr(st, 'is_healthy', True)
        }
        if len(healthy_states) < 2:
            return None

        # 2. Evaluate dLoRA dual triggers (KV >= 90% vs < 90%, OR request-count imbalance)
        pool_ratios = {wid: self._worker_pool_ratio(st) for wid, st in healthy_states.items()}
        req_counts = {wid: int(getattr(st, 'queue_length', 0) or 0) for wid, st in healthy_states.items()}

        max_pool_wid = max(pool_ratios, key=lambda w: (pool_ratios[w], req_counts[w], -w))
        min_pool_wid = min(pool_ratios, key=lambda w: (pool_ratios[w], req_counts[w], w))

        src_wid: Optional[int] = None
        dst_wids: List[int] = []
        trigger_kind: Optional[str] = None

        if (
            pool_ratios[max_pool_wid] >= self.dlora_kv_util_threshold
            and pool_ratios[min_pool_wid] < self.dlora_kv_util_threshold
        ):
            src_wid = max_pool_wid
            dst_wids = sorted(
                (w for w in healthy_states if w != src_wid and pool_ratios[w] < self.dlora_kv_util_threshold),
                key=lambda w: (pool_ratios[w], req_counts[w], len(getattr(healthy_states[w], 'cached_adapters', ())), w),
            )
            trigger_kind = 'kv'
        else:
            avg_reqs = sum(req_counts.values()) / len(req_counts)
            max_req_wid = max(req_counts, key=lambda w: (req_counts[w], pool_ratios[w], -w))
            if (req_counts[max_req_wid] - avg_reqs) >= self.dlora_req_imbalance_threshold:
                src_wid = max_req_wid
                dst_wids = sorted(
                    (w for w in healthy_states if w != src_wid and req_counts[w] < avg_reqs),
                    key=lambda w: (req_counts[w], len(getattr(healthy_states[w], 'cached_adapters', ())), w),
                )
                trigger_kind = 'req'

        if src_wid is None or not dst_wids:
            return None

        if trigger_kind == 'kv':
            self.dlora_kv_triggers += 1
        else:
            self.dlora_req_triggers += 1

        # 3. Rank-blind demand-vs-replica share deficit selection (find_best_lora_weight_schedule)
        total_replicas = max(1, sum(len(ws) for ws in adapter_to_workers.values()))
        best_candidate: Optional[dict] = None

        for cand_ad, win in self._arrivals.items():
            cand_cached = set(adapter_to_workers.get(cand_ad, set()))
            if src_wid not in cand_cached:
                continue
            cand_inflight = {w for (a, w) in self._inflight_preloads if a == cand_ad}
            if len(cand_cached | cand_inflight) >= self.max_replicas:
                continue

            count = len(win)
            expected_share = count / total_arrivals
            replica_share = len(cand_cached) / total_replicas
            share_deficit = expected_share - replica_share
            if share_deficit <= 0.0:
                continue
            rank = self._get_rank(cand_ad)
            adapter_cells = 4 * rank
            latest_ts = win[-1]

            for target_wid in dst_wids:
                if target_wid in cand_cached or (cand_ad, target_wid) in self._inflight_preloads:
                    continue
                if now < self._cooldown_until.get((cand_ad, target_wid), 0.0):
                    continue

                target_state = healthy_states[target_wid]
                self.triggered_candidates += 1

                if not getattr(target_state, 'cache_state_valid', True):
                    self.skip_reasons['target_unknown_cache'] += 1
                    continue
                if target_state.has_adapter(cand_ad):
                    self.skip_reasons['already_resident'] += 1
                    continue
                report_time = float(getattr(target_state, 'worker_report_time', 0.0) or 0.0)
                if report_time > 0.0:
                    age = now - report_time
                    if age < 0.0 or age > self.max_report_age_s:
                        self.skip_reasons['stale_report'] += 1
                        continue

                snap = getattr(target_state, 'resource_snapshot', None)
                max_protected_replica_cells: Optional[int] = None
                if snap is not None and snap.get('valid'):
                    total_cells = int(snap['total_cells'])
                    max_lora_cells = (
                        int(total_cells * self.max_lora_ratio)
                        if self.max_lora_ratio is not None
                        else total_cells
                    )
                    if adapter_cells > max_lora_cells:
                        self.skip_reasons['exceeds_lora_budget'] += 1
                        continue
                    max_protected_replica_cells = int(max_lora_cells * self.max_replica_lora_ratio)
                    used_protected_cells = sum(
                        cells
                        for _ad, (exp, cells) in self._protected_replicas[target_wid].items()
                        if exp > now
                    )
                    if used_protected_cells + adapter_cells > max_protected_replica_cells:
                        self.skip_reasons['replica_budget_full'] += 1
                        continue

                cand_info = {
                    'adapter_dir': cand_ad,
                    'worker_id': target_wid,
                    'share_deficit': share_deficit,
                    'count': count,
                    'latest_ts': latest_ts,
                    'target_reqs': req_counts[target_wid],
                    'target_cached': len(getattr(target_state, 'cached_adapters', ())),
                    'rank': rank,
                    'adapter_cells': adapter_cells,
                    'max_protected_replica_cells': max_protected_replica_cells,
                }
                cand_key = (
                    cand_info['share_deficit'],
                    cand_info['count'],
                    cand_info['latest_ts'],
                    -cand_info['target_reqs'],
                    -cand_info['target_cached'],
                    -cand_info['worker_id'],
                )
                if best_candidate is None or cand_key > best_candidate['_sort_key']:
                    cand_info['_sort_key'] = cand_key
                    best_candidate = cand_info
                break  # Pick the lightest eligible destination for this adapter

        if best_candidate is None:
            return None

        win_ad = best_candidate['adapter_dir']
        win_wid = best_candidate['worker_id']
        win_key = (win_ad, win_wid)

        self._inflight_preloads[win_key] = now
        self._protected_replicas[win_wid][win_ad] = (
            now + self.protection_sec,
            best_candidate['adapter_cells'],
        )
        self._cooldown_until[win_key] = now + self.cooldown_s
        self._last_dlora_rebalance_at = now

        self.dispatched_preloads += 1
        self.dispatched_by_rank[best_candidate['rank']] += 1
        self.dispatched_by_worker[win_wid] += 1

        return {
            'worker_id': win_wid,
            'adapter_dir': win_ad,
            'protection_sec': self.protection_sec,
            'redundant_adapters': None,
            'max_lora_ratio': self.max_lora_ratio,
            'kv_headroom_cells': 0,
            'max_protected_replica_cells': best_candidate['max_protected_replica_cells'],
            'allow_non_redundant_eviction': True,
            'singleton_min_idle_sec': 0.0,
            'priority': float(best_candidate['share_deficit']),
            'health': max(0.0, 1.0 - pool_ratios[win_wid]),
            'target_score': float(-best_candidate['target_reqs']),
            'zero_singleton_loss': False,
            'window_count': best_candidate['count'],
            'window_score': float(best_candidate['share_deficit']),
            'has_mem_conflict': trigger_kind == 'kv',
            'rank': best_candidate['rank'],
        }

    def record_routing_decision(
        self,
        *,
        adapter_dir: Optional[str],
        request_rwpt: float,
        selected_worker: int,
        worker_states: dict,
        adapter_to_workers: dict,
        resource_risks: Optional[dict] = None,
        mem_conflict_targets: Optional[Iterable[int]] = None,
        now: Optional[float] = None,
    ) -> Optional[dict]:
        """Record one routing decision's conflict ledger and return at most one preload action."""
        self.evaluations += 1
        now = time.time() if now is None else float(now)
        self._sync_tracking(worker_states, now)

        if not adapter_dir or self.num_workers < 2:
            return None

        if self.mode == 'popularity':
            return self._record_popularity_decision(
                adapter_dir=adapter_dir,
                worker_states=worker_states,
                adapter_to_workers=adapter_to_workers,
                now=now,
            )

        if self.mode == 'dlora':
            return self._record_dlora_decision(
                adapter_dir=adapter_dir,
                worker_states=worker_states,
                adapter_to_workers=adapter_to_workers,
                now=now,
            )

        # Update adapter online average RWPT (zero magic fallback)
        req_rwpt = max(0.0, float(request_rwpt or 0.0))
        if req_rwpt > 0.0:
            prev_ema = self._adapter_rwpt_ema.get(adapter_dir)
            if prev_ema is None:
                self._adapter_rwpt_ema[adapter_dir] = req_rwpt
            else:
                self._adapter_rwpt_ema[adapter_dir] = (
                    DEFAULT_RWPT_EMA_ALPHA * req_rwpt + (1.0 - DEFAULT_RWPT_EMA_ALPHA) * prev_ema
                )

        # Step 1 (6.2): Record unified [0, 1.0] conflict into 4.0s sliding window
        cached_workers: Set[int] = set(adapter_to_workers.get(adapter_dir, set()))
        mem_targets: Set[int] = set(mem_conflict_targets or ())
        selected_state = worker_states.get(selected_worker)

        if (
            selected_state is not None
            and len(cached_workers) >= 1
            and len(cached_workers) < self.max_replicas
            and selected_worker in cached_workers
        ):
            l_selected = self._worker_total_load(selected_state)
            for target_wid, target_state in worker_states.items():
                if target_wid == selected_worker or target_wid in cached_workers:
                    continue
                l_target = self._worker_total_load(target_state)
                delta_l = l_selected - l_target
                compute_gain = (self.w2 * delta_l) if delta_l > self.compute_deadband else 0.0
                is_mem = target_wid in mem_targets
                mem_gain = self.mem_conflict_weight if is_mem else 0.0
                g = min(1.0, max(compute_gain, mem_gain))

                key = (adapter_dir, target_wid)
                win = self._conflicts.get(key)
                if win is not None:
                    cutoff = now - self.window_s
                    while win and win[0][0] < cutoff:
                        win.popleft()
                if g > 0.0:
                    if win is None:
                        win = deque()
                        self._conflicts[key] = win
                    win.append((now, g, is_mem))
                    self.conflict_events += 1
                    if compute_gain > 0.0:
                        self.compute_conflict_events += 1
                    if is_mem:
                        self.mem_conflict_events += 1

        # Step 2 (6.3 + 6.4): Scan triggered candidates, filter by 4 health gates, rank & pick 1
        cutoff = now - self.window_s
        best_per_adapter: Dict[str, dict] = {}

        for key in list(self._conflicts.keys()):
            win = self._conflicts[key]
            while win and win[0][0] < cutoff:
                win.popleft()
            if not win:
                del self._conflicts[key]
                continue

            cand_ad, cand_wid = key
            count = len(win)
            score_sum = sum(item[1] for item in win)
            if count < self.min_conflict_count or score_sum < self.trigger_score_threshold:
                continue

            if now < self._cooldown_until.get(key, 0.0):
                continue

            cand_cached = set(adapter_to_workers.get(cand_ad, set()))
            cand_inflight = {w for (a, w) in self._inflight_preloads if a == cand_ad}
            if len(cand_cached) == 0 or len(cand_cached | cand_inflight) >= self.max_replicas:
                continue

            self.triggered_candidates += 1
            has_mem = any(item[2] for item in win)

            health_info, skip_reason = self._check_target_health(
                cand_ad,
                cand_wid,
                has_mem_conflict=has_mem,
                cached_workers=cand_cached,
                worker_states=worker_states,
                adapter_to_workers=adapter_to_workers,
                # Only reuse Layer 2 per-request risks for the current request's adapter;
                # other queued candidates are checked directly against the Worker snapshot.
                resource_risks=(resource_risks if cand_ad == adapter_dir else None),
                now=now,
            )
            if health_info is None:
                self.skip_reasons[skip_reason or 'unknown'] += 1
                continue

            rank = health_info['rank']
            avg_rwpt = self._adapter_rwpt_ema.get(cand_ad, self.routing_capacity * 0.2)
            u_bar = avg_rwpt / self.routing_capacity
            size_factor = (rank / self.min_rank) ** self.size_penalty_alpha
            priority = (score_sum * u_bar) / max(1e-6, size_factor)

            candidate = {
                'adapter_dir': cand_ad,
                'worker_id': cand_wid,
                'priority': priority,
                'window_count': count,
                'window_score': score_sum,
                'has_mem_conflict': has_mem,
                **health_info,
            }
            existing = best_per_adapter.get(cand_ad)
            if existing is None or (
                candidate['target_score'], candidate['priority'], -candidate['worker_id']
            ) > (
                existing['target_score'], existing['priority'], -existing['worker_id']
            ):
                best_per_adapter[cand_ad] = candidate

        if not best_per_adapter:
            return None

        # Pick single highest-priority eligible adapter across all adapters that fit target sub-budget
        winner = max(
            best_per_adapter.values(),
            key=lambda c: (c['priority'], c['target_score'], -c['worker_id']),
        )
        win_ad = winner['adapter_dir']
        win_wid = winner['worker_id']
        win_key = (win_ad, win_wid)

        self._inflight_preloads[win_key] = now
        self._protected_replicas[win_wid][win_ad] = (
            now + self.protection_sec,
            winner['adapter_cells'],
        )
        self._cooldown_until[win_key] = now + self.cooldown_s
        self._conflicts.pop(win_key, None)

        self.dispatched_preloads += 1
        self.dispatched_by_rank[winner['rank']] += 1
        self.dispatched_by_worker[win_wid] += 1
        if winner['has_mem_conflict']:
            self.dispatched_with_mem_conflict += 1
        else:
            self.dispatched_compute_only += 1
        if winner['zero_singleton_loss']:
            self.dispatched_zero_singleton_loss += 1

        return {
            'worker_id': win_wid,
            'adapter_dir': win_ad,
            'protection_sec': self.protection_sec,
            'redundant_adapters': winner['redundant_adapters'],
            'max_lora_ratio': self.max_lora_ratio,
            'kv_headroom_cells': self.worker_kv_headroom_cells,
            'max_protected_replica_cells': winner['max_protected_replica_cells'],
            'allow_non_redundant_eviction': True,
            'singleton_min_idle_sec': self.singleton_min_idle_sec,
            'priority': winner['priority'],
            'health': winner['health'],
            'target_score': winner['target_score'],
            'zero_singleton_loss': winner['zero_singleton_loss'],
            'window_count': winner['window_count'],
            'window_score': winner['window_score'],
            'has_mem_conflict': winner['has_mem_conflict'],
            'rank': winner['rank'],
        }


# Backward-compatible symbol alias while callers transition cleanly in Step 3.
ReplicaManager = ConflictReplicaController
