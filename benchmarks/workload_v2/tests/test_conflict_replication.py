"""Unit tests for Layer 3 conflict-driven LoRA replication (Sections 6.2-6.6)."""

import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.routing_experiment.config import ExperimentConfig
from benchmarks.workload_v2 import performance_run
from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.dispatch_tracker import DispatchTracker
from slora.server.router.replica_manager import (
    ConflictReplicaController,
    PROTOCOL as REPL_PROTOCOL,
    compute_snapshot_active_peak_kv_cells,
    validate_replication_mode,
)
from slora.server.router.resource_routing import (
    PROTOCOL as RR_PROTOCOL,
    ResourceRoutingController,
)
from slora.server.router.worker_state import RoutingConfig, WorkerState


C = 8993.4


def make_snapshot(
    *,
    total_cells: int = 15000,
    resident_adapter_cells: dict = None,
    kv_live_cells: int = 2000,
    active_reqs: list = None,
    prefilling_reqs: list = None,
    waiting_reqs: list = None,
    protected_adapters: list = None,
    valid: bool = True,
):
    resident = dict(resident_adapter_cells or {})
    res_sum = sum(resident.values())
    avail = max(0, total_cells - res_sum - kv_live_cells)
    return dict(
        protocol=RR_PROTOCOL,
        valid=valid,
        requests=dict(
            active=list(active_reqs or []),
            prefilling=list(prefilling_reqs or []),
            waiting=list(waiting_reqs or []),
        ),
        resident_adapter_cells=resident,
        protected_adapters=list(protected_adapters or []),
        total_cells=total_cells,
        available_cells=avail,
        resident_cells=res_sum,
        kv_live_cells=kv_live_cells,
        limits=dict(
            max_total_tokens=total_cells,
            batch_max_tokens=8192,
            running_max_req_size=64,
        ),
    )


def make_worker_state(
    worker_id: int,
    *,
    cached_adapters: set = None,
    pending_rwpt: float = 0.0,
    prefilling_rwpt: float = 0.0,
    active_rwpt: float = 0.0,
    snapshot: dict = None,
    report_time: float = 100.0,
    healthy: bool = True,
    cache_state_valid: bool = True,
    epoch: str = 'e1',
    report_seq: int = 1,
    ack_seq: int = 0,
):
    cached = set(cached_adapters or ())
    return WorkerState(
        worker_id=worker_id,
        cached_adapters=cached,
        queue_length=0,
        is_healthy=healthy,
        pending_prefill_tokens=int(pending_rwpt),
        prefilling_rwpt_tokens=int(prefilling_rwpt),
        active_rwpt_tokens=int(active_rwpt),
        report_seq=report_seq,
        routing_epoch=epoch,
        ack_dispatch_seq=ack_seq,
        worker_report_time=report_time,
        router_received_time=report_time,
        cache_state_valid=cache_state_valid,
        resource_snapshot=snapshot,
    )


def make_snap_req(
    req_id: str,
    adapter_dir: str,
    input_len: int,
    max_output_len: int,
    *,
    output_count: int = 1,
    rank: int = 128,
    dispatch_seq: int = 1,
):
    return dict(
        request_id=req_id,
        adapter_dir=adapter_dir,
        input_len=input_len,
        max_output_len=max_output_len,
        output_count=output_count,
        rank=rank,
        dispatch_seq=dispatch_seq,
        finished=False,
        aborted=False,
    )


def test_mode_validation():
    validate_replication_mode('off', 'round-robin')
    validate_replication_mode('conflict', 'adapter-aware')
    with pytest.raises(ValueError):
        validate_replication_mode('legacy', 'adapter-aware')
    with pytest.raises(ValueError):
        validate_replication_mode('conflict', 'round-robin')


def test_62_trigger_two_mem_conflicts_in_4s_even_with_zero_compute_gap():
    """6.2 Soft-OR + 6.4 fix: pure memory conflict triggers even when ΔL <= 0.4."""
    ctl = ConflictReplicaController(
        num_workers=2,
        routing_capacity=C,
        w1=1.0,
        w2=0.4,
        max_lora_ratio=0.2,
        lora_ranks={'hot': 128, 'other': 16},
    )
    t0 = 100.0
    # L0 = 1.2, L1 = 1.0 -> ΔL = 0.2 <= 0.4 (inside deadband!), L_prefill_1 = 0.2 <= 1.0
    s0 = make_worker_state(0, cached_adapters={'hot'}, active_rwpt=1.2 * C, report_time=t0,
                           snapshot=make_snapshot(resident_adapter_cells={'hot': 512}, kv_live_cells=12000))
    s1 = make_worker_state(1, cached_adapters={'other'}, prefilling_rwpt=0.2 * C, active_rwpt=0.8 * C,
                           report_time=t0, snapshot=make_snapshot(resident_adapter_cells={'other': 64}, kv_live_cells=2000))
    states = {0: s0, 1: s1}
    a2w = {'hot': {0}, 'other': {1}}
    risks = {0: {'status': 'higher', 'level': 2}, 1: {'status': 'lower', 'level': 0}}

    # 1st blocked cache break -> N=1, G=1.0 -> must NOT trigger
    act1 = ctl.record_routing_decision(
        adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
        worker_states=states, adapter_to_workers=a2w,
        resource_risks=risks, mem_conflict_targets={1}, now=t0,
    )
    assert act1 is None

    # 2nd blocked cache break 0.8s later -> N=2, G=2.0 >= 1.5 -> MUST trigger despite ΔL=0.2!
    s0.worker_report_time = s1.worker_report_time = t0 + 0.8
    act2 = ctl.record_routing_decision(
        adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
        worker_states=states, adapter_to_workers=a2w,
        resource_risks=risks, mem_conflict_targets={1}, now=t0 + 0.8,
    )
    assert act2 is not None
    assert act2['adapter_dir'] == 'hot'
    assert act2['worker_id'] == 1
    assert act2['has_mem_conflict'] is True
    assert act2['protection_sec'] == 8.0
    assert act2['singleton_min_idle_sec'] == 4.0
    assert ctl.dispatched_with_mem_conflict == 1
    assert ctl.dispatched_compute_only == 0


def test_62_trigger_compute_only_three_hits_and_deadband_filtering():
    ctl = ConflictReplicaController(
        num_workers=2, routing_capacity=C, w1=1.0, w2=0.4, max_lora_ratio=0.2,
        lora_ranks={'hot': 128, 'small': 16},
    )
    t0 = 200.0
    a2w = {'hot': {0}}

    # Inside deadband: ΔL = 0.35 <= 0.4 -> never records any conflict
    for i in range(5):
        t = t0 + i * 0.3
        s0 = make_worker_state(0, cached_adapters={'hot'}, active_rwpt=0.65 * C, report_time=t,
                               snapshot=make_snapshot(resident_adapter_cells={'hot': 512}))
        s1 = make_worker_state(1, cached_adapters=set(), active_rwpt=0.30 * C, report_time=t,
                               snapshot=make_snapshot())
        assert ctl.record_routing_decision(
            adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
            worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t,
        ) is None
    assert ctl.conflict_events == 0

    # Above deadband: ΔL = 1.5 -> g = 0.4 * 1.5 = 0.6 per request -> triggers on 3rd (G = 1.8 >= 1.5)
    t1 = 210.0
    for i in range(3):
        t = t1 + i * 0.4
        s0 = make_worker_state(0, cached_adapters={'hot'}, active_rwpt=1.8 * C, report_time=t,
                               snapshot=make_snapshot(resident_adapter_cells={'hot': 512}))
        s1 = make_worker_state(1, cached_adapters=set(), prefilling_rwpt=0.1 * C, active_rwpt=0.2 * C,
                               report_time=t, snapshot=make_snapshot())
        act = ctl.record_routing_decision(
            adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
            worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t,
        )
        if i < 2:
            assert act is None
        else:
            assert act is not None
            assert act['adapter_dir'] == 'hot'
            assert act['worker_id'] == 1
            assert act['window_count'] == 3
            assert act['window_score'] == pytest.approx(1.8, abs=1e-3)
            assert act['has_mem_conflict'] is False
    assert ctl.dispatched_compute_only == 1


def test_62_window_4s_clean_expiry_mixed_trigger_and_cooldown_rollback():
    ctl = ConflictReplicaController(
        num_workers=2, routing_capacity=C, w1=1.0, w2=0.4, max_lora_ratio=0.2,
        lora_ranks={'hot': 128, 'small': 16},
    )
    a2w = {'hot': {0}}

    def states_at(t, dL=1.5):
        return {
            0: make_worker_state(0, cached_adapters={'hot'}, active_rwpt=(0.2 + dL) * C, report_time=t,
                                 snapshot=make_snapshot(resident_adapter_cells={'hot': 512})),
            1: make_worker_state(1, cached_adapters=set(), active_rwpt=0.2 * C, report_time=t,
                                 snapshot=make_snapshot()),
        }

    # t=100.0: 1 compute conflict (g=0.6)
    assert ctl.record_routing_decision(
        adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
        worker_states=states_at(100.0), adapter_to_workers=a2w, now=100.0,
    ) is None

    # t=104.5 (> 4.0s later): 1 mem conflict (g=1.0). Old t=100.0 expired -> N=1, no trigger!
    assert ctl.record_routing_decision(
        adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
        worker_states=states_at(104.5, dL=0.0), adapter_to_workers=a2w,
        mem_conflict_targets={1}, now=104.5,
    ) is None

    # t=105.0: 1 compute conflict (g=0.6) -> combines with t=104.5 -> N=2, G=1.6 >= 1.5 -> triggers!
    act = ctl.record_routing_decision(
        adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
        worker_states=states_at(105.0, dL=1.5), adapter_to_workers=a2w, now=105.0,
    )
    assert act is not None

    # Simulate send failure rollback -> releases reservation and enforces 3.0s cooldown until 108.0
    ctl.notify_preload_result('hot', 1, success=False, now=105.0)
    for t in (106.0, 106.5):
        assert ctl.record_routing_decision(
            adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
            worker_states=states_at(t, dL=0.0), adapter_to_workers=a2w,
            mem_conflict_targets={1}, now=t,
        ) is None

    # After cooldown expires at 108.1 -> triggers cleanly
    act2 = ctl.record_routing_decision(
        adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
        worker_states=states_at(108.1, dL=0.0), adapter_to_workers=a2w,
        mem_conflict_targets={1}, now=108.1,
    )
    assert act2 is not None


def test_63_priority_sublinear_size_penalty_and_small_fits_remaining_budget():
    ctl = ConflictReplicaController(
        num_workers=2, routing_capacity=C, w1=1.0, w2=0.4, max_lora_ratio=0.2,
        lora_ranks={'big_r128': 128, 'other_r128': 128, 'mid_r64': 64, 'small_r16': 16},
    )
    t = 300.0
    # Pre-seed conflict ledger while worker 1 is briefly overloaded so both cross threshold simultaneously
    s0 = make_worker_state(0, cached_adapters={'big_r128', 'small_r16'}, active_rwpt=2.5 * C,
                           report_time=t, snapshot=make_snapshot(resident_adapter_cells={'big_r128': 512, 'small_r16': 64}))
    s1_busy = make_worker_state(1, cached_adapters=set(), prefilling_rwpt=1.5 * C,
                                report_time=t, snapshot=make_snapshot())
    a2w = {'big_r128': {0}, 'small_r16': {0}}

    # Heavy r128 accumulates G=4.0 (4 mem conflicts, rwpt=2500)
    for k in range(4):
        assert ctl.record_routing_decision(
            adapter_dir='big_r128', request_rwpt=2500.0, selected_worker=0,
            worker_states={0: s0, 1: s1_busy}, adapter_to_workers=a2w,
            mem_conflict_targets={1}, now=t + 0.1 * k,
        ) is None
    # Mild r16 accumulates G=1.6 (1 mem + 1 compute 0.6, rwpt=1700)
    assert ctl.record_routing_decision(
        adapter_dir='small_r16', request_rwpt=1700.0, selected_worker=0,
        worker_states={0: s0, 1: s1_busy}, adapter_to_workers=a2w,
        mem_conflict_targets={1}, now=t + 0.4,
    ) is None
    # Now worker 1 becomes healthy! On next small_r16 conflict, BOTH big_r128 and small_r16 are eligible:
    # big_r128 priority = 4.0*(2500/C)/sqrt(8) > small_r16 priority = 1.6*(1700/C)/sqrt(1) -> big_r128 MUST win!
    t_ok = t + 0.5
    s0.worker_report_time = t_ok
    s1_ok = make_worker_state(1, cached_adapters=set(), prefilling_rwpt=0.1 * C,
                              report_time=t_ok, snapshot=make_snapshot())
    act = ctl.record_routing_decision(
        adapter_dir='small_r16', request_rwpt=1700.0, selected_worker=0,
        worker_states={0: s0, 1: s1_ok}, adapter_to_workers=a2w,
        now=t_ok,
    )
    assert act is not None
    assert act['adapter_dir'] == 'big_r128'

    # Now reserve 256 more cells on worker 1 -> 512 + 256 = 768 / 1050 used (only 282 cells left!).
    # Another r128 (512 > 282) cannot fit, so eligible mid_r64 (256 <= 282) MUST still be allowed to fit!
    ctl._protected_replicas[1]['existing_r64'] = (t_ok + 8.0, 256)
    a2w2 = {'big_r128': {0, 1}, 'other_r128': {0}, 'mid_r64': {0}, 'small_r16': {0}}
    ctl._conflicts.clear()
    ctl._conflicts[('other_r128', 1)] = ctl._conflicts.get(('other_r128', 1)) or __import__('collections').deque(
        [(t_ok, 1.0, True), (t_ok + 0.1, 1.0, True), (t_ok + 0.2, 1.0, True)]
    )
    ctl._adapter_rwpt_ema['other_r128'] = 2500.0
    ctl._conflicts[('mid_r64', 1)] = __import__('collections').deque(
        [(t_ok, 1.0, True), (t_ok + 0.1, 1.0, True)]
    )
    ctl._adapter_rwpt_ema['mid_r64'] = 2000.0
    s0.cached_adapters = {'big_r128', 'other_r128', 'mid_r64', 'small_r16'}
    s1_ok.cached_adapters = {'big_r128'}
    act_small = ctl.record_routing_decision(
        adapter_dir='mid_r64', request_rwpt=2000.0, selected_worker=0,
        worker_states={0: s0, 1: s1_ok}, adapter_to_workers=a2w2,
        now=t_ok + 0.3,
    )
    assert act_small is not None
    assert act_small['adapter_dir'] == 'mid_r64'
    assert ctl.skip_reasons['replica_budget_full'] >= 1


def test_64_health_gates_prefill_cap_aligned_kv_headroom_and_no_preemption():
    ctl = ConflictReplicaController(
        num_workers=2, routing_capacity=C, w1=1.0, w2=0.4, max_lora_ratio=0.2,
        lora_ranks={'r1': 128, 'r2': 128, 'r3': 128, 'idle1': 128, 'idle2': 128, 'idle3': 128, 'idle4': 128, 'idle5': 128, 'idle6': 85},
    )
    t0 = 400.0
    # Target GPU 1 has 2900 cells of resident idle LoRA (near 3000 cap!) and active_peak_kv = 9800.
    # Naive (15000 - 9800 - (2900+512) = 1788 < 2048) would wrongly reject;
    # Worker-aligned (15000 - 9800 - min(3000, 3412) = 2200 >= 2048) MUST PASS!
    # Also GPU 1 has L_active = 1.4 (smoothly decoding) and L_prefill = 0.4 <= 1.0 -> MUST PASS!
    idle_res = {'idle1': 512, 'idle2': 512, 'idle3': 512, 'idle4': 512, 'idle5': 512, 'idle6': 340}
    assert sum(idle_res.values()) == 2900
    snap_ok = make_snapshot(
        total_cells=15000,
        resident_adapter_cells=idle_res,
        kv_live_cells=9800,
    )
    s0 = make_worker_state(0, cached_adapters={'r1', 'r2', 'r3'}, active_rwpt=3.5 * C, report_time=t0,
                           snapshot=make_snapshot(resident_adapter_cells={'r1': 512, 'r2': 512, 'r3': 512}))
    s1 = make_worker_state(1, cached_adapters=set(idle_res), prefilling_rwpt=0.4 * C, active_rwpt=1.0 * C,
                           report_time=t0, snapshot=snap_ok)
    a2w = {'r1': {0}, 'r2': {0}, 'r3': {0}, **{k: {1} for k in idle_res}}

    # Trigger r1 via 2 mem conflicts -> passes aligned KV headroom & prefill cap!
    ctl.record_routing_decision(adapter_dir='r1', request_rwpt=2500.0, selected_worker=0,
                                worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                mem_conflict_targets={1}, now=t0)
    act1 = ctl.record_routing_decision(adapter_dir='r1', request_rwpt=2500.0, selected_worker=0,
                                       worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                       mem_conflict_targets={1}, now=t0 + 0.2)
    assert act1 is not None and act1['adapter_dir'] == 'r1'
    # Router gate uses 2048, while Worker execution guard uses 1024 hysteresis cushion (2048 // 2)
    assert ctl.get_stats()['kv_headroom_cells'] == 2048
    assert ctl.get_stats()['worker_kv_headroom_cells'] == 1024
    assert act1['kv_headroom_cells'] == 1024
    # Simulate Worker 1 completing preload of r1 (protection stays active for full 8.0s)
    s1.cached_adapters.add('r1')
    a2w['r1'].add(1)

    # If active_peak_kv rises to 10200 -> 15000 - 10200 - 3000 = 1800 < 2048 -> MUST skip!
    s1_tight = make_worker_state(1, cached_adapters=set(idle_res), prefilling_rwpt=0.2 * C,
                                 report_time=t0 + 0.4,
                                 snapshot=make_snapshot(total_cells=15000, resident_adapter_cells=idle_res, kv_live_cells=10200))
    s0.worker_report_time = t0 + 0.4
    ctl.record_routing_decision(adapter_dir='r2', request_rwpt=2500.0, selected_worker=0,
                                worker_states={0: s0, 1: s1_tight}, adapter_to_workers=a2w,
                                mem_conflict_targets={1}, now=t0 + 0.4)
    act_tight = ctl.record_routing_decision(adapter_dir='r2', request_rwpt=2500.0, selected_worker=0,
                                            worker_states={0: s0, 1: s1_tight}, adapter_to_workers=a2w,
                                            mem_conflict_targets={1}, now=t0 + 0.5)
    assert act_tight is None
    assert ctl.skip_reasons['insufficient_kv_headroom'] >= 1

    # Once KV clears, r2 succeeds (2 x 512 = 1024 <= 1050 sub-cap!)
    s0.worker_report_time = s1.worker_report_time = t0 + 0.6
    act2 = ctl.record_routing_decision(adapter_dir='r2', request_rwpt=2500.0, selected_worker=0,
                                       worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                       mem_conflict_targets={1}, now=t0 + 0.6)
    assert act2 is not None and act2['adapter_dir'] == 'r2'
    # Simulate Worker 1 completing preload of r2 (now 1024/1050 protected for 8.0s)
    s1.cached_adapters.add('r2')
    a2w['r2'].add(1)

    # r3 at t0 + 2.0 (inside 8s protection window!) -> strict NO preemption -> skipped (replica_budget_full)
    s0.worker_report_time = s1.worker_report_time = t0 + 2.0
    ctl.record_routing_decision(adapter_dir='r3', request_rwpt=2500.0, selected_worker=0,
                                worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                mem_conflict_targets={1}, now=t0 + 2.0)
    act3_blocked = ctl.record_routing_decision(adapter_dir='r3', request_rwpt=2500.0, selected_worker=0,
                                               worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                               mem_conflict_targets={1}, now=t0 + 2.2)
    assert act3_blocked is None
    assert ctl.skip_reasons['replica_budget_full'] >= 1

    # At t0 + 9.0 (past 8s protection expiry of r1/r2) -> r3 now succeeds cleanly!
    s0.worker_report_time = s1.worker_report_time = t0 + 9.0
    ctl.record_routing_decision(adapter_dir='r3', request_rwpt=2500.0, selected_worker=0,
                                worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                mem_conflict_targets={1}, now=t0 + 9.0)
    act3_ok = ctl.record_routing_decision(adapter_dir='r3', request_rwpt=2500.0, selected_worker=0,
                                          worker_states={0: s0, 1: s1}, adapter_to_workers=a2w,
                                          mem_conflict_targets={1}, now=t0 + 9.2)
    assert act3_ok is not None and act3_ok['adapter_dir'] == 'r3'


def test_64_multi_gpu_bottleneck_health_and_zero_singleton_loss_preference():
    ctl = ConflictReplicaController(
        num_workers=3, routing_capacity=C, w1=1.0, w2=0.4, max_lora_ratio=0.2,
        lora_ranks={'hot': 128, 'dup': 128, 's1': 128, 's2': 128, 's3': 128, 's4': 128, 's5': 128, 's6': 128},
    )
    t0 = 500.0
    # 1) Bottleneck min test:
    # GPU 1: h_comp = 0.95 (L_prefill=0.05), h_mem = 2400/12000 = 0.20 -> min = 0.20 (avg 0.575)
    # GPU 2: h_comp = 0.65 (L_prefill=0.35), h_mem = 7200/12000 = 0.60 -> min = 0.60 (avg 0.625)
    s0 = make_worker_state(0, cached_adapters={'hot'}, active_rwpt=3.0 * C, report_time=t0,
                           snapshot=make_snapshot(resident_adapter_cells={'hot': 512}))
    s1 = make_worker_state(1, cached_adapters=set(), prefilling_rwpt=0.05 * C, report_time=t0,
                           snapshot=make_snapshot(total_cells=15000, kv_live_cells=12088))  # headroom=2400 -> h_mem=0.20
    s2 = make_worker_state(2, cached_adapters=set(), prefilling_rwpt=0.35 * C, report_time=t0,
                           snapshot=make_snapshot(total_cells=15000, kv_live_cells=7288))  # headroom=7200 -> h_mem=0.60
    a2w = {'hot': {0}}

    ctl.record_routing_decision(adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
                                worker_states={0: s0, 1: s1, 2: s2}, adapter_to_workers=a2w,
                                mem_conflict_targets={1, 2}, now=t0)
    act = ctl.record_routing_decision(adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
                                      worker_states={0: s0, 1: s1, 2: s2}, adapter_to_workers=a2w,
                                      mem_conflict_targets={1, 2}, now=t0 + 0.2)
    assert act is not None
    assert act['worker_id'] == 2  # Bottleneck min chooses GPU 2 over memory-tight GPU 1!

    # 2) Zero-singleton-loss preference test when GPU 1 and GPU 2 have identical bottleneck health:
    ctl.reset_stats()
    full_w1 = {'dup': 512, 's1': 512, 's2': 512, 's3': 512, 's4': 512, 's5': 440}  # 3000 cells, has redundant 'dup'!
    full_w2 = {'s6': 512, 's1': 512, 's2': 512, 's3': 512, 's4': 512, 's5': 440}  # 3000 cells, all singletons!
    # Make 'dup' also cached on GPU 0 (redundant!), while s1..s6 are unique to their respective cards
    a2w_tie = {
        'hot': {0},
        'dup': {0, 1},
        's1': {1}, 's2': {1}, 's3': {1}, 's4': {1}, 's5': {1},
        's6': {2},
    }
    full_w2 = {'s6': 512, 'u1': 512, 'u2': 512, 'u3': 512, 'u4': 512, 'u5': 440}
    a2w_tie.update({k: {2} for k in full_w2})
    s1_eq = make_worker_state(1, cached_adapters=set(full_w1), prefilling_rwpt=0.2 * C, report_time=t0,
                              snapshot=make_snapshot(total_cells=15000, resident_adapter_cells=full_w1, kv_live_cells=3000))
    s2_eq = make_worker_state(2, cached_adapters=set(full_w2), prefilling_rwpt=0.2 * C, report_time=t0,
                              snapshot=make_snapshot(total_cells=15000, resident_adapter_cells=full_w2, kv_live_cells=3000))
    ctl.record_routing_decision(adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
                                worker_states={0: s0, 1: s1_eq, 2: s2_eq}, adapter_to_workers=a2w_tie,
                                mem_conflict_targets={1, 2}, now=t0)
    act_tie = ctl.record_routing_decision(adapter_dir='hot', request_rwpt=2500.0, selected_worker=0,
                                          worker_states={0: s0, 1: s1_eq, 2: s2_eq}, adapter_to_workers=a2w_tie,
                                          mem_conflict_targets={1, 2}, now=t0 + 0.2)
    assert act_tie is not None
    assert act_tie['worker_id'] == 1
    assert act_tie['zero_singleton_loss'] is True
    assert 'dup' in act_tie['redundant_adapters']


def test_end_to_end_layer1_layer2_guard_layer3_conflict_closed_loop():
    """Real AdapterAwareRouter + DispatchTracker + ResourceRoutingController + ConflictReplicaController."""
    cfg = RoutingConfig(
        strategy='adapter-aware', w1=1.0, w2=0.4, w3=0.0,
        load_metric='rwpt_active', profiled_rank_beta=0.00954, routing_capacity=C,
    )
    router = AdapterAwareRouter(2, cfg)
    router.set_adapter_ranks({'hot': 128, 'other': 16})
    tracker = DispatchTracker(2, 'epoch-e2e')
    rr = ResourceRoutingController('guard', router)
    repl = ConflictReplicaController(
        num_workers=2, routing_capacity=C, w1=1.0, w2=0.4,
        max_lora_ratio=0.2, lora_ranks={'hot': 128, 'other': 16},
    )

    now = time.time()
    # GPU 0 has 'hot' cached and 2 heavy decoding requests consuming peak KV = 13500 -> reclaim_deficit
    # for incoming 1200+200=1400 request is ~400 (< emergency 2048), so Guard BLOCKS cache break!
    snap0 = make_snapshot(
        total_cells=15000,
        resident_adapter_cells={'hot': 512},
        kv_live_cells=9000,
        active_reqs=[
            make_snap_req('a1', 'hot', 6400, 1000, output_count=10, rank=128, dispatch_seq=1),
            make_snap_req('a2', 'hot', 6400, 1000, output_count=10, rank=128, dispatch_seq=2),
        ],
        protected_adapters=['hot'],
    )
    snap1 = make_snapshot(
        total_cells=15000,
        resident_adapter_cells={'other': 64},
        kv_live_cells=1000,
        active_reqs=[],
        protected_adapters=[],
    )
    ws0 = make_worker_state(0, cached_adapters={'hot'}, active_rwpt=1.0 * C, snapshot=snap0,
                            report_time=now, epoch='epoch-e2e', report_seq=1, ack_seq=2)
    ws0.current_batch_size = 2
    ws1 = make_worker_state(1, cached_adapters={'other'}, active_rwpt=0.1 * C, snapshot=snap1,
                            report_time=now, epoch='epoch-e2e', report_seq=1, ack_seq=0)
    tracker.reserve(0, 'a1', 6000, int(6000 * (1 + 0.00954 * 128)))
    tracker.reserve(0, 'a2', 6000, int(6000 * (1 + 0.00954 * 128)))
    assert tracker.accept_report(ws0)
    assert tracker.accept_report(ws1)
    router.update_worker_state(0, tracker.effective_state(0, 'rwpt_active'))
    router.update_worker_state(1, tracker.effective_state(1, 'rwpt_active'))

    actions = []
    for idx in range(2):
        ts = time.time()
        router.worker_states[0].worker_report_time = ts
        router.worker_states[1].worker_report_time = ts
        req = dict(
            request_id=f'incoming-{idx}',
            adapter_dir='hot',
            prompt_ids=[1] * 1200,
            sampling_params={'max_new_tokens': 200},
        )
        wid = router.select_worker(
            'hot',
            refine_worker=lambda b, c: rr.refine_worker(req, b, c, router, tracker),
        )
        assert wid == 0  # Guard blocks cache break to preserve affinity!
        assert rr.last_decision['mem_conflict_targets'] == [1]
        act = repl.record_routing_decision(
            adapter_dir='hot',
            request_rwpt=1200 * (1 + 0.00954 * 128),
            selected_worker=wid,
            worker_states=router.worker_states,
            adapter_to_workers=router.adapter_to_workers,
            resource_risks=rr.last_decision['risks'],
            mem_conflict_targets=rr.last_decision['mem_conflict_targets'],
            now=ts,
        )
        actions.append(act)

    assert rr.blocked_cache_breaks == 2
    assert actions[0] is None
    assert actions[1] is not None
    assert actions[1]['worker_id'] == 1
    assert actions[1]['adapter_dir'] == 'hot'
    assert actions[1]['has_mem_conflict'] is True
    stats = repl.get_stats()
    assert stats['protocol'] == REPL_PROTOCOL
    assert stats['dispatched_preloads'] == 1
    assert stats['dispatched_by_rank'] == {'128': 1}


def test_performance_run_receipt_validation_for_replication_mode(tmp_path):
    """Verify performance_run accepts replication_mode='conflict' receipts and rejects mismatches."""
    model_dir = tmp_path / 'base'
    model_dir.mkdir()
    ad_dir = tmp_path / 'ad0'
    ad_dir.mkdir()
    config = ExperimentConfig(
        routing_strategy='adapter-aware',
        alpha=1.0,
        req_rate=5.0,
        duration=200,
        num_adapters=10,
        num_workers=2,
        gpu_ids='0,1',
        num_token=15000,
        routing_w1=1.0,
        routing_w2=0.4,
        routing_w3=0.0,
        load_metric='rwpt_active',
        profiled_rank_beta=0.00954,
        routing_capacity=C,
        resource_routing_mode='guard',
        replication_mode='conflict',
    )
    config.validate()
    assert '--replication-mode' in config.to_server_args()
    assert 'conflict' in config.to_server_args()

    plan = dict(
        base_model=str(model_dir),
        adapter_sources={16: str(ad_dir), 64: str(ad_dir), 128: str(ad_dir)},
        startup=dict(cpu_adapter_cache=False, batch_max_tokens=8192),
    )
    aliases = performance_run.expected_adapters(config, plan)
    now = time.time()
    snap = dict(
        version=1,
        run_id='run-1',
        router_pid=1234,
        routing_epoch='ep-1',
        model_dir=str(model_dir.resolve()),
        registered_adapters_sha256=performance_run.json_digest(aliases),
        registered_adapter_count=len(aliases),
        num_token=15000,
        max_lora_ratio=0.2,
        cpu_adapter_cache_requested=False,
        serving_limits=dict(batch_max_tokens=8192),
        replication_enabled=True,
        replication_mode='conflict',
        replication=dict(protocol=REPL_PROTOCOL, mode='conflict', dispatched_preloads=3),
        routing_shadow_settings=None,
        batch_forecast_settings=None,
        resource_shadow_settings=None,
        resource_routing=dict(mode='guard'),
        routing=dict(
            w1=1.0, w2=0.4, w3=0.0,
            load_metric='rwpt_active',
            profiled_rank_beta=0.00954,
            routing_capacity=C,
            capacity=C,
            resource_routing_mode='guard',
            replication_mode='conflict',
        ),
        workers={
            '0': dict(
                is_healthy=True, cache_state_valid=True, report_seq=1,
                ack_dispatch_seq=0, issued_dispatch_seq=0, routing_epoch='ep-1',
                profiled_rank_beta=0.00954, queue_length=0, waiting=0, prefilling=0,
                active=0, cached_adapter_count=0, pending_dispatch_count=0,
                uncertain_dispatch_count=0, worker_report_time=now, router_received_time=now,
            ),
            '1': dict(
                is_healthy=True, cache_state_valid=True, report_seq=1,
                ack_dispatch_seq=0, issued_dispatch_seq=0, routing_epoch='ep-1',
                profiled_rank_beta=0.00954, queue_length=0, waiting=0, prefilling=0,
                active=0, cached_adapter_count=0, pending_dispatch_count=0,
                uncertain_dispatch_count=0, worker_report_time=now, router_received_time=now,
            ),
        },
    )
    stats = dict(
        routing_strategy='adapter-aware',
        num_workers=2,
        gpu_ids=[0, 1],
        timestamp=now,
        total_requests=0,
        failed_requests=0,
        worker_request_counts={'0': 0, '1': 0},
        performance_snapshot=snap,
    )
    performance_run.check_snapshot(
        stats, config, plan, 'run-1', now - 1.0, expected_count=0,
    )

    # Mismatched replication_enabled=False must fail validation
    bad_snap = dict(snap, replication_enabled=False)
    with pytest.raises(ValueError, match='replication'):
        performance_run.check_snapshot(
            dict(stats, performance_snapshot=bad_snap), config, plan, 'run-1',
            now - 1.0, expected_count=0,
        )

    # Mismatched replication_mode='off' must fail validation
    bad_routing = dict(snap['routing'], replication_mode='off')
    with pytest.raises(ValueError, match='replication mode'):
        performance_run.check_snapshot(
            dict(stats, performance_snapshot=dict(snap, routing=bad_routing)), config, plan, 'run-1',
            now - 1.0, expected_count=0,
        )


def test_polish_cross_adapter_risk_isolation_and_2s_inflight_recovery():
    """Verify #1 (unrelated request risks don't block other candidates) and #3 (2.0s inflight timeout)."""
    ctl = ConflictReplicaController(
        num_workers=2, routing_capacity=C, w1=1.0, w2=0.4, max_lora_ratio=0.2,
        lora_ranks={'hot_r128': 128, 'huge_r16': 16},
    )
    assert ctl.inflight_timeout_s == 2.0
    t0 = 600.0
    s0 = make_worker_state(0, cached_adapters={'hot_r128', 'huge_r16'}, active_rwpt=2.5 * C,
                           report_time=t0, snapshot=make_snapshot(resident_adapter_cells={'hot_r128': 512, 'huge_r16': 64}))
    s1_busy = make_worker_state(1, cached_adapters=set(), prefilling_rwpt=1.5 * C,
                                report_time=t0, snapshot=make_snapshot(kv_live_cells=2000))
    a2w = {'hot_r128': {0}, 'huge_r16': {0}}

    # Trigger hot_r128 while worker 1 is briefly prefill-busy
    for k in range(2):
        assert ctl.record_routing_decision(
            adapter_dir='hot_r128', request_rwpt=2500.0, selected_worker=0,
            worker_states={0: s0, 1: s1_busy}, adapter_to_workers=a2w,
            mem_conflict_targets={1}, now=t0 + 0.1 * k,
        ) is None

    # Next request is an UNRELATED 'huge_r16' whose own Layer 2 risk says worker 1 is 'higher'
    # (e.g. huge prompt), while worker 1's actual snapshot is completely healthy (kv_live=2000, L_prefill=0.1).
    # hot_r128 MUST NOT be blocked by huge_r16's unrelated per-request risk!
    t1 = t0 + 0.3
    s0.worker_report_time = t1
    s1_ok = make_worker_state(1, cached_adapters=set(), prefilling_rwpt=0.1 * C,
                              report_time=t1, snapshot=make_snapshot(kv_live_cells=2000))
    act = ctl.record_routing_decision(
        adapter_dir='huge_r16', request_rwpt=3000.0, selected_worker=0,
        worker_states={0: s0, 1: s1_ok}, adapter_to_workers=a2w,
        resource_risks={0: {'status': 'higher', 'level': 2}, 1: {'status': 'higher', 'level': 2}},
        now=t1,
    )
    assert act is not None
    assert act['adapter_dir'] == 'hot_r128'
    assert ('hot_r128', 1) in ctl._inflight_preloads
    assert 'hot_r128' in ctl._protected_replicas[1]

    # If Worker 1 silently skipped the preload, after 2.0s inflight_timeout_s both inflight &
    # reserved sub-budget MUST auto-release!
    t2 = t1 + 2.1
    s0.worker_report_time = s1_ok.worker_report_time = t2
    ctl.record_routing_decision(
        adapter_dir='huge_r16', request_rwpt=1500.0, selected_worker=0,
        worker_states={0: s0, 1: s1_ok}, adapter_to_workers=a2w, now=t2,
    )
    assert ('hot_r128', 1) not in ctl._inflight_preloads
    assert 'hot_r128' not in ctl._protected_replicas[1]
    assert ctl.inflight_expired_count == 1


def test_popularity_baseline_triggers_on_raw_qps_without_conflict_or_kv_gate():
    """Verify --replication-mode popularity triggers purely on QPS without conflict/KV/singleton guards."""
    validate_replication_mode('popularity', 'adapter-aware')
    ctl = ConflictReplicaController(
        num_workers=2, mode='popularity', routing_capacity=C, w1=1.0, w2=0.4,
        max_lora_ratio=0.2, lora_ranks={'hot_r128': 128, 'hot_r16': 16},
        window_s=4.0, popularity_min_count=4, cooldown_s=3.0, protection_sec=8.0,
    )
    t0 = 700.0
    # Zero load gap AND tight KV on Worker 1 (kv_headroom < 2048) — conflict mode would NEVER trigger here,
    # while QPS popularity baseline MUST trigger on the 4th arrival in 4.0s!
    s0 = make_worker_state(
        0, cached_adapters={'hot_r128'}, active_rwpt=0.0, report_time=t0,
        snapshot=make_snapshot(resident_adapter_cells={'hot_r128': 512}, kv_live_cells=2000),
    )
    s1_kv_tight = make_worker_state(
        1, cached_adapters=set(), active_rwpt=0.0, report_time=t0,
        snapshot=make_snapshot(kv_live_cells=13500),  # headroom ~ 1500 - 512 = 988 < 2048
    )
    a2w = {'hot_r128': {0}}

    for k in range(3):
        s0.worker_report_time = s1_kv_tight.worker_report_time = t0 + 0.1 * k
        act = ctl.record_routing_decision(
            adapter_dir='hot_r128', request_rwpt=2500.0, selected_worker=0,
            worker_states={0: s0, 1: s1_kv_tight}, adapter_to_workers=a2w,
            now=t0 + 0.1 * k,
        )
        assert act is None

    t_trig = t0 + 0.3
    s0.worker_report_time = s1_kv_tight.worker_report_time = t_trig
    act = ctl.record_routing_decision(
        adapter_dir='hot_r128', request_rwpt=2500.0, selected_worker=0,
        worker_states={0: s0, 1: s1_kv_tight}, adapter_to_workers=a2w,
        now=t_trig,
    )
    assert act is not None
    assert act['adapter_dir'] == 'hot_r128'
    assert act['worker_id'] == 1
    assert act['kv_headroom_cells'] == 0
    assert act['singleton_min_idle_sec'] == 0.0
    assert act['redundant_adapters'] is None
    assert act['protection_sec'] == 8.0
    stats = ctl.get_stats()
    assert stats['mode'] == 'popularity'
    assert stats['popularity_min_count'] == 4
    assert stats['popularity_qps_threshold'] == pytest.approx(1.0)
    assert stats['dispatched_preloads'] == 1
    assert stats['dispatched_by_rank'] == {'128': 1}


def test_popularity_baseline_config_and_rank_agnostic_qps_ranking():
    """Verify ExperimentConfig, mode validation, and rank-agnostic QPS ranking for popularity mode."""
    cfg = ExperimentConfig(
        routing_strategy='adapter-aware',
        alpha=1.0,
        req_rate=5.0,
        duration=200,
        num_adapters=100,
        num_workers=2,
        gpu_ids='0,1',
        num_token=15000,
        load_metric='rwpt_active',
        routing_capacity=C,
        resource_routing_mode='guard',
        replication_mode='popularity',
    )
    cfg.validate()
    srv_args = cfg.to_server_args()
    assert '--replication-mode' in srv_args
    assert srv_args[srv_args.index('--replication-mode') + 1] == 'popularity'
    with pytest.raises(ValueError, match='adapter-aware'):
        validate_replication_mode('popularity', 'round-robin')

    # Rank-agnostic QPS ranking: r16 with 5 arrivals in 4s must beat r128 with 4 arrivals
    ctl = ConflictReplicaController(
        num_workers=2, mode='popularity', routing_capacity=C, w1=1.0, w2=0.4,
        max_lora_ratio=0.2, lora_ranks={'hot_r128': 128, 'hot_r16': 16},
        window_s=4.0, popularity_min_count=4,
    )
    t0 = 800.0
    s0 = make_worker_state(0, cached_adapters={'hot_r128', 'hot_r16'}, report_time=t0, snapshot=make_snapshot())
    s1_unhealthy = make_worker_state(1, cached_adapters=set(), report_time=t0, healthy=False, snapshot=make_snapshot())
    a2w = {'hot_r128': {0}, 'hot_r16': {0}}
    for k in range(4):
        ctl.record_routing_decision(
            adapter_dir='hot_r128', request_rwpt=2500.0, selected_worker=0,
            worker_states={0: s0, 1: s1_unhealthy}, adapter_to_workers=a2w, now=t0 + 0.05 * k,
        )
    for k in range(4):
        ctl.record_routing_decision(
            adapter_dir='hot_r16', request_rwpt=500.0, selected_worker=0,
            worker_states={0: s0, 1: s1_unhealthy}, adapter_to_workers=a2w, now=t0 + 0.3 + 0.05 * k,
        )
    # Now Worker 1 becomes healthy on the 5th arrival of hot_r16 -> raw QPS picks hot_r16 (5 > 4)
    t1 = t0 + 0.6
    s0.worker_report_time = t1
    s1_ok = make_worker_state(1, cached_adapters=set(), report_time=t1, snapshot=make_snapshot())
    act = ctl.record_routing_decision(
        adapter_dir='hot_r16', request_rwpt=500.0, selected_worker=0,
        worker_states={0: s0, 1: s1_ok}, adapter_to_workers=a2w, now=t1,
    )
    assert act is not None
    assert act['adapter_dir'] == 'hot_r16'
    assert act['window_count'] == 5


def test_dlora_style_active_requests_routing_metric_and_capacity():
    """Verify --load-metric active_requests scores workers by normalized total request count (rank-blind)."""
    from slora.server.router.adapter_aware_router import AdapterAwareRouter
    from slora.server.router.dispatch_tracker import DispatchTracker
    from slora.server.router.worker_state import RoutingConfig

    cfg_default = RoutingConfig(strategy='adapter-aware', w1=1.0, w2=0.4, load_metric='active_requests')
    assert cfg_default.active_requests_capacity == pytest.approx(4.0)

    cfg = RoutingConfig(
        strategy='adapter-aware', w1=1.0, w2=0.4, load_metric='active_requests', routing_capacity=4.0
    )
    router = AdapterAwareRouter(num_workers=2, config=cfg)
    assert router.capacity_for_metric('active_requests') == pytest.approx(4.0)

    # Worker 0 caches hot_r128 with 12 active+waiting requests; Worker 1 is cold with 0 requests.
    # Score(W0) = 1.0 - 0.4*(12/4) = -0.2 < Score(W1) = 0.0 -> breaks affinity at delta_req > 10.
    router.worker_states[0] = make_worker_state(0, cached_adapters={'hot_r128'}, active_rwpt=0.0)
    router.worker_states[0].queue_length = 12
    router.worker_states[1] = make_worker_state(1, cached_adapters=set(), active_rwpt=99999.0)
    router.worker_states[1].queue_length = 0
    assert router.calculate_score(0, 'hot_r128') == pytest.approx(-0.2)
    assert router.calculate_score(1, 'hot_r128') == pytest.approx(0.0)
    # Even though Worker 1 has huge active_rwpt, active_requests is rank/RWPT-blind and picks W1!
    assert router.select_worker('hot_r128') == 1

    # When delta_req <= 10 (e.g. 8 vs 0), Score(W0) = 1.0 - 0.8 = 0.2 > 0.0 -> keeps cache affinity!
    router.worker_states[0].queue_length = 8
    assert router.select_worker('hot_r128') == 0

    # Verify DispatchTracker merges optimistic in-flight request count into queue_length
    tracker = DispatchTracker(num_workers=2, epoch='ep-dlora')
    rep0 = make_worker_state(0, cached_adapters={'hot_r128'}, active_rwpt=0.0)
    rep0.queue_length = 5
    rep0.routing_epoch = 'ep-dlora'
    rep0.report_seq = 1
    rep0.ack_dispatch_seq = 0
    assert tracker.accept_report(rep0)
    tracker.reserve(0, 'req-1', raw_tokens=1000, rwpt_tokens=2000)
    tracker.reserve(0, 'req-2', raw_tokens=1000, rwpt_tokens=2000)
    eff = tracker.effective_state(0, 'active_requests')
    assert eff.queue_length == 7
    assert eff.optimistic_request_count == 2


def test_dlora_style_replication_dual_triggers_and_share_deficit():
    """Verify --replication-mode dlora mirrors dLoRA's 90% KV + req-imbalance triggers and share-deficit selection."""
    validate_replication_mode('dlora', 'adapter-aware')
    with pytest.raises(ValueError, match='adapter-aware'):
        validate_replication_mode('dlora', 'round-robin')

    ctl = ConflictReplicaController(
        num_workers=2, mode='dlora', routing_capacity=4.0, w1=1.0, w2=0.4,
        max_lora_ratio=0.2, lora_ranks={'hot_r128': 128, 'hot_r16': 16},
        cooldown_s=3.0, protection_sec=8.0,
        dlora_demand_window_s=10.0, dlora_rebalance_interval_s=4.0,
        dlora_kv_util_threshold=0.90, dlora_req_imbalance_threshold=4.0,
    )
    t0 = 900.0
    # 1. Balanced workers (req 4 vs 4, pool 50% vs 50%) -> neither dLoRA trigger fires
    s0 = make_worker_state(
        0, cached_adapters={'hot_r128', 'hot_r16'}, report_time=t0,
        snapshot=make_snapshot(resident_adapter_cells={'hot_r128': 512, 'hot_r16': 64}, kv_live_cells=6000),
    )
    s0.queue_length = 4
    s0.pool_used_ratio = 0.50
    s1 = make_worker_state(
        1, cached_adapters=set(), report_time=t0,
        snapshot=make_snapshot(resident_adapter_cells={}, kv_live_cells=6000),
    )
    s1.queue_length = 4
    s1.pool_used_ratio = 0.50
    a2w = {'hot_r128': {0}, 'hot_r16': {0}}

    # Feed 4 arrivals for hot_r16 and 2 arrivals for hot_r128 while balanced -> no dispatch
    for k in range(4):
        s0.worker_report_time = s1.worker_report_time = t0 + 0.05 * k
        assert ctl.record_routing_decision(
            adapter_dir='hot_r16', request_rwpt=500.0, selected_worker=0,
            worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t0 + 0.05 * k,
        ) is None
    for k in range(2):
        s0.worker_report_time = s1.worker_report_time = t0 + 0.3 + 0.05 * k
        assert ctl.record_routing_decision(
            adapter_dir='hot_r128', request_rwpt=3000.0, selected_worker=0,
            worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t0 + 0.3 + 0.05 * k,
        ) is None
    assert ctl.dispatched_preloads == 0

    # 2. Trigger by request-count imbalance: W0=12 vs W1=2 (12 - 7 = 5 >= 4.0)
    # Even though hot_r128 has 6x higher RWPT, hot_r16 has higher request share (4/7 vs 3/7)
    # with identical replica share (1/2) -> rank-blind share deficit MUST select hot_r16!
    t1 = t0 + 0.5
    s0.queue_length = 12
    s1.queue_length = 2
    s0.worker_report_time = s1.worker_report_time = t1
    act = ctl.record_routing_decision(
        adapter_dir='hot_r128', request_rwpt=3000.0, selected_worker=0,
        worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t1,
    )
    assert act is not None
    assert act['adapter_dir'] == 'hot_r16'
    assert act['worker_id'] == 1
    assert act['kv_headroom_cells'] == 0
    assert act['singleton_min_idle_sec'] == 0.0
    assert act['redundant_adapters'] is None
    assert act['has_mem_conflict'] is False
    assert ctl.dlora_req_triggers == 1

    # 2b. Within global rebalance interval (4.0s), dLoRA must NOT spam back-to-back preloads
    t_spam = t1 + 0.2
    s0.worker_report_time = s1.worker_report_time = t_spam
    assert ctl.record_routing_decision(
        adapter_dir='hot_r128', request_rwpt=3000.0, selected_worker=0,
        worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t_spam,
    ) is None

    # 3. After global rebalance interval elapses (t2 = t1 + 4.5s), trigger by coarse 90% KV pool
    # threshold even when request counts are equal (6 vs 6), and target W1 has tight KV (< 2048)!
    t2 = t1 + 4.5
    s0.queue_length = 6
    s1.queue_length = 6
    s0.pool_used_ratio = 0.92
    s1.pool_used_ratio = 0.86
    s1.resource_snapshot = make_snapshot(resident_adapter_cells={'hot_r16': 64}, kv_live_cells=12800)
    s1.cached_adapters = {'hot_r16'}
    a2w = {'hot_r128': {0}, 'hot_r16': {0, 1}}
    s0.worker_report_time = s1.worker_report_time = t2
    act2 = ctl.record_routing_decision(
        adapter_dir='hot_r128', request_rwpt=3000.0, selected_worker=0,
        worker_states={0: s0, 1: s1}, adapter_to_workers=a2w, now=t2,
    )
    assert act2 is not None
    assert act2['adapter_dir'] == 'hot_r128'
    assert act2['worker_id'] == 1
    assert act2['has_mem_conflict'] is True
    assert ctl.dlora_kv_triggers == 1

    stats = ctl.get_stats()
    assert stats['mode'] == 'dlora'
    assert stats['dlora_rebalance_interval_s'] == pytest.approx(4.0)
    assert stats['dlora_kv_triggers'] == 1
    assert stats['dlora_req_triggers'] == 1
    assert stats['dispatched_preloads'] == 2
    assert stats['dispatched_by_rank'] == {'16': 1, '128': 1}


def test_dlora_style_experiment_config_and_cli_args():
    """Verify ExperimentConfig accepts active_requests + dlora and emits exact server CLI flags."""
    cfg = ExperimentConfig(
        routing_strategy='adapter-aware',
        alpha=1.0,
        req_rate=5.0,
        duration=200,
        num_adapters=100,
        num_workers=2,
        gpu_ids='0,1',
        num_token=15000,
        load_metric='active_requests',
        routing_w1=1.0,
        routing_w2=0.4,
        routing_capacity=4.0,
        resource_routing_mode='off',
        replication_mode='dlora',
    )
    cfg.validate()
    srv_args = cfg.to_server_args()
    assert srv_args[srv_args.index('--load-metric') + 1] == 'active_requests'
    assert srv_args[srv_args.index('--routing-capacity') + 1] == '4.0'
    assert srv_args[srv_args.index('--replication-mode') + 1] == 'dlora'





