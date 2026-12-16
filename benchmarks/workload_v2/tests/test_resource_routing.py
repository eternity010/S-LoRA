"""CPU unit tests for production unified-pool admission-risk routing (--resource-routing-mode)."""

import asyncio
from dataclasses import asdict
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from slora.server.router import resource_routing as prod
from slora.server.router import resource_shadow as shadow
from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.dispatch_tracker import DispatchTracker
from slora.server.router.worker_state import RoutingConfig, WorkerState
from benchmarks.routing_experiment.config import ExperimentConfig
from benchmarks.workload_v2 import performance_replay as perf
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from benchmarks.workload_v2.tests.test_performance_run import execute, lifecycle, prepared
from benchmarks.tests.test_routing_experiment.test_dispatch_accounting import manager, request
from benchmarks.tests.test_routing_experiment.test_prefill_load_visibility import worker_factory


def make_meta(rid='req-in', rank=64, length=512, max_out=128, out_cnt=0, seq=None):
    row = dict(
        request_id=rid,
        adapter_dir=f'/adapters/r{rank}',
        rank=rank,
        input_len=length,
        max_output_len=max_out,
        output_count=out_cnt,
        finished=False,
        aborted=False,
    )
    if seq is not None:
        row['dispatch_seq'] = seq
    return row


def make_state(wid=0, *, protocol=prod.PROTOCOL, run_id=None, total=4096, resident=None,
               waiting=(), active=(), prefilling=(), live=0, load=0, report_time=100.0):
    resident = {'/adapters/r64': 256} if resident is None else dict(resident)
    groups = dict(waiting=list(waiting), active=list(active), prefilling=list(prefilling))
    known = sum(groups.values(), [])
    snap = dict(
        protocol=protocol,
        valid=True,
        requests=groups,
        resident_adapter_cells=resident,
        protected_adapters=[],
        total_cells=total,
        available_cells=total - sum(resident.values()) - live,
        resident_cells=sum(resident.values()),
        kv_live_cells=live,
        limits=dict(max_total_tokens=total, batch_max_tokens=8192, running_max_req_size=1000),
    )
    if run_id is not None:
        snap['run_id'] = run_id
    return WorkerState(
        wid,
        cached_adapters=set(resident),
        pending_prefill_tokens=load,
        queue_length=len(known),
        waiting_request_count=len(waiting),
        current_batch_size=len(active),
        prefilling_request_count=len(prefilling),
        routing_epoch='epoch-1',
        report_seq=3,
        ack_dispatch_seq=max([r['dispatch_seq'] for r in known] or [0]),
        worker_report_time=report_time,
        resource_snapshot=snap,
    )


def test_default_off_captures_no_snapshot_and_rejects_shadow_conflict(worker_factory, monkeypatch):
    from slora.server.router.gpu_worker import GPUWorker
    monkeypatch.delenv(shadow.ENVIRONMENT, raising=False)
    worker, _ = worker_factory([])
    state_dict = worker._get_state_for_reporter()
    assert 'resource_snapshot' not in state_dict

    monkeypatch.setenv(shadow.ENVIRONMENT, json.dumps({
        'run_id': 'r1',
        'settings': dict(protocol=shadow.PROTOCOL, budget_model='all-known-outstanding-v1',
                         max_requests=64, max_report_age_s=0.5, beta=0.00845, w1=1.0, w2=0.4),
    }))
    args = SimpleNamespace(**dict(vars(worker.args), resource_routing_mode='guard'))
    with patch.object(GPUWorker, '_setup_gpu', lambda self: None), pytest.raises(ValueError, match='cannot be combined'):
        GPUWorker(0, 0, args)


@pytest.mark.parametrize('pool_0,pool_1,res_1,expected_guard,expected_tiered', [
    # higher (0) vs lower (1) -> both guard and tiered switch 0 -> 1
    (896, 2000, {'/adapters/r64': 256}, 1, 1),
    # higher (0) vs eviction_dependent (1: idle r128 reclaimable) -> guard stays 0, tiered switches 0 -> 1
    (896, 1400, {'/adapters/r128': 512}, 0, 1),
    # eviction_dependent (0) vs lower (1) -> guard stays 0, tiered switches 0 -> 1
    (1400, 2000, {}, 0, 1),
    # both higher -> both fall back to baseline 0
    (896, 896, {}, 0, 0),
])
def test_guard_matches_shadow_policy_and_tiered_upgrades_intermediate_tiers(
        pool_0, pool_1, res_1, expected_guard, expected_tiered, monkeypatch):
    now = 100.1
    monkeypatch.setattr(prod.time, 'time', lambda: now)

    cfg = RoutingConfig(
        strategy='adapter-aware', load_metric='rwpt_active',
        w1=1.0, w2=1.0, w3=0.0, profiled_rank_beta=0.00954, routing_capacity=8993.4,
    )
    router = AdapterAwareRouter(2, cfg)
    router.set_adapter_ranks({'/adapters/r64': 64, '/adapters/r128': 128})
    tracker = DispatchTracker(2, 'epoch-1')

    res_0 = {'/adapters/r128': 512} if pool_0 == 1400 else {'/adapters/r64': 256}
    s0 = make_state(0, total=pool_0, resident=res_0, load=0, report_time=100.0)
    s1 = make_state(1, total=pool_1, resident=res_1, load=500, report_time=100.0)
    router.update_worker_state(0, s0)
    router.update_worker_state(1, s1)

    raw_req = dict(
        request_id='req-new',
        adapter_dir='/adapters/r64',
        prompt_ids=[1] * 512,
        sampling_params=dict(max_new_tokens=128),
    )

    guard_ctl = prod.ResourceRoutingController('guard', router, cache_preserving=False)
    picked_guard = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: guard_ctl.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked_guard == expected_guard

    # Verify 100% equivalence between legacy guard mode and resource_shadow policy='resource'
    s0_sh = make_state(0, protocol=shadow.PROTOCOL, run_id='r', total=pool_0, resident=res_0, load=0, report_time=100.0)
    s1_sh = make_state(1, protocol=shadow.PROTOCOL, run_id='r', total=pool_1, resident=res_1, load=500, report_time=100.0)
    sh_settings = dict(
        protocol=shadow.PROTOCOL, budget_model='all-known-outstanding-v1',
        max_requests=256, max_report_age_s=0.5, beta=0.00954, w1=1.0, w2=1.0, policy='resource',
    )
    row = dict(
        protocol=shadow.PROTOCOL, run_id='r',
        request=make_meta('req-new', rank=64, length=512, max_out=128),
        captured_at=now, routing_epoch='epoch-1', capacity=cfg.rwpt_capacity,
        config=asdict(cfg), worker_order=[0, 1],
        workers={'0': s0_sh.to_dict(), '1': s1_sh.to_dict()},
        pending={'0': [], '1': []}, hot_selected=False,
    )
    sh_eval = shadow.evaluate(row, sh_settings)
    sh_picked = shadow.policy_decision(row, sh_eval, 'resource')['expected_worker']
    assert picked_guard == sh_picked

    tiered_ctl = prod.ResourceRoutingController('tiered', router, cache_preserving=False)
    picked_tiered = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: tiered_ctl.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked_tiered == expected_tiered


def test_cache_preserving_guard_protects_hits_and_rescues_same_cache_deficits(monkeypatch):
    now = [200.0]
    monkeypatch.setattr(prod.time, 'time', lambda: now[0])

    cfg = RoutingConfig(
        strategy='adapter-aware', load_metric='rwpt_active',
        w1=1.0, w2=0.4, w3=0.0, profiled_rank_beta=0.00954, routing_capacity=8993.4,
    )
    router = AdapterAwareRouter(2, cfg)
    router.set_adapter_ranks({'/adapters/r64': 64})
    tracker = DispatchTracker(2, 'epoch-1')
    ctl = prod.ResourceRoutingController('guard', router)

    raw_req = dict(
        request_id='req-new',
        adapter_dir='/adapters/r64',
        prompt_ids=[1] * 512,
        sampling_params=dict(max_new_tokens=128),
    )

    # Case 1: Shallow 1->0 higher (deficit < 2048) MUST NOT break cache hit!
    s0 = make_state(0, total=896, resident={'/adapters/r64': 256}, live=300, load=0, report_time=199.9)
    s1 = make_state(1, total=4096, resident={}, load=500, report_time=199.9)
    router.update_worker_state(0, s0)
    router.update_worker_state(1, s1)
    picked = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: ctl.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked == 0
    assert ctl.get_stats()['blocked_cache_breaks'] == 1
    assert ctl.get_stats()['applied_switches'] == 0

    # Case 2: Same-cache (0->0 both cold) in all_budgets_tight where W1 has >=1024 smaller KV deficit -> switches 0->1!
    w0_q = [make_meta('q0', rank=64, length=2400, max_out=400, seq=1)]
    w1_q = [make_meta('q1', rank=64, length=700, max_out=200, seq=1)]
    s0 = make_state(0, total=1500, resident={}, waiting=w0_q, load=100, report_time=199.9)
    s1 = make_state(1, total=1500, resident={}, waiting=w1_q, load=200, report_time=199.9)
    router.update_worker_state(0, s0)
    router.update_worker_state(1, s1)
    picked = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: ctl.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked == 1
    assert ctl.get_stats()['tight_deficit_switches'] == 1
    assert ctl.get_stats()['same_cache_switches'] == 1

    # Case 3: Severe 1->0 emergency stall (deficit >= 2048, target headroom >= 1536) switches once, then respects cooldown!
    w0_heavy = [make_meta('h0', rank=64, length=2600, max_out=600, seq=1)]
    s0 = make_state(0, total=1500, resident={'/adapters/r64': 256}, waiting=w0_heavy, load=0, report_time=199.9)
    s1 = make_state(1, total=4096, resident={}, load=200, report_time=199.9)
    router.update_worker_state(0, s0)
    router.update_worker_state(1, s1)
    picked_1 = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: ctl.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked_1 == 1
    assert ctl.get_stats()['cache_break_switches'] == 1

    # Within 2.0s cooldown, second 1->0 request stays on cached W0:
    now[0] = 200.5
    s0.worker_report_time = 200.4
    s1.worker_report_time = 200.4
    router.update_worker_state(0, s0)
    router.update_worker_state(1, s1)
    picked_2 = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: ctl.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked_2 == 0
    assert ctl.get_stats()['blocked_cache_breaks'] == 2

    # Case 4: Guard must NOT switch higher -> eviction_dependent (ReqQueue does not evict on admission),
    # and MUST use true retain_deficit (not reclaim_deficit) for emergency_cache_break when idle LoRAs exist!
    ctl2 = prod.ResourceRoutingController('guard', router)
    router.set_adapter_ranks({'/adapters/r64': 64, '/adapters/r128': 128})
    # W0: higher (retained_budget = 896-256 = 640, peak = 640 -> deficit 0, wait: make W0 higher with 300 deficit)
    # W1: eviction_dependent (has 512 idle r128 -> retained_budget = 1400-512-256 = 632 <= 640, reclaimed = 1144 > 640)
    s0_h = make_state(0, total=896, resident={}, live=300, load=0, report_time=200.4)
    s1_ev = make_state(1, total=1400, resident={'/adapters/r128': 512}, live=0, load=500, report_time=200.4)
    router.update_worker_state(0, s0_h)
    router.update_worker_state(1, s1_ev)
    picked_no_ev = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: ctl2.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked_no_ev == 0
    assert ctl2.get_stats()['switch_transitions'].get('higher->eviction_dependent', 0) == 0

    # W0 cached /adapters/r64 + 2048 cells of idle r128s -> reclaim_deficit < 2048,
    # BUT true retain_deficit >= 2048 (stalls ReqQueue!), while cold W1 is level=0 with headroom >= 1536 -> MUST emergency break!
    idle_loras = {'/adapters/r64': 256, '/adapters/idle1': 512, '/adapters/idle2': 512,
                  '/adapters/idle3': 512, '/adapters/idle4': 512}
    w0_stall = [make_meta('h1', rank=64, length=2400, max_out=400, seq=1)]
    s0_ev_stall = make_state(0, total=3200, resident=idle_loras, waiting=w0_stall, load=0, report_time=200.4)
    s1_free = make_state(1, total=4096, resident={}, load=200, report_time=200.4)
    router.update_worker_state(0, s0_ev_stall)
    router.update_worker_state(1, s1_free)
    picked_emg = router.select_worker(
        '/adapters/r64',
        refine_worker=lambda base, cands: ctl2.refine_worker(raw_req, base, cands, router, tracker),
    )
    assert picked_emg == 1
    assert ctl2.get_stats()['cache_break_switches'] == 1



def test_dp_manager_guard_runs_purely_in_memory_and_resets_stats(manager, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager._resource_routing_mode = 'guard'
    manager._resource_routing = prod.ResourceRoutingController('guard', manager.router)
    manager.router.set_adapter_ranks({'adapter': 64})
    now = time.time()

    # Same-cache (both cold) where W0 is higher (tight) and W1 is lower -> zero-cache-loss switch 0 -> 1
    s0 = make_state(0, total=300, resident={}, live=250, load=0, report_time=now)
    s1 = make_state(1, total=4096, resident={}, load=100, report_time=now)
    for s in (s0, s1):
        s.routing_epoch = manager._routing_epoch
        assert manager._dispatch_tracker.accept_report(s)
        manager._publish_worker_load(s.worker_id)

    req = dict(request(), request_id='r-mem-1')
    asyncio.run(manager.route_request(req))

    stats = manager._resource_routing.get_stats()
    assert stats['evaluations'] == 1
    assert stats['applied_switches'] == 1
    assert stats['same_cache_switches'] == 1
    assert stats['cache_break_switches'] == 0
    assert stats['switch_transitions'] == {'higher->lower': 1}
    assert [sender.send_json.await_count for sender in manager.request_senders] == [0, 1]
    assert manager._dispatch_tracker.pending[1][1].batch_request['request_id'] == 'r-mem-1'
    assert list(tmp_path.iterdir()) == []

    manager._reset_experiment_stats()
    assert manager._resource_routing.get_stats()['evaluations'] == 0
    assert manager._resource_routing.get_stats()['applied_switches'] == 0


def test_worker_reports_fresh_valid_snapshot_immediately_after_releasing_memory_lock(worker_factory):
    worker, snapshots = worker_factory([])
    worker._resource_routing_mode = 'guard'
    worker._routing_epoch = 'epoch-lock'
    worker._ack_dispatch_seq = 0
    worker.gpu_id = 0

    rpc = worker.model_rpc
    allocator = SimpleNamespace(tot_size=15000, cache_size=15000, can_use_mem_size=14744)
    infer_adapter = SimpleNamespace(mem_manager=allocator, current_request_count={}, protected_replicas={})
    rpc.use_rpc = False
    rpc.world_size = 1
    rpc.model = SimpleNamespace(infer_adapter=infer_adapter, model=SimpleNamespace(mem_manager=allocator))

    orig_load = worker._load_adapters.side_effect

    async def load_and_register(adapters):
        await orig_load(adapters)
        for a in adapters:
            worker.resident_adapter_cells[a] = 4 * worker.lora_ranks[a]
        worker.adapter_cache = {a: True for a in worker.resident_adapter_cells}

    worker._load_adapters = AsyncMock(side_effect=load_and_register)

    captured_before_prefill = []
    orig_prefill = rpc.prefill_batch

    async def checked_prefill(batch_id):
        # While _load_adapters held _adapter_memory_lock, periodic capture saw memory_preparation_in_progress:
        assert snapshots['load'][-1]['resource_snapshot']['valid'] is False
        assert snapshots['load'][-1]['resource_snapshot']['reason'] == 'memory_preparation_in_progress'
        # Immediately after releasing _adapter_memory_lock (before prefill starts!), report_now delivered valid=True:
        assert len(captured_before_prefill) >= 1
        snap = captured_before_prefill[-1]['resource_snapshot']
        assert snap['protocol'] == prod.PROTOCOL
        assert snap['valid'] is True
        return await orig_prefill(batch_id)

    rpc.prefill_batch = checked_prefill
    worker.state_reporter = SimpleNamespace(
        report_now=AsyncMock(side_effect=lambda: captured_before_prefill.append(worker._get_state_for_reporter()) or True),
        report_if_due=AsyncMock(return_value=False),
    )

    worker._enqueue_routed_request(dict(
        request(), adapter_dir='/adapters/rank64', routing_epoch='epoch-lock',
        dispatch_seq=1, sampling_params=dict(max_new_tokens=2, stop_sequences=[]),
    ))
    responses = asyncio.run(worker._process_requests())
    assert all(r['success'] for r in responses)
    assert len(captured_before_prefill) >= 1


def test_cli_validation_and_managed_performance_receipt(assets, lifecycle, tmp_path):
    with pytest.raises(ValueError, match='adapter-aware'):
        perf.prepare_plan(assets[0], 'trace.jsonl', routing_strategy='round-robin',
                          resource_routing_mode='guard', tokenizer=Tokenizer())
    with pytest.raises(ValueError, match='adapter-aware'):
        ExperimentConfig(
            routing_strategy='round-robin', num_adapters=100, alpha=1.0,
            req_rate=8.0, duration=10, resource_routing_mode='guard',
        ).validate()

    cfg, plan, _ = perf.prepare_plan(assets[0], 'trace.jsonl', resource_routing_mode='guard',
                                     w2=1.0, routing_capacity=8993.4, tokenizer=Tokenizer())
    assert '--resource-routing-mode' in cfg.to_server_args()
    assert cfg.resource_routing_mode == 'guard'

    # Verify managed performance_run validates server receipt and records performance_result=True
    l_cfg, l_plan, l_tok, runner = lifecycle
    l_cfg.resource_routing_mode = 'guard'
    l_plan['identity']['config'] = asdict(l_cfg)
    l_plan['input_fingerprint'] = perf.json_digest(l_plan['identity'])

    orig_get = runner.get

    def receipt(*args, **kwargs):
        data = orig_get(*args, **kwargs).json()
        data['performance_snapshot']['routing']['resource_routing_mode'] = 'guard'
        data['performance_snapshot']['resource_routing'] = dict(
            protocol=prod.PROTOCOL, mode='guard', evaluations=len(l_plan['requests']),
            comparable_decisions=len(l_plan['requests']), applied_switches=3,
        )
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    runner._local_http.get = receipt
    result, code = execute(lifecycle, tmp_path / 'prod-guard')
    assert code == 0
    assert result['performance_result'] is True
    assert result['resource_routing']['mode'] == 'guard'
    assert result['resource_routing']['applied_switches'] == 3
