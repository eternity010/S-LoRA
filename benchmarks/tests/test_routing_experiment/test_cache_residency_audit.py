"""CHECK-02 residency-equality regressions using CPU storage substitutes.

Only GPU storage/loading is substituted. Worker, RPC entry points, reporting,
dispatch reconciliation and Router scoring use production methods.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.dispatch_tracker import DispatchTracker
from slora.server.router.gpu_worker import GPUWorker
from slora.server.router.model_infer.model_rpc import ModelRpcServer
from slora.server.router.req_queue import ReqQueue
from slora.server.router.worker_state import RoutingConfig, WorkerState
from slora.server.router.worker_state_reporter import WorkerStateReporter


@pytest.fixture
def scenario(monkeypatch):
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)

    def build(evict=False, fail=False):
        resident = {'a': 256}
        pool_cells = 280 if evict else 800

        def load(adapters, prefetch=False, active_batch_adapters=None):
            if evict:
                assert sum(resident.values()) / pool_cells > .9
                assert 'a' not in (active_batch_adapters or set())
                resident.pop('a', None)
            if fail:
                raise RuntimeError('load failed after eviction')
            for adapter in adapters:
                resident[adapter.lora_dir] = adapter.r * 4

        def usage():
            return dict(total_cells=pool_cells, adapter_cells=list(resident.values()),
                        adapter_cells_by_dir=dict(resident))

        server = ModelRpcServer.__new__(ModelRpcServer)
        server.input_params = SimpleNamespace(bmm=False, no_mem_pool=False)
        server.adapters = [SimpleNamespace(lora_dir='a', r=64), SimpleNamespace(lora_dir='b', r=16)]
        server.adapter_id = {'a': 0, 'b': 1}
        server.cache = {}
        server.infer_adapter = SimpleNamespace(load_adapters=load, get_lora_memory_usage=usage,
                                               add_protection=Mock())

        async def rpc_load(adapters):
            return server.exposed_load_adapters(adapters)

        async def rpc_usage():
            return server.exposed_check_lora_memory()

        async def rpc_preload(adapter, protection):
            return server.exposed_preload_adapter(adapter, protection)

        worker = GPUWorker.__new__(GPUWorker)
        worker.worker_id = 0
        worker.args = SimpleNamespace(no_lora=False)
        worker._routing_epoch = 'audit'
        worker._ack_dispatch_seq = 0
        worker._adapter_memory_lock = None
        worker._adapter_memory_retry_at = 0.0
        worker.actual_adapter_memory_usage = worker.actual_adapter_size = 256
        worker.resident_adapter_cells = dict(resident)
        worker.adapter_cache = {'a': True}
        worker.req_queue = ReqQueue(pool_cells, 3072, 64)
        worker.current_batch = worker.prefilling_batch = None
        worker.lora_ranks = {'a': 64, 'b': 16}
        worker._profiled_rank_beta = .00845
        worker._profiled_alpha = 0.0
        worker._hidden_dim = 4096
        worker.model_rpc = SimpleNamespace(load_adapters=rpc_load, check_lora_memory=rpc_usage,
                                           preload_adapter=rpc_preload)
        worker.state_reporter = WorkerStateReporter(0, state_getter=worker._get_state_for_reporter)
        worker.state_reporter._socket = SimpleNamespace(send_json=AsyncMock())
        return worker, resident

    return build


async def normal_load(worker):
    async with worker._get_adapter_memory_lock():
        return await worker._load_adapters({'b'})


def messages(worker):
    return [call.args[0] for call in worker.state_reporter._socket.send_json.call_args_list]


def test_control_normal_load_without_eviction_ends_consistent(scenario):
    worker, resident = scenario()
    assert asyncio.run(normal_load(worker)) is True
    assert worker.resident_adapter_cells == resident == {'a': 256, 'b': 64}
    assert set(messages(worker)[-1]['cached_adapters']) == set(resident)


def test_internal_eviction_removes_false_hit_from_router_score_and_statistics(scenario):
    worker, resident = scenario(evict=True)
    assert asyncio.run(normal_load(worker)) is True
    assert worker.resident_adapter_cells == resident == {'b': 64}
    reported = WorkerState.from_dict(messages(worker)[-1])
    assert reported.cache_state_valid
    assert reported.cached_adapters == {'b'}

    tracker = DispatchTracker(1, 'audit')
    assert tracker.accept_report(reported)
    router = AdapterAwareRouter(1, RoutingConfig(w1=1, w2=.4, w3=0, load_metric='rwpt_active'))
    router.update_worker_state(0, tracker.effective_state(0, 'rwpt_active'))
    assert router.calculate_score(0, 'a') == 0.0
    assert router.select_worker('a') == 0
    assert router.stats.cache_hits == 0
    assert router.stats.cache_misses == 1
    assert 'a' not in router.adapter_to_workers
    assert 'a' not in resident


def test_preload_reports_the_new_resident_adapter(scenario):
    worker, resident = scenario()
    assert asyncio.run(worker.handle_preload_adapter('b'))['success']
    assert worker.resident_adapter_cells == resident == {'a': 256, 'b': 64}
    asyncio.run(worker.state_reporter.report_now())
    assert set(messages(worker)[-1]['cached_adapters']) == {'a', 'b'}
    assert 'b' in worker.adapter_cache and 'b' in resident


def test_failed_load_after_eviction_removes_nonresident_cache_entries(scenario):
    worker, resident = scenario(evict=True, fail=True)
    assert asyncio.run(normal_load(worker)) is False
    assert worker.resident_adapter_cells == resident == {}
    asyncio.run(worker.state_reporter.report_now())
    assert set(messages(worker)[-1]['cached_adapters']) == set()
    assert messages(worker)[-1]['cache_state_valid'] is True


def test_loading_checkpoint_reports_refreshed_directory(scenario):
    worker, resident = scenario()
    assert asyncio.run(normal_load(worker)) is True
    assert resident == {'a': 256, 'b': 64}
    snapshots = messages(worker)
    assert len(snapshots) >= 2
    assert set(snapshots[0]['cached_adapters']) == {'a', 'b'}
    assert set(snapshots[-1]['cached_adapters']) == {'a', 'b'}


@pytest.mark.parametrize('reply', [None, {}, {'adapter_cells': [256]},
    {'adapter_cells': [256], 'adapter_cells_by_dir': {'a': 64}},
    {'adapter_cells': [True], 'adapter_cells_by_dir': {'a': True}}])
def test_unavailable_or_invalid_snapshot_is_unknown_not_a_cache_hit(scenario, reply):
    worker, resident = scenario()
    worker.model_rpc.check_lora_memory = AsyncMock(return_value=reply)
    assert asyncio.run(normal_load(worker)) is True
    assert resident == {'a': 256, 'b': 64}
    state = worker.state_reporter.get_current_state()
    assert worker.resident_adapter_cells is None
    assert not state.cache_state_valid and not state.cached_adapters
    assert not state.has_adapter('a')
    assert state.is_healthy


def test_snapshot_query_failure_recovers_from_actual_residency(scenario):
    worker, resident = scenario(evict=True)
    original_query = worker.model_rpc.check_lora_memory
    worker.model_rpc.check_lora_memory = AsyncMock(side_effect=RuntimeError('query failed'))
    assert asyncio.run(normal_load(worker)) is True
    assert resident == {'b': 64}
    assert not worker.state_reporter.get_current_state().cache_state_valid
    worker.model_rpc.check_lora_memory = original_query
    assert asyncio.run(worker._update_actual_adapter_usage())
    state = worker.state_reporter.get_current_state()
    assert state.cache_state_valid and state.cached_adapters == {'b'}
    assert set(worker.adapter_cache) == {'b'}


def test_state_is_unknown_while_load_is_suspended(scenario):
    worker, _ = scenario()
    original_load = worker.model_rpc.load_adapters

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def suspended_load(adapters):
            entered.set()
            await release.wait()
            await original_load(adapters)

        worker.model_rpc.load_adapters = suspended_load
        task = asyncio.create_task(normal_load(worker))
        await entered.wait()
        state = worker.state_reporter.get_current_state()
        assert not state.cache_state_valid and not state.cached_adapters
        assert state.is_healthy
        release.set()
        assert await task
        assert worker.state_reporter.get_current_state().cached_adapters == {'a', 'b'}

    asyncio.run(run())


def test_cancelled_load_refreshes_partial_eviction(scenario):
    worker, resident = scenario()

    async def cancelled_load(adapters):
        resident.clear()
        raise asyncio.CancelledError()

    worker.model_rpc.load_adapters = cancelled_load
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(normal_load(worker))
    state = worker.state_reporter.get_current_state()
    assert state.cache_state_valid and not state.cached_adapters
    assert worker.adapter_cache == {}


@pytest.mark.parametrize('fail', [False, True])
def test_reset_uses_actual_snapshot_even_after_partial_failure(scenario, fail):
    worker, resident = scenario()

    async def clear():
        resident.clear()
        if fail:
            raise RuntimeError('clear failed after eviction')

    worker.model_rpc.clear_all_adapters = clear
    result = asyncio.run(worker.reset_adapter_cache())
    assert result['success'] is (not fail)
    state = worker.state_reporter.get_current_state()
    assert state.cache_state_valid and not state.cached_adapters
    assert worker.adapter_cache == {}


def test_explicit_eviction_refreshes_directory(scenario):
    worker, resident = scenario()

    async def evict(**kwargs):
        resident.clear()
        return {'evicted': True, 'evicted_adapters': ['a']}

    worker.model_rpc.trigger_threshold_eviction = evict
    assert asyncio.run(worker._evict_adapters())['evicted']
    state = worker.state_reporter.get_current_state()
    assert state.cache_state_valid and not state.cached_adapters
    assert worker.adapter_cache == {}


@pytest.mark.parametrize('mode', ['bmm', 'no_mem_pool'])
def test_other_backends_keep_legacy_directory(scenario, mode):
    worker, _ = scenario()
    setattr(worker.args, mode, True)
    assert asyncio.run(normal_load(worker)) is True
    assert worker.state_reporter.get_current_state().cached_adapters == {'a', 'b'}


def test_reporting_uses_snapshot_without_an_extra_rpc(scenario):
    worker, _ = scenario()
    query = AsyncMock(return_value={'adapter_cells': [256], 'adapter_cells_by_dir': {'a': 256}})
    worker.model_rpc.check_lora_memory = query
    assert asyncio.run(worker._update_actual_adapter_usage())
    for _ in range(5):
        assert worker.state_reporter.get_current_state().cached_adapters == {'a'}
    assert query.await_count == 1


def test_failed_preload_reports_actual_post_eviction_snapshot(scenario):
    worker, resident = scenario(evict=True, fail=True)
    assert asyncio.run(worker.handle_preload_adapter('b'))['success'] is False
    assert resident == {}
    state = WorkerState.from_dict(messages(worker)[-1])
    assert state.cache_state_valid and not state.cached_adapters
    assert worker.adapter_cache == {}


def test_no_lora_reports_verified_empty_cache_without_querying(scenario):
    worker, _ = scenario()
    worker.args.no_lora = True
    worker.model_rpc.check_lora_memory = AsyncMock(side_effect=AssertionError('unexpected query'))
    assert asyncio.run(worker._update_actual_adapter_usage())
    state = worker.state_reporter.get_current_state()
    assert state.cache_state_valid and not state.cached_adapters
    assert worker.adapter_cache == {}
    worker.model_rpc.check_lora_memory.assert_not_awaited()
