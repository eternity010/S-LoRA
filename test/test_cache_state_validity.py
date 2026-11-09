"""Unknown residency must not affect health, dispatch reconciliation or cache rates."""

import argparse
import asyncio
from unittest.mock import AsyncMock

import pytest

from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.dp_manager import DataParallelRouterManager
from slora.server.router.replica_manager import ReplicaManager
from slora.server.router.worker_state import RoutingConfig, RoutingStats, WorkerState
from slora.server.router.worker_state_cache import WorkerStateCache
from slora.server.router.worker_state_reporter import WorkerStateReporter
from benchmarks.routing_experiment.runner import ExperimentRunner


@pytest.mark.parametrize('valid', [False, True])
def test_validity_survives_serialization_and_reporting(valid):
    state = WorkerState(worker_id=0, cached_adapters={'a'}, cache_state_valid=valid)
    restored = WorkerState.from_dict(state.to_dict())
    assert restored.cache_state_valid is valid
    assert restored.has_adapter('a') is valid
    reporter = WorkerStateReporter(0, state_getter=restored.to_dict)
    message = reporter._create_state_message(reporter.get_current_state())
    cache = WorkerStateCache(1)
    cache.update_from_message(message)
    assert cache.get(0).cache_state_valid is valid
    assert cache.get_workers_with_adapter('a') == ({0} if valid else set())


def test_legacy_report_remains_readable():
    assert WorkerState.from_dict({'worker_id': 0, 'cached_adapters': ['a']}).has_adapter('a')


@pytest.mark.parametrize('value', [None, 0, 1, 'false'])
def test_malformed_validity_does_not_enable_affinity(value):
    state = WorkerState.from_dict({'worker_id': 0, 'cached_adapters': ['a'], 'cache_state_valid': value})
    assert not state.has_adapter('a')


def test_unknown_cache_has_no_bonus_index_miss_or_cold_start():
    router = AdapterAwareRouter(1, RoutingConfig(w1=1, w2=.4))
    router.update_worker_state(0, WorkerState(worker_id=0, cached_adapters={'a'}, cache_state_valid=False))
    assert router.worker_states[0].is_healthy
    assert router.calculate_score(0, 'a') == 0
    assert router.get_workers_with_adapter('a') == set()
    assert router.select_worker('a') == 0
    assert router.stats.cache_unknowns == 1
    assert router.stats.cache_hits == router.stats.cache_misses == router.stats.cold_starts == 0
    router.update_worker_state(0, WorkerState(worker_id=0, cached_adapters={'a'}))
    assert router.select_worker('a') == 0
    assert router.select_worker('b') == 0
    assert router.stats.cache_hits == router.stats.cache_misses == 1
    assert router.stats.cache_hit_rate == router.stats.cache_miss_rate == .5
    assert router.get_stats()['cache_observations'] == 2
    router.reset_stats()
    assert router.stats.cache_unknowns == 0


def test_valid_to_unknown_removes_index_and_replication_does_not_guess():
    router = AdapterAwareRouter(2)
    replica = ReplicaManager(num_workers=2, capacity=3072, w1=1, w2=.4)
    for valid in [True, False, True]:
        state = WorkerState(worker_id=0, cached_adapters={'a'}, cache_state_valid=valid,
                            pending_prefill_tokens=100000, top_k_rwpt_adapters=[('a', 100000)])
        router.update_worker_state(0, state)
        replica.update_worker_state(0, state)
        assert router.get_workers_with_adapter('a') == ({0} if valid else set())
        assert replica.get_replica_distribution('a') == ({0} if valid else set())
        if not valid:
            assert asyncio.run(replica.patrol()) is None


def make_manager(strategy):
    args = argparse.Namespace(num_workers=2, gpu_ids='0,1', routing_strategy=strategy,
                              load_metric='rwpt_active', lora_dirs=[])
    return DataParallelRouterManager(args, 60000, 60001)


def apply_report(manager, message):
    manager.state_receiver = type('Receiver', (), {})()
    manager.state_receiver.recv_json = AsyncMock(side_effect=[message, asyncio.CancelledError()])
    asyncio.run(manager._process_worker_states())


def test_unknown_cache_keeps_check01_pending_load_and_can_ack_it():
    manager = make_manager('adapter-aware')
    sequence = manager._optimistically_update_worker_load(0, {
        'request_id': 'request', 'adapter_dir': 'a', 'prompt_ids': [1] * 100})
    message = dict(type='worker_state', worker_id=0, cached_adapters=['a'],
                   cache_state_valid=False, routing_epoch=manager._routing_epoch,
                   ack_dispatch_seq=0, report_seq=1)
    apply_report(manager, message)
    state = manager.router.worker_states[0]
    assert state.is_healthy and not state.cache_state_valid
    assert state.queue_length == state.optimistic_request_count == 1
    assert manager.worker_state_cache.get(0).cache_state_valid is False
    assert sequence in manager._dispatch_tracker.pending[0]
    message.update(report_seq=2, ack_dispatch_seq=sequence)
    apply_report(manager, message)
    assert not manager._dispatch_tracker.pending[0]
    assert manager.router.worker_states[0].queue_length == 0
    assert manager.router.worker_states[0].is_healthy
    message.update(report_seq=3, cache_state_valid=True, cached_adapters=['b'])
    apply_report(manager, message)
    assert manager.router.worker_states[0].has_adapter('b')
    assert not manager.router.worker_states[0].has_adapter('a')


def test_round_robin_unknown_is_not_recorded_as_a_miss():
    manager = make_manager('round-robin')
    apply_report(manager, dict(type='worker_state', worker_id=0, cache_state_valid=False,
                               cached_adapters=['a']))
    observed = manager._observe_worker_cache(0, 'a')
    assert observed is None
    manager._record_round_robin_cache_observation(observed)
    assert manager.stats['cache_unknowns'] == 1
    assert manager.stats['cache_hits'] == manager.stats['cache_misses'] == 0


def test_dp_replication_waits_for_initial_cache_reports():
    manager = make_manager('adapter-aware')
    manager._init_replica_manager()
    replica = manager.replica_manager
    assert not any(replica._cache_state_valid.values())
    replica.ema_rwpt[0] = 100
    replica.worker_top_k[0] = [('a', 100000)]
    assert asyncio.run(replica.patrol()) is None


def test_unknown_stats_are_excluded_and_reset():
    stats = RoutingStats()
    for hit in [True, False, None]:
        stats.record_request(0, hit)
    assert stats.total_requests == 3
    assert stats.cache_unknowns == 1 and stats.cache_hit_rate == .5
    stats.reset()
    assert stats.cache_unknowns == 0 and stats.cache_hit_rate == 0


def test_experiment_delta_preserves_known_observation_denominator():
    result = ExperimentRunner._calculate_stats_delta(None,
        {'cache_hits': 1, 'cache_misses': 1, 'cache_unknowns': 4},
        {'cache_hits': 2, 'cache_misses': 2, 'cache_unknowns': 9, 'cache_observations': 4})
    assert result['cache_unknowns'] == 5
    assert result['cache_observations'] == 2
    assert result['cache_hit_rate'] == .5
