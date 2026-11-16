"""CPU-only same-state diagnostics, ledger reconstruction and managed isolation."""

import asyncio
import copy
from dataclasses import replace
import json
import os
import random
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks.workload_v2 import performance_replay as perf
from benchmarks.workload_v2 import performance_run as managed
from benchmarks.workload_v2 import routing_shadow as entry
from benchmarks.workload_v2.common import sha256, write_json
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from benchmarks.workload_v2.tests.test_performance_run import execute, lifecycle, prepared
from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.dispatch_tracker import DispatchTracker
from slora.server.router.dp_manager import DataParallelRouterManager
from slora.server.router.routing_shadow import (
    ENVIRONMENT, METRICS, PROTOCOL, RoutingShadowRecorder, analyze, capture, evaluate)
from slora.server.router.worker_state import RoutingConfig, WorkerState


def settings(metric='rwpt_active'):
    return dict(protocol=PROTOCOL, actual_metric=metric, w1=1., beta=.00954,
                tc_w2=.725012, rwpt_w2=.4, max_report_age_s=5.)


def router_and_tracker(metric='rwpt_active', states=None):
    router = AdapterAwareRouter(2, RoutingConfig(load_metric=metric, profiled_rank_beta=.00954,
        w1=1, w2=settings(metric)['tc_w2' if metric == METRICS[0] else 'rwpt_w2'],
        batch_max_tokens=3072, hot_adapter_threshold=1e9))
    router.set_adapter_ranks({'target': 128})
    tracker = DispatchTracker(2, 'epoch')
    states = states or [WorkerState(worker_id=0, pending_raw_tokens=1000, pending_prefill_tokens=2200),
                        WorkerState(worker_id=1, pending_raw_tokens=1100, pending_prefill_tokens=1200)]
    for state in states:
        state = replace(state, report_seq=1, routing_epoch='epoch', ack_dispatch_seq=0,
                        worker_report_time=time.time(), router_received_time=time.time())
        assert tracker.accept_report(state)
        router.update_worker_state(state.worker_id, tracker.effective_state(state.worker_id, metric))
    return router, tracker


def request():
    return dict(request_id='test', adapter_dir='target', prompt_ids=[1] * 32)


def completed_record():
    return dict(request_id='test', adapter_dir='target', input_len=32, rank=128)


def decision(router, tracker, req=None):
    snap = capture(router, req or request(), tracker)
    worker = router.select_worker('target')
    snap.update(actual_worker=worker, attempt=0, hot_selected=False)
    return dict(snap, sequence=1, comparison=evaluate(snap, settings(router.config.load_metric)))


@pytest.mark.parametrize('metric', METRICS)
def test_both_pending_contributions_survive_metric_specific_live_view(metric):
    router, tracker = router_and_tracker(metric)
    tracker.reserve(0, 'previous', 100, 222)
    router.update_worker_state(0, tracker.effective_state(0, metric))
    before = copy.deepcopy((router.worker_states, tracker.pending, router.config, router.stats))
    snap = capture(router, request(), tracker)
    state = snap['workers']['0']
    assert state['pending_raw_tokens'] == 1100
    assert state['pending_prefill_tokens'] == 2422
    assert state['optimistic_raw_tokens'] == 100 and state['optimistic_prefill_tokens'] == 222
    snap.update(actual_worker=router.select_worker('target'), hot_selected=False)
    after_select = copy.deepcopy((router.worker_states, tracker.pending, router.config, router.stats))
    assert evaluate(snap, settings(metric))['actual_policy_agrees']
    assert after_select == (router.worker_states, tracker.pending, router.config, router.stats)
    assert before[:3] == after_select[:3]


def test_rank_changes_choice_and_cache_can_mask_it():
    router, tracker = router_and_tracker()
    snap = decision(router, tracker)
    assert snap['comparison']['choice_disagrees']
    assert snap['comparison']['load_only_choice_disagrees']
    router.worker_states[0].cached_adapters.add('target')
    snap = decision(router, tracker)
    assert snap['comparison']['cache_masks_load_disagreement']
    assert not snap['comparison']['choice_disagrees']


@pytest.mark.parametrize('metric', METRICS)
def test_randomized_production_parity_and_stable_ties(metric):
    rng = random.Random(2027)
    for case in range(80):
        states = [WorkerState(worker_id=wid, queue_length=rng.randrange(0, 140),
            pending_raw_tokens=rng.randrange(0, 4000), pending_prefill_tokens=rng.randrange(0, 8000),
            prefilling_raw_tokens=rng.randrange(0, 1000), prefilling_rwpt_tokens=rng.randrange(0, 2000),
            current_batch_prompt_tokens=rng.randrange(0, 4000), active_rwpt_tokens=rng.randrange(0, 8000),
            cached_adapters={'target'} if rng.randrange(2) else set()) for wid in range(2)]
        if case == 0:
            states = [WorkerState(worker_id=wid) for wid in range(2)]
        router, tracker = router_and_tracker(metric, states)
        if case % 2:
            router.worker_states = dict(reversed(list(router.worker_states.items())))
        row = decision(router, tracker)
        assert row['comparison']['actual_policy_agrees'] is True


@pytest.mark.parametrize('damage,reason', [('cache', 'unknown_cache'), ('stale', 'missing_or_stale_report'),
    ('epoch', 'wrong_report_epoch'), ('hot', 'hot_adapter_round_robin')])
def test_non_comparable_paths_are_explicit(damage, reason):
    router, tracker = router_and_tracker()
    snap = decision(router, tracker)
    if damage == 'cache':
        snap['workers']['0']['cache_state_valid'] = False
    elif damage == 'stale':
        snap['workers']['0']['worker_report_time'] -= 6
    elif damage == 'epoch':
        snap['workers']['0']['routing_epoch'] = 'old'
    else:
        snap['hot_selected'] = True
    result = evaluate(snap, settings())
    assert not result['comparable'] and reason in result['exclusion_reasons']


def test_capture_rejects_an_unpublished_reservation():
    router, tracker = router_and_tracker()
    tracker.reserve(0, 'unpublished', 100, 200)
    with pytest.raises(ValueError, match='ledger differ'):
        capture(router, request(), tracker)


def test_all_over_limit_uses_production_score_fallback_and_health_filter():
    router, tracker = router_and_tracker(states=[WorkerState(worker_id=0, queue_length=120),
        WorkerState(worker_id=1, queue_length=130, cached_adapters={'target'})])
    row = decision(router, tracker)
    assert row['comparison']['queue_limit_fallback']
    assert row['comparison']['actual_policy_agrees'] and row['actual_worker'] == 1
    router.worker_states[0].is_healthy = False
    row = decision(router, tracker)
    assert row['comparison']['candidates'] == [1]


def test_single_candidate_is_not_evidence_of_policy_equivalence(tmp_path):
    router, tracker = router_and_tracker()
    router.worker_states[1].is_healthy = False
    row = decision(router, tracker)
    path = tmp_path / 'shadow.jsonl'
    path.write_text(json.dumps(row) + '\n')
    report = analyze(path, [completed_record()], settings())
    assert report['status'] == 'incomplete'
    assert report['choice_disagreement_rate'] is None


def test_environment_is_default_off_and_evidence_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.delenv(ENVIRONMENT, raising=False)
    assert RoutingShadowRecorder.from_environment(None) is None
    router, tracker = router_and_tracker()
    path = tmp_path / 'shadow.jsonl'
    recorder = RoutingShadowRecorder(path, settings(), router)
    snap = capture(router, request(), tracker)
    recorder.record(snap, router, router.select_worker('target'), 0, time.perf_counter())
    report = analyze(path, [completed_record()], settings())
    assert report['status'] == 'passed' and report['choice_disagreement_rate'] == 1
    assert not report['performance_result']
    with pytest.raises(FileExistsError):
        RoutingShadowRecorder(path, settings(), router)


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'score', 'actual', 'length', 'retry'])
def test_analyzer_rejects_missing_or_changed_evidence(tmp_path, damage):
    router, tracker = router_and_tracker()
    row = decision(router, tracker)
    rows = [row]
    if damage == 'missing':
        rows = []
    elif damage == 'duplicate':
        rows.append(dict(row, sequence=2))
    elif damage == 'score':
        row['comparison']['policies']['rwpt_active']['workers']['0']['score'] += 1
    elif damage == 'actual':
        row['actual_worker'] = 0
    elif damage == 'length':
        row['prompt_len'] += 1
    else:
        row['attempt'] = 1
    path = tmp_path / 'shadow.jsonl'
    path.write_text(''.join(json.dumps(value) + '\n' for value in rows))
    with pytest.raises(ValueError):
        analyze(path, [completed_record()], settings())


def test_prepare_uses_training_only_and_binds_diagnostic_identity(assets):
    dataset, manifest, rows = assets
    (dataset / 'holdout.jsonl').write_bytes((dataset / 'trace.jsonl').read_bytes())
    manifest['traces'].append(dict(manifest['traces'][0], trace_path='holdout.jsonl', window_id='w01'))
    manifest['file_sha256']['holdout.jsonl'] = sha256(dataset / 'holdout.jsonl')
    write_json(dataset / 'dataset_manifest.json', manifest)
    write_json(dataset / 'audit_report.json', dict(status='passed', errors=[], warnings=[], source_verified=True,
        manifest_sha256=sha256(dataset / 'dataset_manifest.json')))
    config, plan, _ = entry.prepare(dataset, 'holdout.jsonl', 'trace.jsonl',
        actual_metric='token_count_active', tokenizer=Tokenizer())
    calibration = plan['routing_shadow']['calibration']
    assert calibration['raw_prompt_tokens'] == sum(row['input_len'] for row in rows)
    assert config.routing_w2 == round(.4 * calibration['ratio'], 6)
    assert plan['identity']['routing_shadow'] == plan['routing_shadow']
    assert plan['input_fingerprint'] == perf.json_digest(plan['identity'])
    plan['routing_shadow'] = dict(plan['routing_shadow'], tc_w2=99)
    with pytest.raises(ValueError, match='Shadow identity'):
        perf.validate_plan(plan)


def test_normal_performance_suppresses_inherited_shadow(lifecycle, tmp_path, monkeypatch):
    monkeypatch.setenv(ENVIRONMENT, 'old-value')
    runner = lifecycle[-1]
    original = runner._start_server
    def start(config):
        assert ENVIRONMENT not in os.environ
        original(config)
    runner._start_server = start
    summary, code = execute(lifecycle, tmp_path / 'run')
    assert code == 0 and summary['performance_result']
    assert os.environ[ENVIRONMENT] == 'old-value'


def test_managed_diagnostic_is_never_a_performance_result(lifecycle, tmp_path):
    config, plan, tokenizer, runner = lifecycle
    options = settings()
    # Fixture plans use the same default RWPT policy as the diagnostic.
    plan['routing_shadow'] = options
    plan['identity'] = dict(plan['identity'], routing_shadow=options)
    plan['input_fingerprint'] = perf.json_digest(plan['identity'])
    original_get = runner.get
    def get(*args, **kwargs):
        response = original_get(*args, **kwargs)
        stats = response.json()
        stats['performance_snapshot']['routing_shadow_settings'] = options
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: stats)
    runner._local_http.get = get
    original_stop = runner._stop_server
    def stop():
        original_stop()
        captured = json.loads(os.environ[ENVIRONMENT])
        shadow_router, tracker = router_and_tracker()
        recorder = RoutingShadowRecorder(captured['path'], captured['settings'], shadow_router)
        for row in plan['requests']:
            req = dict(request_id='test-' + str(row['trace_req_id']), adapter_dir=row['adapter_dir'],
                       prompt_ids=[1] * row['input_len'])
            shadow_router.adapter_ranks[row['adapter_dir']] = row['rank']
            snap = capture(shadow_router, req, tracker)
            recorder.record(snap, shadow_router, shadow_router.select_worker(row['adapter_dir']), 0, time.perf_counter())
    runner._stop_server = stop
    summary, code = execute(lifecycle, tmp_path / 'diagnostic')
    assert code == 0 and summary['diagnostic_result'] and not summary['performance_result']
    assert 'metrics' not in summary and 'diagnostic_client_metrics' in summary
    assert summary['routing_shadow']['counts']['decisions'] == 100
    manifest = json.loads((tmp_path / 'diagnostic/manifest.json').read_text())
    assert manifest['protocol'] == 'managed-routing-shadow-v1'
    assert (tmp_path / 'diagnostic/routing_shadow_summary.json').is_file()


def test_manager_records_pre_reservation_and_never_double_dispatches(tmp_path):
    obj = DataParallelRouterManager.__new__(DataParallelRouterManager)
    obj.routing_strategy = 'adapter-aware'
    obj.router, obj._dispatch_tracker = router_and_tracker()
    obj._routing_epoch = 'epoch'
    obj.stats = dict(total_requests=0, successful_requests=0, failed_requests=0, worker_request_counts=[0, 0])
    obj.request_senders = [SimpleNamespace(send_json=AsyncMock()) for _ in range(2)]
    obj._write_routing_debug_record = Mock()
    obj._routing_shadow = RoutingShadowRecorder(tmp_path / 'shadow.jsonl', settings(), obj.router)
    asyncio.run(obj.route_request(request()))
    assert sum(sender.send_json.await_count for sender in obj.request_senders) == 1
    row = json.loads((tmp_path / 'shadow.jsonl').read_text())
    assert all(state['optimistic_request_count'] == 0 for state in row['workers'].values())
    assert sum(len(entries) for entries in obj._dispatch_tracker.pending.values()) == 1
    assert analyze(tmp_path / 'shadow.jsonl', [completed_record()], settings())['status'] == 'passed'


def test_shadow_logging_failure_does_not_cancel_real_dispatch(tmp_path):
    obj = DataParallelRouterManager.__new__(DataParallelRouterManager)
    obj.routing_strategy = 'adapter-aware'
    obj.router, obj._dispatch_tracker = router_and_tracker()
    obj._routing_epoch = 'epoch'
    obj.stats = dict(total_requests=0, successful_requests=0, failed_requests=0, worker_request_counts=[0, 0])
    obj.request_senders = [SimpleNamespace(send_json=AsyncMock()) for _ in range(2)]
    obj._write_routing_debug_record = Mock()
    obj._routing_shadow = SimpleNamespace(record=Mock(side_effect=OSError('disk full')))
    asyncio.run(obj.route_request(request()))
    assert sum(sender.send_json.await_count for sender in obj.request_senders) == 1
    assert obj.stats['successful_requests'] == 1


def test_missing_shadow_file_fails_the_managed_diagnostic(lifecycle, tmp_path):
    _, plan, _, runner = lifecycle
    options = settings()
    plan['routing_shadow'] = options
    plan['identity'] = dict(plan['identity'], routing_shadow=options)
    plan['input_fingerprint'] = perf.json_digest(plan['identity'])
    original_get = runner.get
    def get(*args, **kwargs):
        stats = original_get(*args, **kwargs).json()
        stats['performance_snapshot']['routing_shadow_settings'] = options
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: stats)
    runner._local_http.get = get
    summary, code = execute(lifecycle, tmp_path / 'diagnostic')
    assert code == 1 and not summary['diagnostic_result'] and not summary['performance_result']
    assert summary['status'] == 'failed' and 'Shadow validation failed' in summary['errors'][0]
