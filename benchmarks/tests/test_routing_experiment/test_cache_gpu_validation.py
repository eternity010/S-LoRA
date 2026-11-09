"""CPU protocol tests; these do not establish real GPU eviction coverage."""

import asyncio
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from routing_experiment.cache_validation import (
    CacheControl, CoverageUnavailable, analyze_cache_evidence, applied_report,
    build_cache_plan, run_cache_validation, send_probe,
)
from routing_experiment.runner import ExperimentRunner
from slora.server.router.cache_validation import process_cache_command
from slora.server.router.validation_log import ValidationLog


@pytest.fixture
def evidence():
    def snapshot(resident):
        return dict(backend=dict(total_cells=4096, available_cells=4096 - sum(resident.values()),
                                 adapter_cells=list(resident.values()), adapter_cells_by_dir=dict(resident)),
                    resident_adapter_cells=dict(resident), worker_cache=list(resident),
                    reported_cache=list(resident), cache_state_valid=True, queue_length=0)

    def stage(name, seq, resident):
        return dict(name=name, success=True, operation='snapshot', report_seq=seq,
                    after=snapshot(resident),
                    router_report=dict(event='worker_report', source_worker_id=0,
                                       applied_seq=seq, cache_state_valid=True,
                                       applied_cache_state_valid=True, cached_adapters=list(resident),
                                       applied_cached_adapters=list(resident)))

    full = {f'high-{i}': 256 for i in range(15)}
    trimmed = {key: value for key, value in full.items() if key != 'high-0'}
    trimmed['low-0'] = 64
    loaded = stage('load_trigger', 2, trimmed)
    loaded.update(before=snapshot(full), operation='load')
    reloaded = dict(trimmed, **{'high-0': 256})
    stages = [stage('reset_initial', 1, {}), loaded,
              stage('after_reload', 3, reloaded), stage('after_reuse', 4, reloaded),
              stage('reset_final', 5, {})]
    requests = []
    for index in range(2):
        request_id = f'probe-{index}'
        requests.append(dict(request_id=request_id, adapter_dir='high-0', success=True,
                             output_tokens=16, finished=True, before_report_seq=index + 2,
                             route=dict(request_id=request_id, adapter_dir='high-0',
                                        selected_worker=0, routing_w1=1.0,
                                        workers={'0': dict(cache_state_valid=True,
                                                           has_adapter=bool(index), cache_bonus=float(index),
                                                           report_seq=index + 2)})))
    return dict(stages=stages, requests=requests, plan=dict(fill=list(full), trigger='low-0'))


def test_real_eviction_fixture_passes(evidence):
    summary = analyze_cache_evidence(evidence)
    assert summary['status'] == 'passed'
    assert summary['evicted_adapters'] == ['high-0']
    assert not summary['performance_result']


@pytest.mark.parametrize('damage', [
    'worker_cache', 'reported_cache', 'resident_adapter_cells', 'cache_state_valid',
    'queue_length', 'router_set', 'router_valid', 'watermark', 'allocator',
    'false_hit', 'false_bonus', 'stale_route', 'tokens', 'aborted',
    'wrong_evicted_adapter', 'not_normal_loader', 'reset',
])
def test_corrupted_evidence_cannot_pass(evidence, damage):
    stage = evidence['stages'][1]
    state = stage['after']
    request = evidence['requests'][0]
    if damage in ('worker_cache', 'reported_cache'):
        state[damage].append('ghost')
    elif damage == 'resident_adapter_cells':
        state[damage]['ghost'] = 256
    elif damage == 'cache_state_valid':
        state[damage] = False
    elif damage == 'queue_length':
        state[damage] = 1
    elif damage == 'router_set':
        stage['router_report']['applied_cached_adapters'].append('ghost')
    elif damage == 'router_valid':
        stage['router_report']['applied_cache_state_valid'] = False
    elif damage == 'watermark':
        stage['router_report']['applied_seq'] = 1
    elif damage == 'allocator':
        state['backend']['available_cells'] += 256
    elif damage == 'false_hit':
        request['route']['workers']['0']['has_adapter'] = True
    elif damage == 'false_bonus':
        request['route']['workers']['0']['cache_bonus'] = 1.0
    elif damage == 'stale_route':
        request['route']['workers']['0']['report_seq'] = 0
    elif damage == 'tokens':
        request['output_tokens'] = 15
    elif damage == 'aborted':
        request['success'] = False
    elif damage == 'wrong_evicted_adapter':
        request['adapter_dir'] = 'high-1'
    elif damage == 'not_normal_loader':
        stage['operation'] = 'explicit_eviction'
    else:
        evidence['stages'][-1]['after'] = copy.deepcopy(state)
    assert analyze_cache_evidence(evidence)['status'] == 'failed'


def test_no_eviction_is_incomplete_not_passed(evidence):
    evidence['stages'] = evidence['stages'][:2]
    stage = evidence['stages'][1]
    stage['before'] = copy.deepcopy(stage['after'])
    evidence['plan']['fill'] = list(stage['before']['backend']['adapter_cells_by_dir'])
    # Keep a coherent rank-64-only before/after snapshot with no removal.
    del stage['before']['backend']['adapter_cells_by_dir']['low-0']
    stage['before']['backend']['adapter_cells'] = [256] * 14
    stage['before']['backend']['available_cells'] = 4096 - 14 * 256
    evidence['plan']['fill'].remove('low-0')
    evidence['requests'] = []
    summary = analyze_cache_evidence(evidence)
    assert summary['status'] == 'incomplete'
    assert 'No real internal eviction observed' in summary['missing_coverage']


def test_missing_final_reset_is_incomplete(evidence):
    evidence['stages'].pop()
    assert analyze_cache_evidence(evidence)['status'] == 'incomplete'


def test_cache_plan_uses_registered_aliases_without_copying_weights(tmp_path):
    config = ExperimentRunner.resolve_suite_configs('dp-cache-residency-validation', '1')[0]
    adapters = []
    for rank in (16, 64):
        template = tmp_path / f'adapter-r{rank}'
        template.mkdir()
        (template / 'adapter_config.json').write_text(json.dumps(dict(r=rank)))
        adapters.extend([('base', f'{template}-{index}') for index in range(16)])
    plan = build_cache_plan(config, adapters, 4096)
    assert len(plan['fill']) == 15 and plan['expected_fill_cells'] == 3840
    assert plan['ranks'][plan['trigger']] == 16
    assert not Path(plan['fill'][0]).exists()
    with pytest.raises(CoverageUnavailable):
        build_cache_plan(config, adapters[:16], 4096)


@pytest.mark.parametrize('gpu_ids', ['0,1', '0,1,2'])
def test_cache_suite_rejects_multiple_workers(gpu_ids):
    with pytest.raises(ValueError, match='one adapter-aware worker'):
        ExperimentRunner.resolve_suite_configs('dp-cache-residency-validation', gpu_ids)


def test_cache_validation_server_key_cannot_reuse_ordinary_validation_server():
    config = ExperimentRunner.resolve_suite_configs('dp-cache-residency-validation')[0]
    cache_key = ExperimentRunner._get_server_config_key(None, config)
    config.workload_type = 'validation'
    assert cache_key != ExperimentRunner._get_server_config_key(None, config)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setenv('SLORA_CACHE_VALIDATION', '1')
    resident = {'a': 256}

    async def memory():
        return dict(total_cells=4096, available_cells=4096 - sum(resident.values()),
                    adapter_cells=list(resident.values()), adapter_cells_by_dir=dict(resident))

    w = SimpleNamespace(worker_id=0, _validation_log=ValidationLog(tmp_path, 0),
                        _uses_verified_cache_snapshot=lambda: True,
                        _get_adapter_memory_lock=lambda: asyncio.Lock(),
                        model_rpc=SimpleNamespace(check_lora_memory=memory),
                        req_queue=SimpleNamespace(waiting_req_list=[]), current_batch=None,
                        prefilling_batch=None, lora_ranks={'a': 64, 'b': 16},
                        resident_adapter_cells=dict(resident), adapter_cache={'a': True},
                        _write_validation_event=Mock())
    w._get_state_for_reporter = lambda: dict(cached_adapters=set(w.adapter_cache),
                                            cache_state_valid=True, queue_length=0)
    w.state_reporter = SimpleNamespace(report_now=AsyncMock(return_value=True), _report_sequence=7)

    async def load(adapters):
        assert adapters == {'b'}
        resident.clear()
        resident['b'] = 64
        w.resident_adapter_cells = dict(resident)
        w.adapter_cache = {'b': True}
        return True

    w._load_adapters = AsyncMock(side_effect=load)
    w.reset_adapter_cache = AsyncMock(return_value=dict(success=True))
    w.handle_preload_adapter = AsyncMock(return_value=dict(success=True))
    return w


def command(worker, operation='load', adapter='b', identifier=None):
    path = worker._validation_log.path.parent / 'cache_command_0.json'
    path.write_text(json.dumps(dict(id=identifier or uuid4().hex, operation=operation, adapter=adapter)))
    asyncio.run(process_cache_command(worker))
    return json.loads(path.with_name('cache_result_0.json').read_text())


def test_control_calls_real_load_path_and_records_before_after(worker):
    result = command(worker)
    assert result['success'] and result['report_seq'] == 7
    assert result['before']['backend']['adapter_cells_by_dir'] == {'a': 256}
    assert result['after']['worker_cache'] == ['b']
    worker._load_adapters.assert_awaited_once_with({'b'})


def test_snapshot_does_not_repair_stale_metadata(worker):
    worker.adapter_cache['ghost'] = True
    worker._update_actual_adapter_usage = AsyncMock(side_effect=AssertionError('must not refresh'))
    result = command(worker, 'snapshot')
    assert result['success']
    assert 'ghost' in result['after']['worker_cache']
    assert 'ghost' not in result['after']['backend']['adapter_cells_by_dir']
    worker._update_actual_adapter_usage.assert_not_called()


@pytest.mark.parametrize('operation', ['reset', 'preload', 'load'])
def test_busy_worker_rejects_mutations(worker, operation):
    worker.req_queue.waiting_req_list.append(object())
    assert not command(worker, operation)['success']
    worker.reset_adapter_cache.assert_not_called()
    worker.handle_preload_adapter.assert_not_called()
    worker._load_adapters.assert_not_called()


def test_preload_uses_zero_protection(worker):
    assert command(worker, 'preload')['success']
    worker.handle_preload_adapter.assert_awaited_once_with('b', protection_sec=0)


def test_duplicate_command_never_replays_mutation(worker):
    identifier = uuid4().hex
    assert command(worker, identifier=identifier)['success']
    assert not command(worker, identifier=identifier)['success']
    assert worker._load_adapters.await_count == 1


def test_unregistered_adapter_rejected(worker):
    assert not command(worker, adapter='/arbitrary/path')['success']
    worker._load_adapters.assert_not_called()


def test_normal_validation_log_does_not_enable_controls(worker, monkeypatch):
    monkeypatch.delenv('SLORA_CACHE_VALIDATION')
    path = worker._validation_log.path.parent / 'cache_command_0.json'
    path.write_text('{}')
    assert asyncio.run(process_cache_command(worker)) is False
    assert path.exists()


def test_failed_report_cannot_ack_success(worker):
    worker.state_reporter.report_now.return_value = False
    assert not command(worker)['success']


def test_partial_router_log_is_not_a_barrier(tmp_path):
    path = tmp_path / 'worker_router.jsonl'
    row = dict(event='worker_report', source_worker_id=0, applied_seq=8)
    path.write_text(json.dumps(row))
    assert applied_report(tmp_path, 7) is None
    path.write_text(json.dumps(row) + '\n')
    assert applied_report(tmp_path, 7)['applied_seq'] == 8
    assert applied_report(tmp_path, 9) is None


def test_controller_waits_for_router_application_not_just_worker_ack(worker, monkeypatch):
    directory = worker._validation_log.path.parent
    calls = []

    def pump(_seconds):
        calls.append(True)
        if len(calls) == 1:
            asyncio.run(process_cache_command(worker))
        else:
            (directory / 'worker_router.jsonl').write_text(json.dumps(dict(
                event='worker_report', source_worker_id=0, applied_seq=7)) + '\n')

    monkeypatch.setattr('routing_experiment.cache_validation.time.sleep', pump)
    result = CacheControl(directory, 2).execute('load', 'b')
    assert len(calls) == 2 and result['router_report']['applied_seq'] == 7
    assert worker._load_adapters.await_count == 1


def test_stream_probe_counts_tokens_without_implicit_retries():
    response = Mock()
    response.iter_lines.return_value = [b'data:' + json.dumps(dict(token={}, finished=index == 15)).encode()
                                       for index in range(16)]
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    session = SimpleNamespace(post=Mock(return_value=response))
    record = send_probe(session, 'http://localhost', 'a', 120)
    assert record['success'] and record['output_tokens'] == 16
    assert record['ttft'] is not None
    assert session.post.call_count == 1


def test_missing_diagnostics_fails_before_control_or_http():
    with pytest.raises(RuntimeError, match='private diagnostics'):
        run_cache_validation(SimpleNamespace(_current_diagnostics_dir=None), None, None, [])


def test_corrupt_backend_is_failed_instead_of_crashing_analyzer(evidence):
    evidence['stages'][1]['after']['backend'] = None
    assert analyze_cache_evidence(evidence)['status'] == 'failed'


def test_controller_timeout_does_not_reissue_command(tmp_path, monkeypatch):
    ticks = iter([0, 0, 2])
    monkeypatch.setattr('routing_experiment.cache_validation.time.monotonic', lambda: next(ticks))
    monkeypatch.setattr('routing_experiment.cache_validation.time.sleep', lambda _: None)
    with pytest.raises(TimeoutError, match='barrier timed out'):
        CacheControl(tmp_path, 1).execute('reset')
    pending = json.loads((tmp_path / 'cache_command_0.json').read_text())
    assert pending['operation'] == 'reset'


def test_dry_run_does_not_construct_runner_or_create_output(tmp_path, monkeypatch, capsys):
    import run_routing_comparison as cli

    destination = tmp_path / 'not-created'
    monkeypatch.setattr(sys, 'argv', ['run_routing_comparison.py', '--suite',
                                    'dp-cache-residency-validation', '--gpu-ids', '1',
                                    '--dry-run', '--output-dir', str(destination)])
    monkeypatch.setattr(ExperimentRunner, '__init__', Mock(side_effect=AssertionError('no startup')))
    cli.main()
    config = json.loads(capsys.readouterr().out)[0]
    assert (config['workload_type'], config['num_workers'], config['gpu_ids']) == ('cache-validation', 1, '1')
    assert not destination.exists()


def test_full_driver_persists_evidence_and_hashes_without_gpu(tmp_path, monkeypatch):
    import routing_experiment.cache_validation as module

    config = ExperimentRunner.resolve_suite_configs('dp-cache-residency-validation')[0]
    plan = dict(fill=[f'high-{i}' for i in range(15)], trigger='low-0')
    monkeypatch.setattr(module, 'build_cache_plan', lambda *_args: plan)
    resident, operations = {}, []

    def snapshot():
        return dict(backend=dict(total_cells=4096, available_cells=4096 - sum(resident.values()),
                                 adapter_cells=list(resident.values()), adapter_cells_by_dir=dict(resident)),
                    resident_adapter_cells=dict(resident), worker_cache=list(resident),
                    reported_cache=list(resident), cache_state_valid=True, queue_length=0)

    class Control:
        def __init__(self, *_args):
            self.seq = 0

        def execute(self, operation, adapter):
            operations.append(operation)
            before = snapshot()
            if operation == 'reset':
                resident.clear()
            elif operation == 'preload':
                resident[adapter] = 256
            elif operation == 'load':
                resident.pop('high-0')
                resident[adapter] = 64
            self.seq += 1
            return dict(success=True, operation=operation, before=before, after=snapshot(),
                        report_seq=self.seq,
                        router_report=dict(event='worker_report', source_worker_id=0,
                                           applied_seq=self.seq, cache_state_valid=True,
                                           applied_cache_state_valid=True, cached_adapters=list(resident),
                                           applied_cached_adapters=list(resident)))

    def probe(session, _host, adapter, _timeout):
        assert session.trust_env is False
        hit = adapter in resident
        resident[adapter] = 256
        request_id = f'probe-{int(hit)}'
        route = dict(request_id=request_id, adapter_dir=adapter, selected_worker=0,
                     routing_w1=1.0, workers={'0': dict(cache_state_valid=True, has_adapter=hit,
                                                     cache_bonus=float(hit), report_seq=len(operations))})
        with (tmp_path / 'route_decisions.jsonl').open('a') as handle:
            handle.write(json.dumps(route) + '\n')
        return dict(request_id=request_id, adapter_dir=adapter, success=True, output_tokens=16,
                    finished=True, ttft=.1, total_latency=.2)

    monkeypatch.setattr(module, 'CacheControl', Control)
    monkeypatch.setattr(module, 'send_probe', probe)
    runner = SimpleNamespace(_current_diagnostics_dir=tmp_path, server_host='http://localhost',
                             _calculate_benchmark_stats=Mock(return_value=dict(total_requests=2)))
    assert run_cache_validation(runner, config, 'base', [])['total_requests'] == 2
    summary = json.loads((tmp_path / 'cache_validation_summary.json').read_text())
    assert summary['status'] == 'passed' and summary['checked_snapshots'] == 20
    manifest = json.loads((tmp_path / 'cache_validation_manifest.json').read_text())
    assert len(manifest['sources']) == 16 and not manifest['performance_result']
    assert operations.count('preload') == 15 and operations.count('load') == 1
