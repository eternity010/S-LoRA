"""CPU acceptance of managed lifecycle, receipts, ownership and durable failures."""

import asyncio
import copy
from dataclasses import replace
import errno
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks.workload_v2 import performance_replay as perf
from benchmarks.workload_v2 import performance_run as managed
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from slora.server.router.adapter_aware_router import AdapterAwareRouter
from slora.server.router.dispatch_tracker import DispatchTracker
from slora.server.router.dp_manager import DataParallelRouterManager
from slora.server.router.round_robin_router import RoundRobinRouter
from slora.server.router.worker_state import RoutingConfig, WorkerState
from slora.server.router.worker_state_cache import WorkerStateCache


@pytest.fixture
def prepared(assets):
    return perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer())


def stats_for(config, plan, run_id, count=0):
    now = managed.time.time()
    aware = config.routing_strategy == 'adapter-aware'
    aliases = managed.expected_adapters(config, plan)
    worker = dict(report_seq=2, worker_report_time=now, router_received_time=now,
                  is_healthy=True, cache_state_valid=True, cached_adapter_count=0,
                  queue_length=0, waiting=0, prefilling=0, active=0,
                  pending_dispatch_count=0, uncertain_dispatch_count=0,
                  issued_dispatch_seq=5 if aware else None, ack_dispatch_seq=4 if aware else None,
                  routing_epoch='epoch' if aware else None, profiled_rank_beta=config.profiled_rank_beta)
    cache_requested = plan.get('startup', {}).get('cpu_adapter_cache', False)
    if cache_requested:
        worker['adapter_startup'] = dict(requested=True, supported=True, disabled_after_error=False,
            hits=len(aliases)-3, misses=3, legacy_loads=3, unique_templates=3, fallbacks=0,
            base_load_s=1, adapter_load_s=2, registered_adapters=len(aliases))
    return dict(timestamp=now, routing_strategy=config.routing_strategy, num_workers=config.num_workers,
                gpu_ids=[int(gpu) for gpu in config.gpu_ids.split(',')], total_requests=count, failed_requests=0,
                cache_hits=count, cache_misses=0, cache_unknowns=0,
                worker_request_counts={str(i): count if i == 0 else 0 for i in range(config.num_workers)},
                performance_snapshot=dict(version=1, run_id=run_id, router_pid=12345, routing_epoch='epoch',
                    model_dir=plan['base_model'], registered_adapters_sha256=perf.json_digest(aliases),
                    registered_adapter_count=len(aliases), num_token=config.num_token,
                    max_lora_ratio=config.max_lora_ratio, replication_enabled=False,
                    cpu_adapter_cache_requested=cache_requested,
                    serving_limits=dict(max_req_total_len=2048,
                        batch_max_tokens=plan.get('startup', {}).get('batch_max_tokens', 3072)),
                    routing=dict(w1=config.routing_w1, w2=config.routing_w2, w3=config.routing_w3,
                                 load_metric=config.load_metric, profiled_rank_beta=config.profiled_rank_beta),
                    workers={str(i): copy.deepcopy(worker) for i in range(config.num_workers)}))


def test_receipt_allows_rolled_back_sequence_gaps(prepared):
    config, plan, _ = prepared
    stats = stats_for(config, plan, 'run')
    managed.check_snapshot(stats, config, plan, 'run', stats['timestamp'] - .1, expected_count=0, empty_cache=True)


def test_receipt_rejects_a_different_prefill_budget(prepared):
    config, plan, _ = prepared
    stats = stats_for(config, plan, 'run')
    stats['performance_snapshot']['serving_limits']['batch_max_tokens'] = 4096
    with pytest.raises(ValueError, match='prefill batch budget differs'):
        managed.check_snapshot(stats, config, plan, 'run', stats['timestamp'] - .1, expected_count=0)


@pytest.mark.parametrize('run_id', ['managed-run', None])
def test_launcher_applies_the_managed_prefill_budget(monkeypatch, run_id):
    launcher = managed.ROOT / 'benchmarks' / 'launch_server.py'
    monkeypatch.setattr(sys, 'argv', [str(launcher), '--model-setting', 'Real', '--parallel-mode', 'data'])
    monkeypatch.syspath_prepend(str(launcher.parent))
    monkeypatch.setenv('SLORA_REPLAY_BATCH_MAX_TOKENS', '8192')
    if run_id is None:
        monkeypatch.delenv('SLORA_PERFORMANCE_RUN_ID', raising=False)
    else:
        monkeypatch.setenv('SLORA_PERFORMANCE_RUN_ID', run_id)
    start = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(managed.subprocess, 'run', start)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(launcher), run_name='__main__')
    assert exit_info.value.code == 0
    args = start.call_args.args[0]
    if run_id is None:
        assert '--batch_max_tokens' not in args
    else:
        assert args[args.index('--batch_max_tokens') + 1] == '8192'


@pytest.mark.parametrize('damage', ['model', 'adapters', 'beta', 'worker_beta', 'weights', 'memory',
                                   'replication', 'topology', 'epoch', 'pid', 'extra_request', 'watermark'])
def test_mismatched_receipts_fail_closed(prepared, damage):
    config, plan, _ = prepared
    stats = stats_for(config, plan, 'run')
    snap = stats['performance_snapshot']
    if damage == 'model':
        snap['model_dir'] = '/wrong'
    elif damage == 'adapters':
        snap['registered_adapters_sha256'] = 'wrong'
    elif damage == 'beta':
        snap['routing']['profiled_rank_beta'] = 1
    elif damage == 'worker_beta':
        snap['workers']['0']['profiled_rank_beta'] = 1
    elif damage == 'weights':
        snap['routing']['w2'] = 99
    elif damage == 'memory':
        snap['num_token'] = 1
    elif damage == 'replication':
        snap['replication_enabled'] = True
    elif damage == 'topology':
        stats['gpu_ids'] = [1, 2]
    elif damage == 'epoch':
        snap['routing_epoch'] = 'restarted'
    elif damage == 'pid':
        snap['router_pid'] = 333
    elif damage == 'extra_request':
        stats['total_requests'] = 1
    else:
        snap['workers']['0']['ack_dispatch_seq'] = 10
    with pytest.raises(ValueError):
        managed.check_snapshot(stats, config, plan, 'run', stats['timestamp'] - .1,
                               expected_count=0, epoch='epoch', router_pid=12345)


@pytest.mark.parametrize('field,value', [('report_seq', 0), ('cache_state_valid', False),
    ('is_healthy', False), ('worker_report_time', 0), ('router_received_time', 0),
    ('queue_length', 1), ('waiting', 1), ('prefilling', 1), ('active', 1),
    ('pending_dispatch_count', 1), ('uncertain_dispatch_count', 1), ('cached_adapter_count', 1),
    ('profiled_rank_beta', None)])
def test_old_or_non_drained_worker_is_not_a_receipt(prepared, field, value):
    config, plan, _ = prepared
    stats = stats_for(config, plan, 'run')
    stats['performance_snapshot']['workers']['0'][field] = value
    with pytest.raises(managed.SnapshotPending):
        managed.check_snapshot(stats, config, plan, 'run', stats['timestamp'] - .1, expected_count=0, empty_cache=True)


def test_round_robin_does_not_require_ignored_weights_or_dispatch_epoch(prepared):
    config, plan, _ = prepared
    config = replace(config, routing_strategy='round-robin')
    stats = stats_for(config, plan, 'run')
    stats['performance_snapshot']['routing']['w2'] = 1.0
    managed.check_snapshot(stats, config, plan, 'run', stats['timestamp'] - .1, expected_count=0)


class FakeRunner:
    def __init__(self, config, plan, **kwargs):
        self.config, self.plan, self.done = config, plan, False
        self.kwargs, self.server_host, self.stopped = kwargs, kwargs['server_host'], False
        self.server_process = SimpleNamespace(poll=lambda: None)
        self._server_pgid = 777
        self._gpu_preflight = dict(allow_shared_gpu=False, observed_occupants=[])
        self._validation_enabled, self._current_routing_debug_file = False, None
        self._local_http = SimpleNamespace(get=self.get, close=Mock())
        self._acquire_runtime_lock = Mock()
        self._wait_for_server = Mock()
        self._reset_adapter_cache = Mock(return_value=True)
        self._update_routing_config = Mock(return_value=True)

    def get(self, *args, **kwargs):
        stats = stats_for(self.config, self.plan, os.environ['SLORA_PERFORMANCE_RUN_ID'],
                          len(self.plan['requests']) if self.done else 0)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: stats)

    def _start_server(self, config):
        assert os.environ['SLORA_REAL_MODEL'] == self.plan['base_model']
        assert os.environ['SLORA_REPLAY_BATCH_MAX_TOKENS'] == str(self.plan['startup']['batch_max_tokens'])
        assert os.environ['DEBUG'] == '0' and 'SLORA_VALIDATION_DIR' not in os.environ
        assert self.kwargs['debug'] is False and self.kwargs['validation_log'] is False
        assert os.environ['SLORA_CPU_ADAPTER_CACHE'] == (
            '1' if self.plan.get('startup', {}).get('cpu_adapter_cache', False) else '0')

    def _stop_server(self):
        self.stopped = True

    def _get_slora_pids(self):
        return {'12345'}


class FakeObserver:
    def __init__(self, *args):
        self.inventory, self.samples = [], []

    def sample(self):
        self.samples.append(dict(errors=[], processes=[]))


@pytest.fixture
def lifecycle(prepared, monkeypatch):
    config, plan, tokenizer = prepared
    runner = FakeRunner(config, plan, server_host='http://127.0.0.1:38000', debug=False, validation_log=False)

    async def replay(host, selected, *, timeout_s, records):
        for row in selected['requests']:
            sent = row['req_time'] + .001
            records.append(dict(row, request_id='test-' + str(row['trace_req_id']),
                scheduled_s=row['req_time'], sent_s=sent, send_delay_s=.001,
                first_token_s=sent + .01, finished_s=sent + .02, ttft_s=.01, latency_s=.02,
                http_status=200, success=True, error=None,
                tokens=[dict(token=dict(id=13, text='\n', logprob=-.1), finished=flag) for flag in (False, True)]))
        runner.done = True
        return dict(records=records, elapsed_s=selected['trace']['duration_s'] + .1, replay_start_utc='test')

    monkeypatch.setattr(managed, 'replay_requests', replay)
    return config, plan, tokenizer, runner


def execute(lifecycle, output, observer_factory=FakeObserver, port_checker=None, **options):
    config, plan, tokenizer, runner = lifecycle
    return managed.run(config, plan, tokenizer, output_dir=output,
                       runner_factory=lambda **kwargs: runner, observer_factory=observer_factory,
                       port_checker=port_checker or Mock(), **options)


def test_full_cpu_lifecycle_saves_evidence_and_restores_environment(lifecycle, tmp_path, monkeypatch):
    monkeypatch.setenv('DEBUG', 'old')
    monkeypatch.setenv('SLORA_VALIDATION_DIR', '/old')
    handler = signal.getsignal(signal.SIGINT)
    summary, code = execute(lifecycle, tmp_path / 'run')
    assert code == 0 and summary['status'] == 'completed' and summary['performance_result']
    assert lifecycle[-1].stopped and os.environ['DEBUG'] == 'old'
    assert os.environ['SLORA_VALIDATION_DIR'] == '/old'
    assert signal.getsignal(signal.SIGINT) is handler
    assert summary['metrics']['throughput_rps'] == pytest.approx(100 / 10.1)
    for name in ('manifest.json', 'summary.json', 'request_records.jsonl', 'server_receipts.json', 'gpu_observations.json'):
        assert (tmp_path / 'run' / name).is_file()
    manifest = json.loads((tmp_path / 'run/manifest.json').read_text())
    assert manifest['database_registration'] is False and manifest['result_authority'] == 'summary.json'
    with pytest.raises(FileExistsError):
        execute(lifecycle, tmp_path / 'run')


@pytest.mark.parametrize('failure', ['occupied', 'foreign_service', 'port', 'cache', 'config', 'heavy_logging',
                                    'wrong_owner', 'cleanup', 'interrupted'])
def test_lifecycle_failures_never_become_performance_results(lifecycle, tmp_path, failure):
    runner = lifecycle[-1]
    expected_code = 1
    if failure == 'occupied':
        runner._start_server = Mock(side_effect=RuntimeError('Selected GPUs occupied'))
    elif failure == 'foreign_service':
        runner._acquire_runtime_lock.side_effect = RuntimeError('foreign S-LoRA running')
    elif failure == 'port':
        runner._start_server = Mock(side_effect=OSError('port collision'))
    elif failure == 'cache':
        runner._reset_adapter_cache.return_value = False
    elif failure == 'config':
        runner._update_routing_config.return_value = False
    elif failure == 'heavy_logging':
        runner._validation_enabled = True
    elif failure == 'wrong_owner':
        runner._get_slora_pids = lambda: {'foreign'}
    elif failure == 'cleanup':
        runner._stop_server = Mock(side_effect=RuntimeError('owned children remain'))
    else:
        runner._wait_for_server.side_effect = managed.RunInterrupted(signal.SIGTERM)
        expected_code = 143
    summary, code = execute(lifecycle, tmp_path / failure)
    assert code == expected_code and not summary['performance_result']
    if failure != 'cleanup':
        assert runner.stopped
    assert json.loads((tmp_path / failure / 'summary.json').read_text())['performance_result'] is False


def test_persistence_failure_still_cleans_owned_server(lifecycle, tmp_path, monkeypatch):
    real_write = managed.atomic_write

    def write(path, value, **kwargs):
        if Path(path).name == 'request_records.jsonl':
            raise OSError('disk full')
        return real_write(path, value, **kwargs)

    monkeypatch.setattr(managed, 'atomic_write', write)
    summary, code = execute(lifecycle, tmp_path / 'disk-full')
    assert code == 1 and lifecycle[-1].stopped and not summary['performance_result']
    assert 'Persistence failed' in summary['errors'][-1]
    assert json.loads((tmp_path / 'disk-full/summary.json').read_text())['status'] == 'failed'


@pytest.mark.parametrize('strategy,metric', [('round-robin', 'rwpt_active'), ('adapter-aware', 'queue_length'),
                                            ('adapter-aware', 'token_count_active')])
def test_other_strategies_follow_same_managed_protocol(assets, lifecycle, tmp_path, strategy, metric):
    config, plan, tokenizer = perf.prepare_plan(assets[0], 'trace.jsonl', tokenizer=Tokenizer(),
                                               routing_strategy=strategy, load_metric=metric)
    runner = lifecycle[-1]
    runner.config, runner.plan = config, plan
    if strategy == 'round-robin':
        runner._update_routing_config.side_effect = AssertionError('RR must not update unused weights')
    summary, code = execute((config, plan, tokenizer, runner), tmp_path / 'other')
    assert code == 0 and summary['performance_result']


def test_bad_client_output_is_persisted_but_not_valid(lifecycle, tmp_path, monkeypatch):
    original = managed.replay_requests

    async def bad_client(*args, **kwargs):
        result = await original(*args, **kwargs)
        result['records'][0]['tokens'].pop()
        return result

    monkeypatch.setattr(managed, 'replay_requests', bad_client)
    summary, code = execute(lifecycle, tmp_path / 'bad-output')
    assert code == 1 and not summary['performance_result'] and lifecycle[-1].stopped
    assert summary['client']['status'] == 'failed'
    assert len((tmp_path / 'bad-output/request_records.jsonl').read_text().splitlines()) == 100


def disconnect(record, error='ServerDisconnectedError: Server disconnected'):
    record.update(success=False, error=error, http_status=None, first_token_s=None, ttft_s=None, tokens=[])


@pytest.mark.parametrize('routed', [99, 100])
def test_disconnect_saves_drained_cache_receipt(lifecycle, tmp_path, monkeypatch, routed):
    runner = lifecycle[-1]
    original = managed.replay_requests

    async def interrupted_request(*args, **kwargs):
        result = await original(*args, **kwargs)
        disconnect(result['records'][0], 'ClientOSError: Can not write request body' if routed == 99
                   else 'ServerDisconnectedError: Server disconnected')
        return result

    def get(*args, **kwargs):
        stats = stats_for(runner.config, runner.plan, os.environ['SLORA_PERFORMANCE_RUN_ID'],
                         routed if runner.done else 0)
        if runner.done:
            stats.update(cache_hits=60, cache_misses=routed - 61, cache_unknowns=1)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: stats)

    monkeypatch.setattr(managed, 'replay_requests', interrupted_request)
    monkeypatch.setattr(runner._local_http, 'get', get)
    output = tmp_path / 'degraded'
    summary, code = execute(lifecycle, output)
    assert code == 0 and summary['status'] == 'degraded' and runner.stopped
    assert summary['client']['completed_requests'] == 99 and summary['client']['failed_requests'] == 1
    assert summary['client']['errors'] and not summary['performance_result']
    assert summary['metrics']['cache_hit_rate'] == pytest.approx(60 / (routed - 1))
    assert json.loads((output / 'server_receipts.json').read_text())['after']['total_requests'] == routed
    assert json.loads((output / 'summary.json').read_text())['status'] == 'degraded'


@pytest.mark.parametrize('failure', ['too_many', 'received_headers', 'invalid_timing'])
def test_disconnect_budget_does_not_relax_protocol_checks(lifecycle, tmp_path, monkeypatch, failure):
    original = managed.replay_requests

    async def interrupted_requests(*args, **kwargs):
        result = await original(*args, **kwargs)
        first, second = result['records'][:2]
        disconnect(first)
        if failure == 'too_many':
            disconnect(second)
        elif failure == 'received_headers':
            first['http_status'] = 200
        else:
            first['finished_s'] = first['sent_s'] - 1
        return result

    monkeypatch.setattr(managed, 'replay_requests', interrupted_requests)
    summary, code = execute(lifecycle, tmp_path / failure)
    assert code == 1 and summary['status'] == 'failed' and not summary['performance_result']


def test_port_failure_happens_before_startup(lifecycle, tmp_path):
    lifecycle[-1]._start_server = Mock(side_effect=AssertionError('must not start'))
    summary, code = execute(lifecycle, tmp_path / 'port', port_checker=Mock(side_effect=OSError('occupied port')))
    assert code == 1 and lifecycle[-1].stopped
    lifecycle[-1]._start_server.assert_not_called()


def test_gpu_interference_marks_run_invalid(lifecycle, tmp_path):
    class Contaminated(FakeObserver):
        def sample(self):
            self.samples.append(dict(errors=['foreign PID']))
            raise managed.GPUInterference('foreign PID')

    summary, code = execute(lifecycle, tmp_path / 'foreign', observer_factory=Contaminated)
    assert code == 1 and summary['status'] == 'invalid' and lifecycle[-1].stopped


def test_interrupt_during_async_replay_preserves_partial_requests(lifecycle, tmp_path, monkeypatch):
    async def interrupted(host, plan, *, records, **kwargs):
        records.append(dict(plan['requests'][0], error='cancelled', success=False))
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        await asyncio.sleep(60)

    monkeypatch.setattr(managed, 'replay_requests', interrupted)
    summary, code = execute(lifecycle, tmp_path / 'interrupt')
    assert code == 130 and summary['status'] == 'interrupted' and lifecycle[-1].stopped
    assert len((tmp_path / 'interrupt/request_records.jsonl').read_text().splitlines()) == 1


def test_cli_forwards_explicit_run_without_real_startup(prepared, tmp_path, monkeypatch):
    monkeypatch.setattr(perf, 'prepare_plan', lambda *a, **kw: prepared)
    execute_run = Mock(return_value=({'status': 'failed'}, 7))
    monkeypatch.setattr(managed, 'run', execute_run)
    assert perf.main(['--run', '--output-dir', str(tmp_path / 'run')]) == 7
    assert execute_run.call_args.kwargs['output_dir'] == tmp_path / 'run'
    execute_run.assert_called_once()


@pytest.mark.parametrize('reuse_address', [False, True])
def test_existing_port_is_refused_without_touching_listener(reuse_address):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, int(reuse_address))
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(OSError):
            managed.check_port('127.0.0.1', port)
        assert listener.fileno() >= 0


def test_closed_server_time_wait_does_not_block_next_run():
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        listener.settimeout(2)
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2) as client:
            with listener.accept()[0] as connection:
                # The server actively closes, leaving TIME_WAIT on its listening port.
                connection.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b''
                client.close()
    with socket.socket() as non_reusing_probe:
        with pytest.raises(OSError) as error:
            non_reusing_probe.bind(address)
        assert error.value.errno == errno.EADDRINUSE
    managed.check_port(*address)
    managed.check_port(*address)


def enable_cpu_cache(lifecycle):
    _, plan, _, _ = lifecycle
    plan['startup']['cpu_adapter_cache'] = True
    plan['input_fingerprint'] = perf.json_digest(plan['identity'])


def test_opt_in_reaches_server_and_saves_actual_startup_receipts(lifecycle, tmp_path):
    enable_cpu_cache(lifecycle)
    summary, code = execute(lifecycle, tmp_path/'cached')
    assert code == 0 and summary['performance_result']
    assert summary['adapter_startup']['0']['hits'] > 0
    assert summary['cpu_cache_fallback_workers'] == []
    manifest = json.loads((tmp_path/'cached/manifest.json').read_text())
    assert manifest['startup'] == {'cpu_adapter_cache': True, 'batch_max_tokens': 8192}


def test_cache_fallback_is_visible_in_completed_result(lifecycle, tmp_path, monkeypatch):
    enable_cpu_cache(lifecycle)
    checker = managed.wait_snapshot
    def receipt(*args, **kwargs):
        stats = checker(*args, **kwargs)
        stats['performance_snapshot']['workers']['0']['adapter_startup']['disabled_after_error'] = True
        return stats
    monkeypatch.setattr(managed, 'wait_snapshot', receipt)
    summary, code = execute(lifecycle, tmp_path/'fallback')
    assert code == 0 and summary['cpu_cache_fallback_workers'] == ['0']


def test_default_run_overrides_inherited_cache_option_and_restores_it(lifecycle, tmp_path, monkeypatch):
    monkeypatch.setenv('SLORA_CPU_ADAPTER_CACHE', '1')
    summary, code = execute(lifecycle, tmp_path/'uncached')
    assert code == 0 and 'adapter_startup' not in summary
    assert os.environ['SLORA_CPU_ADAPTER_CACHE'] == '1'


def test_wrong_cpu_cache_server_option_is_rejected(prepared):
    config, plan, _ = prepared
    stats = stats_for(config, plan, 'run')
    stats['performance_snapshot']['cpu_adapter_cache_requested'] = True
    with pytest.raises(ValueError, match='CPU adapter cache option differs'):
        managed.check_snapshot(stats, config, plan, 'run', stats['timestamp']-.1, expected_count=0)


def test_enabled_cache_requires_worker_startup_receipt(lifecycle):
    enable_cpu_cache(lifecycle)
    config, plan, _, _ = lifecycle
    stats = stats_for(config, plan, 'run')
    stats['performance_snapshot']['workers']['0'].pop('adapter_startup')
    with pytest.raises(managed.SnapshotPending, match='startup receipt'):
        managed.check_snapshot(stats, config, plan, 'run', stats['timestamp']-.1, expected_count=0)


@pytest.mark.parametrize('foreign_gpu,should_fail', [('GPU-a', True), ('GPU-c', False)])
def test_gpu_observation_only_rejects_selected_foreign_processes(monkeypatch, foreign_gpu, should_fail):
    outputs = iter(['0, GPU-a, L40, 49140, 535\n1, GPU-b, L40, 49140, 535\n2, GPU-c, L40, 49140, 535\n',
                    f'{os.getpid()}, GPU-a\n{os.getpid()}, GPU-b\n99999999, {foreign_gpu}\n'])
    monkeypatch.setattr(managed.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=next(outputs)))
    monkeypatch.setattr(os, 'kill', Mock(side_effect=AssertionError('foreign signal')))
    monkeypatch.setattr(os, 'killpg', Mock(side_effect=AssertionError('foreign group signal')))
    observer = managed.GPUObserver('0,1', os.getpgrp())
    if should_fail:
        with pytest.raises(managed.GPUInterference):
            observer.sample()
    else:
        observer.sample()
    assert len(observer.samples) == 1


@pytest.mark.parametrize('failure', ['unknown_uuid', 'missing_context', 'query_error'])
def test_gpu_observation_uncertainty_invalidates_measurement(monkeypatch, failure):
    replies = iter(['0, GPU-a, L40, 49140, 535\n',
                    f'{os.getpid()}, GPU-unknown\n' if failure == 'unknown_uuid' else ''])

    def query(*args, **kwargs):
        if failure == 'query_error' and '--query-compute-apps=pid,gpu_uuid' in args[0]:
            raise OSError('nvidia-smi unavailable')
        return SimpleNamespace(stdout=next(replies))

    monkeypatch.setattr(managed.subprocess, 'run', query)
    observer = managed.GPUObserver('0', os.getpgrp())
    with pytest.raises(managed.GPUInterference):
        observer.sample()
    assert observer.samples[0]['errors']


def test_wait_snapshot_retries_stale_receipt_then_accepts(prepared, monkeypatch):
    config, plan, _ = prepared
    fresh = stats_for(config, plan, 'run')
    stale = copy.deepcopy(fresh)
    stale['timestamp'] = 0
    responses = iter([stale, fresh])
    runner = SimpleNamespace(server_process=SimpleNamespace(poll=lambda: None), server_host='unused',
        _local_http=SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: next(responses))))
    monkeypatch.setattr(managed.time, 'sleep', lambda _: None)
    assert managed.wait_snapshot(runner, config, plan, 'run', fresh['timestamp'] - .1,
                                 expected_count=0) is fresh


def test_wait_snapshot_timeout_does_not_accept_stale_state(prepared, monkeypatch):
    config, plan, _ = prepared
    stale = stats_for(config, plan, 'run')
    stale['timestamp'] = 0
    runner = SimpleNamespace(server_process=SimpleNamespace(poll=lambda: None), server_host='unused',
        _local_http=SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: stale)))
    ticks = iter([0, 2])
    monkeypatch.setattr(managed.time, 'monotonic', lambda: next(ticks))
    with pytest.raises(TimeoutError, match='not fresh'):
        managed.wait_snapshot(runner, config, plan, 'run', managed.time.time(), timeout=1, expected_count=0)


def test_final_receipt_cannot_switch_to_another_run(prepared):
    config, plan, _ = prepared
    stats = stats_for(config, plan, 'another-run')
    with pytest.raises(ValueError, match='identity changed'):
        managed.check_snapshot(stats, config, plan, 'run', stats['timestamp'] - .1,
                               expected_count=0, epoch='epoch', router_pid=12345)


def test_foreign_gpu_arrival_cancels_replay_tasks(monkeypatch):
    async def scenario():
        observer = FakeObserver()

        def sample():
            observer.samples.append({})
            if len(observer.samples) > 1:
                raise managed.GPUInterference('foreign GPU process appeared')

        observer.sample = sample
        closed = []

        async def replay(*args, **kwargs):
            try:
                await asyncio.sleep(60)
            finally:
                closed.append(True)

        monkeypatch.setattr(managed, 'replay_requests', replay)
        with pytest.raises(managed.GPUInterference):
            await managed.monitored_replay(SimpleNamespace(server_host='unused'), {}, [], observer, 60, .001)
        assert closed == [True]

    asyncio.run(scenario())


@pytest.fixture
def manager():
    obj = DataParallelRouterManager.__new__(DataParallelRouterManager)
    obj.num_workers, obj.gpu_ids, obj._routing_epoch = 2, [0, 1], 'epoch'
    obj.routing_strategy = 'adapter-aware'
    obj.args = SimpleNamespace(model_dir='/model', lora_dirs=['/rank16-0'], max_total_token_num=15000,
                               max_lora_ratio=.2, profiled_rank_beta=.00954)
    obj.router = AdapterAwareRouter(2, RoutingConfig(profiled_rank_beta=.00954))
    obj.worker_state_cache = WorkerStateCache(2)
    obj._dispatch_tracker = DispatchTracker(2, 'epoch')
    obj._performance_worker_betas = {0: .00954, 1: .00954}
    obj.replica_manager = None
    obj.stats = dict(start_time=None, total_requests=0, successful_requests=0, failed_requests=0,
                     worker_request_counts={0: 0, 1: 0})
    return obj


def test_server_receipt_is_default_off_and_does_not_mutate_tracker(manager, tmp_path, monkeypatch):
    monkeypatch.delenv('SLORA_PERFORMANCE_RUN_ID', raising=False)
    path = tmp_path / 'stats.json'
    before = copy.deepcopy(manager._dispatch_tracker.pending)
    manager._write_stats_file(str(path))
    assert 'performance_snapshot' not in json.loads(path.read_text())
    monkeypatch.setenv('SLORA_PERFORMANCE_RUN_ID', 'test-run')
    manager._write_stats_file(str(path))
    receipt = json.loads(path.read_text())['performance_snapshot']
    assert receipt['run_id'] == 'test-run' and receipt['workers']['0']['profiled_rank_beta'] == .00954
    assert manager._dispatch_tracker.pending == before
    manager.router = RoundRobinRouter(2)
    receipt = manager._performance_snapshot('rr')
    assert receipt['workers']['0']['issued_dispatch_seq'] is None


def test_worker_beta_receipt_comes_from_actual_report(manager, monkeypatch):
    monkeypatch.setenv('SLORA_PERFORMANCE_RUN_ID', 'test-run')
    manager.state_receiver = SimpleNamespace(recv_json=AsyncMock(side_effect=[
        dict(type='worker_state', worker_id=0, report_seq=1, routing_epoch='epoch', ack_dispatch_seq=0,
             cache_state_valid=True, profiled_rank_beta=.0123,
             adapter_startup=dict(requested=True, hits=99)), asyncio.CancelledError()]))

    async def scenario():
        await manager._process_worker_states()

    asyncio.run(scenario())
    assert manager._performance_worker_betas[0] == .0123
    assert manager._performance_snapshot('run')['workers']['0']['adapter_startup']['hits'] == 99
