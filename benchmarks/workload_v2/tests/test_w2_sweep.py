"""CPU-only acceptance of a shared-server, isolated-trial w2 sweep."""

import asyncio
import copy
from dataclasses import replace
import json
from unittest.mock import Mock

import pytest

from benchmarks.workload_v2 import performance_replay as perf
from benchmarks.workload_v2 import performance_run as managed
from benchmarks.workload_v2.tests.test_functional_replay import assets
from benchmarks.workload_v2.tests.test_performance_run import (
    FakeObserver, disconnect, execute, lifecycle, prepared,
)


def configure_reuse(lifecycle):
    runner = lifecycle[-1]
    runner._start_server = Mock(wraps=runner._start_server)
    runner._stop_server = Mock(wraps=runner._stop_server)

    def update(**kwargs):
        runner.config = replace(runner.config, routing_w1=kwargs['w1'],
            routing_w2=kwargs['w2'], routing_w3=kwargs['w3'], load_metric=kwargs['load_metric'])
        return True

    runner._update_routing_config.side_effect = update

    def reset():
        runner.done = False
        return True

    runner._reset_adapter_cache.side_effect = reset
    return runner


def read(path):
    return json.loads(path.read_text())


def test_plans_change_only_w2_and_keep_original_unmodified(prepared):
    config, plan, _ = prepared
    original = copy.deepcopy(plan)
    selected = perf.prepare_w2_sweep(config, plan, [.1, .4, .8])
    assert plan == original
    assert len({p['input_fingerprint'] for _, p in selected}) == 3
    for c, p in selected:
        perf.validate_plan(p)
        assert p['requests'] == plan['requests']
        assert p['request_plan_sha256'] == plan['request_plan_sha256']
        assert c.profiled_rank_beta == config.profiled_rank_beta
        assert replace(c, routing_w2=config.routing_w2) == config


@pytest.mark.parametrize('values', [[], [.1], [.1, .1], [-1, .4], [float('nan'), .4],
    [float('inf'), .4], [True, .4]])
def test_invalid_weights_fail_before_runner_or_output(lifecycle, tmp_path, values):
    runner = configure_reuse(lifecycle)
    with pytest.raises(ValueError):
        execute(lifecycle, tmp_path/'invalid', w2_values=values)
    assert not (tmp_path/'invalid').exists()
    runner._start_server.assert_not_called()


def test_round_robin_is_not_a_w2_sweep(prepared):
    config, plan, _ = prepared
    with pytest.raises(ValueError, match='adapter-aware'):
        perf.prepare_w2_sweep(replace(config, routing_strategy='round-robin'), plan, [.1, .4])


def test_cli_dry_run_never_starts_or_queries_gpu(prepared, monkeypatch, capsys):
    monkeypatch.setattr(perf, 'prepare_plan', lambda *a, **kw: prepared)
    start = Mock(side_effect=AssertionError('Must not start a server'))
    monkeypatch.setattr(managed, 'run', start)
    assert perf.main(['--dry-run', '--w2-values', '.1', '.4', '.8']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['server_started'] is False
    assert report['gpu_environment_checked'] is False
    assert [t['w2'] for t in report['w2_sweep']['trials']] == [.1, .4, .8]
    start.assert_not_called()


def test_cli_forwards_sweep_to_one_managed_session(prepared, monkeypatch):
    monkeypatch.setattr(perf, 'prepare_plan', lambda *a, **kw: prepared)
    start = Mock(return_value=({}, 0))
    monkeypatch.setattr(managed, 'run', start)
    assert perf.main(['--run', '--w2-values', '.1', '.4']) == 0
    start.assert_called_once()
    assert start.call_args.kwargs['w2_values'] == [.1, .4]


def test_cli_rejects_ambiguous_single_and_sweep_weights():
    with pytest.raises(SystemExit) as error:
        perf.main(['--dry-run', '--w2', '.4', '--w2-values', '.1', '.4'])
    assert error.value.code == 2


def test_all_trials_share_one_server_but_not_counters_or_evidence(lifecycle, tmp_path):
    runner = configure_reuse(lifecycle)
    output = tmp_path/'sweep'
    summary, code = execute(lifecycle, output, w2_values=[.1, .4, .8])
    assert code == 0 and summary['performance_result']
    runner._start_server.assert_called_once()
    runner._stop_server.assert_called_once()
    assert runner._start_server.call_args.args[0].routing_w2 == .1
    assert [c.kwargs['w2'] for c in runner._update_routing_config.call_args_list] == [.1, .4, .8]
    assert runner._reset_adapter_cache.call_count == 3
    manifest = read(output/'manifest.json')
    assert manifest['protocol'] == 'managed-w2-sweep-v1'
    assert manifest['cache_protocol'] == 'reused-server-reset-adapter-cache'
    assert len({t['run_id'] for t in summary['trials']}) == 3
    assert 'metrics' not in summary  # Do not average different parameter settings.
    for trial in summary['trials']:
        folder = output/trial['relative_path']
        child, child_manifest = read(folder/'summary.json'), read(folder/'manifest.json')
        assert child['performance_result'] and child['cleanup_confirmed']
        assert child['observed_requests'] == 100
        assert child['metrics']['cache_hits'] == 100
        assert child_manifest['server_run_id'] == manifest['run_id']
        assert child_manifest['result_authority'] == '../../summary.json'
        assert child_manifest['plan']['identity']['config']['routing_w2'] == trial['w2']
        receipts = read(folder/'server_receipts.json')
        assert receipts['before']['total_requests'] == 0
        assert receipts['after']['total_requests'] == 100
        assert receipts['before']['performance_snapshot']['run_id'] == manifest['run_id']
        assert len((folder/'request_records.jsonl').read_text().splitlines()) == 100
        assert read(folder/'gpu_observations.json')
    assert summary['observed_requests'] == 300


def test_degraded_trial_drains_and_allows_the_next_weight(lifecycle, tmp_path, monkeypatch):
    runner = configure_reuse(lifecycle)
    replay = managed.replay_requests
    get = runner._local_http.get

    async def interrupted_request(*args, **kwargs):
        result = await replay(*args, **kwargs)
        if runner.config.routing_w2 == .1:
            disconnect(result['records'][0])
        return result

    def get_stats(*args, **kwargs):
        response = get(*args, **kwargs)
        stats = response.json()
        if runner.config.routing_w2 == .1 and runner.done:
            stats['total_requests'] = 99
            stats['cache_hits'] = 99
            stats['worker_request_counts']['0'] = 99
        return response

    monkeypatch.setattr(managed, 'replay_requests', interrupted_request)
    monkeypatch.setattr(runner._local_http, 'get', get_stats)
    summary, code = execute(lifecycle, tmp_path / 'degraded', w2_values=[.1, .4])
    assert code == 0 and summary['status'] == 'degraded' and not summary['performance_result']
    assert [trial['status'] for trial in summary['trials']] == ['degraded', 'completed']
    assert [trial['metrics']['cache_hits'] for trial in summary['trials']] == [99, 100]
    runner._start_server.assert_called_once()
    runner._stop_server.assert_called_once()


@pytest.mark.parametrize('failure', ['update', 'cache', 'counters', 'epoch', 'drain', 'cleanup', 'interrupt'])
def test_failure_stops_batch_and_never_finalizes_partial_success(lifecycle, tmp_path, monkeypatch, failure):
    runner = configure_reuse(lifecycle)
    update, reset = runner._update_routing_config.side_effect, runner._reset_adapter_cache.side_effect
    if failure == 'update':
        runner._update_routing_config.side_effect = lambda **kw: (
            False if runner._update_routing_config.call_count == 2 else update(**kw))
    elif failure in ('cache', 'counters'):
        def bad_reset():
            if runner._reset_adapter_cache.call_count == 2:
                return failure == 'counters'
            return reset()
        runner._reset_adapter_cache.side_effect = bad_reset
    elif failure in ('epoch', 'drain'):
        wait = managed.wait_snapshot
        completed_receipts = 0

        def damaged(*args, **kwargs):
            nonlocal completed_receipts
            if kwargs['expected_count'] == 100:
                completed_receipts += 1
                if failure == 'drain' and completed_receipts == 2:
                    raise TimeoutError('Previous trial has not drained')
            if failure == 'epoch' and runner._update_routing_config.call_count == 2:
                raise ValueError('Router restarted or was replaced during measurement')
            return wait(*args, **kwargs)
        monkeypatch.setattr(managed, 'wait_snapshot', damaged)
    elif failure == 'cleanup':
        runner._stop_server.side_effect = RuntimeError('owned processes remain')
    else:
        replay = managed.replay_requests

        async def interrupted(*args, **kwargs):
            if runner._update_routing_config.call_count == 2:
                raise asyncio.CancelledError()
            return await replay(*args, **kwargs)
        monkeypatch.setattr(managed, 'replay_requests', interrupted)
    output = tmp_path/'failed'
    summary, code = execute(lifecycle, output, w2_values=[.1, .4, .8])
    assert code != 0 and not summary['performance_result']
    runner._start_server.assert_called_once()
    runner._stop_server.assert_called_once()
    if failure != 'cleanup':
        assert runner._update_routing_config.call_count <= 2
        assert summary['trials'][2]['status'] == 'not_run'
        skipped = output/summary['trials'][2]['relative_path']
        assert read(skipped/'gpu_observations.json') == []
    assert all(not t['performance_result'] for t in summary['trials'])
    assert read(output/'summary.json')['performance_result'] is False
    first = output/summary['trials'][0]['relative_path']
    assert len((first/'request_records.jsonl').read_text().splitlines()) == 100


def test_later_persistence_failure_cannot_validate_batch(lifecycle, tmp_path, monkeypatch):
    configure_reuse(lifecycle)
    write = managed.atomic_write

    def failed_write(path, value, **kwargs):
        if path.name == 'summary.json' and isinstance(value, dict) and value.get('server_run_id'):
            if value.get('performance_result'):
                raise OSError('disk full during finalization')
        return write(path, value, **kwargs)

    monkeypatch.setattr(managed, 'atomic_write', failed_write)
    output = tmp_path/'disk_failure'
    summary, code = execute(lifecycle, output, w2_values=[.1, .4])
    assert code != 0 and summary['performance_result'] is False
    assert read(output/'summary.json')['status'] == 'failed'


def test_gpu_interference_in_second_trial_aborts_whole_batch(lifecycle, tmp_path):
    runner = configure_reuse(lifecycle)

    class ForeignGPU(FakeObserver):
        def sample(self):
            super().sample()
            if runner._update_routing_config.call_count == 2:
                self.samples[-1]['errors'].append('Foreign GPU process')
                raise managed.GPUInterference('Foreign GPU process')

    summary, code = execute(lifecycle, tmp_path/'gpu', observer_factory=ForeignGPU,
                            w2_values=[.1, .4, .8])
    assert code != 0 and summary['status'] == 'invalid'
    assert runner._update_routing_config.call_count == 2
    assert all(not t['performance_result'] for t in summary['trials'])
    assert summary['trials'][2]['status'] == 'not_run'
    runner._stop_server.assert_called_once()
