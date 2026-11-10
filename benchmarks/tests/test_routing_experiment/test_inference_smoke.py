"""CPU protocol tests, not real-model GPU acceptance."""

import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import run_routing_comparison as cli
from routing_experiment import inference_smoke as smoke
from routing_experiment.runner import ExperimentRunner


def configuration():
    return ExperimentRunner.resolve_suite_configs('dp-llama2-inference-smoke')[0]


@pytest.mark.parametrize('from_benchmarks', [True, False])
def test_smoke_import_in_fresh_process_without_pythonpath(from_benchmarks):
    root = Path(__file__).resolve().parents[3]
    cwd = root / 'benchmarks' if from_benchmarks else root
    package = 'routing_experiment' if from_benchmarks else 'benchmarks.routing_experiment'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env.pop('PYTHONPATH', None)
    result = subprocess.run(
        [sys.executable, '-c', f'from {package}.inference_smoke import build_smoke_plan, inspect_adapter; '
         'assert callable(build_smoke_plan) and callable(inspect_adapter)'],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def assets(tmp_path, monkeypatch):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps(dict(
        rms_norm_eps=1e-5, max_position_embeddings=4096, intermediate_size=11008)))
    adapters = []
    for rank in (16, 64, 128):
        source = tmp_path / f'rank{rank}'
        source.mkdir()
        (source / 'adapter_config.json').write_text(json.dumps({'r': rank}))
        adapters.append((None, str(source) + '-0'))
    inspect = Mock(side_effect=lambda source, base, expected, rank: {'rank': rank})
    monkeypatch.setattr(smoke, 'inspect_adapter', inspect)
    tokenizer = SimpleNamespace(encode=lambda text: [1] * (257 if text.startswith('Hello ') else 8))
    return model, adapters, tokenizer, inspect


def test_suite_and_native_plan(assets):
    model, adapters, tokenizer, inspect = assets
    config = configuration()
    assert (config.num_workers, config.num_token, config.num_adapters) == (1, 8192, 12)
    plan = smoke.build_smoke_plan(config, model, adapters, tokenizer)
    assert len(plan['cases']) == 12
    assert inspect.call_count == 3
    assert not plan['performance_result']
    for rank in smoke.RANKS:
        cases = [c for c in plan['cases'] if c['rank'] == rank]
        assert len(cases) == 4
        assert cases[0]['prompt'] == cases[1]['prompt']
        assert len({c['adapter_dir'] for c in cases}) == 1
    assert all(c['input_len'] >= 200 for c in plan['cases'] if c['phase'] == 'mixed_long')


@pytest.mark.parametrize('damage', ['base', 'missing_rank', 'pool', 'short_prompt'])
def test_invalid_assets_fail_before_gpu(assets, damage):
    model, adapters, tokenizer, _ = assets
    config = configuration()
    if damage == 'base':
        (model / 'config.json').write_text('{}')
    elif damage == 'missing_rank':
        adapters.pop()
    elif damage == 'pool':
        config.num_token = 4096
    else:
        tokenizer.encode = lambda _: [1] * 8
    with pytest.raises(ValueError):
        smoke.build_smoke_plan(config, model, adapters, tokenizer)


def test_validation_requires_one_worker_and_separate_server_key():
    config = configuration()
    key = ExperimentRunner._get_server_config_key(None, config)
    assert key.endswith('_validation_smoke')
    config.workload_type = 'synthetic'
    assert not ExperimentRunner._get_server_config_key(None, config).endswith('_smoke')
    with pytest.raises(ValueError, match='one adapter-aware worker'):
        ExperimentRunner.resolve_suite_configs('dp-llama2-inference-smoke', '0,1')


@pytest.mark.parametrize('suite,gpus', [('dp-llama2-inference-smoke', '2'),
                                      ('dp-llama2-multiworker-smoke', '1,2')])
def test_dry_run_does_not_construct_runner(monkeypatch, tmp_path, capsys, suite, gpus):
    output = tmp_path / 'absent'
    monkeypatch.setattr(sys, 'argv', ['run_routing_comparison.py', '--suite',
                                    suite, '--gpu-ids', gpus,
                                    '--dry-run', '--output-dir', str(output)])
    monkeypatch.setattr(ExperimentRunner, '__init__', Mock(side_effect=AssertionError('GPU startup')))
    cli.main()
    assert json.loads(capsys.readouterr().out)[0]['gpu_ids'] == gpus
    assert not output.exists()


def tokens(count=2):
    return [dict(token=dict(id=index + 10, text=' token', logprob=-.1), finished=index == count - 1)
            for index in range(count)]


@pytest.mark.parametrize('damage', ['count', 'early', 'no_finish', 'abort', 'id', 'bool_id',
                                   'nan', 'inf', 'missing_prob', 'text', 'empty', 'shape'])
def test_invalid_stream_cannot_pass(damage):
    events = tokens()
    if damage == 'count':
        events.pop()
    elif damage == 'early':
        events[0]['finished'] = True
    elif damage == 'no_finish':
        events[-1]['finished'] = False
    elif damage == 'abort':
        events[-1]['finished'] = -1
    elif damage in ('id', 'bool_id'):
        events[0]['token']['id'] = 32000 if damage == 'id' else True
    elif damage in ('nan', 'inf', 'missing_prob'):
        events[0]['token']['logprob'] = None if damage == 'missing_prob' else float(damage)
    elif damage == 'text':
        events[0]['token']['text'] = None
    elif damage == 'empty':
        for event in events:
            event['token']['text'] = ''
    else:
        events[0] = []
    with pytest.raises((ValueError, KeyError)):
        smoke.validate_tokens(events, 2)


class Response:
    def __init__(self, events, http_error=False):
        self.events, self.http_error = events, http_error
        self.content = self.lines()

    async def lines(self):
        for event in self.events:
            yield b'data:' + json.dumps(event).encode() + b'\n'
            yield b'\n'

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    def raise_for_status(self):
        if self.http_error:
            raise RuntimeError('HTTP 500')


@pytest.mark.parametrize('mode', ['valid', 'http_error', 'malformed'])
def test_stream_client_records_protocol_failures(mode):
    case = dict(request_id='r', adapter_dir='rank16-0', prompt='test', output_len=2)
    session = SimpleNamespace(post=Mock(return_value=Response(
        [None, {}] if mode == 'malformed' else tokens(), http_error=mode == 'http_error')))
    record = asyncio.run(smoke.send_smoke_request(session, 'http://localhost', case))
    assert record['success'] is (mode == 'valid')
    assert record['total_latency'] >= 0
    assert session.post.call_args.kwargs['json']['parameters']['ignore_eos']


@pytest.fixture
def evidence(assets):
    model, adapters, tokenizer, _ = assets
    plan = smoke.build_smoke_plan(configuration(), model, adapters, tokenizer)
    records, routes, worker = [], [], []
    mixed = []
    for case in plan['cases']:
        records.append(dict(case, success=True, tokens=tokens(case['output_len']), ttft=.1, total_latency=.2))
        routes.append(dict(request_id=case['request_id'], adapter_dir=case['adapter_dir'],
                           selected_worker=0, workers={'0': dict(cache_state_valid=True,
                           has_adapter=case['phase'] != 'cold_load')}))
        worker.append(dict(case, event='received'))
        worker.append(dict(request_id=case['request_id'], event='terminal', success=True))
        if case['phase'] == 'mixed_long':
            mixed.append(dict(case))
    for stage in ('after_prefill', 'active'):
        worker.append(dict(event='lifecycle', stage=stage,
                           requests=dict(waiting=[], prefilling=mixed if stage == 'after_prefill' else [],
                                         active=mixed if stage == 'active' else [])))
    return dict(plan=plan, records=records, routes=routes, worker_records=worker,
                reset_confirmed=True, dispatch=dict(errors=[], missing_coverage=[], sent_requests=12))


def test_complete_evidence_passes(evidence):
    summary = smoke.analyze_smoke(evidence)
    assert summary['status'] == 'passed'
    assert summary['completed_requests'] == 12
    assert summary['long_prefill_ranks'] == [16, 64, 128]
    assert not summary['performance_result']


def output_tokenizer():
    return SimpleNamespace(decode=lambda ids, **_: '\n' * len(ids) if set(ids) == {13}
                           else ' token' * len(ids))


def test_whitespace_tokens_are_valid_but_not_quality_evidence(evidence):
    record = evidence['records'][-2]
    for event in record['tokens']:
        event['token'].update(id=13, text='\n')
    smoke.validate_tokens(record['tokens'], 64)
    summary = smoke.analyze_smoke(evidence, output_tokenizer())
    assert summary['status'] == 'passed'
    assert summary['text_decode_checked']
    assert len(summary['warnings']) == 1
    record['tokens'][0]['token']['text'] = ''
    assert smoke.analyze_smoke(evidence, output_tokenizer())['status'] == 'failed'


@pytest.mark.parametrize('text', ['', ' wrong'])
def test_lost_or_corrupted_decoded_text_cannot_pass(text):
    events = tokens()
    for event in events:
        event['token'].update(id=13, text=text)
    with pytest.raises(ValueError, match='independently decoded'):
        smoke.validate_decoded_text(events, output_tokenizer())


@pytest.mark.parametrize('damage', ['reset', 'http', 'route', 'route_duplicate', 'cache', 'greedy',
                                   'received', 'terminal', 'lifecycle', 'dispatch', 'malformed'])
def test_damaged_evidence_fails(evidence, damage):
    if damage == 'reset':
        evidence['reset_confirmed'] = False
    elif damage == 'http':
        evidence['records'].pop()
    elif damage == 'route':
        evidence['routes'][0]['adapter_dir'] = 'other'
    elif damage == 'route_duplicate':
        evidence['routes'].append(copy.deepcopy(evidence['routes'][0]))
    elif damage == 'cache':
        evidence['routes'][3]['workers']['0']['has_adapter'] = False
    elif damage == 'greedy':
        evidence['records'][3]['tokens'][0]['token']['id'] += 1
    elif damage == 'received':
        evidence['worker_records'][0]['rank'] = 128
    elif damage == 'terminal':
        evidence['worker_records'][1]['success'] = False
    elif damage == 'lifecycle':
        evidence['worker_records'][-1]['requests']['active'][0]['input_len'] += 1
    elif damage == 'dispatch':
        evidence['dispatch']['errors'].append('lost reservation')
    else:
        evidence.pop('plan')
    assert smoke.analyze_smoke(evidence)['status'] == 'failed'


@pytest.mark.parametrize('stage', ['active', 'after_prefill'])
def test_unobserved_gpu_batch_is_incomplete_not_passed(evidence, stage):
    evidence['worker_records'] = [r for r in evidence['worker_records'] if r.get('stage') != stage]
    summary = smoke.analyze_smoke(evidence)
    assert summary['status'] == 'incomplete'
    assert not summary['errors']


@pytest.mark.parametrize('reset_ok', [True, False])
def test_driver_saves_evidence_and_resets_before_requests(evidence, tmp_path, monkeypatch, reset_ok):
    def write_rows(name, rows):
        (tmp_path / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    write_rows('worker_0.jsonl', evidence['worker_records'])
    write_rows('route_decisions.jsonl', evidence['routes'])
    groups = []

    async def send(_host, cases, _timeout):
        groups.append(cases)
        ids = {c['request_id'] for c in cases}
        return [r for r in evidence['records'] if r['request_id'] in ids]

    monkeypatch.setattr(smoke, 'send_group', send)
    monkeypatch.setattr(smoke, 'local_tokenizer', lambda _: output_tokenizer())
    monkeypatch.setattr(smoke, 'wait_valid_report', Mock())
    monkeypatch.setattr(smoke, 'wait_for_dispatch_drain', Mock())
    monkeypatch.setattr(smoke, 'analyze_dispatch_evidence', lambda *_: evidence['dispatch'])
    runner = SimpleNamespace(_current_diagnostics_dir=tmp_path, _inference_smoke_plan=evidence['plan'],
                             server_host='http://localhost', _reset_adapter_cache=Mock(return_value=reset_ok),
                             _calculate_benchmark_stats=Mock(return_value={'completed': 12}))
    if reset_ok:
        assert smoke.run_inference_smoke(runner, configuration(), None, None) == dict(
            completed=12, performance_result=False, inference_smoke_status='passed')
        assert [len(g) for g in groups] == [1] * 6 + [6]
    else:
        with pytest.raises(RuntimeError, match='did not pass'):
            smoke.run_inference_smoke(runner, configuration(), None, None)
        assert groups == []
        runner._calculate_benchmark_stats.assert_not_called()
    summary = json.loads((tmp_path / 'inference_smoke_summary.json').read_text())
    assert summary['status'] == ('passed' if reset_ok else 'failed')
    assert not summary['performance_result']
    assert (tmp_path / 'inference_smoke_manifest.json').exists()


@pytest.mark.parametrize('damage', [None, 'other_error', 'bad_finish', 'bad_decode'])
def test_offline_reanalysis_preserves_original_and_only_reclassifies_whitespace(
        evidence, tmp_path, monkeypatch, damage):
    record = evidence['records'][-2]
    for event in record['tokens']:
        event['token'].update(id=13, text='\n')
    record['success'] = False
    record['error'] = 'ValueError: Generation returned only empty/whitespace text'
    evidence['runtime_error'] = 'RuntimeError: HTTP smoke request failed; inspect request records'
    if damage == 'other_error':
        record['error'] = 'RuntimeError: HTTP 500'
    elif damage == 'bad_finish':
        record['tokens'][-1]['finished'] = -1
    elif damage == 'bad_decode':
        record['tokens'][0]['token']['text'] = ' wrong'
    originals = {
        'inference_smoke_evidence.json': json.dumps(evidence),
        'inference_smoke_summary.json': json.dumps(dict(status='failed')),
        'inference_smoke_manifest.json': '{}',
        'worker_0.jsonl': ''.join(json.dumps(row) + '\n' for row in evidence['worker_records']),
        'worker_router.jsonl': '',
        'route_decisions.jsonl': ''.join(json.dumps(row) + '\n' for row in evidence['routes']),
    }
    for name, text in originals.items():
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(smoke, 'local_tokenizer', lambda _: output_tokenizer())
    monkeypatch.setattr(smoke, 'analyze_dispatch_evidence', lambda *_: evidence['dispatch'])
    if damage in ('bad_finish', 'bad_decode'):
        with pytest.raises(ValueError):
            smoke.reanalyze_smoke(tmp_path)
        assert not (tmp_path / 'inference_smoke_reanalysis_v2').exists()
    else:
        summary, output = smoke.reanalyze_smoke(tmp_path)
        assert summary['status'] == ('passed' if damage is None else 'failed')
        assert summary['original_status'] == 'failed'
        assert len(summary['reclassified_request_ids']) == (1 if damage is None else 0)
        assert (output / 'receipt.json').exists()
        with pytest.raises(FileExistsError):
            smoke.reanalyze_smoke(tmp_path)
    assert {name: (tmp_path / name).read_text() for name in originals} == originals


@pytest.fixture(params=[2, 3])
def multi_evidence(assets, request):
    model, adapters, tokenizer, _ = assets
    count = request.param
    config = ExperimentRunner.resolve_suite_configs(
        'dp-llama2-multiworker-smoke', ','.join(str(wid) for wid in range(count)))[0]
    plan = smoke.build_smoke_plan(config, model, adapters, tokenizer)
    records, routes, worker, mixed, counters = [], [], [], {wid: [] for wid in range(count)}, {}
    for case in plan['cases']:
        key = (case['phase'], case['rank'])
        ordinal = counters.get(key, 0)
        counters[key] = ordinal + 1
        wid = ordinal % count
        records.append(dict(case, success=True, tokens=tokens(case['output_len']), ttft=.1, total_latency=.2))
        routes.append(dict(request_id=case['request_id'], adapter_dir=case['adapter_dir'],
                           selected_worker=wid, routing_w1=0.0 if case['phase'] != 'mixed_long' else config.routing_w1,
                           routing_w2=config.routing_w2, routing_w3=config.routing_w3, load_metric=config.load_metric,
                           workers={str(wid): dict(cache_state_valid=True, has_adapter=case['phase'] != 'cold_load')}))
        worker.append(dict(case, event='received', worker_id=wid))
        worker.append(dict(event='terminal', worker_id=wid, request_id=case['request_id'], success=True))
        if case['phase'] == 'mixed_long':
            mixed[wid].append(dict(case))
    for wid, cases in mixed.items():
        for stage in ('after_prefill', 'active'):
            worker.append(dict(event='lifecycle', stage=stage, worker_id=wid,
                               requests=dict(waiting=[], prefilling=cases if stage == 'after_prefill' else [],
                                             active=cases if stage == 'active' else [])))
    return dict(plan=plan, records=records, routes=routes, worker_records=worker,
                reset_confirmed=True, dispatch=dict(errors=[], missing_coverage=[], sent_requests=12 * count),
                routing_updates=[dict(stage=stage, success=True) for stage in ('balance', 'restore')])


def test_multiworker_plan_and_complete_coverage(multi_evidence):
    plan = multi_evidence['plan']
    count = plan['num_workers']
    assert len(plan['cases']) == 12 * count
    assert len({c['request_id'] for c in plan['cases']}) == 12 * count
    summary = smoke.analyze_smoke(multi_evidence, output_tokenizer())
    assert summary['status'] == 'passed'
    assert len(summary['worker_coverage']) == count
    assert all(c['mixed_batch'] and c['long_prefill'] == [16, 64, 128]
               and c['cold_load'] == c['resident_reuse'] == [16, 64, 128]
               for c in summary['worker_coverage'].values())


def test_multiworker_requires_two_workers_and_distinct_server_key():
    with pytest.raises(ValueError, match='at least two'):
        ExperimentRunner.resolve_suite_configs('dp-llama2-multiworker-smoke', '0')
    config = ExperimentRunner.resolve_suite_configs('dp-llama2-multiworker-smoke')[0]
    assert ExperimentRunner._get_server_config_key(None, config).endswith('_validation_multi_smoke')


@pytest.mark.parametrize('damage', ['receive_owner', 'terminal_owner', 'lifecycle_owner',
                                   'log_file', 'normal_weights', 'warmup_weights', 'update', 'reuse_output'])
def test_multiworker_corruption_fails(multi_evidence, damage):
    evidence = multi_evidence
    if damage == 'receive_owner':
        evidence['worker_records'][0]['worker_id'] = 1
    elif damage == 'terminal_owner':
        evidence['worker_records'][1]['worker_id'] = 1
    elif damage == 'lifecycle_owner':
        evidence['worker_records'][-1]['worker_id'] = 0
    elif damage == 'log_file':
        evidence['worker_records'][0]['_log_worker_id'] = 1
    elif damage == 'normal_weights':
        evidence['routes'][-1]['routing_w1'] = 0.0
    elif damage == 'warmup_weights':
        evidence['routes'][0]['routing_w1'] = 1.0
    elif damage == 'update':
        evidence['routing_updates'][-1]['success'] = False
    else:
        record = next(r for r in evidence['records'] if r['phase'] == 'resident_reuse')
        record['tokens'][0]['token']['id'] += 1
    assert smoke.analyze_smoke(evidence)['status'] == 'failed'


@pytest.mark.parametrize('stage', ['active', 'after_prefill', 'all_worker_traffic'])
def test_global_batch_coverage_cannot_hide_an_uncovered_worker(multi_evidence, stage):
    evidence = multi_evidence
    if stage == 'all_worker_traffic':
        for route in evidence['routes']:
            if route['selected_worker'] == 1:
                route['selected_worker'] = 0
                route['workers'] = {'0': route['workers']['1']}
        for row in evidence['worker_records']:
            if row['worker_id'] == 1:
                row['worker_id'] = 0
    else:
        evidence['worker_records'] = [row for row in evidence['worker_records']
                                      if not (row.get('stage') == stage and row['worker_id'] == 1)]
    summary = smoke.analyze_smoke(evidence)
    assert summary['status'] == 'incomplete'
    assert any('Worker 1:' in reason for reason in summary['missing_coverage'])


def test_compare_greedy_reuse_per_worker_not_between_workers(multi_evidence):
    routes = {r['request_id']: r for r in multi_evidence['routes']}
    for record in multi_evidence['records']:
        if (record['phase'] in ('cold_load', 'resident_reuse')
                and routes[record['request_id']]['selected_worker'] == 1):
            record['tokens'][0]['token']['id'] += 1
    assert smoke.analyze_smoke(multi_evidence)['status'] == 'passed'


@pytest.mark.parametrize('failure', [None, 'http', 'balance', 'restore'])
def test_multiworker_driver_balances_restores_and_collects_all_logs(
        multi_evidence, tmp_path, monkeypatch, failure):
    evidence = multi_evidence
    count = evidence['plan']['num_workers']
    config = ExperimentRunner.resolve_suite_configs('dp-llama2-multiworker-smoke', evidence['plan']['gpu_ids'])[0]
    for wid in range(count):
        (tmp_path / f'worker_{wid}.jsonl').write_text(''.join(
            json.dumps(row) + '\n' for row in evidence['worker_records'] if row['worker_id'] == wid))
    (tmp_path / 'route_decisions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in evidence['routes']))
    groups = []

    async def send(_host, cases, _timeout):
        groups.append(cases)
        ids = {c['request_id'] for c in cases}
        result = [copy.deepcopy(r) for r in evidence['records'] if r['request_id'] in ids]
        if failure == 'http':
            result[0]['success'] = False
            result[0]['error'] = 'HTTP failure'
        return result

    update = Mock(side_effect=lambda **kw: not (
        (failure == 'balance' and kw['w1'] == 0.0) or (failure == 'restore' and kw['w1'] == config.routing_w1)))
    dispatch = Mock(return_value=evidence['dispatch'])
    barrier = Mock()
    monkeypatch.setattr(smoke, 'send_group', send)
    monkeypatch.setattr(smoke, 'local_tokenizer', lambda _: output_tokenizer())
    monkeypatch.setattr(smoke, 'wait_valid_report', barrier)
    monkeypatch.setattr(smoke, 'wait_for_dispatch_drain', Mock())
    monkeypatch.setattr(smoke, 'analyze_dispatch_evidence', dispatch)
    runner = SimpleNamespace(_current_diagnostics_dir=tmp_path, _inference_smoke_plan=evidence['plan'],
                             server_host='http://localhost', _reset_adapter_cache=Mock(return_value=True),
                             _update_routing_config=update, _calculate_benchmark_stats=Mock(return_value={}))
    if failure is None:
        result = smoke.run_inference_smoke(runner, config, None, None)
        assert result['inference_smoke_status'] == 'passed'
        assert [len(g) for g in groups] == [count] * 6 + [count * 6]
        assert all(call.kwargs['num_workers'] == count for call in barrier.call_args_list)
    else:
        with pytest.raises(RuntimeError, match='did not pass'):
            smoke.run_inference_smoke(runner, config, None, None)
        runner._calculate_benchmark_stats.assert_not_called()
    assert update.call_args_list[0].kwargs['w1'] == 0.0
    assert update.call_args_list[-1].kwargs['w1'] == config.routing_w1
    assert all(call.kwargs['reset_stats'] is False for call in update.call_args_list)
    dispatch.assert_called_once_with(tmp_path, 12 * count, count)
    saved = json.loads((tmp_path / 'inference_smoke_evidence.json').read_text())
    assert {r['worker_id'] for r in saved['worker_records']} == set(range(count))


def test_report_barrier_requires_all_workers(tmp_path, monkeypatch):
    report = dict(event='worker_report', source_worker_id=0, cache_state_valid=True,
                  applied_cache_state_valid=True, effective_queue_length=0, pending_sequences=[],
                  cached_adapters=[], applied_cached_adapters=[])
    path = tmp_path / 'worker_router.jsonl'
    path.write_text(json.dumps(report) + '\n')
    with pytest.raises(TimeoutError):
        smoke.wait_valid_report(tmp_path, 0, num_workers=2)
    path.write_text(json.dumps(report) + '\n' + json.dumps(dict(report, source_worker_id=1)) + '\n')
    assert set(smoke.wait_valid_report(tmp_path, 0, empty=True, num_workers=2)) == {0, 1}
