"""CPU checks for beta-pair protocol, ordering and failure handling."""

import asyncio
import copy
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import run_routing_comparison as cli
from routing_experiment import beta_comparison as beta
from routing_experiment.runner import ExperimentRunner
from routing_experiment.suite import ExperimentSuite


@pytest.fixture
def assets(tmp_path, monkeypatch):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps(dict(rms_norm_eps=1e-5,
        max_position_embeddings=4096, intermediate_size=11008)))
    for rank in (16, 64, 128):
        source = tmp_path / f'rank{rank}'
        source.mkdir()
        (source / 'adapter_config.json').write_text(json.dumps(dict(r=rank)))
    adapters = [(str(model), str(tmp_path / f'rank{rank}') + f'-{i}')
                for i in range(4) for rank in (16, 64, 128)]
    config = replace(ExperimentRunner.resolve_suite_configs('dp-llama2-beta-pilot-6rps')[0],
                     num_adapters=12, duration=1)
    trace = tmp_path / 'trace.jsonl'
    rows = [dict(req_id=i, adapter_id=i % 3, input_len=i + 4, output_len=2, req_time=i * .1)
            for i in range(6)]
    trace.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    monkeypatch.setattr(beta, 'inspect_adapter', lambda source, base, expected, rank: dict(rank=rank))
    tokenizer = SimpleNamespace(encode=lambda text: list(range(len(text.split()) + 2)))
    return config, model, adapters, trace, tokenizer


def plan_for(assets):
    config, model, adapters, trace, tokenizer = assets
    return beta.build_beta_plan(config, model, adapters, trace, tokenizer)


@pytest.mark.parametrize('suffix,order', [('pilot', [0.00845]), ('ab', [0.00845, 0.00954]),
                                        ('ba', [0.00954, 0.00845])])
def test_suite_orders_change_only_beta(suffix, order):
    name = f'dp-llama2-beta-{suffix}-6rps'
    configs = ExperimentRunner.resolve_suite_configs(name)
    assert [c.profiled_rank_beta for c in configs] == order
    assert ExperimentSuite.get_suite_info(name)['config_count'] == len(order)
    for config in configs:
        config.validate()
        assert (config.gpu_ids, config.num_workers, config.duration, config.req_rate) == ('0,1', 2, 180, 6.0)
        assert config.num_adapters == 100 and config.num_token == 15000
        assert config.load_metric == 'rwpt_active' and config.routing_w2 == .4
        assert not config.allow_shared_gpu and not config.enable_replication
        assert config.to_server_args()[config.to_server_args().index('--profiled-rank-beta') + 1] == str(config.profiled_rank_beta)
    if len(configs) == 2:
        assert replace(configs[0], profiled_rank_beta=configs[1].profiled_rank_beta) == configs[1]


@pytest.mark.parametrize('override', [dict(allow_shared_gpu=True), dict(num_workers=1, gpu_ids='0'),
                                     dict(load_metric='rwpt'), dict(routing_w2=.5), dict(enable_replication=True),
                                     dict(profiled_rank_beta=float('nan')), dict(profiled_rank_beta=float('inf'))])
def test_pair_guards_reject_unfair_or_invalid_settings(assets, override):
    with pytest.raises(ValueError):
        replace(assets[0], **override).validate()


def test_fixed_mapping_lengths_and_fingerprint(assets):
    plan = plan_for(assets)
    assert len(plan['requests']) == 6
    assert plan['rank_request_counts'] == {16: 2, 64: 2, 128: 2}
    assert all(r['input_len'] == r['nominal_input_len'] + 2 for r in plan['requests'])
    config, model, adapters, trace, tokenizer = assets
    other = beta.build_beta_plan(replace(config, profiled_rank_beta=.00954, workload_name='other-order'),
                                 model, adapters, trace, tokenizer)
    assert plan['comparison_fingerprint'] == other['comparison_fingerprint']
    changed = beta.build_beta_plan(replace(config, gpu_ids='0,2'), model, adapters, trace, tokenizer)
    assert plan['comparison_fingerprint'] != changed['comparison_fingerprint']
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    rows[0]['req_time'] = .001
    trace.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    assert plan['comparison_fingerprint'] != plan_for(assets)['comparison_fingerprint']


@pytest.mark.parametrize('damage', ['base', 'missing_rank', 'duplicate_id', 'length', 'arrival',
                                   'count', 'one_rank_traffic', 'invalid_adapter'])
def test_preflight_rejects_mismatched_assets_or_trace(assets, damage):
    config, model, adapters, trace, tokenizer = assets
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if damage == 'base':
        (model / 'config.json').write_text('{}')
    elif damage == 'missing_rank':
        (model.parent / 'rank128/adapter_config.json').write_text('{"r": 32}')
    elif damage == 'duplicate_id':
        rows[-1]['req_id'] = 0
    elif damage == 'length':
        rows[0]['input_len'] = 2048
    elif damage == 'arrival':
        rows[-1]['req_time'] = float('nan')
    elif damage == 'count':
        rows.pop()
    elif damage == 'one_rank_traffic':
        for row in rows:
            row['adapter_id'] = 0
    else:
        rows[-1]['adapter_id'] = 99
    trace.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError):
        beta.build_beta_plan(config, model, adapters, trace, tokenizer)


@pytest.fixture
def evidence(assets):
    config = assets[0]
    plan = plan_for(assets)
    records, routes = [], []
    for i, row in enumerate(plan['requests']):
        request_id = f'beta-{i}'
        tokens = [dict(token=dict(id=13, text='\n', logprob=-.1), finished=last) for last in (False, True)]
        records.append(dict(row, request_id=request_id, success=True, tokens=tokens, output_tokens=2,
                            generated_text='\n\n', ttft=.1, total_latency=.2, schedule_delay=.001))
        routes.append(dict(request_id=request_id, selected_worker=i % 2, adapter_dir=row['adapter_dir'],
                           prompt_len=row['input_len'], profiled_rank_beta=config.profiled_rank_beta,
                           load_metric=config.load_metric, routing_w1=1.0, routing_w2=.4, routing_w3=0.0,
                           workers={str(wid): dict(load_pressure=.1) for wid in (0, 1)}))
    return config, plan, records, routes


def test_complete_pair_trial_is_not_claimed_near_saturation(evidence):
    summary = beta.analyze_beta_replay(*evidence, elapsed=1)
    assert summary['status'] == 'passed'
    assert summary['worker_request_counts'] == {0: 3, 1: 3}
    assert summary['empty_or_whitespace_requests'] == 6
    assert not summary['near_saturation_assumed']


@pytest.mark.parametrize('damage', ['http', 'short', 'logprob', 'finished', 'duplicate_route',
                                   'wrong_beta', 'wrong_adapter', 'wrong_prompt', 'wrong_weights',
                                   'no_pressure', 'timing', 'trace_mismatch'])
def test_corrupted_trial_cannot_pass(evidence, damage):
    config, plan, records, routes = evidence
    if damage == 'http':
        records[0]['success'] = False
    elif damage == 'short':
        records[0]['output_tokens'] = 1
    elif damage == 'logprob':
        records[0]['tokens'][0]['token']['logprob'] = float('nan')
    elif damage == 'finished':
        records[0]['tokens'][-1]['finished'] = False
    elif damage == 'duplicate_route':
        routes.append(copy.deepcopy(routes[0]))
    elif damage == 'wrong_beta':
        routes[0]['profiled_rank_beta'] = .00954
    elif damage == 'wrong_adapter':
        routes[0]['adapter_dir'] = 'other'
    elif damage == 'wrong_prompt':
        routes[0]['prompt_len'] += 1
    elif damage == 'wrong_weights':
        routes[0]['routing_w2'] = 1.0
    elif damage == 'no_pressure':
        routes[0]['workers']['0'].clear()
    elif damage == 'timing':
        records[0]['ttft'] = float('nan')
    else:
        records[0]['req_time'] += .1
    assert beta.analyze_beta_replay(config, plan, records, routes, 1)['status'] == 'failed'


def test_missing_worker_traffic_is_reported(evidence):
    config, plan, records, routes = evidence
    for route in routes:
        route['selected_worker'] = 0
    assert beta.analyze_beta_replay(config, plan, records, routes, 1)['status'] == 'incomplete'


def test_async_replay_uses_fixed_arrivals_and_ignores_proxy(evidence, monkeypatch):
    import aiohttp
    _, plan, _, _ = evidence
    for row in plan['requests']:
        row['req_time'] = 0
    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    factory = Mock(return_value=session)
    monkeypatch.setattr(aiohttp, 'ClientSession', factory)

    async def send(_session, host, case, **options):
        assert options['require_nonempty_text'] is False
        return dict(case, tokens=[{}, {}], sent_at=beta.time.time(), finished_at=beta.time.time(),
                    ttft=.1, total_latency=.2, generated_text='ok', success=True)

    monkeypatch.setattr(beta, 'send_smoke_request', send)
    records, elapsed = asyncio.run(beta.replay_beta_requests('http://localhost', plan))
    assert factory.call_args.kwargs['trust_env'] is False
    assert [r['trace_req_id'] for r in records] == list(range(6))
    assert len({r['request_id'] for r in records}) == 6
    assert all('prompt' not in r and r['output_tokens'] == 2 for r in records)
    assert elapsed > 0


def test_filtered_special_token_text_is_not_a_failed_performance_request(evidence):
    for record in evidence[2]:
        record['generated_text'] = ''
        for event in record['tokens']:
            event['token'].update(id=2, text='')
    assert beta.analyze_beta_replay(*evidence, elapsed=1)['status'] == 'passed'


def test_performance_suite_refuses_heavy_lifecycle_logging(tmp_path):
    runner = ExperimentRunner(output_dir=str(tmp_path), validation_log=True)
    config = ExperimentRunner.resolve_suite_configs('dp-llama2-beta-pilot-6rps')[0]
    with pytest.raises(ValueError, match='validation-log'):
        runner._start_server(config)


@pytest.mark.parametrize('reset_ok', [False, True])
def test_trial_driver_saves_failure_and_success_evidence(evidence, tmp_path, monkeypatch, reset_ok):
    config, plan, records, routes = evidence
    runner = ExperimentRunner(output_dir=str(tmp_path))
    runner._current_diagnostics_dir = tmp_path
    runner._beta_comparison_plan = plan
    runner._gpu_preflight = dict(allow_shared_gpu=False)
    monkeypatch.setattr(runner, '_reset_adapter_cache', lambda: reset_ok)
    calculate = Mock(return_value=dict(total_requests=6))
    monkeypatch.setattr(runner, '_calculate_benchmark_stats', calculate)
    replay = AsyncMock(return_value=(records, 1))
    monkeypatch.setattr(beta, 'replay_beta_requests', replay)
    (tmp_path / 'route_decisions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in routes))
    if reset_ok:
        assert beta.run_beta_comparison(runner, config)['total_requests'] == 6
    else:
        with pytest.raises(RuntimeError, match='failed/incomplete'):
            beta.run_beta_comparison(runner, config)
        calculate.assert_not_called()
        replay.assert_not_called()
    saved = json.loads((tmp_path / 'beta_comparison_summary.json').read_text())
    assert saved['status'] == ('passed' if reset_ok else 'failed')
    assert (tmp_path / 'beta_comparison_manifest.json').exists()
    assert list(tmp_path.glob('request_latencies_*.jsonl'))


@pytest.mark.parametrize('suite', ['dp-llama2-beta-ab-6rps', 'dp-llama2-beta-ba-6rps'])
def test_each_pair_configuration_forces_fresh_server(tmp_path, monkeypatch, suite):
    runner = ExperimentRunner(output_dir=str(tmp_path))
    experiment = Mock(return_value=SimpleNamespace(throughput=1., avg_latency=1.))
    monkeypatch.setattr(runner, 'run_single_experiment', experiment)
    monkeypatch.setattr(runner, '_needs_server_restart', lambda _: False)
    monkeypatch.setattr(runner, '_stop_server', Mock())
    monkeypatch.setattr('routing_experiment.runner.time.sleep', lambda _: None)
    runner.run_suite(suite)
    assert experiment.call_count == 2
    assert all(call.kwargs['start_server'] is True for call in experiment.call_args_list)
    with pytest.raises(ValueError, match='fresh server'):
        ExperimentRunner.run_single_experiment(runner, ExperimentRunner.resolve_suite_configs(suite)[0],
                                               start_server=False)


def test_beta_dry_run_does_not_construct_runner(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, 'argv', ['run_routing_comparison.py', '--suite', 'dp-llama2-beta-ab-6rps',
                                    '--gpu-ids', '0,2', '--dry-run', '--output-dir', str(tmp_path / 'absent')])
    monkeypatch.setattr(ExperimentRunner, '__init__', Mock(side_effect=AssertionError('GPU startup')))
    cli.main()
    assert [x['profiled_rank_beta'] for x in json.loads(capsys.readouterr().out)] == [.00845, .00954]
    assert not (tmp_path / 'absent').exists()
