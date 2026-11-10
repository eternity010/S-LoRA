"""CPU tests for strict full-trace validation and owned-server cleanup."""

import copy
import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from benchmarks.workload_v2 import functional_replay as replay
from benchmarks.workload_v2.common import PROMPT_RECIPE, VERSION, build_catalog, sha256, write_json, write_jsonl


class Tokenizer:
    def encode(self, text):
        return [1, 3] + [2] * text.count(' a')

    def decode(self, ids, **kwargs):
        return '\n' * len(ids)


@pytest.fixture
def assets(tmp_path, monkeypatch):
    model = tmp_path / 'model'
    model.mkdir()
    write_json(model / 'config.json', {})
    checks = [dict(rank=rank, adapter_dir=str(tmp_path / f'rank{rank}'),
                   weight_sha256={'fixture.bin': str(rank)}, config_sha256=str(rank)) for rank in replay.RANKS]
    monkeypatch.setattr(replay, 'inspect_adapter', lambda source, model, expected, rank:
                        next(check for check in checks if check['rank'] == rank))
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    write_json(dataset / 'adapter_catalog.json', build_catalog(2027))
    rows = [dict(req_id=i, adapter_id=i, rank=replay.RANKS[i % 3], input_len=7 + i % 3,
                 output_len=2, req_time=i / 10, prompt_recipe=PROMPT_RECIPE) for i in range(100)]
    write_jsonl(dataset / 'trace.jsonl', rows)
    entry = dict(trace_path='trace.jsonl', statistics_path='stats.json', duration_s=10,
                 target_rps=10, requests=100, window_id='w00', seed=2027, scenario='balanced')
    manifest = dict(version=VERSION, prompt_recipe=PROMPT_RECIPE, traces=[entry],
                    catalog_path='adapter_catalog.json', catalog_seed=2027, adapter_checks=checks,
                    tokenizer=dict(path=str(model), file_sha256={'config.json': sha256(model / 'config.json')}),
                    max_total_tokens=2048, request_count=100,
                    file_sha256={name: sha256(dataset / name) for name in ('trace.jsonl', 'adapter_catalog.json')})
    write_json(dataset / 'dataset_manifest.json', manifest)
    write_json(dataset / 'audit_report.json', dict(status='passed', errors=[], warnings=[], source_verified=True,
               manifest_sha256=sha256(dataset / 'dataset_manifest.json')))
    return dataset, manifest, rows


def plan_for(assets):
    return replay.build_plan(assets[0], 'trace.jsonl', '0,1', True, Tokenizer())


def test_cpu_plan_uses_catalog_exact_prompt_and_full_duration(assets):
    config, plan, _ = plan_for(assets)
    assert config.num_adapters == 100 and config.duration == 10
    assert config.allow_shared_gpu and config.profiled_rank_beta == .00954
    assert plan['performance_result'] is False and plan['full_trace_replayed'] is True
    assert len(plan['requests']) == 100
    assert {row['adapter_id'] for row in plan['requests']} == set(range(100))
    assert plan['requests'][98]['adapter_dir'].endswith('rank128-32')
    assert plan['input_lengths_checked'] == 3


@pytest.mark.parametrize('damage', ['hash', 'rank', 'recipe', 'length', 'arrival', 'duplicates', 'catalog'])
def test_plan_rejects_malformed_trace_or_catalog(assets, damage):
    dataset, manifest, rows = assets
    if damage == 'rank':
        rows[0]['rank'] = 128
    elif damage == 'recipe':
        rows[0]['prompt_recipe'] = 'wrong'
    elif damage == 'length':
        rows[0]['input_len'] = 2048
    elif damage == 'arrival':
        rows[-1]['req_time'] = 10
    elif damage == 'duplicates':
        rows[-1]['req_id'] = 0
    elif damage == 'catalog':
        catalog = build_catalog(2027)
        catalog[0]['rank'] = 64
        write_json(dataset / 'adapter_catalog.json', catalog)
    write_jsonl(dataset / 'trace.jsonl', rows)
    if damage != 'hash':
        for name in manifest['file_sha256']:
            manifest['file_sha256'][name] = sha256(dataset / name)
        write_json(dataset / 'dataset_manifest.json', manifest)
        write_json(dataset / 'audit_report.json', dict(status='passed', errors=[], warnings=[], source_verified=True,
                   manifest_sha256=sha256(dataset / 'dataset_manifest.json')))
    else:
        with (dataset / 'trace.jsonl').open('a') as handle:
            handle.write('{}\n')
    with pytest.raises(ValueError):
        plan_for(assets)


@pytest.fixture
def evidence(assets):
    config, plan, tokenizer = plan_for(assets)
    records, routes, workers = [], [], []
    for i, case in enumerate(plan['requests']):
        rid, wid = f'test-{i}', i % 2
        tokens = [dict(token=dict(id=13, text='\n', logprob=-.1), finished=last) for last in (False, True)]
        records.append(dict(case, request_id=rid, success=True, tokens=tokens, generated_text='\n\n',
                            ttft=.1, total_latency=.2))
        routes.append(dict(request_id=rid, selected_worker=wid, adapter_dir=case['adapter_dir'],
                           prompt_len=case['input_len'], profiled_rank_beta=config.profiled_rank_beta,
                           load_metric=config.load_metric, routing_w1=1.0, routing_w2=.4, routing_w3=0.0))
        workers.extend([dict(case, request_id=rid, event='received', worker_id=wid, _log_worker_id=wid),
                        dict(event='terminal', request_id=rid, worker_id=wid, _log_worker_id=wid, success=True)])
    return dict(config=config, plan=plan, records=records, routes=routes, workers=workers,
                dispatch=dict(errors=[], missing_coverage=[]), tokenizer=tokenizer, reset_confirmed=True)


def test_analysis_checks_full_coverage_but_never_claims_semantic_quality(evidence):
    summary = replay.analyze(**evidence)
    assert summary['status'] == 'passed'
    assert summary['completed_requests'] == 100 and summary['active_adapter_count'] == 100
    assert summary['rank_request_counts'] == {16: 34, 64: 33, 128: 33}
    assert summary['whitespace_only_requests'] == 100 and summary['warnings']
    assert not summary['performance_result'] and 'throughput' not in summary


@pytest.mark.parametrize('damage', ['missing_client', 'duplicate_client', 'wrong_client', 'missing_route',
                                   'wrong_worker', 'wrong_prompt', 'wrong_beta', 'worker_rank', 'worker_failure',
                                   'duplicate_terminal', 'token_count', 'token_nan', 'bad_decode', 'timing', 'reset'])
def test_bad_evidence_fails(evidence, damage):
    if damage == 'missing_client':
        evidence['records'].pop()
    elif damage == 'duplicate_client':
        evidence['records'].append(copy.deepcopy(evidence['records'][0]))
    elif damage == 'wrong_client':
        evidence['records'][0]['input_len'] += 1
    elif damage == 'missing_route':
        evidence['routes'].pop()
    elif damage == 'wrong_worker':
        evidence['routes'][0]['selected_worker'] = 1
    elif damage == 'wrong_prompt':
        evidence['routes'][0]['prompt_len'] += 1
    elif damage == 'wrong_beta':
        evidence['routes'][0]['profiled_rank_beta'] = 0
    elif damage == 'worker_rank':
        evidence['workers'][0]['rank'] = 128
    elif damage == 'worker_failure':
        evidence['workers'][1]['success'] = False
    elif damage == 'duplicate_terminal':
        evidence['workers'].append(evidence['workers'][1])
    elif damage == 'token_count':
        evidence['records'][0]['tokens'].pop()
    elif damage == 'token_nan':
        evidence['records'][0]['tokens'][0]['token']['logprob'] = float('nan')
    elif damage == 'bad_decode':
        evidence['records'][0]['tokens'][0]['token']['text'] = 'wrong'
    elif damage == 'timing':
        evidence['records'][0]['ttft'] = float('nan')
    else:
        evidence['reset_confirmed'] = False
    assert replay.analyze(**evidence)['status'] == 'failed'


def test_lifecycle_wrong_original_length_fails(evidence):
    case = evidence['records'][0]
    evidence['workers'].append(dict(event='lifecycle', worker_id=0, _log_worker_id=0,
        requests=dict(active=[dict(case, input_len=999)])))
    assert replay.analyze(**evidence)['status'] == 'failed'


def test_startup_failure_always_cleans_up_and_saves_failure(assets, tmp_path, monkeypatch):
    config, plan, tokenizer = plan_for(assets)
    runner = Mock()
    runner._start_server.side_effect = RuntimeError('occupied GPU')
    monkeypatch.setenv('SLORA_REAL_MODEL', 'old-value')
    output = tmp_path / 'output'
    result = replay.run(config, plan, tokenizer, output, runner_factory=lambda **kw: runner)
    assert result['status'] == 'failed' and 'occupied GPU' in result['errors'][0]
    runner._stop_server.assert_called_once()
    runner._local_http.close.assert_called_once()
    assert os.environ['SLORA_REAL_MODEL'] == 'old-value'
    assert json.loads((output / 'functional_replay_summary.json').read_text())['status'] == 'failed'
    with pytest.raises(FileExistsError):
        replay.run(config, plan, tokenizer, output, runner_factory=lambda **kw: runner)


def test_successful_runner_does_not_save_performance_result(evidence, tmp_path, monkeypatch):
    runner = Mock()
    runner._gpu_preflight = dict(allow_shared_gpu=True)
    runner._current_diagnostics_dir = tmp_path / 'diagnostics'
    runner._update_routing_config.return_value = True
    runner._reset_adapter_cache.return_value = True
    runner.server_host = 'http://localhost:38000'
    monkeypatch.setenv('PATH', '/unrelated-base-environment')
    old_path = os.environ['PATH']

    def check_launch_environment(config):
        assert os.environ['PATH'].split(os.pathsep)[0] == str(Path(sys.executable).parent)
        assert os.environ['PYTHONPATH'].split(os.pathsep)[0] == str(Path(__file__).resolve().parents[3])

    runner._start_server.side_effect = check_launch_environment
    monkeypatch.setattr(replay, 'wait_valid_report', lambda *a, **kw: None)
    monkeypatch.setattr(replay, 'wait_for_dispatch_drain', lambda *a, **kw: None)
    monkeypatch.setattr(replay, 'analyze_dispatch_evidence', lambda *a, **kw: evidence['dispatch'])
    monkeypatch.setattr(replay, 'read_records', lambda *a: evidence['routes'])
    monkeypatch.setattr(replay, 'worker_rows', lambda *a: evidence['workers'])

    async def fake_replay(host, plan, records, timeout):
        records.extend(evidence['records'])

    monkeypatch.setattr(replay, 'replay', fake_replay)
    output = tmp_path / 'successful'
    result = replay.run(evidence['config'], evidence['plan'], evidence['tokenizer'], output,
                        runner_factory=lambda **kw: runner)
    assert result['status'] == 'passed' and not result['performance_result']
    runner._calculate_benchmark_stats.assert_not_called()
    runner._save_result.assert_not_called()
    runner._stop_server.assert_called_once()
    assert os.environ['PATH'] == old_path
    assert not (output / 'results.jsonl').exists()
