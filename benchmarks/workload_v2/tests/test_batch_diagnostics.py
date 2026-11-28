"""CPU checks of real-batch metadata, exact coverage and diagnostic-only lifecycle."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.workload_v2 import batch_diagnostics as diag
from benchmarks.workload_v2 import performance_replay as perf
from benchmarks.workload_v2 import performance_run as managed
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from benchmarks.workload_v2.tests.test_performance_run import execute, lifecycle, prepared
from slora.server.router.prefill_diagnostics import ENVIRONMENT, PROTOCOL, PrefillBatchLog
from slora.server.router.model_infer.model_rpc import ModelRpcServer


def settings(beta=.00954):
    return dict(protocol=PROTOCOL, beta=beta, timing='model_rpc_prefill_wall', scope='all_prefill_batches')


@pytest.fixture
def server():
    params = SimpleNamespace(swap=True, scheduler='slora', no_lora=False, no_kernel=False,
        no_lora_compute=False, bmm=False, no_mem_pool=False, batch_max_tokens=3072,
        max_total_token_num=15000, max_req_total_len=2048)
    batch = SimpleNamespace(requests=[{'request_id':'a'}, {'request_id':'b'}],
        adapter_dirs=['r16', 'r128'], input_lengths=[256, 512], nopad_total_token_num=768,
        nopad_max_len_in_batch=512)
    return SimpleNamespace(world_size=1, input_params=params, cache={'batch':batch},
        adapters=[SimpleNamespace(r=16), SimpleNamespace(r=128)], adapter_id={'r16':0, 'r128':1},
        forward=Mock(return_value={'a':(1,{}), 'b':(2,{})}))


def logger_for(tmp_path, server):
    return PrefillBatchLog(dict(directory=str(tmp_path), run_id='run', settings=settings()), server, 0, 0, .00954)


def test_default_off_does_not_touch_server_or_files(monkeypatch):
    monkeypatch.delenv(ENVIRONMENT, raising=False)
    assert PrefillBatchLog.from_environment(None, 0, 0, .00954) is None
    obj = SimpleNamespace(forward=Mock(return_value='result'))
    assert ModelRpcServer.exposed_prefill_batch(obj, 'x') == 'result'
    obj.forward.assert_called_once_with('x', is_prefill=True)


def test_capture_precedes_token_growth_and_decode_is_not_logged(server, tmp_path):
    log = logger_for(tmp_path, server)
    server._prefill_batch_log = log
    def forward(batch_id, is_prefill):
        server.cache[batch_id].input_lengths[0] += 1
        return {'a':(1,{}), 'b':(2,{})}
    server.forward.side_effect = forward
    ModelRpcServer.exposed_prefill_batch(server, 'batch')
    ModelRpcServer.exposed_decode_batch(server, 'batch')
    assert server.forward.call_count == 2
    lines = [json.loads(line) for line in log.path.open()]
    assert len(lines) == 2 and lines[1]['event'] == 'prefill'
    assert [r['input_len'] for r in lines[1]['requests']] == [256,512]
    assert lines[1]['branch_from_dimensions'] == 'triton_prefill'
    assert lines[1]['distinct_adapters'] == 2 and lines[1]['model_rpc_prefill_wall_ms'] > 0


def test_inference_failure_is_not_retried(server, tmp_path):
    log = logger_for(tmp_path, server)
    server.forward.side_effect = RuntimeError('engine failed')
    with pytest.raises(RuntimeError, match='engine failed'):
        log.forward(server, 'batch')
    assert server.forward.call_count == 1
    assert len(log.path.read_text().splitlines()) == 1


@pytest.mark.parametrize('failure', ['capture','write'])
def test_instrument_failure_does_not_duplicate_or_cancel_inference(server, tmp_path, failure):
    log = logger_for(tmp_path, server)
    if failure == 'capture':
        server.cache['batch'].nopad_total_token_num = -1
    else:
        log.path = SimpleNamespace(open=Mock(side_effect=OSError('disk full')))
    result = log.forward(server, 'batch')
    assert set(result) == {'a','b'} and log.errors == 1
    server.forward.assert_called_once_with('batch', is_prefill=True)


def test_wrong_beta_or_existing_log_fails_startup(server, tmp_path):
    logger_for(tmp_path, server)
    with pytest.raises(FileExistsError):
        logger_for(tmp_path, server)
    with pytest.raises(ValueError, match='settings/backend'):
        PrefillBatchLog(dict(directory=str(tmp_path), run_id='run', settings=settings(.1)), server, 1, 1, .00954)


@pytest.fixture
def batch_plan(assets):
    return diag.prepare(assets[0], 'trace.jsonl', tokenizer=Tokenizer())


def write_headers(directory, config, options, run_id, batch_max_tokens=3072):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for wid, gpu in enumerate(map(int, config.gpu_ids.split(','))):
        header = dict(event='header', sequence=0, protocol=PROTOCOL, worker_id=wid, gpu_id=gpu,
            pid=20000+wid, run_id=run_id, settings=options,
            backend=dict(world_size=1, num_token=config.num_token, max_req_total_len=2048,
                         batch_max_tokens=batch_max_tokens))
        (directory / f'worker_{wid}.jsonl').write_text(json.dumps(header)+'\n')


def append_batches(directory, records, *, all_on_zero=False):
    counts = {'0':0, '1':0}
    for wid in range(2):
        selected = records if wid == 0 and all_on_zero else [] if all_on_zero else records[wid*50:(wid+1)*50]
        counts[str(wid)] = len(selected)
        pos, seq = 0, 0
        with (Path(directory) / f'worker_{wid}.jsonl').open('a') as handle:
            while pos < len(selected):
                size = (seq % 3) + 1
                requests = [{k:r[k] for k in ('request_id','adapter_dir','input_len','rank')}
                            for r in selected[pos:pos+size]]
                pos += len(requests)
                seq += 1
                lengths = [r['input_len'] for r in requests]
                ranks = [r['rank'] for r in requests]
                row = dict(event='prefill', sequence=seq, worker_id=wid, batch_id=f'{wid}-{seq}', requests=requests,
                    batch_size=len(requests), total_prompt_tokens=sum(lengths), min_input_len=min(lengths),
                    max_input_len=max(lengths), max_rank=max(ranks), distinct_adapters=len({r['adapter_dir'] for r in requests}),
                    branch_from_dimensions='triton_prefill' if len(requests)>=2 and max(lengths)>=200 and max(ranks)>=64 else 'bgmv',
                    rwpt=sum(diag.rank_weighted_prompt_tokens(r['input_len'],r['rank'],.00954) for r in requests),
                    model_rpc_prefill_wall_ms=1., timestamp=1.)
                handle.write(json.dumps(row)+'\n')
    return counts


@pytest.fixture
def evidence(batch_plan, tmp_path):
    config, plan, _ = batch_plan
    records = [dict(r, request_id='test-'+str(r['trace_req_id']), success=True) for r in plan['requests']]
    directory = tmp_path / 'logs'
    write_headers(directory, config, plan['batch_diagnostics'], 'run')
    headers = diag.read_headers(directory, config, plan['batch_diagnostics'], 'run', {'20000','20001'})
    counts = append_batches(directory, records)
    return directory, config, plan, records, headers, counts


def test_exact_request_and_worker_coverage_with_distinct_denominators(evidence):
    report = diag.analyze(*evidence)
    assert report['requests'] == 100 and report['prefill_batches'] > 0
    assert not report['performance_result']
    groups = report['groups']['single_vs_multi']
    assert groups['single']['request_share'] < groups['single']['batch_share']
    assert sum(v['requests'] for v in groups.values()) == 100
    assert sum(v['rpc_time_share'] for v in groups.values()) == pytest.approx(1.)
    assert report['groups']['microbenchmark_shape_scope']['outside']['requests'] == 100


@pytest.mark.parametrize('failure', ['missing','duplicate','rank','shape','branch','time','sequence','header'])
def test_corrupt_or_incomplete_batches_fail_analysis(evidence, failure):
    directory = evidence[0]
    path = directory/'worker_0.jsonl'
    rows = [json.loads(line) for line in path.open()]
    if failure == 'missing':
        rows.pop()
    elif failure == 'duplicate':
        rows[2]['requests'][0] = copy.deepcopy(rows[1]['requests'][0])
    elif failure == 'rank':
        rows[1]['requests'][0]['rank'] = 8
    elif failure == 'shape':
        rows[1]['total_prompt_tokens'] += 1
    elif failure == 'branch':
        rows[1]['branch_from_dimensions'] = 'wrong'
    elif failure == 'time':
        rows[1]['model_rpc_prefill_wall_ms'] = -1
    elif failure == 'sequence':
        rows[1]['sequence'] = 10
    else:
        rows[0]['run_id'] = 'another'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):
        diag.analyze(*evidence)


def test_headers_require_owned_distinct_worker_processes(evidence):
    directory, config, plan, *_ = evidence
    with pytest.raises(ValueError, match='owned unique'):
        diag.read_headers(directory, config, plan['batch_diagnostics'], 'run', {'20000'})


def test_dataset_length_bound_is_not_the_service_length_limit(evidence):
    directory, config, plan, *_ = evidence
    for wid in range(config.num_workers):
        path = directory/f'worker_{wid}.jsonl'
        rows = [json.loads(line) for line in path.open()]
        rows[0]['backend']['max_req_total_len'] = 3072
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    limits = dict(max_req_total_len=3072, batch_max_tokens=3072)
    headers = diag.read_headers(directory, config, plan['batch_diagnostics'], 'run', serving_limits=limits)
    assert headers['0']['backend']['max_req_total_len'] == 3072
    with pytest.raises(ValueError, match='actual service receipt'):
        diag.read_headers(directory, config, plan['batch_diagnostics'], 'run',
                          serving_limits=dict(limits, max_req_total_len=2048))


def test_settings_are_bound_to_plan_identity(batch_plan):
    _, plan, _ = batch_plan
    plan['batch_diagnostics'] = dict(plan['batch_diagnostics'], beta=99)
    with pytest.raises(ValueError, match='Batch diagnostic identity'):
        perf.validate_plan(plan)


def test_analysis_rechecks_client_records_against_frozen_trace(evidence):
    evidence[3][0]['input_len'] += 1
    with pytest.raises(ValueError, match='frozen trace plan'):
        diag.analyze(*evidence)


def enable_managed_diagnostics(lifecycle, monkeypatch, *, missing_row=False):
    config, plan, _, runner = lifecycle
    options = settings(config.profiled_rank_beta)
    plan['batch_diagnostics'] = options
    plan['identity'] = dict(plan['identity'], batch_diagnostics=options)
    plan['input_fingerprint'] = perf.json_digest(plan['identity'])
    original_start = runner._start_server
    def start(selected):
        original_start(selected)
        runtime = json.loads(os.environ[ENVIRONMENT])
        write_headers(runtime['directory'], config, options, runtime['run_id'],
                      batch_max_tokens=plan['startup']['batch_max_tokens'])
    runner._start_server = start
    runner._get_slora_pids = lambda: {'12345','20000','20001'}
    original_replay = managed.replay_requests
    async def replay(*args, **kwargs):
        result = await original_replay(*args, **kwargs)
        runtime = json.loads(os.environ[ENVIRONMENT])
        selected = result['records'][:-1] if missing_row else result['records']
        append_batches(runtime['directory'], selected, all_on_zero=True)
        return result
    monkeypatch.setattr(managed, 'replay_requests', replay)


def test_managed_batch_diagnostic_never_becomes_a_performance_result(lifecycle, tmp_path, monkeypatch):
    enable_managed_diagnostics(lifecycle, monkeypatch)
    report, code = execute(lifecycle, tmp_path/'run')
    assert code == 0 and report['diagnostic_result'] and not report['performance_result']
    assert report['batch_diagnostics']['requests'] == 100
    assert 'diagnostic_client_metrics' in report and 'metrics' not in report
    manifest = json.loads((tmp_path/'run/manifest.json').read_text())
    assert manifest['protocol'] == 'managed-prefill-batch-diagnostics-v1' and manifest['batch_artifacts']


def test_missing_batch_request_invalidates_managed_result(lifecycle, tmp_path, monkeypatch):
    enable_managed_diagnostics(lifecycle, monkeypatch, missing_row=True)
    report, code = execute(lifecycle, tmp_path/'run')
    assert code == 1 and not report['diagnostic_result'] and not report['performance_result']
    assert 'Batch diagnostic validation failed' in report['errors'][0]


def test_normal_performance_suppresses_and_restores_inherited_batch_logging(lifecycle, tmp_path, monkeypatch):
    monkeypatch.setenv(ENVIRONMENT, 'old')
    runner = lifecycle[-1]
    original = runner._start_server
    def start(config):
        assert ENVIRONMENT not in os.environ
        original(config)
    runner._start_server = start
    report, code = execute(lifecycle, tmp_path/'run')
    assert code == 0 and report['performance_result'] and os.environ[ENVIRONMENT] == 'old'


def test_cli_dry_run_never_starts_gpu(batch_plan, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(diag, 'prepare', lambda *args, **kwargs: batch_plan)
    monkeypatch.setattr(managed, 'run', Mock(side_effect=AssertionError('GPU forbidden')))
    output = tmp_path/'absent'
    assert diag.main(['--dry-run','--output-root',str(output)]) == 0 and not output.exists()
    assert json.loads(capsys.readouterr().out)['server_started'] is False
