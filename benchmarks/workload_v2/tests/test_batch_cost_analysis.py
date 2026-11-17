"""CPU checks for temporal holdout, equal-parameter fits and immutable evidence."""

import copy
import json
from datetime import datetime, timezone

import pytest

from benchmarks.workload_v2 import batch_cost_analysis as cost
from benchmarks.workload_v2 import batch_diagnostics
from benchmarks.workload_v2.common import sha256, write_json, write_jsonl
from benchmarks.workload_v2.tests.test_batch_diagnostics import batch_plan, evidence
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from slora.server.router.rwpt import rank_weighted_prompt_tokens


def row(index, *, feature='tc'):
    rank = (16,64,128)[index % 3]
    requests = [dict(rank=rank, input_len=64+(index*29)%900)]
    if index % 2:
        requests.append(dict(rank=(16,64,128)[(index+1)%3], input_len=64+(index*37)%900))
    raw = sum(r['input_len'] for r in requests)
    rwpt = sum(rank_weighted_prompt_tokens(r['input_len'],r['rank'],.00954) for r in requests)
    branch = ('triton_prefill' if len(requests)>=2 and max(r['input_len'] for r in requests)>=200
              and max(r['rank'] for r in requests)>=64 else 'bgmv')
    return dict(worker_id=index%2, sequence=index+1, timestamp=1000+index+.5,
        model_rpc_prefill_wall_ms=11+.08*({'tc':raw,'rwpt':rwpt}[feature]),
        total_prompt_tokens=raw, rwpt=rwpt, requests=requests, batch_size=len(requests),
        max_input_len=max(r['input_len'] for r in requests), branch_from_dimensions=branch)


@pytest.mark.parametrize('target', ['tc','rwpt'])
def test_recovers_known_line_on_time_heldout_batches(target):
    report, predictions = cost.analyze([row(i,feature=target) for i in range(180)],1000.,180.)
    assert report['coverage']['training']['batches'] == 120
    assert report['coverage']['holdout']['batches'] == 60
    assert report['coverage']['excluded_crossing']['batches'] == 0
    assert report['beta_fitted'] is False and report['performance_result'] is False
    models = report['strata']['all']['models']
    assert models[target]['holdout']['mae_ms'] < 1e-10
    assert models['rwpt' if target=='tc' else 'tc']['holdout']['mae_ms'] > 1
    assert all(m['fitted_parameters']==2 for s in report['strata'].values() for m in s['models'].values())
    assert all(p['sequence'] >= 121 for p in predictions)


def test_holdout_targets_cannot_change_training_coefficients():
    rows = [row(i) for i in range(180)]
    original, _ = cost.analyze(rows,1000.,180.)
    changed = copy.deepcopy(rows)
    for r in changed[120:]:
        r['model_rpc_prefill_wall_ms'] += 5
    updated, _ = cost.analyze(changed,1000.,180.)
    for name in ('tc','rwpt'):
        left, right = [report['strata']['all']['models'][name] for report in (original,updated)]
        assert left['intercept_ms'] == right['intercept_ms']
        assert left['ms_per_work_unit'] == right['ms_per_work_unit']
        assert left['holdout']['mae_ms'] != right['holdout']['mae_ms']


def test_crossing_batches_excluded_and_final_drain_is_holdout():
    rows = [dict(row(1),timestamp=1119.5,model_rpc_prefill_wall_ms=40),
            dict(row(2),timestamp=1120.2,model_rpc_prefill_wall_ms=400),
            dict(row(3),timestamp=1185.,model_rpc_prefill_wall_ms=40)]
    training,holdout,crossing,cutoff = cost.split_batches(rows,1000.,180.)
    assert cutoff == 1120
    assert [r['sequence'] for r in training] == [2]
    assert [r['sequence'] for r in crossing] == [3]
    assert [r['sequence'] for r in holdout] == [4]


@pytest.mark.parametrize('field,value', [('model_rpc_prefill_wall_ms',-1),
    ('model_rpc_prefill_wall_ms',float('nan')),('total_prompt_tokens',0),('rwpt',float('inf'))])
def test_invalid_samples_are_rejected(field,value):
    sample = dict(row(0),**{field:value})
    with pytest.raises(ValueError,match='Invalid batch'):
        cost.split_batches([sample],1000.,180.)


def test_duplicate_batches_and_pre_replay_rows_are_rejected():
    with pytest.raises(ValueError,match='Duplicate'):
        cost.split_batches([row(0),row(0)],1000.,180.)
    with pytest.raises(ValueError,match='precedes'):
        cost.split_batches([dict(row(0),timestamp=999.)],1000.,180.)


def test_sparse_strata_are_not_presented_as_comparisons():
    rows = [dict(row(i),batch_size=1,branch_from_dimensions='bgmv') for i in range(180)]
    report, _ = cost.analyze(rows,1000.,180.)
    assert report['strata']['multi']['status'] == 'insufficient_samples'
    assert report['strata']['multi']['models'] == {}


def test_constant_features_do_not_claim_a_two_parameter_fit():
    rows = [dict(row(i),total_prompt_tokens=100,rwpt=200) for i in range(180)]
    with pytest.raises(ValueError,match='Insufficient data'):
        cost.analyze(rows,1000.,180.)


def test_zero_beta_features_produce_identical_predictions():
    rows = [dict(row(i),rwpt=row(i)['total_prompt_tokens']) for i in range(180)]
    report, _ = cost.analyze(rows,1000.,180.)
    fits = report['strata']['all']['models']
    assert fits['tc'] == fits['rwpt']


def test_metrics_retain_nonpositive_predictions_and_undefined_r2():
    metrics = cost.error_metrics([2.,2.],[-1.,2.])
    assert metrics['nonpositive_predictions'] == 1
    assert metrics['r2'] is None
    assert metrics['mape_pct'] == 75
    with pytest.raises(ValueError,match='Invalid predictions'):
        cost.error_metrics([0.],[1.])


@pytest.fixture
def saved_run(evidence,tmp_path):
    directory,config,plan,records,headers,counts = evidence
    run = tmp_path/'run'
    directory.rename(run)
    (run/'prefill_batches').mkdir()
    for wid in range(config.num_workers):
        (run/f'worker_{wid}.jsonl').rename(run/'prefill_batches'/f'worker_{wid}.jsonl')
    summary = batch_diagnostics.analyze(run/'prefill_batches',config,plan,records,headers,counts)
    write_json(run/'batch_diagnostics_summary.json',summary)
    write_json(run/'summary.json',dict(run_id='run',status='completed',diagnostic_result=True,
        performance_result=False,cleanup_confirmed=True,validation_status='passed',errors=[]))
    write_jsonl(run/'request_records.jsonl',records)
    write_json(run/'server_receipts.json',dict(batch_headers=headers,
        before=dict(performance_snapshot=dict(serving_limits=dict(batch_max_tokens=3072,max_req_total_len=2048))),
        after=dict(worker_request_counts=counts)))
    write_json(run/'gpu_observations.json',[dict(errors=[],processes=[dict(pid=20000+i,gpu_id=str(i),owned=True)
        for i in range(config.num_workers)])])
    source='benchmarks/workload_v2/batch_diagnostics.py'
    root=cost.Path(__file__).resolve().parents[3]
    write_json(run/'manifest.json',dict(protocol='managed-prefill-batch-diagnostics-v1',run_id='run',plan=plan,
        source_sha256={source:sha256(root/source)},
        batch_artifacts={'batch_diagnostics_summary.json':dict(sha256=sha256(run/'batch_diagnostics_summary.json'),
            size_bytes=(run/'batch_diagnostics_summary.json').stat().st_size)},
        replay_start_utc=datetime.fromtimestamp(0,timezone.utc).isoformat()))
    return run


def test_load_revalidates_coverage_identity_and_hashes_without_gpu(saved_run,monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,'_lazy_init',lambda:pytest.fail('CUDA forbidden'))
    rows,start,duration,provenance=cost.load_run(saved_run)
    assert rows and start == 0 and duration > 0
    assert provenance['beta'] == .00954 and provenance['verified_original_source_files'] == 1
    assert provenance['input_sha256']['manifest.json'] == sha256(saved_run/'manifest.json')


@pytest.mark.parametrize('failure',['artifact','requests','gpu','source','summary'])
def test_corrupt_evidence_is_rejected(saved_run,failure):
    if failure == 'artifact':
        with (saved_run/'batch_diagnostics_summary.json').open('a') as f:
            f.write(' ')
    elif failure == 'requests':
        records=cost.read_jsonl(saved_run/'request_records.jsonl')
        write_jsonl(saved_run/'request_records.jsonl',records[:-1])
    elif failure == 'gpu':
        write_json(saved_run/'gpu_observations.json',[dict(errors=['foreign process'],processes=[])])
    elif failure == 'source':
        manifest=json.loads((saved_run/'manifest.json').read_text())
        manifest['source_sha256']={k:'0'*64 for k in manifest['source_sha256']}
        write_json(saved_run/'manifest.json',manifest)
    else:
        summary=json.loads((saved_run/'summary.json').read_text())
        write_json(saved_run/'summary.json',dict(summary,performance_result=True))
    with pytest.raises(ValueError):
        cost.load_run(saved_run)


def test_cli_separately_saves_analysis_without_overwriting_inputs(tmp_path,monkeypatch,capsys):
    run=tmp_path/'original'
    run.mkdir()
    source=run/'summary.json'
    source.write_text('{"original":true}\n')
    before=source.read_bytes()
    monkeypatch.setattr(cost,'load_run',lambda directory:([row(i) for i in range(180)],1000.,180.,
        dict(run_id='original',beta=.00954,input_sha256={'summary.json':sha256(source)})))
    assert cost.main(['--run-dir',str(run),'--output-dir',str(tmp_path/'analysis')]) == 0
    assert source.read_bytes() == before
    assert (tmp_path/'analysis/holdout_predictions.jsonl').exists()
    report=json.loads((tmp_path/'analysis/analysis.json').read_text())
    assert report['performance_result'] is False
    assert 'TC MAPE' in (tmp_path/'analysis/report.md').read_text()
    with pytest.raises(FileExistsError):
        cost.main(['--run-dir',str(run),'--output-dir',str(tmp_path/'analysis')])
