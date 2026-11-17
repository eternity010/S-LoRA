"""Frozen-reference validation must never train on the new window."""

import copy
import json

import pytest

from benchmarks.workload_v2 import batch_cost_analysis as cost
from benchmarks.workload_v2 import batch_cost_validation as validation
from benchmarks.workload_v2.common import sha256, write_json
from benchmarks.workload_v2.tests.test_batch_cost_analysis import row


@pytest.fixture
def reference():
    rows = [row(i,feature='rwpt' if i%2==0 else 'tc') for i in range(180)]
    report,_ = cost.analyze(rows,1000.,180.)
    return report,rows


def test_target_is_evaluated_without_any_fit(reference,monkeypatch):
    report,rows=reference
    before=copy.deepcopy(report)
    monkeypatch.setattr(cost,'fit_line',lambda *a:pytest.fail('Target fitting is forbidden'))
    result,predictions=validation.evaluate(report,rows)
    assert result['conclusion']=='reproduced'
    assert result['target_fitted_parameters']==0 and not result['performance_result']
    assert result['strata']['single']['target']['batches']==90
    assert len([p for p in predictions if p['stratum']=='all' and p['model']=='tc'])==180
    assert report==before
    for name,entry in result['strata'].items():
        for model,fit in entry['models'].items():
            assert fit['intercept_ms']==report['strata'][name]['models'][model]['intercept_ms']
            assert fit['ms_per_work_unit']==report['strata'][name]['models'][model]['ms_per_work_unit']


def test_nonreproduction_is_valid_not_an_analysis_failure(reference):
    report,_=reference
    changed=[row(i,feature='tc' if i%2==0 else 'rwpt') for i in range(180)]
    result,_=validation.evaluate(report,changed)
    assert result['status']=='completed' and result['conclusion']=='not_reproduced'
    assert not all(result['direction_checks'].values())


def test_sparse_group_is_inconclusive(reference):
    report,rows=reference
    result,_=validation.evaluate(report,rows[:10])
    assert result['conclusion']=='insufficient_samples'
    assert set(result['direction_checks'].values())=={None}


@pytest.fixture
def saved_reference(reference,tmp_path,monkeypatch):
    report,rows=reference
    directory=tmp_path/'reference'
    directory.mkdir()
    manifest=directory/'manifest.json'
    write_json(manifest,dict(original=True))
    provenance=dict(run_id='reference',directory=str(directory),beta=.00954,
        input_sha256={'manifest.json':sha256(manifest)},analysis_source_sha256=sha256(cost.__file__))
    report=dict(report,provenance=provenance)
    path=tmp_path/'analysis.json'
    write_json(path,report)
    monkeypatch.setattr(cost,'load_run',lambda directory:(rows,1000.,180.,provenance))
    return path


def test_reference_fit_reproduction_handles_json_key_types(saved_reference):
    loaded=validation.load_reference(saved_reference)
    assert loaded['strata']['single']['models']['rwpt']['fitted_parameters']==2


@pytest.mark.parametrize('field',['slope','evidence','source'])
def test_modified_reference_rejected(saved_reference,field):
    report=json.loads(saved_reference.read_text())
    if field=='slope':
        report['strata']['single']['models']['rwpt']['ms_per_work_unit']+=1
    elif field=='evidence':
        report['provenance']['input_sha256']['manifest.json']='0'*64
    else:
        report['provenance']['analysis_source_sha256']='0'*64
    write_json(saved_reference,report)
    with pytest.raises(ValueError):
        validation.load_reference(saved_reference)


@pytest.fixture
def compatible(tmp_path):
    common=dict(base_model='base',adapter_sources={'16':'adapter'},adapter_mapping={'0':'a'},
        seed=2027,scenario='production_reference',manifest_sha256='manifest',catalog_sha256='catalog',
        prompt_recipe='recipe',batch_diagnostics={'beta':.00954},
        identity={'config':{'gpu_ids':'0,1','profiled_rank_beta':.00954,'routing_w2':.4}})
    provenances=[]
    for name in ('w01','w02'):
        directory=tmp_path/name
        directory.mkdir()
        write_json(directory/'manifest.json',dict(plan=dict(common,source_window=name,trace_sha256=name)))
        provenances.append(dict(run_id=name,directory=str(directory),beta=.00954))
    return dict(provenance=provenances[0]),provenances[1]


def test_compatible_new_window_accepted(compatible):
    validation.check_compatibility(*compatible)


@pytest.mark.parametrize('change',['same_run','same_window','w2','beta','mapping'])
def test_nonmatching_target_rejected(compatible,change):
    reference,target=compatible
    path=cost.Path(target['directory'])/'manifest.json'
    manifest=json.loads(path.read_text())
    if change=='same_run':
        target['run_id']=reference['provenance']['run_id']
    elif change=='same_window':
        manifest['plan']['source_window']='w01'
    elif change=='w2':
        manifest['plan']['identity']['config']['routing_w2']=.8
    elif change=='beta':
        target['beta']=.02
    else:
        manifest['plan']['adapter_mapping']={}
    write_json(path,manifest)
    with pytest.raises(ValueError):
        validation.check_compatibility(reference,target)


def test_cli_saves_separately_and_never_overwrites(reference,compatible,tmp_path,monkeypatch):
    report,rows=reference
    previous,target=compatible
    for provenance in (previous['provenance'],target):
        path=cost.Path(provenance['directory'])/'manifest.json'
        provenance['input_sha256']={'manifest.json':sha256(path)}
    report['provenance']=previous['provenance']
    path=tmp_path/'reference-analysis.json'
    write_json(path,report)
    monkeypatch.setattr(validation,'load_reference',lambda p:report)
    monkeypatch.setattr(cost,'load_run',lambda p:(rows,2000.,180.,target))
    output=tmp_path/'analysis'
    argv=['--reference-analysis',str(path),'--run-dir',target['directory'],'--output-dir',str(output)]
    assert validation.main(argv)==0
    saved=json.loads((output/'validation.json').read_text())
    assert saved['target_fitted_parameters']==0 and not saved['performance_result']
    assert (output/'validation_predictions.jsonl').exists()
    for provenance in (previous['provenance'],target):
        assert sha256(cost.Path(provenance['directory'])/'manifest.json')==provenance['input_sha256']['manifest.json']
    with pytest.raises(FileExistsError):
        validation.main(argv)
