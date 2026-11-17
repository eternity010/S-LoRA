"""CPU-only next-prefill forecasts, admission parity and fail-closed evidence checks."""

import asyncio
import copy
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from slora.server.router import batch_forecast as core
from slora.server.router.worker_state import WorkerState
from slora.server.router.worker_state_reporter import WorkerStateReporter
from benchmarks.workload_v2 import batch_forecast as bench, performance_replay as perf, performance_run as managed
from benchmarks.workload_v2.tests.test_batch_diagnostics import enable_managed_diagnostics
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from benchmarks.workload_v2.tests.test_performance_run import prepared, lifecycle, execute
from benchmarks.tests.test_routing_experiment.test_dispatch_accounting import manager, worker, report, request
from benchmarks.tests.test_routing_experiment.test_prefill_load_visibility import worker_factory, make_req


def settings(beta=.00954, *, busy=False):
    return dict(protocol=core.BUSY_PROTOCOL if busy else core.PROTOCOL,
        scope='selected_worker_next_batch',max_requests=64,max_report_age_s=.5,
        beta=beta,models={branch:dict(feature=feature,intercept_ms=10.,ms_per_work_unit=.1)
            for branch,feature in [('bgmv','rwpt'),('triton_prefill','tc')]})


def metadata(name='x',length=512,rank=64,**changes):
    return dict(request_id=name,adapter_dir=f'r{rank}',input_len=length,rank=rank,max_output_len=128,
        output_count=0,aborted=False,finished=False,**changes)


def snapshot(waiting=(),active=(),pending=(),incoming=None, *, prefilling=(),busy=False,phase='executing'):
    known=list(active)+list(waiting)+list(prefilling)
    ack=max([r['dispatch_seq'] for r in known] or [0])
    protocol=core.BUSY_PROTOCOL if busy else core.PROTOCOL
    result=dict(protocol=protocol,event='forecast',run_id='run',worker_id=0,attempt=0,
        routing_epoch='epoch',captured_at=100.,snapshot_point='after_selection_before_reservation',
        request=incoming or metadata(),pending=list(pending),state=dict(is_healthy=True,routing_epoch='epoch',
            ack_dispatch_seq=ack,report_seq=2,worker_report_time=99.9,cache_state_valid=True,
            waiting_request_count=len(waiting),current_batch_size=len(active),
            batch_forecast_snapshot=dict(protocol=protocol,run_id='run',valid=True,complete=True,
                waiting_count=len(waiting),active_count=len(active),prefilling_count=0,waiting=list(waiting),
                active=list(active),memory_busy=False,resident_adapter_cells={},
                limits=dict(max_total_tokens=15000,batch_max_tokens=3072,running_max_req_size=1000))))
    if busy:
        result['state']['prefilling_request_count']=len(prefilling)
        observed=result['state']['batch_forecast_snapshot']
        observed.update(prefilling=list(prefilling),prefilling_count=len(prefilling),
                        prefill_phase=phase if prefilling else 'idle')
        observed['resident_adapter_cells']={r['adapter_dir']:r['rank']*4 for r in prefilling}
    return result


def test_default_off_has_no_wire_field_or_recorder(monkeypatch):
    monkeypatch.delenv(core.ENVIRONMENT,raising=False)
    assert core.BatchForecastRecorder.from_environment(None) is None
    state=WorkerState(0)
    assert 'batch_forecast_snapshot' not in state.to_dict()
    reporter=WorkerStateReporter(0)
    assert 'batch_forecast_snapshot' not in reporter._create_state_message(state)


def test_detached_admission_uses_real_limits_without_mutating_state():
    sample=snapshot(waiting=[metadata('q',dispatch_seq=1)],incoming=metadata('x',rank=128))
    before=copy.deepcopy(sample)
    prediction=core.predict(sample,settings())
    assert prediction['status']=='predicted' and prediction['shape']['request_ids']==['q','x']
    assert prediction['shape']['branch']=='triton_prefill'
    assert sample==before


def test_active_requests_do_not_become_prefill_members():
    active=[dict(metadata('active',dispatch_seq=1),output_count=3)]
    prediction=core.predict(snapshot(active=active),settings())
    assert prediction['shape']['request_ids']==['x'] and prediction['shape']['branch']=='bgmv'


def test_two_waiters_over_token_limit_are_not_assumed_to_batch():
    sample=snapshot(waiting=[metadata('q',1800,dispatch_seq=1)],incoming=metadata('x',1800))
    assert core.predict(sample,settings())['reason']=='incoming_not_admitted_in_next_batch'


@pytest.mark.parametrize('pool,allowed',[(896,False),(897,True)])
def test_strict_memory_boundary_and_resident_adapter_counted_once(pool,allowed):
    sample=snapshot()
    observed=sample['state']['batch_forecast_snapshot']
    observed['limits']['max_total_tokens']=pool
    observed['resident_adapter_cells']={'r64':256}
    assert (core.predict(sample,settings())['status']=='predicted') is allowed


def test_running_request_limit_is_obeyed():
    sample=snapshot(active=[dict(metadata('a',dispatch_seq=1),output_count=2)])
    sample['state']['batch_forecast_snapshot']['limits']['running_max_req_size']=1
    assert core.predict(sample,settings())['status']=='abstained'


def test_pending_reservations_join_in_sequence_and_confirmed_requests_do_not_duplicate():
    pending=dict(sequence=2,uncertain=False,request=metadata('p',rank=128))
    sample=snapshot(waiting=[metadata('q',dispatch_seq=1)],pending=[pending])
    assert core.predict(sample,settings())['shape']['request_ids']==['q','p','x']
    sample['pending'][0]['sequence']=1
    with pytest.raises(ValueError,match='covered or unordered'):
        core.predict(sample,settings())


@pytest.mark.parametrize('reason', ['stale_report','unknown_residency','truncated_queue_or_active',
    'prefill_or_preparation_in_progress','uncertain_dispatch','missing_pending_metadata','active_batch_finishing'])
def test_unreliable_snapshots_abstain(reason):
    sample=snapshot()
    observed=sample['state']['batch_forecast_snapshot']
    if reason=='stale_report': sample['state']['worker_report_time']=99.
    elif reason=='unknown_residency': observed['resident_adapter_cells']=None
    elif reason=='truncated_queue_or_active': observed['complete']=False
    elif reason=='prefill_or_preparation_in_progress': observed['prefilling_count']=1
    elif reason in ('uncertain_dispatch','missing_pending_metadata'):
        sample['pending']=[dict(sequence=1,uncertain=reason=='uncertain_dispatch',request=None)]
    else:
        sample=snapshot(active=[dict(metadata('a',dispatch_seq=1),finished=True)])
    assert core.predict(sample,settings())==dict(status='abstained',reason=reason)


def test_waiting_count_or_duplicate_ids_rejected():
    sample=snapshot()
    sample['state']['waiting_request_count']=1
    with pytest.raises(ValueError,match='counters differ'):
        core.predict(sample,settings())
    with pytest.raises(ValueError,match='Duplicate'):
        core.predict(snapshot(waiting=[metadata('x',dispatch_seq=1)]),settings())


def test_branch_rule_does_not_reduce_to_request_count():
    sample=snapshot(waiting=[metadata('q',rank=16,dispatch_seq=1)],incoming=metadata('x',rank=16))
    assert core.predict(sample,settings())['shape']['branch']=='bgmv'


def test_worker_snapshot_report_and_ack_roundtrip(manager,worker):
    worker.resident_adapter_cells={}
    worker._adapter_memory_lock=None
    worker._batch_forecast_options=dict(run_id='run',settings=settings(.00845))
    payload=dict(request(),routing_epoch=manager._routing_epoch,dispatch_seq=1)
    worker._enqueue_routed_request(payload)
    reporter=WorkerStateReporter(0,state_getter=worker._get_state_for_reporter)
    message=reporter._create_state_message(reporter.get_current_state())
    captured=copy.deepcopy(message['batch_forecast_snapshot'])
    assert captured['waiting'][0]['dispatch_seq']==1
    async def apply():
        manager.state_receiver=SimpleNamespace(recv_json=Mock())
        # The Router cannot accept an acknowledgement it has never issued.
        manager._dispatch_tracker.reserve(0,payload['request_id'],100,154)
        from unittest.mock import AsyncMock
        manager.state_receiver.recv_json=AsyncMock(side_effect=[message,asyncio.CancelledError()])
        await manager._process_worker_states()
    asyncio.run(apply())
    assert manager._dispatch_tracker.reported[0].batch_forecast_snapshot==captured
    worker._enqueue_routed_request(dict(payload,request_id='b',dispatch_seq=2))
    assert message['batch_forecast_snapshot']==captured


def test_recorder_failures_do_not_repeat_dispatch(manager):
    manager.router.select_worker=lambda _:0
    manager._batch_forecast=Mock()
    manager._batch_forecast.record.side_effect=OSError('disk full')
    manager._batch_forecast.request_metadata.side_effect=ValueError('bad diagnostic')
    asyncio.run(manager.route_request(request()))
    assert manager.request_senders[0].send_json.await_count==1
    assert manager._dispatch_tracker.pending[0][1].batch_request is None


def test_pending_metadata_retired_only_by_covering_report(manager,tmp_path):
    opts=dict(path=str(tmp_path/'forecast.jsonl'),settings=settings(.00845),run_id='run')
    manager._batch_forecast=core.BatchForecastRecorder(opts,manager.router)
    manager.router.select_worker=lambda _:0
    asyncio.run(manager.route_request(request()))
    assert manager._dispatch_tracker.pending[0][1].batch_request['input_len']==100
    asyncio.run(report(manager,1,0))
    assert manager._dispatch_tracker.pending[0]
    asyncio.run(report(manager,2,1))
    assert not manager._dispatch_tracker.pending[0]


def test_worker_capture_error_does_not_touch_real_queue():
    worker=SimpleNamespace(req_queue=None)
    assert core.worker_snapshot(worker,dict(run_id='r',settings=settings()))['valid'] is False


@pytest.fixture
def saved_forecasts(tmp_path):
    options=settings()
    path=tmp_path/'forecasts.jsonl'
    samples=[snapshot(incoming=metadata('q')),snapshot(pending=[dict(sequence=1,uncertain=False,request=metadata('q'))])]
    records=[dict(request_id=r,adapter_dir='r64',input_len=512,rank=64,output_len=128) for r in ('q','x')]
    header=dict(event='header',protocol=core.PROTOCOL,sequence=0,run_id='run',pid=12345,settings=options)
    lines=[header]
    for seq,sample in enumerate(samples,1):
        lines.append(dict(sample,sequence=seq,compute_elapsed_s=.001,prediction=core.predict(sample,options)))
    path.write_text(''.join(json.dumps(r)+'\n' for r in lines))
    directory=tmp_path/'actual'
    directory.mkdir()
    actual=dict(worker_id=0,sequence=1,timestamp=101.,model_rpc_prefill_wall_ms=40.,
        requests=[dict(request_id=r,adapter_dir='r64',input_len=512,rank=64) for r in ('q','x')])
    (directory/'worker_0.jsonl').write_text('{}\n'+json.dumps(actual)+'\n')
    return path,options,'run',12345,records,directory


def test_offline_match_reports_composition_error_and_earliest_not_best_forecast(saved_forecasts):
    report,details=bench.analyze(*saved_forecasts)
    assert report['coverage']==1 and report['exact_membership_rate']==.5
    assert report['branch_accuracy']==.5 and len(details)==2
    assert report['coarse_forecast']['single_multi_accuracy']==.5
    assert report['coarse_forecast']['batch_size_within_one_rate']==1
    unique=report['earliest_dispatch_per_batch']
    assert unique['predictable_batches']==1
    assert unique['forecast_error']['mae_ms']!=unique['oracle_shape_error']['mae_ms']


def test_abstained_earliest_forecast_is_not_replaced_by_a_later_success(saved_forecasts):
    path=saved_forecasts[0]
    rows=[json.loads(line) for line in path.open()]
    rows[1]['state']['worker_report_time']=99.
    rows[1]['prediction']=core.predict(rows[1],saved_forecasts[1])
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result,_=bench.analyze(*saved_forecasts)
    assert result['coverage']==.5 and result['exact_membership_rate']==1
    assert result['exact_membership_overall_coverage']==.5
    assert result['earliest_dispatch_per_batch']['predictable_batches']==0
    assert result['coarse_forecast']['single_multi_accuracy']==1
    assert result['coarse_forecast']['single_multi_overall_coverage']==.5


def test_coarse_accuracy_accepts_approximate_sizes_and_inclusive_tolerances():
    rows=[dict(single_multi_correct=True,absolute_batch_size_error=1,observed_ms=100.,predicted_ms=p)
          for p in (80.,130.,150.,151.)]
    result=bench.coarse_accuracy(rows,8)
    assert result['single_multi_accuracy']==1 and result['single_multi_overall_coverage']==.5
    assert result['batch_size_within_one_rate']==1
    for tolerance,count in [(20,1),(30,2),(50,3)]:
        assert result['timing_within_pct'][str(tolerance)]==dict(correct=count,
            rate_among_predictions=count/4,overall_coverage=count/8)


def test_no_predictions_does_not_look_like_perfect_coarse_accuracy():
    result=bench.coarse_accuracy([],10)
    assert result['single_multi_accuracy'] is None and result['single_multi_overall_coverage']==0
    assert result['timing_within_pct']['30']==dict(correct=0,rate_among_predictions=None,overall_coverage=0)


@pytest.mark.parametrize('failure',['missing','prediction','request','wrong_worker','past_batch','header'])
def test_corrupted_forecast_evidence_fails(saved_forecasts,failure):
    path= saved_forecasts[0]
    rows=[json.loads(line) for line in path.open()]
    if failure=='missing': rows.pop()
    elif failure=='prediction': rows[1]['prediction']['shape']['batch_size']=99
    elif failure=='request': rows[1]['request']['rank']=16
    elif failure=='wrong_worker': rows[1]['worker_id']=1
    elif failure=='past_batch': rows[1]['captured_at']=102.
    else: rows[0]['pid']=999
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):
        bench.analyze(*saved_forecasts)


def test_normal_managed_run_suppresses_inherited_forecast(lifecycle,tmp_path,monkeypatch):
    monkeypatch.setenv(core.ENVIRONMENT,'do not inherit')
    runner=lifecycle[-1]
    start=runner._start_server
    def checked(config):
        assert core.ENVIRONMENT not in os.environ
        start(config)
    runner._start_server=checked
    result,code=execute(lifecycle,tmp_path/'normal')
    assert code==0 and result['performance_result']
    assert os.environ[core.ENVIRONMENT]=='do not inherit'


@pytest.mark.parametrize('missing',[False,True])
@pytest.mark.parametrize('busy',[False,True])
def test_managed_shadow_checks_coverage_and_never_marks_performance(lifecycle,tmp_path,monkeypatch,missing,busy):
    enable_managed_diagnostics(lifecycle,monkeypatch)
    config,plan,_,runner=lifecycle
    options=settings(config.profiled_rank_beta,busy=busy)
    plan['batch_forecast']=options
    plan['identity']=dict(plan['identity'],batch_forecast=options)
    plan['input_fingerprint']=perf.json_digest(plan['identity'])
    get=runner.get
    def receipt(*args,**kwargs):
        response=get(*args,**kwargs)
        value=response.json()
        value['performance_snapshot']['batch_forecast_settings']=options
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:value)
    runner._local_http.get=receipt
    start=runner._start_server
    def started(selected):
        start(selected)
        runtime=json.loads(os.environ[core.ENVIRONMENT])
        header=dict(event='header',protocol=options['protocol'],sequence=0,run_id=runtime['run_id'],pid=12345,settings=options)
        with open(runtime['path'],'x') as f:
            f.write(json.dumps(header)+'\n')
    runner._start_server=started
    replay=managed.replay_requests
    async def measured(*args,**kwargs):
        result=await replay(*args,**kwargs)
        runtime=json.loads(os.environ[core.ENVIRONMENT])
        rows=result['records'][:-1] if missing else result['records']
        with open(runtime['path'],'a') as f:
            for sequence,r in enumerate(rows,1):
                # Fully logged abstentions must not be mistaken for prediction accuracy.
                sample=dict(protocol=options['protocol'],event='forecast',run_id=runtime['run_id'],worker_id=0,
                    request=dict(request_id=r['request_id'],adapter_dir=r['adapter_dir'],input_len=r['input_len'],
                        rank=r['rank'],max_output_len=r['output_len'],output_count=0,aborted=False,finished=False),
                    captured_at=0.,routing_epoch='epoch',attempt=0,snapshot_point='after_selection_before_reservation',
                    state=dict(is_healthy=True,routing_epoch='epoch',ack_dispatch_seq=0,report_seq=0),pending=[],
                    sequence=sequence,compute_elapsed_s=.001)
                sample['prediction']=core.predict(sample,options)
                if busy:
                    sample['baseline_prediction']=core.predict_baseline(sample,options)
                f.write(json.dumps(sample)+'\n')
        return result
    monkeypatch.setattr(managed,'replay_requests',measured)
    result,code=execute(lifecycle,tmp_path/'shadow')
    assert not result['performance_result']
    if missing:
        assert code==1 and not result['diagnostic_result']
        assert any('Batch forecast validation failed' in e for e in result['errors'])
    else:
        assert code==0 and result['diagnostic_result']
        assert result['batch_forecast']['coverage']==0
        assert result['batch_forecast']['exact_membership_rate'] is None
        manifest=json.loads((tmp_path/'shadow/manifest.json').read_text())
        assert manifest['protocol']=='managed-'+options['protocol'] and manifest['forecast_artifacts']
        if busy:
            assert result['batch_forecast']['paired_comparison']['newly_predicted_requests']==0


def test_plan_binds_forecast_identity(prepared):
    _,plan,_=prepared
    plan['batch_forecast']=settings()
    with pytest.raises(ValueError,match='forecast identity'):
        perf.validate_plan(plan)


def test_prepare_reuses_cpu_asset_preflight_and_freezes_reference(assets,prepared,monkeypatch):
    _,original,_=prepared
    original=json.loads(json.dumps(original))
    frozen=dict(models=settings()['models'],beta=.00954,reference_analysis='reference',reference_analysis_sha256='hash',
        original_source_sha256={})
    monkeypatch.setattr(bench,'calibration',lambda _: (frozen,original))
    _,plan,_=bench.prepare(assets[0],'trace.jsonl',tokenizer=Tokenizer())
    perf.validate_plan(plan)
    assert plan['batch_forecast']['max_requests']==64 and plan['batch_forecast']['max_report_age_s']==.5


def test_calibration_rejects_modified_reference_input(tmp_path):
    p=tmp_path/'reference.json'
    p.write_text(json.dumps(dict(protocol=bench.cost.PROTOCOL,status='completed',beta_fitted=False,performance_result=False,
        provenance=dict(directory=str(tmp_path),input_sha256={'reference.json':'0'*64}))))
    with pytest.raises(ValueError,match='Reference evidence changed'):
        bench.calibration(p)


def test_busy_extension_preserves_baseline_and_detaches_projected_requests(monkeypatch):
    from slora.server.router import req_queue
    sample=snapshot(active=[dict(metadata('a',dispatch_seq=1),output_count=4)],
        prefilling=[metadata('f',rank=128,dispatch_seq=2)],
        waiting=[metadata('q',dispatch_seq=3)],busy=True)
    before=copy.deepcopy(sample)
    captured=[]
    real=req_queue.ReqQueue.generate_new_batch
    def admission(queue,current,*args,**kwargs):
        captured.extend((r.request_id,len(r.output_ids)) for r in current.reqs)
        return real(queue,current,*args,**kwargs)
    monkeypatch.setattr(req_queue.ReqQueue,'generate_new_batch',admission)
    assert core.predict_baseline(sample,settings(busy=True))['reason']=='prefill_or_preparation_in_progress'
    result=core.predict(sample,settings(busy=True))
    assert result['shape']['request_ids']==['q','x']
    assert result['horizon']=='after_current_prefill_and_one_decode'
    assert captured==[('a',5),('f',2)]
    assert sample==before


@pytest.mark.parametrize('limit,allowed',[(1533,False),(1534,True)])
def test_busy_projection_strict_memory_boundary_counts_prefill_and_residency_once(limit,allowed):
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True)
    sample['state']['batch_forecast_snapshot']['limits']['max_total_tokens']=limit
    assert (core.predict(sample,settings(busy=True))['status']=='predicted') is allowed


@pytest.mark.parametrize('output_limit,allowed',[(1,True),(2,True),(3,False)])
def test_busy_projection_drops_only_requests_reaching_requested_limit(output_limit,allowed):
    f=dict(metadata('f',dispatch_seq=1),max_output_len=output_limit)
    sample=snapshot(prefilling=[f],busy=True)
    sample['state']['batch_forecast_snapshot']['limits']['running_max_req_size']=1
    assert (core.predict(sample,settings(busy=True))['status']=='predicted') is allowed


@pytest.mark.parametrize('phase',['preparing','finishing','unknown'])
def test_busy_projection_never_guesses_through_unstable_phases(phase):
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True,phase=phase)
    assert core.predict(sample,settings(busy=True))['reason']=='prefill_phase_not_projectable'


@pytest.mark.parametrize('phase',['ready','executing','prefilled'])
def test_busy_projection_accepts_stable_prefill_boundaries(phase):
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True,phase=phase)
    result=core.predict(sample,settings(busy=True))
    assert result['status']=='predicted' and result['source_prefill_phase']==phase


@pytest.mark.parametrize('failure,reason',[
    ('locked','prefill_or_preparation_in_progress'),
    ('residency','unknown_residency'),('missing_adapter','prefill_residency_unverified'),
    ('finished','prefill_batch_finishing'),('aborted','prefill_batch_finishing'),
    ('output_started','prefill_batch_finishing'),('truncated','truncated_queue_or_active'),
])
def test_busy_projection_fails_closed_on_unsafe_state(failure,reason):
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True)
    observed=sample['state']['batch_forecast_snapshot']
    if failure=='locked': observed['memory_busy']=True
    elif failure=='residency': observed['resident_adapter_cells']=None
    elif failure=='missing_adapter': observed['resident_adapter_cells']={}
    elif failure=='truncated': observed['complete']=False
    elif failure=='output_started': observed['prefilling'][0]['output_count']=1
    else: observed['prefilling'][0][failure]=True
    assert core.predict(sample,settings(busy=True))==dict(status='abstained',reason=reason)


@pytest.mark.parametrize('failure',['count','missing','ack','duplicate'])
def test_busy_projection_rejects_inconsistent_prefill_metadata(failure):
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True)
    observed=sample['state']['batch_forecast_snapshot']
    if failure=='count': sample['state']['prefilling_request_count']=2
    elif failure=='missing': observed['prefilling']=[]
    elif failure=='ack': sample['state']['ack_dispatch_seq']=0
    else: observed['prefilling'][0]['request_id']='x'
    with pytest.raises(ValueError):
        core.predict(sample,settings(busy=True))


def test_busy_extension_does_not_simulate_later_batches_or_invent_future_arrivals():
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],
        waiting=[metadata('q',1800,dispatch_seq=2)],incoming=metadata('x',1800),busy=True)
    assert core.predict(sample,settings(busy=True))['reason']=='incoming_not_admitted_after_current_prefill'
    sample=snapshot(busy=True)
    assert core.predict(sample,settings(busy=True))==core.predict_baseline(sample,settings(busy=True))


def test_busy_worker_snapshot_bounds_prefill_metadata_and_copies_requests(worker):
    from slora.server.io_struct import Batch
    worker.resident_adapter_cells={'adapter':256}
    worker._adapter_memory_lock=None
    worker._batch_forecast_prefill_phase='executing'
    worker._enqueue_routed_request(dict(request(),routing_epoch=worker._routing_epoch,dispatch_seq=1))
    req=worker.req_queue.waiting_req_list.pop()
    worker.prefilling_batch=Batch('f',[req])
    options=dict(run_id='run',settings=settings(.00845,busy=True))
    captured=core.worker_snapshot(worker,options)
    assert captured['valid'] and captured['complete']
    assert captured['prefill_phase']=='executing' and captured['prefilling'][0]['dispatch_seq']==1
    req.output_ids.append(42)
    assert captured['prefilling'][0]['output_count']==0
    options['settings']['max_requests']=1
    worker.prefilling_batch.reqs.append(copy.copy(req))
    bounded=core.worker_snapshot(worker,options)
    assert not bounded['complete'] and bounded['prefilling_count']==2 and len(bounded['prefilling'])==1


def test_actual_worker_reports_stable_boundaries_for_synchronous_prefill(worker_factory):
    req=make_req('f',max_new_tokens=3)
    req.routing_epoch='epoch'
    req.dispatch_seq=1
    worker,observed=worker_factory([req])
    worker._routing_epoch='epoch'
    worker._ack_dispatch_seq=1
    worker.resident_adapter_cells={req.adapter_dir:64}
    worker._batch_forecast_options=dict(run_id='run',settings=settings(.00845,busy=True))
    checkpoints=[]
    async def checkpoint():
        checkpoints.append(core.worker_snapshot(worker,worker._batch_forecast_options))
        await asyncio.sleep(0)
    worker._cooperative_checkpoint=checkpoint
    def prefill(_):
        observed['synchronous_prefill']=core.worker_snapshot(worker,worker._batch_forecast_options)
        return {req.request_id:(42,{})}
    worker.model_rpc.prefill_batch.side_effect=prefill
    responses=asyncio.run(worker._process_requests())
    assert len(responses)==2 and all(r['success'] for r in responses)
    assert [s['prefill_phase'] for s in checkpoints]==['ready','prefilled']
    assert all(s['valid'] and s['prefilling'][0]['output_count']==0 for s in checkpoints)
    assert observed['load'][0]['batch_forecast_snapshot']['prefill_phase']=='preparing'
    assert observed['init'][0]['batch_forecast_snapshot']['memory_busy']
    assert observed['synchronous_prefill']['prefill_phase']=='executing'
    assert observed['decode'][0]['batch_forecast_snapshot']['prefill_phase']=='idle'
    assert worker._batch_forecast_prefill_phase=='idle' and worker.prefilling_batch is None


@pytest.mark.parametrize('failure',['load','init','prefill','cancel_load','cancel_prefill'])
def test_worker_resets_forecast_phase_on_failure_or_cancellation(worker_factory,failure):
    worker,_=worker_factory([make_req('f')],fail_at=failure)
    if failure.startswith('cancel_'):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(worker._process_requests())
    else:
        asyncio.run(worker._process_requests())
    assert worker._batch_forecast_prefill_phase=='idle' and worker.prefilling_batch is None


def test_busy_recorder_saves_both_predictions_on_one_snapshot(manager,tmp_path,monkeypatch):
    from slora.server.router.worker_state import WorkerState
    opts=dict(path=str(tmp_path/'v2.jsonl'),settings=settings(.00845,busy=True),run_id='run')
    recorder=core.BatchForecastRecorder(opts,manager.router)
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True)
    sample['state']['routing_epoch']=manager._routing_epoch
    sample['state']['worker_id']=0
    monkeypatch.setattr(core.time,'time',lambda:100.)
    manager._dispatch_tracker.reported[0]=WorkerState.from_dict(sample['state'])
    recorder.record(manager.router,manager._dispatch_tracker,request(),0,0)
    header,row=[json.loads(line) for line in (tmp_path/'v2.jsonl').read_text().splitlines()]
    assert header['protocol']==row['protocol']==core.BUSY_PROTOCOL
    assert row['prediction']['status']=='predicted'
    assert row['baseline_prediction']['status']=='abstained'
    assert row['prediction']==core.predict(row,opts['settings'])


@pytest.fixture
def saved_busy_forecasts(saved_forecasts):
    path,_,run_id,pid,records,directory=saved_forecasts
    options=settings(busy=True)
    header=dict(event='header',protocol=core.BUSY_PROTOCOL,sequence=0,run_id=run_id,pid=pid,settings=options)
    sample=snapshot(prefilling=[metadata('f',dispatch_seq=1)],busy=True,incoming=metadata('q'))
    sample['prediction']=core.predict(sample,options)
    sample['baseline_prediction']=core.predict_baseline(sample,options)
    # This previously prefilling request was dispatched earlier, while idle.
    first=snapshot(incoming=metadata('f'),busy=True)
    first['captured_at']=99.7
    first['state']['worker_report_time']=99.6
    first.update(sequence=1,compute_elapsed_s=.001,captured_at=99.7,
                 prediction=core.predict(first,options),baseline_prediction=core.predict_baseline(first,options))
    sample.update(sequence=2,compute_elapsed_s=.001)
    last=snapshot(pending=[dict(sequence=2,uncertain=False,request=metadata('q'))],
        prefilling=[metadata('f',dispatch_seq=1)],busy=True)
    last.update(sequence=3,compute_elapsed_s=.001,
                prediction=core.predict(last,options),baseline_prediction=core.predict_baseline(last,options))
    path.write_text(''.join(json.dumps(r)+'\n' for r in (header,first,sample,last)))
    actual=json.loads((directory/'worker_0.jsonl').read_text().splitlines()[1])
    first_batch=dict(actual,sequence=1,timestamp=99.9,requests=[dict(request_id='f',adapter_dir='r64',input_len=512,rank=64)])
    actual['sequence']=2
    (directory/'worker_0.jsonl').write_text('{}\n'+json.dumps(first_batch)+'\n'+json.dumps(actual)+'\n')
    records.append(dict(request_id='f',adapter_dir='r64',input_len=512,rank=64,output_len=128))
    return path,options,run_id,pid,records,directory


def test_busy_offline_comparison_includes_abstentions_and_earliest_batch(saved_busy_forecasts):
    report,details=bench.analyze(*saved_busy_forecasts)
    assert report['coverage']==1 and report['baseline']['coverage']==pytest.approx(1/3)
    paired=report['paired_comparison']
    assert paired['newly_predicted_requests']==2 and paired['lost_predictions']==0
    assert paired['new_forecasts_by_prefill_phase']=={'executing':2}
    assert paired['new_forecasts_coarse']['timing_within_pct']['30']['overall_coverage']==0
    assert paired['correct_within_30_delta']==0  # Extra predictions can be inaccurate.
    assert report['earliest_dispatch_per_batch']['predictable_batches']==2
    assert report['baseline']['earliest_dispatch_per_batch']['predictable_batches']==1
    assert [r['forecast_horizon'] for r in details]==[
        'next_admission','after_current_prefill_and_one_decode','after_current_prefill_and_one_decode']


@pytest.mark.parametrize('failure',['missing_baseline','changed_baseline','prefill_metadata'])
def test_busy_offline_rejects_invalid_paired_evidence(saved_busy_forecasts,failure):
    path=saved_busy_forecasts[0]
    rows=[json.loads(line) for line in path.open()]
    if failure=='missing_baseline': del rows[2]['baseline_prediction']
    elif failure=='changed_baseline': rows[1]['baseline_prediction']['shape']['batch_size']=99
    else: rows[2]['state']['batch_forecast_snapshot']['prefilling'][0]['rank']=16
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):
        bench.analyze(*saved_busy_forecasts)


def test_prepare_busy_extension_is_explicit_and_bound_to_plan(assets,prepared,monkeypatch):
    _,original,_=prepared
    original=json.loads(json.dumps(original))
    frozen=dict(models=settings()['models'],beta=.00954,reference_analysis='reference',reference_analysis_sha256='hash',
        original_source_sha256={})
    monkeypatch.setattr(bench,'calibration',lambda _: (frozen,original))
    _,plan,_=bench.prepare(assets[0],'trace.jsonl',tokenizer=Tokenizer(),busy_prefill=True)
    assert plan['batch_forecast']['protocol']==core.BUSY_PROTOCOL
    assert plan['identity']['batch_forecast']==plan['batch_forecast']
    perf.validate_plan(plan)
