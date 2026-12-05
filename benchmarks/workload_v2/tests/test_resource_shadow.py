"""CPU resource-budget observations, paired choices and strict evidence checks."""

import asyncio
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from slora.server.router import resource_shadow as core
from slora.server.router.worker_state import RoutingConfig, WorkerState
from slora.server.router.worker_state_reporter import WorkerStateReporter
from slora.server.router.req_queue import ReqQueue
from benchmarks.workload_v2 import resource_shadow as bench, performance_run as managed, performance_replay as perf
from benchmarks.workload_v2.tests.test_functional_replay import assets, Tokenizer
from benchmarks.workload_v2.tests.test_performance_run import lifecycle, prepared, execute
from benchmarks.tests.test_routing_experiment.test_dispatch_accounting import manager, worker, report, request
from benchmarks.tests.test_routing_experiment.test_prefill_load_visibility import worker_factory, make_req


def settings(beta=.00954, w2=.4):
    return dict(protocol=core.PROTOCOL, budget_model='all-known-outstanding-v1', max_requests=64,
                max_report_age_s=.5, beta=beta, w1=1., w2=w2)


def metadata(name='x', rank=64, length=512, **changes):
    row = dict(request_id=name, adapter_dir=f'r{rank}', rank=rank, input_len=length,
               max_output_len=128, output_count=0, finished=False, aborted=False)
    row.update(changes)
    return row


def state(wid=0, *, load=0, total=4096, resident=None, waiting=(), active=(), prefilling=(), live=0):
    resident = {'r64':256} if resident is None else resident
    groups = dict(waiting=list(waiting), active=list(active), prefilling=list(prefilling))
    known = sum(groups.values(), [])
    return WorkerState(wid, cached_adapters=set(resident), pending_prefill_tokens=load,
        queue_length=len(known), waiting_request_count=len(waiting), current_batch_size=len(active),
        prefilling_request_count=len(prefilling), routing_epoch='epoch', report_seq=2,
        ack_dispatch_seq=max([r['dispatch_seq'] for r in known] or [0]), worker_report_time=99.9,
        resource_snapshot=dict(protocol=core.PROTOCOL, run_id='run', valid=True, requests=groups,
            resident_adapter_cells=resident, protected_adapters=[], total_cells=total,
            available_cells=total-sum(resident.values())-live, kv_live_cells=live,
            resident_cells=sum(resident.values()), limits=dict(max_total_tokens=total,
                batch_max_tokens=3072, running_max_req_size=1000)))


def risk(value, incoming=None, pending=()):
    return core.resource_risk(value.to_dict(), list(pending), incoming or metadata(),
                              settings(), 'run', 'epoch', 100.)


def decision(states=None, incoming=None, config=None):
    config = config or RoutingConfig(strategy='adapter-aware', load_metric='rwpt_active', w1=1., w2=.4,
                                     w3=0., profiled_rank_beta=.00954)
    states = states or [state(0, load=100), state(1, load=200)]
    return dict(protocol=core.PROTOCOL, event='decision', run_id='run', sequence=1, attempt=0,
        request=incoming or metadata(), captured_at=100., routing_epoch='epoch', capacity=config.batch_max_tokens,
        config=asdict(config), worker_order=[s.worker_id for s in states],
        snapshot_point='before_selection_and_reservation',
        workers={str(s.worker_id):s.to_dict() for s in states},
        pending={str(s.worker_id):[] for s in states}, hot_selected=False, actual_worker=0, compute_elapsed_s=.001)


def test_default_off_wire_and_recorder(monkeypatch):
    monkeypatch.delenv(core.ENVIRONMENT, raising=False)
    assert core.ResourceShadowRecorder.from_environment(None) is None
    value=WorkerState(0)
    assert 'resource_snapshot' not in value.to_dict()
    assert 'resource_snapshot' not in WorkerStateReporter(0)._create_state_message(value)


@pytest.mark.parametrize('pool,status', [(896,'higher'),(897,'lower')])
def test_strict_capacity_boundary_and_resident_counted_once(pool,status):
    value=state(total=pool)
    before=copy.deepcopy(value)
    result=risk(value)
    assert result['status']==status and result['kv_peak_budget']==640
    assert result['kv_budget_keep_cache']==pool-256 and result['reserved_adapter_cells']=={}
    assert value==before


def test_shared_inflight_adapter_reserves_once():
    value=state(resident={})
    pending=[dict(sequence=1, uncertain=False, request=metadata('p'))]
    result=risk(value,pending=pending)
    assert result['reserved_adapter_cells']=={'r64':256} and result['incoming_adapter_cells']==0
    assert result['known_requests_after']==2


def test_reclaimable_idle_cache_is_not_classified_as_hard_exhaustion():
    value=state(total=1400,resident={'r128':512})
    result=risk(value)
    assert result['status']=='eviction_dependent'
    assert result['kv_budget_keep_cache']==632 and result['kv_budget_max_reclaim']==1144
    assert result['reclaimable_cells_upper_bound']==512 and result['incoming_adapter_cells']==256
    value.resource_snapshot['protected_adapters']=['r128']
    assert risk(value)['status']=='higher'


def test_requested_output_limit_is_a_budget_not_a_true_future_length():
    short=risk(state(total=897),metadata(max_output_len=128))
    longer=risk(state(total=897),metadata(max_output_len=256))
    assert short['status']=='lower' and longer['status']=='higher'


def test_current_live_kv_cannot_disappear_from_budget():
    value=state(live=3000)
    assert risk(value)['kv_peak_budget']==3000


def test_all_known_waiters_count_even_past_one_real_batch_token_limit():
    value=state(waiting=[metadata('q',length=2000,dispatch_seq=1)])
    result=risk(value,metadata(length=2000))
    assert result['known_requests_after']==2 and result['status']=='higher'
    assert result['kv_peak_budget']>value.resource_snapshot['limits']['batch_max_tokens']


@pytest.mark.parametrize('damage,reason',[
    ('stale','stale_report'), ('epoch','missing_or_wrong_report'),
    ('missing','missing_resource_snapshot'),('invalid','memory_preparation_in_progress'),
    ('cache','unknown_cache'),('pending','uncertain_or_missing_pending_metadata'),
    ('bound','too_many_known_requests'),('finished','request_transition'),
])
def test_unknown_states_never_become_zero_pressure(damage,reason):
    value=state()
    pending=[]
    if damage=='stale': value.worker_report_time=99.
    elif damage=='epoch': value.routing_epoch='old'
    elif damage=='missing': value.resource_snapshot=None
    elif damage=='invalid': value.resource_snapshot=dict(protocol=core.PROTOCOL,run_id='run',valid=False,
                                                        reason='memory_preparation_in_progress')
    elif damage=='cache': value.cache_state_valid=False
    elif damage=='pending': pending=[dict(sequence=1,request=None,uncertain=True)]
    elif damage=='bound': pending=[dict(sequence=i+1,request=metadata(str(i)),uncertain=False) for i in range(64)]
    else: value=state(active=[metadata('a',dispatch_seq=1,finished=True)])
    assert risk(value,pending=pending)==dict(status='unknown',reason=reason)


@pytest.mark.parametrize('damage',['count','duplicate','watermark','reserved_order','pool','layout'])
def test_inconsistent_resources_raise_instead_of_silently_changing_scores(damage):
    value=state(waiting=[metadata('q',dispatch_seq=1)])
    pending=[]
    if damage=='count': value.waiting_request_count=2
    elif damage=='duplicate': value.resource_snapshot['requests']['waiting'][0]['request_id']='x'
    elif damage=='watermark': value.ack_dispatch_seq=0
    elif damage=='reserved_order': pending=[dict(sequence=1,request=metadata('p'),uncertain=False)]
    elif damage=='pool': value.resource_snapshot['resident_cells']=0
    else: value.resource_snapshot['resident_adapter_cells']['r64']=128
    with pytest.raises(ValueError):
        risk(value,pending=pending)


def test_equal_resource_risk_keeps_original_order_despite_common_increment():
    sample=decision()
    result=core.evaluate(sample,settings())
    assert result['comparable'] and not result['choice_changed'] and result['proposed_worker']==0
    workers=result['workers']
    assert workers['0']['proposed_score']-workers['0']['baseline_score']==pytest.approx(
        workers['1']['proposed_score']-workers['1']['baseline_score'])


def test_resource_difference_can_change_choice_without_changing_load_units():
    a,b=state(0,load=100,total=896),state(1,load=200,total=897)
    result=core.evaluate(decision([a,b]),settings())
    assert result['baseline_worker']==0 and result['proposed_worker']==1 and result['choice_changed']
    assert result['workers']['0']['risk']['status']=='higher'
    assert result['workers']['1']['risk']['status']=='lower'


@pytest.mark.parametrize('reason',['unknown_resource_state','all_budgets_tight'])
def test_no_trustworthy_better_candidate_falls_back(reason):
    a,b=state(0,load=100,total=896),state(1,load=200,total=896)
    if reason=='unknown_resource_state': b.resource_snapshot=None
    result=core.evaluate(decision([a,b]),settings())
    assert result['fallback_reason']==reason and result['proposed_worker']==0 and not result['choice_changed']


def test_fixed_cache_affinity_is_preserved_within_same_risk_class():
    a,b=state(0,load=100,resident={}),state(1,load=200)
    sample=decision([a,b]); sample['actual_worker']=1
    result=core.evaluate(sample,settings())
    assert result['baseline_worker']==result['proposed_worker']==1


def test_positive_risk_cohort_reproduces_without_claiming_counterfactual_accuracy(evidence):
    directory,config,plan,records,_,_=evidence
    path=directory/'resource_shadow.jsonl'
    rows=[json.loads(line) for line in path.open()]
    first=rows[1]
    first['workers']={str(i):state(i,total=config.num_token,resident={}).to_dict()
                      for i in range(config.num_workers)}
    first['captured_at']=100.
    first['comparison']=core.evaluate(first,plan['resource_shadow'])
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result,details=bench.analyze(*evidence)
    assert result['comparable_decisions']==1 and result['comparable_coverage']==.01
    assert result['actionable_coverage']==.01
    assert result['selected_risk_outcomes']['lower']['requests']==1
    assert result['selected_risk_outcomes']['unknown']['requests']==99
    assert result['choice_changes']==0 and details[0]['selected_risk']=='lower'


@pytest.fixture
def pool_worker():
    allocator=SimpleNamespace(tot_size=4096,cache_size=4096,can_use_mem_size=3840)
    adapter=SimpleNamespace(mem_manager=allocator,current_request_count={},protected_replicas={})
    return SimpleNamespace(args=SimpleNamespace(),worker_id=0,gpu_id=0,_routing_epoch='epoch',
        _adapter_memory_lock=None,resident_adapter_cells={'r64':256},
        req_queue=ReqQueue(4096,3072,1000),current_batch=None,prefilling_batch=None,
        model_rpc=SimpleNamespace(use_rpc=False,world_size=1,
            model=SimpleNamespace(infer_adapter=adapter,model=SimpleNamespace(mem_manager=allocator))))


def test_snapshot_reads_cpu_allocator_counters_not_global_free_gpu_memory(pool_worker):
    import torch
    with patch.object(torch.cuda,'mem_get_info',side_effect=AssertionError('No GPU query')):
        snapshot=core.worker_snapshot(pool_worker,dict(run_id='run',settings=settings()))
    assert snapshot['valid'] and snapshot['available_cells']==3840 and snapshot['kv_live_cells']==0
    assert snapshot['resident_cells']==256
    pool_worker.model_rpc.model.infer_adapter.mem_manager.can_use_mem_size=3800
    assert snapshot['available_cells']==3840


@pytest.mark.parametrize('damage',['lock','unknown','bad_counters','not_local','split_pool'])
def test_pool_capture_marks_unreliable_data_invalid(pool_worker,damage):
    if damage=='lock': pool_worker._adapter_memory_lock=SimpleNamespace(locked=lambda:True)
    elif damage=='unknown': pool_worker.resident_adapter_cells=None
    elif damage=='bad_counters': pool_worker.model_rpc.model.infer_adapter.mem_manager.can_use_mem_size=4097
    elif damage=='not_local': pool_worker.model_rpc.use_rpc=True
    else: pool_worker.model_rpc.model.infer_adapter.mem_manager.cache_size=3000
    assert core.worker_snapshot(pool_worker,dict(run_id='run',settings=settings()))['valid'] is False


def test_bad_pool_backend_is_unknown_not_zero_free_or_fully_free(pool_worker):
    pool_worker.model_rpc.model=SimpleNamespace()
    value=core.worker_snapshot(pool_worker,dict(run_id='run',settings=settings()))
    assert value['valid'] is False and value['reason']=='unsupported_or_invalid_pool'
    assert 'available_cells' not in value


def test_active_and_queued_adapters_are_never_counted_as_reclaimable():
    value=state(total=1400,resident={'r128':512},waiting=[metadata('q',rank=128,dispatch_seq=1)])
    result=risk(value)
    assert result['reclaimable_cells_upper_bound']==0


def test_unknown_or_uncertain_peer_preserves_original_choice_not_just_known_candidates():
    a,b=state(0,load=100),state(1,load=200)
    b.resource_snapshot=None
    sample=decision([a,b])
    result=core.evaluate(sample,settings())
    assert not result['comparable'] and result['proposed_worker']==result['baseline_worker']==0


@pytest.mark.parametrize('bad',[{'beta':float('nan')},{'max_requests':0},{'budget_model':'other'},
                              {'w2':0},{'max_report_age_s':0}])
def test_settings_are_checked_before_collecting_or_scoring(bad):
    with pytest.raises(ValueError): core.validate_settings(dict(settings(),**bad))


def test_resource_wire_roundtrip_uses_existing_watermark(manager,worker):
    worker._resource_shadow_options=dict(run_id='run',settings=settings(.00845,w2=1.))
    worker.resident_adapter_cells=None
    worker._adapter_memory_lock=None
    worker._enqueue_routed_request(dict(request(),routing_epoch=worker._routing_epoch,dispatch_seq=1))
    reporter=WorkerStateReporter(0,state_getter=worker._get_state_for_reporter)
    message=reporter._create_state_message(reporter.get_current_state())
    original=copy.deepcopy(message['resource_snapshot'])
    manager._dispatch_tracker.reserve(0,'a',100,154)
    asyncio.run(report(manager,1,1,resource_snapshot=message['resource_snapshot']))
    assert manager._dispatch_tracker.reported[0].resource_snapshot==original
    assert message['ack_dispatch_seq']==1


def test_diagnostic_failure_never_resends_or_loses_pending_metadata(manager):
    manager._resource_shadow=Mock(run_id='run')
    manager._resource_shadow.record.side_effect=OSError('disk full')
    manager.router.select_worker=lambda _:0
    asyncio.run(manager.route_request(request()))
    assert manager.request_senders[0].send_json.await_count==1
    assert manager._dispatch_tracker.pending[0][1].batch_request['max_output_len']==128


@pytest.mark.parametrize('policy,failure,hot,expected', [
    ('baseline', False, False, 0), ('resource', False, False, 1),
    ('resource', True, False, 0), ('resource', False, True, 0),
])
def test_live_selection_accounts_and_sends_only_to_actual_worker(manager, tmp_path, monkeypatch,
                                                        policy, failure, hot, expected):
    config = manager.router.config
    opts = dict(settings(config.profiled_rank_beta, config.w2), policy=policy)
    path = tmp_path/'decisions.jsonl'
    recorder = core.ResourceShadowRecorder(dict(path=path, run_id='run', settings=opts), manager.router)
    manager._resource_shadow = recorder
    for s in (state(0, total=896, resident={'adapter':256}, live=640), state(1, total=896, resident={})):
        s.routing_epoch = manager._routing_epoch
        s.worker_report_time = time.time()
        assert manager._dispatch_tracker.accept_report(s)
        manager._publish_worker_load(s.worker_id)
    if failure:
        monkeypatch.setattr(recorder, 'refine_worker', Mock(side_effect=ValueError('bad observation')))
    if hot:
        monkeypatch.setattr(manager.router._rate_tracker, 'is_hot', lambda *_: True)
    asyncio.run(manager.route_request(request()))
    assert [sender.send_json.await_count for sender in manager.request_senders] == [
        int(i == expected) for i in range(2)]
    assert set(manager._dispatch_tracker.pending[expected]) == {1}
    assert manager._dispatch_tracker.pending[1-expected] == {}
    assert manager.stats['worker_request_counts'][expected] == 1
    assert manager.router.stats.worker_request_counts[expected] == 1
    assert manager.router.stats.cache_hits == int(expected == 0)
    assert manager.router.stats.cache_misses == int(expected == 1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if failure:
        assert len(rows) == 1
    else:
        assert len(rows) == 2
        assert rows[1]['actual_worker'] == expected
        assert rows[1]['policy_decision'] == dict(baseline_worker=0, proposed_worker=0 if hot else 1,
            expected_worker=expected, switched=expected == 1)


@pytest.mark.parametrize('exception', ['unknown', 'all_tight', 'eviction_only', 'all_queues_full'])
def test_live_policy_keeps_baseline_outside_strict_switch(exception):
    a, b = state(0, load=100, total=896), state(1, load=200, total=897)
    if exception == 'unknown':
        b.resource_snapshot = None
    elif exception == 'all_tight':
        b = state(1, load=200, total=896)
    elif exception == 'eviction_only':
        b = state(1, total=1400, resident={'r128':512}, load=4000)
    sample = decision([a, b])
    if exception == 'all_queues_full':
        for s in sample['workers'].values():
            s['queue_length'] = sample['config']['max_queue_length']
    opts = dict(settings(), policy='resource')
    comparison = core.evaluate(sample, opts)
    assert core.policy_decision(sample, comparison, 'resource') == dict(
        baseline_worker=0, proposed_worker=0, expected_worker=0, switched=False)


def test_real_queue_records_only_first_attempt_and_actual_admission(worker_factory,tmp_path):
    worker,_=worker_factory([])
    worker._routing_epoch='epoch'; worker._ack_dispatch_seq=0; worker.gpu_id=0
    opts=dict(directory=str(tmp_path),run_id='run',settings=settings(.00845))
    log=core.AdmissionLog(opts,worker)
    worker._resource_admission_log=log
    worker.req_queue.validation_callback=worker._record_admission_event
    worker._enqueue_routed_request(dict(request(),adapter_dir='/adapters/rank64',
        routing_epoch='epoch',dispatch_seq=1,sampling_params=dict(max_new_tokens=2,stop_sequences=[])))
    responses=asyncio.run(worker._process_requests())
    assert all(r['success'] for r in responses)
    rows=[json.loads(line) for line in log.path.open()]
    assert [r['event'] for r in rows]==['header','received','first_attempt','admitted']
    log.attempt('admission',request_id='a')
    assert len(log.path.read_text().splitlines())==4


def test_admission_log_io_errors_leave_real_admission_unchanged(worker_factory,tmp_path):
    worker,_=worker_factory([])
    worker._routing_epoch='epoch'; worker._ack_dispatch_seq=0; worker.gpu_id=0
    worker._resource_admission_log=core.AdmissionLog(dict(directory=str(tmp_path),run_id='run',settings=settings()),worker)
    worker._resource_admission_log.path=SimpleNamespace(open=Mock(side_effect=OSError('disk full')))
    worker.req_queue.validation_callback=worker._record_admission_event
    worker._enqueue_routed_request(dict(request(),adapter_dir='/adapters/rank64',routing_epoch='epoch',
        dispatch_seq=1,sampling_params=dict(max_new_tokens=2,stop_sequences=[])))
    assert all(r['success'] for r in asyncio.run(worker._process_requests()))


def write_evidence(directory,config,plan,records, *, missing=False):
    directory.mkdir(parents=True,exist_ok=True)
    opts=plan['resource_shadow']; run_id='run'
    header=dict(event='header',protocol=core.PROTOCOL,run_id=run_id,pid=12345,settings=opts,sequence=0)
    decisions=[header]
    worker_rows={}
    batch_budget = plan.get('startup', {}).get('batch_max_tokens', 3072)
    for wid,gpu in enumerate(map(int,config.gpu_ids.split(','))):
        worker_rows[wid]=[dict(header,worker_id=wid,gpu_id=gpu,pid=20000+wid,
            limits=dict(max_total_tokens=config.num_token,batch_max_tokens=batch_budget,running_max_req_size=1000))]
    for seq,r in enumerate(records,1):
        request_meta=metadata(r['request_id'],r['rank'],r['input_len'],adapter_dir=r['adapter_dir'],
                              max_output_len=r['output_len'])
        states=[WorkerState(i,report_seq=0) for i in range(config.num_workers)]
        sample=decision(states,request_meta,RoutingConfig(strategy=config.routing_strategy,
            load_metric=config.load_metric,w1=config.routing_w1,w2=config.routing_w2,w3=config.routing_w3,
            profiled_rank_beta=config.profiled_rank_beta))
        sample.update(sequence=seq,captured_at=100.+seq)
        sample['comparison']=core.evaluate(sample,opts)
        if 'policy' in opts:
            sample['policy_decision']=core.policy_decision(sample,sample['comparison'],opts['policy'])
        decisions.append(sample)
        received=dict(event='received',request=dict(request_meta,dispatch_seq=seq))
        cells=4*r['rank']; peak=r['input_len']+r['output_len']
        attempt=dict(event='first_attempt',request_id=r['request_id'],resident_adapter_cells={},
            reserved_adapter_cells={r['adapter_dir']:cells},resident_cells=0,reserved_cells=cells,
            required_adapter_ranks={r['adapter_dir']:r['rank']},candidate_count=1,batch_tokens_before=0,
            total_cells=config.num_token,kv_budget=config.num_token-cells,kv_peak=peak,
            memory_allowed=True,concurrency_allowed=True,batch_tokens_allowed=True)
        admitted=dict(event='admitted',request_id=r['request_id'],dispatch_seq=seq)
        for index,event in enumerate((received,attempt,admitted),1):
            if not missing or seq!=len(records) or index!=3:
                worker_rows[0].append(dict(event,sequence=len(worker_rows[0]),timestamp=100.+seq+index*.001,
                                           routing_epoch='epoch'))
    (directory/'resource_shadow.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in decisions))
    (directory/'admissions').mkdir(exist_ok=True)
    for wid,rows in worker_rows.items():
        (directory/'admissions'/f'worker_{wid}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


@pytest.fixture
def evidence(assets,tmp_path):
    config,plan,_=bench.prepare(assets[0],'trace.jsonl',tokenizer=Tokenizer())
    records=[dict(r,request_id=f'test-{r["trace_req_id"]}',success=True) for r in plan['requests']]
    write_evidence(tmp_path,config,plan,records)
    headers=bench.read_headers(tmp_path,config,plan['resource_shadow'],'run',12345,{'20000','20001'})
    counts={str(w):len(records) if w==0 else 0 for w in range(config.num_workers)}
    return tmp_path,config,plan,records,headers,counts


def test_offline_unknowns_stay_in_denominator_and_are_not_performance(evidence):
    result,details=bench.analyze(*evidence)
    assert result['status']=='passed' and not result['performance_result']
    assert result['comparable_coverage']==result['actionable_coverage']==0 and result['choice_changes']==0
    assert result['fallback_reasons']=={'unknown_resource_state':100}
    assert len(details)==100 and result['selected_risk_outcomes']['unknown']['requests']==100


@pytest.mark.parametrize('damage',['decision','missing','prediction','tokens','header','budget','sequence','time'])
def test_offline_invalid_evidence_fails(evidence,damage):
    directory=evidence[0]
    if damage in ('decision','missing','prediction','tokens','header'):
        path=directory/'resource_shadow.jsonl'
        rows=[json.loads(line) for line in path.open()]
        if damage=='decision': rows[1]['actual_worker']=1
        elif damage=='missing': rows.pop()
        elif damage=='prediction': rows[1]['comparison']['choice_changed']=True
        elif damage=='tokens': rows[1]['request']['input_len']+=1
        else: rows[0]['pid']=999
    else:
        path=directory/'admissions/worker_0.jsonl'
        rows=[json.loads(line) for line in path.open()]
        if damage=='budget': rows[2]['kv_budget']-=1
        elif damage=='sequence': rows[2]['sequence']=99
        else: rows[3]['timestamp']=0.
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError): bench.analyze(*evidence)


@pytest.mark.parametrize('field,value',[('reserved_cells',0),('candidate_count',0),('batch_tokens_before',8192),
    ('concurrency_allowed',False),('batch_tokens_allowed',False),('memory_allowed',1)])
def test_actual_budget_event_is_revalidated_not_trusted(evidence,field,value):
    path=evidence[0]/'admissions/worker_0.jsonl'
    rows=[json.loads(line) for line in path.open()]
    rows[2][field]=value
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError): bench.analyze(*evidence)


def test_normal_runs_suppress_resource_environment(lifecycle,tmp_path,monkeypatch):
    monkeypatch.setenv(core.ENVIRONMENT,'untrusted inherited value')
    start=lifecycle[-1]._start_server
    def checked(config):
        assert core.ENVIRONMENT not in os.environ
        start(config)
    lifecycle[-1]._start_server=checked
    result,code=execute(lifecycle,tmp_path/'normal')
    assert code==0 and result['performance_result'] and os.environ[core.ENVIRONMENT]=='untrusted inherited value'


@pytest.mark.parametrize('missing',[False,True])
@pytest.mark.parametrize('policy',[None, 'baseline', 'resource'])
def test_managed_resource_probe_requires_admission_coverage_and_never_promotes_performance(
        lifecycle,tmp_path,monkeypatch,missing,policy):
    config,plan,_,runner=lifecycle
    opts=settings(config.profiled_rank_beta,config.routing_w2)
    if policy is not None:
        opts['policy'] = policy
    plan['resource_shadow']=opts
    plan['identity']=dict(plan['identity'],resource_shadow=opts)
    plan['input_fingerprint']=perf.json_digest(plan['identity'])
    get=runner.get
    def receipt(*args,**kwargs):
        value=get(*args,**kwargs).json()
        value['performance_snapshot']['resource_shadow_settings']=opts
        if policy is not None:
            value.update(cache_hits=0, cache_misses=value['total_requests'])
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:value)
    runner._local_http.get=receipt
    runner._get_slora_pids=lambda:{'12345','20000','20001'}
    start=runner._start_server
    def started(selected):
        start(selected)
        runtime=json.loads(os.environ[core.ENVIRONMENT])
        out=Path(runtime['path']).parent
        write_evidence(out,config,plan,[])
        for name in ('resource_shadow.jsonl','admissions/worker_0.jsonl','admissions/worker_1.jsonl'):
            path=out/name
            rows=[json.loads(line) for line in path.open()]
            rows[0]['run_id']=runtime['run_id']
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    runner._start_server=started
    replay=managed.replay_requests
    async def measured(*args,**kwargs):
        result=await replay(*args,**kwargs)
        runtime=json.loads(os.environ[core.ENVIRONMENT])
        out=Path(runtime['path']).parent
        write_evidence(out,config,plan,result['records'],missing=missing)
        for path in [out/'resource_shadow.jsonl',*sorted((out/'admissions').glob('*.jsonl'))]:
            rows=[json.loads(line) for line in path.open()]
            for row in rows:
                if 'run_id' in row: row['run_id']=runtime['run_id']
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return result
    monkeypatch.setattr(managed,'replay_requests',measured)
    result,code=execute(lifecycle,tmp_path/'resource')
    assert not result['performance_result']
    assert code==(1 if missing else 0) and result['diagnostic_result'] is not missing
    if not missing:
        assert result['resource_shadow']['comparable_coverage']==0
        manifest=json.loads((tmp_path/'resource/manifest.json').read_text())
        assert manifest['protocol']=='managed-'+core.PROTOCOL and manifest['resource_artifacts']
        if policy is not None:
            assert result['resource_shadow']['policy'] == policy
            assert result['resource_shadow']['applied_switches'] == 0
            assert result['resource_shadow']['actual_admission']['requests'] == len(plan['requests'])


def test_resource_settings_bound_to_input_identity(prepared):
    _,plan,_=prepared
    plan['resource_shadow']=settings()
    with pytest.raises(ValueError,match='Resource shadow identity'): perf.validate_plan(plan)


def test_resource_settings_receipt_is_required(lifecycle,tmp_path):
    config,plan,_,_=lifecycle
    plan['resource_shadow']=settings(config.profiled_rank_beta,config.routing_w2)
    plan['identity']=dict(plan['identity'],resource_shadow=plan['resource_shadow'])
    plan['input_fingerprint']=perf.json_digest(plan['identity'])
    result,code=execute(lifecycle,tmp_path/'wrong-receipt')
    assert code==1 and any('resource shadow settings differ' in e for e in result['errors'])
    assert not result['diagnostic_result'] and not result['performance_result']


def test_probe_cannot_be_combined_with_other_shadow_modes(lifecycle,tmp_path):
    config,plan,_,_=lifecycle
    plan['resource_shadow']=settings(config.profiled_rank_beta,config.routing_w2)
    plan['batch_forecast']={'not':'a valid combination'}
    plan['identity']=dict(plan['identity'],resource_shadow=plan['resource_shadow'],batch_forecast=plan['batch_forecast'])
    plan['input_fingerprint']=perf.json_digest(plan['identity'])
    with pytest.raises(ValueError,match='cannot be combined'):
        execute(lifecycle,tmp_path/'mixed')


@pytest.mark.parametrize('damage', ['actual', 'policy_row', 'cache_receipt'])
def test_ab_analysis_rejects_inconsistent_dispatch_or_accounting(evidence, damage):
    directory,config,plan,records,_,counts = evidence
    plan['resource_shadow'] = dict(plan['resource_shadow'], policy='resource')
    write_evidence(directory,config,plan,records)
    headers = bench.read_headers(directory, config, plan['resource_shadow'], 'run', 12345)
    cache = dict(cache_hits=0, cache_misses=len(records), cache_unknowns=0)
    if damage == 'cache_receipt':
        cache.update(cache_hits=1, cache_misses=len(records)-1)
    else:
        path = directory/'resource_shadow.jsonl'
        rows = [json.loads(line) for line in path.open()]
        if damage == 'actual':
            rows[1]['actual_worker'] = 1
        else:
            rows[1]['policy_decision']['switched'] = True
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError, match='A/B'):
        bench.analyze(directory, config, plan, records, headers, counts, cache_counts=cache)


@pytest.fixture
def ab_dirs(assets, tmp_path):
    dirs = []
    for policy, ttft, switches in [('baseline', .5, 0), ('resource', .4, 2)]:
        _, plan, _ = bench.prepare(assets[0], 'trace.jsonl', tokenizer=Tokenizer(), policy=policy)
        arm = tmp_path/policy
        arm.mkdir()
        n = plan['trace']['requests']
        diagnostic = dict(status='passed', requests=n, policy=policy, strict_proposals=2,
            applied_switches=switches, switched_cache_transitions={},
            actual_admission=dict(admission_delay_p90_ms=10, first_memory_rejections=5))
        artifact = arm/'resource_shadow_summary.json'
        artifact.write_text(json.dumps(diagnostic))
        manifest = dict(run_id=policy, plan=plan, resource_shadow=plan['resource_shadow'],
            source_sha256={'code':'same'}, packages={}, cache_protocol='fresh-server-cold-adapter-cache',
            measured_logs={'resource_shadow':True}, gpu_observation={'interval_s':5},
            gpu_inventory=[dict(index=str(i), uuid=f'gpu-{i}') for i in range(2)],
            resource_artifacts={artifact.name:{'sha256':bench.sha256(artifact)}})
        summary = dict(status='completed', phase='finished', validation_status='passed',
            diagnostic_result=True, cleanup_confirmed=True, performance_result=False, run_id=policy,
            resource_shadow=diagnostic, client=dict(completed_requests=n, failed_requests=0),
            diagnostic_client_metrics=dict(p90_ttft_s=ttft, throughput_rps=8., cache_hit_rate=.9))
        for name, data in (('manifest.json', manifest), ('summary.json', summary)):
            (arm/name).write_text(json.dumps(data))
        dirs.append(arm)
    return dirs


def test_compare_completed_arms_uses_the_full_population(ab_dirs):
    result = bench.compare_runs(*ab_dirs)
    assert not result['performance_result']
    assert result['resource_minus_baseline']['p90_ttft_s'] == pytest.approx(-.1)
    assert result['arms']['baseline']['applied_switches'] == 0
    assert result['arms']['resource']['applied_switches'] == 2


@pytest.mark.parametrize('damage', ['gpu_inventory', 'measured_logs', 'source_sha256', 'incomplete', 'artifact'])
def test_compare_rejects_unmatched_or_invalid_arms(ab_dirs, damage):
    arm = ab_dirs[1]
    if damage == 'incomplete':
        path = arm/'summary.json'
        data = json.loads(path.read_text())
        data['cleanup_confirmed'] = False
    elif damage == 'artifact':
        path = arm/'resource_shadow_summary.json'
        data = json.loads(path.read_text())
        data['applied_switches'] = 10
    else:
        path = arm/'manifest.json'
        data = json.loads(path.read_text())
        if damage == 'gpu_inventory':
            data[damage][0]['uuid'] = 'another-gpu'
        else:
            data[damage]['changed'] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        bench.compare_runs(*ab_dirs)


def test_read_headers_validates_serving_batch_budget(evidence):
    directory, config, plan, _, _, _ = evidence
    budget = plan['startup']['batch_max_tokens']
    headers = bench.read_headers(directory, config, plan['resource_shadow'], 'run', 12345,
                                 {'20000', '20001'}, serving_limits={'batch_max_tokens': budget})
    assert headers['workers']['0']['limits']['batch_max_tokens'] == budget
    with pytest.raises(ValueError, match='batch limits differ'):
        bench.read_headers(directory, config, plan['resource_shadow'], 'run', 12345,
                           {'20000', '20001'}, serving_limits={'batch_max_tokens': budget + 1})


def test_prepare_forwards_num_token_w2_and_routing_capacity(assets):
    config, plan, _ = bench.prepare(assets[0], 'trace.jsonl', tokenizer=Tokenizer(),
                                    policy='resource', num_token=20000, w2=1.0, routing_capacity=16000.0)
    assert config.num_token == 20000
    assert config.routing_w2 == 1.0
    assert config.routing_capacity == 16000.0
    assert plan['resource_shadow']['w2'] == 1.0
    assert plan['resource_shadow']['policy'] == 'resource'
