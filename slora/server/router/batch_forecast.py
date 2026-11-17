"""Opt-in next-prefill forecasting on detached queue metadata; never schedules work."""

import json
import logging
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from .rwpt import rank_weighted_prompt_tokens


PROTOCOL = 'next-prefill-shadow-v1'
BUSY_PROTOCOL = 'next-prefill-shadow-v2'
ENVIRONMENT = 'SLORA_BATCH_FORECAST_SHADOW'
logger = logging.getLogger(__name__)


def validate_settings(settings):
    if (settings.get('protocol') not in (PROTOCOL, BUSY_PROTOCOL)
            or settings.get('scope') != 'selected_worker_next_batch'
            or type(settings.get('max_requests')) is not int or not 1 <= settings['max_requests'] <= 256
            or type(settings.get('max_report_age_s')) not in (int,float)
            or not 0 < settings['max_report_age_s'] <= 5
            or type(settings.get('beta')) not in (int,float)
            or not math.isfinite(settings['beta']) or settings['beta'] < 0):
        raise ValueError('Invalid next-prefill forecast settings')
    for branch in ('bgmv','triton_prefill'):
        model = settings['models'][branch]
        if model.get('feature') != ('rwpt' if branch == 'bgmv' else 'tc'):
            raise ValueError('Invalid forecast feature')
        if any(type(model.get(k)) not in (int,float) or not math.isfinite(model[k]) or model[k] < 0
               for k in ('intercept_ms','ms_per_work_unit')):
            raise ValueError('Invalid frozen forecast coefficients')


def validate_request(row):
    if (not isinstance(row.get('request_id'),str) or not row['request_id']
            or not isinstance(row.get('adapter_dir'),str) or not row['adapter_dir']
            or any(type(row.get(k)) is not int or row[k] <= 0 for k in ('input_len','rank','max_output_len'))
            or type(row.get('output_count')) is not int or not 0 <= row['output_count'] <= row['max_output_len']
            or type(row.get('aborted')) is not bool or type(row.get('finished')) is not bool):
        raise ValueError('Invalid forecast request metadata')


def request_metadata(request, rank):
    row = dict(request_id=request['request_id'],adapter_dir=request['adapter_dir'],
        input_len=len(request['prompt_ids']),rank=rank,
        max_output_len=request.get('sampling_params',{}).get('max_new_tokens',128),
        output_count=0,aborted=False,finished=False)
    validate_request(row)
    return row


def worker_snapshot(worker, options):
    """Called inside the ordinary synchronous state getter; no new RPC or GPU access."""
    try:
        settings = options['settings']
        def metadata(req):
            row = dict(request_id=req.request_id,adapter_dir=req.adapter_dir,input_len=req.input_len,
                rank=worker.lora_ranks[req.adapter_dir],max_output_len=req.max_output_len,
                output_count=len(req.output_ids),aborted=req.aborted,finished=req.has_generate_finished,
                dispatch_seq=req.dispatch_seq)
            validate_request(row)
            if req.routing_epoch != worker._routing_epoch or type(req.dispatch_seq) is not int:
                raise ValueError('Request epoch/sequence differs')
            return row
        waiting = worker.req_queue.waiting_req_list
        active = worker.current_batch.reqs if worker.current_batch else []
        prefilling = worker.prefilling_batch.reqs if worker.prefilling_batch else []
        limit = settings['max_requests']
        resident = worker.resident_adapter_cells
        lock = worker._adapter_memory_lock
        result = dict(protocol=settings['protocol'],run_id=options['run_id'],valid=True,
            waiting_count=len(waiting),active_count=len(active),prefilling_count=len(prefilling),
            complete=len(waiting) <= limit and len(active) <= limit,
            waiting=[metadata(r) for r in waiting[:limit]],active=[metadata(r) for r in active[:limit]],
            memory_busy=bool(lock and lock.locked()),
            resident_adapter_cells=dict(resident) if resident is not None else None,
            limits=dict(max_total_tokens=worker.req_queue.max_total_tokens,
                batch_max_tokens=worker.req_queue.batch_max_tokens,
                running_max_req_size=worker.req_queue.running_max_req_size))
        if settings['protocol'] == BUSY_PROTOCOL:
            result.update(complete=result['complete'] and len(prefilling) <= limit,
                prefilling=[metadata(r) for r in prefilling[:limit]],
                prefill_phase=(getattr(worker, '_batch_forecast_prefill_phase', 'unknown')
                               if prefilling else 'idle'))
        return result
    except Exception:
        logger.exception('Cannot capture next-prefill shadow state; normal report is unchanged')
        return dict(protocol=options['settings']['protocol'],run_id=options['run_id'],valid=False)


def batch_shape(requests, beta):
    lengths = [r['input_len'] for r in requests]
    maximum, rank = max(lengths), max(r['rank'] for r in requests)
    branch = 'triton_prefill' if len(requests) >= 2 and maximum >= 200 and rank >= 64 else 'bgmv'
    return dict(request_ids=[r['request_id'] for r in requests],batch_size=len(requests),
        total_prompt_tokens=sum(lengths),rwpt=sum(rank_weighted_prompt_tokens(r['input_len'],r['rank'],beta)
            for r in requests),max_input_len=maximum,max_rank=rank,
        distinct_adapters=len({r['adapter_dir'] for r in requests}),branch=branch)


def shape_cost(shape, settings):
    model = settings['models'][shape['branch']]
    feature = shape['rwpt'] if model['feature'] == 'rwpt' else shape['total_prompt_tokens']
    return model['intercept_ms'] + model['ms_per_work_unit'] * feature


def _predict(snapshot, settings, *, allow_busy=False):
    """Forecast one admission opportunity, on CPU copies and explicit assumptions."""
    validate_settings(settings)
    def abstain(reason):
        return dict(status='abstained',reason=reason)
    state = snapshot['state']
    observed = state.get('batch_forecast_snapshot')
    if not state.get('is_healthy'):
        return abstain('unhealthy_worker')
    if (state.get('routing_epoch') != snapshot['routing_epoch'] or type(state.get('ack_dispatch_seq')) is not int
            or state.get('report_seq',0) <= 0):
        return abstain('missing_or_wrong_report')
    age = snapshot['captured_at'] - state.get('worker_report_time',0)
    if not 0 <= age <= settings['max_report_age_s']:
        return abstain('stale_report')
    if not observed or observed.get('protocol') != settings['protocol'] or observed.get('run_id') != snapshot['run_id']:
        return abstain('missing_forecast_snapshot')
    if not observed.get('valid'):
        return abstain('invalid_forecast_snapshot')
    if not observed['complete']:
        return abstain('truncated_queue_or_active')
    busy = bool(observed['prefilling_count'])
    if observed['memory_busy'] or (busy and not allow_busy):
        return abstain('prefill_or_preparation_in_progress')
    if busy and observed.get('prefill_phase') not in ('ready', 'executing', 'prefilled'):
        return abstain('prefill_phase_not_projectable')
    resident = observed['resident_adapter_cells']
    if resident is None or not state.get('cache_state_valid'):
        return abstain('unknown_residency')
    if (len(observed['waiting']) != observed['waiting_count'] or len(observed['active']) != observed['active_count']
            or observed['waiting_count'] != state['waiting_request_count']
            or observed['active_count'] != state['current_batch_size']):
        raise ValueError('Forecast counters differ from the atomic Worker report')
    if any(type(cells) is not int or cells <= 0 for cells in resident.values()):
        raise ValueError('Invalid resident adapter reservation')
    active, waiting = observed['active'], list(observed['waiting'])
    prefilling = observed.get('prefilling', []) if busy else []
    if busy and (len(prefilling) != observed['prefilling_count']
                 or observed['prefilling_count'] != state.get('prefilling_request_count')):
        raise ValueError('Prefilling counters differ from the atomic Worker report')
    known = active + waiting + prefilling
    for row in known:
        validate_request(row)
        if type(row.get('dispatch_seq')) is not int or not 0 < row['dispatch_seq'] <= state['ack_dispatch_seq']:
            raise ValueError('Known request is not covered by the report watermark')
    if any(r['finished'] or r['aborted'] for r in active):
        return abstain('active_batch_finishing')
    if any(r['finished'] or r['aborted'] or r['output_count'] for r in prefilling):
        return abstain('prefill_batch_finishing')
    if busy and any(r['adapter_dir'] not in resident for r in prefilling):
        return abstain('prefill_residency_unverified')
    if any(r['output_count'] for r in waiting):
        raise ValueError('Waiting request already generated tokens')
    if [r['dispatch_seq'] for r in waiting] != sorted(r['dispatch_seq'] for r in waiting):
        raise ValueError('Waiting order differs from dispatch order')
    previous = state['ack_dispatch_seq']
    for entry in snapshot['pending']:
        if type(entry['sequence']) is not int or entry['sequence'] <= previous:
            raise ValueError('Pending dispatch is covered or unordered')
        previous = entry['sequence']
        if entry['uncertain']:
            return abstain('uncertain_dispatch')
        row = entry['request']
        if row is None:
            return abstain('missing_pending_metadata')
        validate_request(row)
        waiting.append(row)
    validate_request(snapshot['request'])
    waiting.append(snapshot['request'])
    if len(waiting) > settings['max_requests']:
        return abstain('waiting_with_pending_exceeds_limit')
    ids = [r['request_id'] for r in active + waiting + prefilling]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate request across active, prefilling, waiting, pending and incoming')
    if busy:
        # Worker merges the first-token prefill results, then decodes once before
        # its next admission. Early EOS/future arrivals remain unknown, not fitted.
        promoted = [dict(r, output_count=1) for r in prefilling if r['max_output_len'] > 1]
        active = [dict(r, output_count=r['output_count'] + 1) for r in list(active) + promoted
                  if r['output_count'] + 1 < r['max_output_len']]
    # Reuse real admission code on detached CPU objects, including strict KV limits.
    from .req_queue import ReqQueue
    from ..io_struct import Batch
    def detached(row):
        return SimpleNamespace(**row,output_ids=range(row['output_count']))
    queue = ReqQueue(**observed['limits'])
    queue.waiting_req_list = [detached(r) for r in waiting]
    current = Batch('shadow-active',[detached(r) for r in active]) if active else None
    ranks = {r['adapter_dir']:r['rank'] for r in active + waiting}
    batch = queue.generate_new_batch(current,ranks,resident_adapter_cells=dict(resident))
    if batch is None or snapshot['request']['request_id'] not in batch.id_to_reqs:
        return abstain('incoming_not_admitted_after_current_prefill' if busy
                       else 'incoming_not_admitted_in_next_batch')
    by_id = {r['request_id']:r for r in waiting}
    shape = batch_shape([by_id[r.request_id] for r in batch.reqs],settings['beta'])
    result = dict(status='predicted',shape=shape,model_rpc_prefill_wall_ms=shape_cost(shape,settings),
        report_age_s=age,pending_dispatches=len(snapshot['pending']))
    if busy:
        result.update(horizon='after_current_prefill_and_one_decode',
            source_prefill_phase=observed['prefill_phase'],
            assumptions=['no_unobserved_arrivals_or_early_eos', 'verified_residency_unchanged'])
    return result


def predict(snapshot, settings):
    return _predict(snapshot, settings, allow_busy=settings['protocol'] == BUSY_PROTOCOL)


def predict_baseline(snapshot, settings):
    """The v1 algorithm on the very same snapshot, without the busy extension."""
    return _predict(snapshot, settings)


class BatchForecastRecorder:
    def __init__(self, options, router):
        self.settings,self.run_id = options['settings'],options['run_id']
        validate_settings(self.settings)
        if router.config.strategy != 'adapter-aware' or router.config.profiled_rank_beta != self.settings['beta']:
            raise ValueError('Forecast settings differ from the actual router')
        self.path,self.sequence = Path(options['path']),0
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('x') as f:
            f.write(json.dumps(dict(event='header',protocol=self.settings['protocol'],sequence=0,run_id=self.run_id,
                pid=os.getpid(),settings=self.settings),allow_nan=False)+'\n')

    @classmethod
    def from_environment(cls, router):
        value = os.environ.get(ENVIRONMENT)
        return cls(json.loads(value),router) if value else None

    def request_metadata(self, request, router):
        return request_metadata(request,router.get_adapter_rank(request['adapter_dir']))

    def record(self, router, tracker, request, worker_id, attempt):
        started = time.perf_counter()
        state = tracker.reported[worker_id]
        snapshot = dict(protocol=self.settings['protocol'],event='forecast',run_id=self.run_id,worker_id=worker_id,attempt=attempt,
            request=self.request_metadata(request,router),captured_at=time.time(),routing_epoch=tracker.epoch,
            snapshot_point='after_selection_before_reservation',state=state.to_dict(),
            pending=[dict(sequence=seq,request=entry.batch_request,uncertain=entry.uncertain)
                for seq,entry in tracker.pending[worker_id].items()])
        snapshot['prediction'] = predict(snapshot,self.settings)
        if self.settings['protocol'] == BUSY_PROTOCOL:
            snapshot['baseline_prediction'] = predict_baseline(snapshot, self.settings)
        self.sequence += 1
        snapshot.update(sequence=self.sequence,compute_elapsed_s=time.perf_counter()-started)
        with self.path.open('a') as f:
            f.write(json.dumps(snapshot,allow_nan=False)+'\n')
