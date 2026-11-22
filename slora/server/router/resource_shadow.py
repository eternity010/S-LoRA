"""Resource-budget observations and an opt-in, guarded routing comparison."""

import json
import logging
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from .batch_forecast import request_metadata, validate_request
from .rwpt import rank_weighted_prompt_tokens
from .worker_state import RoutingConfig, WorkerState


PROTOCOL = 'resource-pressure-shadow-v1'
ENVIRONMENT = 'SLORA_RESOURCE_SHADOW'
POLICIES = ('baseline', 'resource')
logger = logging.getLogger(__name__)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_settings(settings, config=None):
    require(settings.get('protocol') == PROTOCOL
            and settings.get('budget_model') == 'all-known-outstanding-v1'
            and type(settings.get('max_requests')) is int and 1 <= settings['max_requests'] <= 256,
            'Invalid resource shadow protocol/bounds')
    for key in ('beta', 'w1', 'w2', 'max_report_age_s'):
        value = settings.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                'Invalid resource shadow setting: ' + key)
    require(settings['w2'] > 0 and 0 < settings['max_report_age_s'] <= 5,
            'Invalid resource shadow weight/report age')
    require('policy' not in settings or settings['policy'] in POLICIES, 'Invalid resource routing policy')
    if config is not None:
        require(config.strategy == 'adapter-aware' and config.load_metric == 'rwpt_active'
                and config.w3 == 0 and config.w1 == settings['w1'] and config.w2 == settings['w2']
                and config.profiled_rank_beta == settings['beta'], 'Resource shadow differs from actual routing')


def worker_metadata(worker, req):
    row = dict(request_id=req.request_id, adapter_dir=req.adapter_dir, input_len=req.input_len,
        rank=worker.lora_ranks[req.adapter_dir], max_output_len=req.max_output_len,
        output_count=len(req.output_ids), finished=req.has_generate_finished, aborted=req.aborted,
        dispatch_seq=req.dispatch_seq)
    validate_request(row)
    require(req.routing_epoch == worker._routing_epoch and type(req.dispatch_seq) is int,
            'Resource request epoch/sequence differs')
    return row


def worker_snapshot(worker, options):
    """Read local Python allocator counters; no RPC, tensor copy or GPU query."""
    base = dict(protocol=PROTOCOL, run_id=options['run_id'], valid=False)
    try:
        lock = worker._adapter_memory_lock
        if lock is not None and lock.locked():
            return dict(base, reason='memory_preparation_in_progress')
        resident = worker.resident_adapter_cells
        if resident is None:
            return dict(base, reason='unknown_residency')
        client = worker.model_rpc
        require(client.use_rpc is False and client.world_size == 1, 'Only local world_size=1 is supported')
        require(not any(getattr(worker.args, flag, False) for flag in ('no_lora', 'bmm', 'no_mem_pool')),
                'Only native pooled LoRA is supported')
        server = client.model
        allocator = server.infer_adapter.mem_manager
        require(allocator is server.model.mem_manager, 'KV and adapters do not share an allocator')
        total, free = allocator.tot_size, allocator.can_use_mem_size
        require(type(total) is int and type(free) is int and total > 0 and 0 <= free <= total
                and allocator.cache_size == total, 'Unsupported/invalid unified pool counters')
        resident = dict(resident)
        require(all(isinstance(a, str) and type(c) is int and c > 0 for a, c in resident.items())
                and sum(resident.values()) <= total-free, 'Residency exceeds actual allocated cells')
        groups = dict(waiting=worker.req_queue.waiting_req_list,
            active=worker.current_batch.reqs if worker.current_batch else [],
            prefilling=worker.prefilling_batch.reqs if worker.prefilling_batch else [])
        count = sum(map(len, groups.values()))
        if count > options['settings']['max_requests']:
            return dict(base, reason='truncated_requests')
        groups = {name: [worker_metadata(worker, req) for req in reqs] for name, reqs in groups.items()}
        if any(r['finished'] or r['aborted'] or r['output_count'] >= r['max_output_len']
               for reqs in groups.values() for r in reqs):
            return dict(base, reason='request_transition')
        require(all(r['adapter_dir'] in resident for name in ('active', 'prefilling') for r in groups[name]),
                'Executing adapter missing from verified residency')
        now = time.time()
        adapter = server.infer_adapter
        protected = {a for a, n in adapter.current_request_count.items() if n > 0}
        protected.update(a for a, expiry in adapter.protected_replicas.items() if expiry > now)
        return dict(base, valid=True, requests=groups, resident_adapter_cells=resident,
            protected_adapters=sorted(protected & set(resident)), total_cells=total,
            available_cells=free, resident_cells=sum(resident.values()),
            kv_live_cells=total-free-sum(resident.values()),
            limits=dict(max_total_tokens=worker.req_queue.max_total_tokens,
                batch_max_tokens=worker.req_queue.batch_max_tokens,
                running_max_req_size=worker.req_queue.running_max_req_size))
    except Exception as error:
        return dict(base, reason='unsupported_or_invalid_pool', detail=str(error)[:160])


def resource_risk(state, pending, request, settings, run_id, epoch, captured_at):
    unknown = lambda reason: dict(status='unknown', reason=reason)
    if (state.get('routing_epoch') != epoch or state.get('report_seq', 0) <= 0
            or type(state.get('ack_dispatch_seq')) is not int):
        return unknown('missing_or_wrong_report')
    age = captured_at-state.get('worker_report_time', 0)
    if not 0 <= age <= settings['max_report_age_s']:
        return unknown('stale_report')
    observed = state.get('resource_snapshot')
    if not observed or observed.get('protocol') != PROTOCOL or observed.get('run_id') != run_id:
        return unknown('missing_resource_snapshot')
    if not observed.get('valid'):
        return unknown(observed.get('reason', 'invalid_resource_snapshot'))
    if not state.get('cache_state_valid'):
        return unknown('unknown_cache')
    groups = observed['requests']
    require(all(len(groups[name]) == state[field] for name, field in (
        ('waiting', 'waiting_request_count'), ('active', 'current_batch_size'),
        ('prefilling', 'prefilling_request_count'))), 'Resource membership counters differ')
    known = [r for name in ('active', 'prefilling', 'waiting') for r in groups[name]]
    for r in known:
        validate_request(r)
        require(type(r.get('dispatch_seq')) is int and 0 < r['dispatch_seq'] <= state['ack_dispatch_seq'],
                'Resource membership is not covered by the report watermark')
    previous = state['ack_dispatch_seq']
    for entry in pending:
        require(type(entry['sequence']) is int and entry['sequence'] > previous, 'Invalid pending order/watermark')
        previous = entry['sequence']
        if entry['uncertain'] or entry['request'] is None:
            return unknown('uncertain_or_missing_pending_metadata')
        validate_request(entry['request'])
        known.append(entry['request'])
    validate_request(request)
    if len(known)+1 > settings['max_requests']:
        return unknown('too_many_known_requests')
    ids = [r['request_id'] for r in known]+[request['request_id']]
    require(len(set(ids)) == len(ids), 'Duplicate resource request membership')
    if any(r['finished'] or r['aborted'] or r['output_count'] >= r['max_output_len'] for r in known):
        return unknown('request_transition')
    resident = observed['resident_adapter_cells']
    total, free = observed['total_cells'], observed['available_cells']
    require(type(total) is int and type(free) is int and total > 0 and 0 <= free <= total
            and observed['limits']['max_total_tokens'] == total
            and all(type(c) is int and c > 0 for c in resident.values())
            and set(resident) == set(state['cached_adapters'])
            and observed['resident_cells'] == sum(resident.values())
            and observed['kv_live_cells'] == total-free-sum(resident.values()) >= 0,
            'Invalid resource pool/residency counters')
    all_requests = known+[request]
    ranks = {r['adapter_dir']: r['rank'] for r in all_requests}
    require(all(r['rank'] == ranks[r['adapter_dir']] for r in all_requests)
            and all(resident[a] == 4*ranks[a] for a in ranks if a in resident),
            'Adapter rank/cell layout differs from native QKVO reservation')
    from .req_queue import ReqQueue
    from ..io_struct import Batch
    def detached(r):
        return SimpleNamespace(**r, output_ids=range(r['output_count']))
    active = [detached(r) for r in known if r['output_count']]
    queued = [r for r in known if not r['output_count']]+[request]
    queue = ReqQueue(**observed['limits'])
    budgets = []
    queue.validation_callback = lambda event, **fields: budgets.append(fields)
    queue._validation_batch_input_tokens = 0
    queue._init_cache_list(Batch('resource-shadow', active) if active else None,
                           ranks, resident_adapter_cells=dict(resident))
    # Reserve all known unfinished work, not a predicted simultaneous real batch.
    # Continue after a failed budget check; do not call generate_new_batch.
    for row in queued:
        queue._can_add_new_req(detached(row), ranks)
    budget = budgets[-1]
    peak = max(budget['kv_peak'], observed['kv_live_cells'])
    required = set(ranks) | set(observed['protected_adapters'])
    require(set(observed['protected_adapters']) <= set(resident), 'Unknown protected adapter')
    reclaimable = sum(c for a, c in resident.items() if a not in required)
    retained_budget = budget['kv_budget']
    reclaimed_budget = retained_budget+reclaimable
    slots_ok = len(all_requests) <= observed['limits']['running_max_req_size']
    level = (0 if slots_ok and peak < retained_budget else
             1 if slots_ok and peak < reclaimed_budget else 2)
    return dict(status=('lower', 'eviction_dependent', 'higher')[level], level=level,
        known_requests_after=len(all_requests), kv_peak_budget=peak,
        kv_budget_keep_cache=retained_budget, kv_budget_max_reclaim=reclaimed_budget,
        reclaimable_cells_upper_bound=reclaimable, concurrency_allowed=slots_ok,
        reserved_adapter_cells=budget['reserved_adapter_cells'],
        incoming_adapter_cells=(0 if request['adapter_dir'] in resident
            or request['adapter_dir'] in {r['adapter_dir'] for r in known} else 4*request['rank']),
        report_age_s=age)


def capture(router, request, tracker, run_id):
    states, pending = {}, {}
    for wid, state in router.worker_states.items():
        entries = tracker.pending[wid]
        require(state.optimistic_request_count == len(entries)
                and state.optimistic_prefill_tokens == sum(r.rwpt_tokens for r in entries.values()),
                'Resource shadow and causal dispatch ledger differ')
        states[str(wid)] = state.to_dict()
        pending[str(wid)] = [dict(sequence=seq, request=r.batch_request, uncertain=r.uncertain)
                             for seq, r in entries.items()]
    return dict(protocol=PROTOCOL, run_id=run_id, request=request_metadata(
        request, router.get_adapter_rank(request['adapter_dir'])), workers=states, pending=pending,
        captured_at=time.time(), routing_epoch=tracker.epoch,
        capacity=router.capacity_for_metric(),
        config=dict(vars(router.config)), worker_order=list(router.worker_states),
        snapshot_point='before_selection_and_reservation', hot_before=router.stats.hot_adapter_redistributions)


def evaluate(row, settings):
    from .adapter_aware_router import AdapterAwareRouter
    config = RoutingConfig(**row['config'])
    validate_settings(settings, config)
    require(row['capacity'] == config.rwpt_capacity and row['capacity'] > 0,
            'Wrong RWPT pressure normalization')
    view = object.__new__(AdapterAwareRouter)
    view.config, view._capacity = config, row['capacity']
    order = row['worker_order']
    require(order and len(set(order)) == len(order) and set(map(str, order)) == set(row['workers'])
            == set(row['pending']), 'Resource candidate identity differs')
    view.worker_states = {wid: WorkerState.from_dict(row['workers'][str(wid)]) for wid in order}
    healthy = [wid for wid in order if view.worker_states[wid].is_healthy]
    candidates = [wid for wid in healthy if view.worker_states[wid].queue_length < config.max_queue_length] or healthy
    if not candidates or row.get('hot_selected'):
        return dict(comparable=False, fallback_reason='no_candidates_or_hot_adapter', workers={},
                    baseline_worker=None, proposed_worker=row.get('actual_worker'), choice_changed=False)
    work = rank_weighted_prompt_tokens(row['request']['input_len'], row['request']['rank'], settings['beta'])
    workers = {}
    for wid in candidates:
        state = view.worker_states[wid]
        load = state.pending_prefill_tokens+state.prefilling_rwpt_tokens+state.active_rwpt_tokens
        require(type(load) is int and load >= 0, 'Invalid resource load')
        workers[str(wid)] = dict(load_before=load, pressure_after=(load+work)/view._capacity,
            baseline_score=view.calculate_score(wid, row['request']['adapter_dir']),
            proposed_score=view.calculate_score(wid, row['request']['adapter_dir'])-config.w2*work/view._capacity,
            risk=resource_risk(row['workers'][str(wid)], row['pending'][str(wid)], row['request'],
                               settings, row['run_id'], row['routing_epoch'], row['captured_at']))
    def select(ids, key):
        return sorted(ids, key=lambda wid: (-workers[str(wid)][key], view.worker_states[wid].queue_length))[0]
    baseline = select(candidates, 'baseline_score')
    risks = [workers[str(wid)]['risk'] for wid in candidates]
    comparable = all(r['status'] != 'unknown' for r in risks)
    minimum = min(r['level'] for r in risks) if comparable else None
    eligible = [wid for wid in candidates if workers[str(wid)]['risk'].get('level') == minimum] if comparable else []
    fallback = 'unknown_resource_state' if not comparable else 'all_budgets_tight' if minimum == 2 else None
    # The request increment is common: cancel it before sorting to avoid rounding
    # changing otherwise identical scores. Only the resource candidate set differs.
    proposed = select(eligible, 'baseline_score') if fallback is None else baseline
    if 'policy' not in settings:
        require(row.get('actual_worker', baseline) == baseline,
                'Actual selection differs from the unchanged baseline')
    return dict(comparable=comparable, fallback_reason=fallback, baseline_worker=baseline,
                proposed_worker=proposed, choice_changed=proposed != baseline, workers=workers)


def policy_decision(row, comparison, policy):
    """Restrict overrides to known higher-to-lower risk transitions."""
    require(policy in POLICIES, 'Invalid resource routing policy')
    baseline = comparison['baseline_worker']
    if baseline is None:  # Production hot-adapter or health fallback.
        require('actual_worker' in row, 'Missing actual Worker for routing fallback')
        baseline = row['actual_worker']
    proposed = comparison['proposed_worker']
    workers = comparison['workers']
    if (not comparison['comparable'] or comparison['fallback_reason'] is not None
            or not any(row['workers'][wid]['queue_length'] < row['config']['max_queue_length'] for wid in workers)
            or workers[str(baseline)]['risk']['status'] != 'higher'
            or workers[str(proposed)]['risk']['status'] != 'lower'):
        proposed = baseline
    actual = proposed if policy == 'resource' else baseline
    return dict(baseline_worker=baseline, proposed_worker=proposed, expected_worker=actual,
                switched=actual != baseline)


class ResourceShadowRecorder:
    def __init__(self, options, router):
        self.settings, self.run_id = options['settings'], options['run_id']
        validate_settings(self.settings, router.config)
        self.live_comparison = 'policy' in self.settings
        self.path, self.sequence = Path(options['path']), 0
        with self.path.open('x') as f:
            f.write(json.dumps(dict(event='header', protocol=PROTOCOL, run_id=self.run_id,
                pid=os.getpid(), settings=self.settings, sequence=0))+'\n')

    @classmethod
    def from_environment(cls, router):
        value = os.environ.get(ENVIRONMENT)
        return cls(json.loads(value), router) if value else None

    def refine_worker(self, row, baseline, candidates):
        result = evaluate(row, self.settings)
        require(result['baseline_worker'] == baseline and set(map(str, candidates)) == set(result['workers']),
                'Observed candidates differ from production ranking')
        selected = policy_decision(row, result, self.settings['policy'])['expected_worker']
        row['comparison'] = result
        return selected

    def record(self, row, router, actual_worker, attempt, started):
        row.update(actual_worker=actual_worker, attempt=attempt,
                   hot_selected=router.stats.hot_adapter_redistributions != row.pop('hot_before'))
        result = row['comparison'] if 'comparison' in row else evaluate(row, self.settings)
        if self.live_comparison:
            applied = policy_decision(row, result, self.settings['policy'])
            require(actual_worker == applied['expected_worker'], 'Actual dispatch differs from the configured policy')
            row['policy_decision'] = applied
        self.sequence += 1
        row.update(event='decision', sequence=self.sequence, comparison=result,
                   compute_elapsed_s=time.perf_counter()-started)
        with self.path.open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')


class AdmissionLog:
    """Only received, first candidate-budget attempt and actual admission per request."""
    def __init__(self, options, worker):
        self.worker, self.options = worker, options
        validate_settings(options['settings'])
        self.first, self.sequence = set(), 0
        self.path = Path(options['directory'])/f'worker_{worker.worker_id}.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('x') as f:
            f.write(json.dumps(dict(event='header', protocol=PROTOCOL, run_id=options['run_id'],
                pid=os.getpid(), worker_id=worker.worker_id, gpu_id=worker.gpu_id,
                settings=options['settings'], sequence=0, limits=dict(
                    max_total_tokens=worker.req_queue.max_total_tokens,
                    batch_max_tokens=worker.req_queue.batch_max_tokens,
                    running_max_req_size=worker.req_queue.running_max_req_size)))+'\n')

    def event(self, event, **fields):
        try:
            self.sequence += 1
            with self.path.open('a') as f:
                f.write(json.dumps(dict(event=event, sequence=self.sequence, timestamp=time.time(),
                    routing_epoch=self.worker._routing_epoch, **fields), allow_nan=False)+'\n')
        except Exception:
            logger.exception('Resource admission evidence failed; normal inference is unchanged')

    def received(self, req):
        try:
            self.event('received', request=worker_metadata(self.worker, req))
        except Exception:
            logger.exception('Resource request metadata failed; normal inference is unchanged')

    def attempt(self, event, **fields):
        try:
            rid = fields['request_id']
            if rid not in self.first:
                self.first.add(rid)
                self.event('first_attempt', candidate_count=len(self.worker.req_queue.cache_len_list),
                    batch_tokens_before=self.worker.req_queue._validation_batch_input_tokens, **fields)
        except Exception:
            logger.exception('Resource attempt evidence failed; normal admission is unchanged')

    def admitted(self, req):
        try:
            self.event('admitted', request_id=req.request_id, dispatch_seq=req.dispatch_seq)
        except Exception:
            logger.exception('Resource admission evidence failed; normal admission is unchanged')
