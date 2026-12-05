"""Managed resource-pressure diagnostics and instrumented routing A/B."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from slora.server.router.resource_shadow import POLICIES, PROTOCOL, evaluate, policy_decision, validate_settings
from . import functional_replay
from .common import read_jsonl, sha256
from .performance_replay import finite, json_digest, prepare_plan, require, validate_plan


def prepare(dataset, trace, gpu_ids='0,1', *, cpu_adapter_cache=False, tokenizer=None, policy=None,
            num_token=15000, w2=.4, routing_capacity=None):
    config, plan, tokenizer = prepare_plan(dataset, trace, gpu_ids, beta=.00954, w2=w2,
        num_token=num_token, routing_capacity=routing_capacity,
        cpu_adapter_cache=cpu_adapter_cache, tokenizer=tokenizer)
    settings = dict(protocol=PROTOCOL, budget_model='all-known-outstanding-v1',
        max_requests=64, max_report_age_s=.5, beta=config.profiled_rank_beta,
        w1=config.routing_w1, w2=config.routing_w2)
    if policy is not None:
        settings['policy'] = policy
    validate_settings(settings)
    root = Path(__file__).resolve().parents[2]
    sources = dict(plan['identity']['client_source_sha256'])
    for name in ('slora/server/router/resource_shadow.py', 'benchmarks/workload_v2/resource_shadow.py'):
        sources[name] = sha256(root/name)
    identity = dict(plan['identity'], resource_shadow=settings, client_source_sha256=sources)
    plan.update(resource_shadow=settings, identity=identity, input_fingerprint=json_digest(identity))
    validate_plan(plan)
    return config, plan, tokenizer


def read_headers(directory, config, settings, run_id, router_pid, owned_pids=None, serving_limits=None):
    directory = Path(directory)
    with (directory/'resource_shadow.jsonl').open() as f:
        router = json.loads(next(f))
    require(router == dict(event='header', protocol=PROTOCOL, run_id=run_id, pid=router_pid,
                           settings=settings, sequence=0), 'Wrong resource Router header')
    paths = list((directory/'admissions').glob('worker_*.jsonl'))
    require({p.name for p in paths} == {f'worker_{i}.jsonl' for i in range(config.num_workers)},
            'Missing/extra resource Worker logs')
    workers, pids = {}, {router_pid}
    for wid, gpu in enumerate(map(int, config.gpu_ids.split(','))):
        with (directory/'admissions'/f'worker_{wid}.jsonl').open() as f:
            header = json.loads(next(f))
        pid = header.get('pid')
        require(type(pid) is int and pid > 0 and pid not in pids
                and (owned_pids is None or str(pid) in owned_pids), 'Resource Worker is not uniquely owned')
        limits = header.get('limits', {})
        require(set(limits) == {'max_total_tokens', 'batch_max_tokens', 'running_max_req_size'}
                and all(type(n) is int and n > 0 for n in limits.values())
                and limits['max_total_tokens'] == config.num_token,
                'Resource Worker limits differ from the supported service')
        if serving_limits is not None:
            require(limits['batch_max_tokens'] == serving_limits.get('batch_max_tokens'),
                    'Resource Worker batch limits differ from actual service receipt')
        require(header == dict(event='header', protocol=PROTOCOL, run_id=run_id, pid=pid,
            worker_id=wid, gpu_id=gpu, settings=settings, sequence=0, limits=limits), 'Wrong resource Worker identity')
        workers[str(wid)] = header
        pids.add(pid)
    return dict(router=router, workers=workers)


def metadata_matches(request, record):
    return (all(request.get(k) == record[k] for k in ('request_id', 'adapter_dir', 'input_len', 'rank'))
            and request.get('max_output_len') == record['output_len'])


def analyze(directory, config, plan, records, headers, worker_counts, *, cache_counts=None):
    directory = Path(directory)
    settings, run_id = plan['resource_shadow'], headers['router']['run_id']
    policy = settings.get('policy')
    require(read_headers(directory, config, settings, run_id, headers['router']['pid']) == headers,
            'Resource evidence headers changed')
    expected = {r['request_id']: r for r in records}
    require(len(expected) == len(records) == len(plan['requests']) and all(r['success'] for r in records),
            'Resource replay has missing/duplicate/failed client requests')
    planned = {r['trace_req_id']: r for r in plan['requests']}
    require(Counter(r['trace_req_id'] for r in records) == Counter(planned.keys())
            and all(all(r[k] == planned[r['trace_req_id']][k]
                for k in ('adapter_dir', 'input_len', 'rank', 'output_len', 'req_time')) for r in records),
            'Resource client evidence differs from the frozen trace')
    rows = read_jsonl(directory/'resource_shadow.jsonl')[1:]
    decisions, counts, fallbacks, unknowns, compute = {}, Counter(), Counter(), Counter(), []
    policy_counts, actual_cache_counts, cache_transitions = Counter(), Counter(), Counter()

    def cache_outcome(row, wid):
        state = row['workers'][str(wid)]
        if not state['cache_state_valid']:
            return 'cache_unknowns'
        return 'cache_hits' if row['request']['adapter_dir'] in state['cached_adapters'] else 'cache_misses'

    for seq, row in enumerate(rows, 1):
        rid = row['request']['request_id']
        require(row.get('event') == 'decision' and row.get('protocol') == PROTOCOL
                and row.get('run_id') == run_id and row.get('sequence') == seq and row.get('attempt') == 0
                and row.get('snapshot_point') == 'before_selection_and_reservation'
                and rid in expected and rid not in decisions and metadata_matches(row['request'], expected[rid]),
                'Invalid/missing/duplicate/retried resource decision')
        require(row.get('actual_worker') in range(config.num_workers)
                and finite(row['captured_at']) and finite(row['compute_elapsed_s'])
                and row['compute_elapsed_s'] >= 0, 'Invalid resource decision timing/Worker')
        result = evaluate(row, settings)
        require(result == row['comparison'], 'Resource decision does not reproduce')
        if policy is not None:
            applied = policy_decision(row, result, policy)
            require(applied == row.get('policy_decision') and applied['expected_worker'] == row['actual_worker'],
                    'Recorded dispatch does not match resource A/B policy')
            policy_counts['strict_proposals'] += applied['proposed_worker'] != applied['baseline_worker']
            policy_counts['applied_switches'] += applied['switched']
            actual_cache_counts[cache_outcome(row, row['actual_worker'])] += 1
            if applied['switched']:
                old = cache_outcome(row, applied['baseline_worker'])
                new = cache_outcome(row, row['actual_worker'])
                cache_transitions[old+'->'+new] += 1
        counts['comparable_decisions'] += result['comparable']
        counts['actionable_decisions'] += result['comparable'] and result['fallback_reason'] is None
        counts['choice_changes'] += result['choice_changed']
        risks = [entry['risk'] for entry in result['workers'].values()]
        counts['risk_distinguishes_candidates'] += (result['comparable']
            and len({r['level'] for r in risks}) > 1)
        if result['fallback_reason']:
            fallbacks[result['fallback_reason']] += 1
        for risk in risks:
            if risk['status'] == 'unknown':
                unknowns[risk['reason']] += 1
        decisions[rid] = row
        compute.append(row['compute_elapsed_s']*1000)
    require(set(decisions) == set(expected), 'Resource decisions do not cover the full replay')
    if policy is not None and cache_counts is not None:
        require(all(actual_cache_counts[key] == cache_counts[key]
                    for key in ('cache_hits', 'cache_misses', 'cache_unknowns')),
                'Router cache counters do not match the actual A/B selections')
    for row in rows:
        for wid, state in row['workers'].items():
            snapshot = state.get('resource_snapshot') or {}
            if snapshot.get('valid'):
                require(snapshot['total_cells'] == config.num_token, 'Resource pool differs from configured cells')
                known = [r for requests in snapshot['requests'].values() for r in requests]
            else:
                known = []
            known += [entry['request'] for entry in row['pending'][wid] if entry['request'] is not None]
            for request in known:
                rid = request['request_id']
                require(rid in expected and metadata_matches(request, expected[rid])
                        and decisions[rid]['actual_worker'] == int(wid)
                        and decisions[rid]['captured_at'] <= row['captured_at']+.001,
                        'Resource snapshot membership differs from actual dispatches/metadata')
    events, routed = {}, Counter()
    ranks = {r['adapter_dir']: r['rank'] for r in records}
    for wid in range(config.num_workers):
        limits = headers['workers'][str(wid)]['limits']
        received_sequences = []
        for seq, event in enumerate(read_jsonl(directory/'admissions'/f'worker_{wid}.jsonl')[1:], 1):
            kind = event.get('event')
            rid = event['request']['request_id'] if kind == 'received' else event.get('request_id')
            require(event.get('sequence') == seq and kind in ('received', 'first_attempt', 'admitted')
                    and rid in expected and decisions[rid]['actual_worker'] == wid
                    and event['routing_epoch'] == decisions[rid]['routing_epoch']
                    and finite(event['timestamp']), 'Invalid admission event identity/order')
            bucket = events.setdefault(rid, {})
            require(kind not in bucket, 'Duplicate admission event')
            if kind == 'received':
                request = event['request']
                require(metadata_matches(request, expected[rid]) and request['output_count'] == 0
                        and not request['finished'] and not request['aborted']
                        and type(request['dispatch_seq']) is int and request['dispatch_seq'] > 0,
                        'Received resource request differs from client evidence')
                received_sequences.append(request['dispatch_seq'])
                routed[str(wid)] += 1
            else:
                require('received' in bucket, 'Admission attempt precedes receive')
            if kind == 'first_attempt':
                resident, reserved = event['resident_adapter_cells'], event['reserved_adapter_cells']
                require(resident is not None and event['total_cells'] == config.num_token
                    and event['resident_cells'] == sum(resident.values())
                    and event['reserved_cells'] == sum(reserved.values())
                    and not set(resident) & set(reserved)
                    and event['kv_budget'] == config.num_token-sum(resident.values())-sum(reserved.values())
                    and type(event['kv_peak']) is int and event['kv_peak'] >= 0
                    and all(a in ranks and c == 4*ranks[a] for a, c in resident.items())
                    and all(ranks.get(a) == rank for a, rank in event['required_adapter_ranks'].items())
                    and reserved == {a:4*rank for a, rank in event['required_adapter_ranks'].items() if a not in resident}
                    and type(event['candidate_count']) is int and event['candidate_count'] > 0
                    and type(event['batch_tokens_before']) is int and event['batch_tokens_before'] >= 0
                    and all(type(event[k]) is bool for k in ('memory_allowed','concurrency_allowed','batch_tokens_allowed'))
                    and event['memory_allowed'] == (event['kv_peak'] < event['kv_budget'])
                    and event['concurrency_allowed'] == (event['candidate_count'] <= limits['running_max_req_size'])
                    and event['batch_tokens_allowed'] == (event['batch_tokens_before']+expected[rid]['input_len']
                                                          <= limits['batch_max_tokens']),
                    'Actual admission budget is inconsistent')
            if kind == 'admitted':
                require('first_attempt' in bucket
                        and event['dispatch_seq'] == bucket['received']['request']['dispatch_seq'],
                        'Actual admission precedes budget check or changed dispatch sequence')
            bucket[kind] = event
        require(received_sequences == sorted(set(received_sequences)), 'Worker receive watermark is unordered')
    require(set(events) == set(expected) and all(set(e) == {'received', 'first_attempt', 'admitted'}
            for e in events.values()) and all(routed[str(i)] == worker_counts[str(i)]
            for i in range(config.num_workers)), 'Admission coverage differs from the complete replay')
    cohorts = defaultdict(list)
    details = []
    for rid, events_for_request in events.items():
        decision = decisions[rid]
        received, attempt, admitted = (events_for_request[k] for k in ('received', 'first_attempt', 'admitted'))
        times = [decision['captured_at'], received['timestamp'], attempt['timestamp'], admitted['timestamp']]
        require(all(a <= b+.001 for a, b in zip(times, times[1:])), 'Admission timing is not causal')
        actual = decision['comparison']['workers'].get(str(decision['actual_worker']), {})
        risk = actual.get('risk', {}).get('status', 'not_comparable')
        detail = dict(request_id=rid, actual_worker=decision['actual_worker'], selected_risk=risk,
            choice_changed=decision['comparison']['choice_changed'],
            first_memory_rejection=not attempt['memory_allowed'],
            first_concurrency_rejection=not attempt['concurrency_allowed'],
            first_batch_token_rejection=not attempt['batch_tokens_allowed'],
            receive_to_first_attempt_ms=max(0, attempt['timestamp']-received['timestamp'])*1000,
            receive_to_admission_ms=max(0, admitted['timestamp']-received['timestamp'])*1000)
        if policy is not None:
            applied = decision['policy_decision']
            detail.update(baseline_worker=applied['baseline_worker'], proposed_worker=applied['proposed_worker'],
                          applied_switch=applied['switched'])
        cohorts[risk].append(detail)
        details.append(detail)
    def summarize(selected):
        return dict(requests=len(selected), first_memory_rejections=sum(r['first_memory_rejection'] for r in selected),
            first_concurrency_rejections=sum(r['first_concurrency_rejection'] for r in selected),
            first_batch_token_rejections=sum(r['first_batch_token_rejection'] for r in selected),
            admission_delay_p50_ms=float(np.median([r['receive_to_admission_ms'] for r in selected])),
            admission_delay_p90_ms=float(np.percentile([r['receive_to_admission_ms'] for r in selected], 90)))
    summary = dict(status='passed', protocol=PROTOCOL, performance_result=False, requests=len(records),
        comparable_decisions=counts['comparable_decisions'], comparable_coverage=counts['comparable_decisions']/len(records),
        actionable_decisions=counts['actionable_decisions'], actionable_coverage=counts['actionable_decisions']/len(records),
        choice_changes=counts['choice_changes'], choice_change_rate=counts['choice_changes']/len(records),
        risk_distinguishes_candidates=counts['risk_distinguishes_candidates'],
        fallback_reasons=dict(fallbacks), unknown_candidate_reasons=dict(unknowns),
        selected_risk_outcomes={risk: summarize(selected) for risk, selected in cohorts.items()},
        worker_request_counts=dict(routed), compute_ms=dict(mean=float(np.mean(compute)),
            p90=float(np.percentile(compute, 90)), scope='capture/evaluation only, excluding reporting and file I/O'),
        limitations=['Passed means evidence validity, not routing improvement or accurate TTFT prediction',
            'All known outstanding requests are budgeted together; this is a conservative risk model, not a future batch',
            'Reclaimable cells are an optimistic upper bound, not a guaranteed eviction policy outcome',
            'Admission outcomes exist only for the actually selected Worker, not the counterfactual choice',
            'Outcome cohorts are descriptive under unchanged routing; differences do not establish causal accuracy',
            'Requested maximum output length is a budget input, not the future true generation length',
            'Unknown/all-tight states fall back; bounded metadata, stale reports and logging perturbations remain'])
    if policy is not None:
        summary.update(policy=policy, strict_proposals=policy_counts['strict_proposals'],
            applied_switches=policy_counts['applied_switches'], switched_cache_transitions=dict(cache_transitions),
            actual_admission=summarize(details))
        summary['limitations'][4] = (
            'Outcome cohorts are descriptive within each executed policy; compare the full request population')
    return summary, details


def compare_runs(baseline_dir, resource_dir):
    arms, matches = {}, []
    for policy, directory in zip(POLICIES, (baseline_dir, resource_dir)):
        directory = Path(directory)
        manifest = json.loads((directory/'manifest.json').read_text())
        summary = json.loads((directory/'summary.json').read_text())
        plan = manifest['plan']
        validate_plan(plan)
        settings = plan['resource_shadow']
        require(settings.get('policy') == policy and manifest['resource_shadow'] == settings
                and summary['resource_shadow']['policy'] == policy
                and manifest['run_id'] == summary['run_id']
                and summary['status'] == 'completed' and summary['phase'] == 'finished'
                and summary['validation_status'] == 'passed' and summary['diagnostic_result'] is True
                and summary['cleanup_confirmed'] is True and summary['performance_result'] is False,
                'Expected a completed, validated instrumented ' + policy + ' arm')
        evidence_name = 'resource_shadow_summary.json'
        require(sha256(directory/evidence_name) == manifest['resource_artifacts'][evidence_name]['sha256'],
                'Resource summary artifact hash differs')
        evidence = json.loads((directory/evidence_name).read_text())
        require(evidence['status'] == 'passed'
                and all(evidence[key] == value for key, value in summary['resource_shadow'].items()),
                'Resource summary and verified evidence differ')
        n = evidence['requests']
        require(n == plan['trace']['requests'] == summary['client']['completed_requests']
                and summary['client']['failed_requests'] == 0, 'Incomplete A/B arm')
        identity = dict(plan['identity'], resource_shadow={k: v for k, v in settings.items() if k != 'policy'})
        ids = identity['config']['gpu_ids'].split(',')
        inventory = {gpu['index']: gpu for gpu in manifest['gpu_inventory']}
        matches.append(dict(identity=identity, source_sha256=manifest['source_sha256'],
            packages=manifest['packages'], cache_protocol=manifest['cache_protocol'],
            logs=manifest['measured_logs'], gpu_observation=manifest['gpu_observation'],
            devices=[inventory[wid] for wid in ids]))
        metrics = summary['diagnostic_client_metrics']
        admission = evidence['actual_admission']
        arms[policy] = dict(run_id=manifest['run_id'], requests=n,
            p90_ttft_s=metrics['p90_ttft_s'], throughput_rps=metrics['throughput_rps'],
            cache_hit_rate=metrics['cache_hit_rate'], admission_p90_ms=admission['admission_delay_p90_ms'],
            first_memory_rejection_rate=admission['first_memory_rejections']/n,
            strict_proposals=evidence['strict_proposals'], applied_switches=evidence['applied_switches'],
            switched_cache_transitions=evidence['switched_cache_transitions'])
    require(matches[0] == matches[1], 'A/B inputs, source, logging or physical GPUs differ')
    require(arms['baseline']['run_id'] != arms['resource']['run_id'], 'A/B arms must be separate server runs')
    delta = {}
    for key in ('p90_ttft_s', 'throughput_rps', 'admission_p90_ms', 'cache_hit_rate', 'first_memory_rejection_rate'):
        a, b = (arms[policy][key] for policy in POLICIES)
        delta[key] = b-a if a is not None and b is not None else None
    return dict(status='matched_instrumented_pair', performance_result=False, arms=arms,
                resource_minus_baseline=delta, primary_metric='p90_ttft_s',
                note='Exploratory comparison with matched instrumentation; verify order effects with B then A.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=functional_replay.DEFAULT_DATASET)
    parser.add_argument('--trace', default='traces/w02_seed2027_production_reference_8rps.jsonl')
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--num-token', type=int, default=15000)
    parser.add_argument('--w2', type=float, default=.4)
    parser.add_argument('--routing-capacity', type=float, default=None)
    parser.add_argument('--cpu-adapter-cache', action='store_true')
    parser.add_argument('--policy', choices=POLICIES, help='Execute one instrumented A/B arm; omit for legacy shadow only')
    parser.add_argument('--output-root', type=Path, default=Path('/home/hzheng/rankflow-results/diagnostics'))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--compare', nargs=2, type=Path, metavar=('BASELINE_DIR', 'RESOURCE_DIR'),
                       help='Validate and compare two completed instrumented arms offline')
    args = parser.parse_args(argv)
    if args.compare is not None:
        print(json.dumps(compare_runs(*args.compare), indent=2, allow_nan=False))
        return 0
    config, plan, tokenizer = prepare(args.dataset, args.trace, args.gpu_ids,
        cpu_adapter_cache=args.cpu_adapter_cache, policy=args.policy,
        num_token=args.num_token, w2=args.w2, routing_capacity=args.routing_capacity)
    if args.run:
        from .performance_run import run
        return run(config, plan, tokenizer, output_root=args.output_root)[1]
    print(json.dumps(dict(status='cpu_preflight_passed', server_started=False, performance_result=False,
        resource_shadow=plan['resource_shadow'], trace=plan['trace'], input_fingerprint=plan['input_fingerprint']), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
