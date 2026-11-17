"""CPU preparation and replay of next-prefill forecasts without changing dispatch."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from slora.server.router.batch_forecast import (
    PROTOCOL, BUSY_PROTOCOL, batch_shape, predict, predict_baseline, shape_cost, validate_settings,
)
from . import batch_cost_analysis as cost, batch_diagnostics, functional_replay
from .common import read_jsonl, sha256
from .performance_replay import finite, json_digest, require, validate_plan


DEFAULT_REFERENCE = Path('/home/hzheng/rankflow-results/diagnostics/run-3666da69999b4bc2baadad034291fd32/'
    'analyses/prefill-cost-56c21586ea51448fa91fcd14c9681f4f/analysis.json')


def calibration(reference):
    reference = Path(reference).resolve()
    report = json.loads(reference.read_text())
    require(report['protocol'] == cost.PROTOCOL and report['status'] == 'completed'
            and report['beta_fitted'] is False and report['performance_result'] is False,
            'Expected a completed frozen-beta reference')
    provenance = report['provenance']
    directory = Path(provenance['directory'])
    require(all(sha256(directory/name) == digest for name,digest in provenance['input_sha256'].items()),
            'Reference evidence changed')
    require(sha256(cost.__file__) == provenance['analysis_source_sha256'], 'Reference analysis code changed')
    manifest = json.loads((directory/'manifest.json').read_text())
    plan = manifest['plan']
    validate_plan(plan)
    config = SimpleNamespace(**plan['identity']['config'])
    receipts = json.loads((directory/'server_receipts.json').read_text())
    rebuilt = batch_diagnostics.analyze(directory/'prefill_batches',config,plan,
        read_jsonl(directory/'request_records.jsonl'),receipts['batch_headers'],receipts['after']['worker_request_counts'])
    require(rebuilt == json.loads((directory/'batch_diagnostics_summary.json').read_text()),
            'Historical reference batches do not revalidate')
    rows = [r for wid in range(config.num_workers)
            for r in read_jsonl(directory/'prefill_batches'/f'worker_{wid}.jsonl')[1:]]
    reanalysis,_ = cost.analyze(rows,datetime.fromisoformat(manifest['replay_start_utc']).timestamp(),
                               plan['trace']['duration_s'])
    reanalysis = json.loads(json.dumps(reanalysis))
    require(reanalysis['strata'] == report['strata'], 'Reference fit cannot be reproduced')
    models = {}
    for branch,model in [('bgmv','rwpt'),('triton_prefill','tc')]:
        fit = report['strata'][branch]['models'][model]
        models[branch] = dict(feature=model,intercept_ms=fit['intercept_ms'],ms_per_work_unit=fit['ms_per_work_unit'])
    return dict(reference_analysis=str(reference),reference_analysis_sha256=sha256(reference),
        original_source_sha256=manifest['source_sha256'],models=models,beta=provenance['beta']),plan


def prepare(dataset, trace, reference=DEFAULT_REFERENCE, gpu_ids='0,1', *, cpu_adapter_cache=False,
            tokenizer=None, busy_prefill=False):
    frozen,original = calibration(reference)
    previous = original['identity']['config']
    config,plan,tokenizer = batch_diagnostics.prepare(dataset,trace,gpu_ids,beta=frozen['beta'],
        w2=previous['routing_w2'],num_token=previous['num_token'],cpu_adapter_cache=cpu_adapter_cache,tokenizer=tokenizer)
    normalized = json.loads(json.dumps(plan))
    require(all(normalized[key] == original[key] for key in ('base_model','adapter_sources','adapter_mapping',
        'seed','scenario','catalog_sha256','manifest_sha256')), 'Calibration and replay assets/scenario differ')
    require({k:v for k,v in normalized['identity']['config'].items() if k not in ('trace_file','workload_name')}
            == {k:v for k,v in previous.items() if k not in ('trace_file','workload_name')},
            'Calibration and replay topology/parameters differ')
    settings = dict(protocol=BUSY_PROTOCOL if busy_prefill else PROTOCOL,
        scope='selected_worker_next_batch',max_requests=64,
        max_report_age_s=.5,**frozen)
    validate_settings(settings)
    root = Path(__file__).resolve().parents[2]
    sources = dict(plan['identity']['client_source_sha256'])
    for name in ('benchmarks/workload_v2/batch_forecast.py','benchmarks/workload_v2/batch_cost_analysis.py',
                 'slora/server/router/batch_forecast.py'):
        sources[name] = sha256(root/name)
    identity = dict(plan['identity'],batch_forecast=settings,client_source_sha256=sources)
    plan.update(batch_forecast=settings,identity=identity,input_fingerprint=json_digest(identity))
    validate_plan(plan)
    return config,plan,tokenizer


def read_header(path,settings,run_id,router_pid):
    with Path(path).open() as f:
        header = json.loads(next(f))
    require(header == dict(event='header',protocol=settings['protocol'],sequence=0,run_id=run_id,pid=router_pid,settings=settings),
            'Forecast header is not from this managed Router/settings')
    return header


def coarse_accuracy(rows,total):
    count = len(rows)
    correct = sum(r['single_multi_correct'] for r in rows)
    timing = {}
    for tolerance in (20,30,50):
        hits = sum(abs(r['predicted_ms']-r['observed_ms'])/r['observed_ms']
                   <= tolerance/100+1e-12 for r in rows)
        timing[str(tolerance)] = dict(correct=hits,rate_among_predictions=hits/count if count else None,
                                     overall_coverage=hits/total if total else None)
    return dict(single_multi_accuracy=correct/count if count else None,
        single_multi_overall_coverage=correct/total if total else None,
        batch_size_within_one_rate=sum(r['absolute_batch_size_error'] <= 1 for r in rows)/count if count else None,
        timing_within_pct=timing)


def _analyze(path,settings,run_id,router_pid,records,batch_directory, *, baseline=False):
    read_header(path,settings,run_id,router_pid)
    expected = {r['request_id']:r for r in records}
    require(len(expected) == len(records), 'Duplicate client IDs')
    actual = {}
    for p in sorted(Path(batch_directory).glob('worker_*.jsonl')):
        for row in read_jsonl(p)[1:]:
            for request in row['requests']:
                rid = request['request_id']
                require(rid not in actual, 'Duplicate actual prefill membership')
                actual[rid] = row
    require(set(actual) == set(expected), 'Actual prefill coverage differs from client coverage')
    seen,reasons,details,representatives = set(),Counter(),[],{}
    elapsed = []
    with Path(path).open() as f:
        next(f)
        for sequence,line in enumerate(f,1):
            row = json.loads(line)
            request = row['request']
            rid = request['request_id']
            require(row.get('event') == 'forecast' and row.get('protocol') == settings['protocol']
                and row.get('sequence') == sequence and row.get('run_id') == run_id
                and row.get('attempt') == 0 and row.get('snapshot_point') == 'after_selection_before_reservation'
                and rid in expected and rid not in seen, 'Missing/duplicate/retried forecast decision')
            seen.add(rid)
            original = expected[rid]
            require(all(request[key] == original[key] for key in ('adapter_dir','input_len','rank'))
                and request['max_output_len'] == original['output_len'], 'Forecast request differs from replay')
            for known in ([entry['request'] for entry in row['pending'] if entry['request'] is not None]
                          + list((row['state'].get('batch_forecast_snapshot') or {}).get('waiting',[]))
                          + list((row['state'].get('batch_forecast_snapshot') or {}).get('active',[]))
                          + list((row['state'].get('batch_forecast_snapshot') or {}).get('prefilling',[]))):
                require(known['request_id'] in expected and all(known[key] == expected[known['request_id']][key]
                    for key in ('adapter_dir','input_len','rank'))
                    and known['max_output_len'] == expected[known['request_id']]['output_len'],
                    'Known forecast metadata differs from replay')
            prediction = (predict_baseline if baseline else predict)(row,settings)
            require(prediction == row.get('baseline_prediction' if baseline else 'prediction'),
                    'Saved forecast differs from offline reproduction')
            if baseline and prediction['status'] == 'predicted':
                require(prediction == row['prediction'], 'Busy extension changed a usable baseline forecast')
            observed = actual[rid]
            require(observed['worker_id'] == row['worker_id'] and
                observed['timestamp']-observed['model_rpc_prefill_wall_ms']/1000 >= row['captured_at']-.001,
                'Actual batch precedes forecast or belongs to another Worker')
            require(finite(row['compute_elapsed_s']) and row['compute_elapsed_s'] >= 0, 'Invalid shadow timing')
            elapsed.append(row['compute_elapsed_s']*1000)
            key = (observed['worker_id'],observed['sequence'])
            if prediction['status'] == 'abstained':
                reasons[prediction['reason']] += 1
                representatives.setdefault(key,None)
                continue
            guessed,truth = set(prediction['shape']['request_ids']),{r['request_id'] for r in observed['requests']}
            oracle = batch_shape(observed['requests'],settings['beta'])
            comparison = dict(request_id=rid,worker_id=row['worker_id'],actual_batch_sequence=observed['sequence'],
                exact_membership=guessed == truth,exact_order=prediction['shape']['request_ids'] == [r['request_id'] for r in observed['requests']],
                branch_correct=prediction['shape']['branch'] == oracle['branch'],
                single_multi_correct=(prediction['shape']['batch_size'] == 1) == (len(truth) == 1),
                absolute_batch_size_error=abs(prediction['shape']['batch_size']-len(truth)),
                jaccard=len(guessed & truth)/len(guessed | truth),predicted_ms=prediction['model_rpc_prefill_wall_ms'],
                observed_ms=observed['model_rpc_prefill_wall_ms'],
                oracle_shape_predicted_ms=shape_cost(oracle,settings),
                missing_predicted_members=len(guessed-truth),unpredicted_actual_members=len(truth-guessed))
            details.append(comparison)
            if settings['protocol'] == BUSY_PROTOCOL:
                comparison['forecast_horizon'] = prediction.get('horizon', 'next_admission')
                comparison['source_prefill_phase'] = prediction.get('source_prefill_phase')
            representatives.setdefault(key,comparison)
    require(seen == set(expected), 'Forecast decisions do not cover all client requests')
    unique = [r for r in representatives.values() if r is not None]
    def metrics(rows,field):
        return cost.error_metrics([r['observed_ms'] for r in rows],[r[field] for r in rows]) if rows else None
    count = len(details)
    return dict(protocol=settings['protocol'],status='passed',performance_result=False,requests=len(records),
        predicted_requests=count,coverage=count/len(records),abstained_requests=len(records)-count,
        abstention_reasons=dict(reasons),actual_batches=len(representatives),
        exact_membership_requests=sum(r['exact_membership'] for r in details),
        exact_membership_rate=sum(r['exact_membership'] for r in details)/count if count else None,
        exact_membership_overall_coverage=sum(r['exact_membership'] for r in details)/len(records),
        branch_accuracy=sum(r['branch_correct'] for r in details)/count if count else None,
        coarse_forecast=coarse_accuracy(details,len(records)),
        mean_jaccard=float(np.mean([r['jaccard'] for r in details])) if count else None,
        mean_absolute_batch_size_error=float(np.mean([r['absolute_batch_size_error'] for r in details])) if count else None,
        per_dispatch_forecast_error=metrics(details,'predicted_ms'),
        per_dispatch_exact_membership_error=metrics([r for r in details if r['exact_membership']],'predicted_ms'),
        earliest_dispatch_per_batch=dict(actual_batches=len(representatives),predictable_batches=len(unique),
            coarse_forecast=coarse_accuracy(unique,len(representatives)),
            forecast_error=metrics(unique,'predicted_ms'),oracle_shape_error=metrics(unique,'oracle_shape_predicted_ms')),
        compute_ms=dict(mean=float(np.mean(elapsed)),p90=float(np.percentile(elapsed,90)),
                        note=('Capture and forecast only; excludes file I/O and Worker reporting overhead'
                              + ('; includes both predictors on the same snapshot'
                                 if settings['protocol'] == BUSY_PROTOCOL else ''))),
        limitations=['Passed means complete/reproducible evidence, not that predictions are accurate enough to route',
            'Selected Worker only; no counterfactual Worker delay or policy improvement is measured',
            'One admission opportunity from a stale snapshot; future arrivals and decode progress are unknown',
            'Abstentions stay in the overall coverage denominator; cost errors condition on predictions',
            'Per-dispatch errors repeat large batches; earliest-dispatch-per-batch avoids selecting later favorable forecasts',
            'Oracle shape uses future membership only for post-hoc diagnosis, never the live forecast',
            'No full TTFT, decode-cost prediction, deliberate batching delay or runtime routing update']),details


def analyze(path,settings,run_id,router_pid,records,batch_directory):
    args = (path,settings,run_id,router_pid,records,batch_directory)
    report,details = _analyze(*args)
    if settings['protocol'] == BUSY_PROTOCOL:
        baseline,original = _analyze(*args,baseline=True)
        old_ids,new_ids = {r['request_id'] for r in original},{r['request_id'] for r in details}
        require(old_ids <= new_ids, 'Busy extension lost usable baseline forecasts')
        added = [r for r in details if r['request_id'] not in old_ids]
        report['baseline'] = baseline
        before = baseline['coarse_forecast']['timing_within_pct']['30']
        after = report['coarse_forecast']['timing_within_pct']['30']
        report['paired_comparison'] = dict(
            baseline_predicted_requests=len(old_ids), expanded_predicted_requests=len(new_ids),
            newly_predicted_requests=len(added), lost_predictions=len(old_ids-new_ids),
            new_forecasts_by_prefill_phase=dict(Counter(r['source_prefill_phase'] for r in added)),
            correct_within_30_delta=after['correct']-before['correct'],
            overall_coverage_within_30_delta=after['overall_coverage']-before['overall_coverage'],
            new_forecasts_coarse=coarse_accuracy(added,len(records)),
            new_forecasts_error=cost.error_metrics([r['observed_ms'] for r in added],
                [r['predicted_ms'] for r in added]) if added else None,
            note='Same dispatches/snapshots under unchanged actual routing; not two routing policies')
        report['limitations'].append(
            'Busy projection assumes current prefill succeeds, one decode step, no early EOS/future arrivals '
            'and unchanged verified residency; it does not estimate this preceding work or queue delay')
    return report,details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=functional_replay.DEFAULT_DATASET)
    parser.add_argument('--trace',default='traces/w02_seed2027_production_reference_8rps.jsonl')
    parser.add_argument('--reference-analysis',type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument('--gpu-ids',default='0,1')
    parser.add_argument('--cpu-adapter-cache',action='store_true')
    parser.add_argument('--busy-prefill',action='store_true',
                        help='Shadow v2: project one admission after executing prefill; retain v1 baseline')
    parser.add_argument('--output-root',type=Path,default=Path('/home/hzheng/rankflow-results/diagnostics'))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--run',action='store_true')
    modes.add_argument('--dry-run',action='store_true')
    args = parser.parse_args(argv)
    config,plan,tokenizer = prepare(args.dataset,args.trace,args.reference_analysis,args.gpu_ids,
                                  cpu_adapter_cache=args.cpu_adapter_cache,busy_prefill=args.busy_prefill)
    if args.run:
        from .performance_run import run
        return run(config,plan,tokenizer,output_root=args.output_root)[1]
    print(json.dumps(dict(status='cpu_preflight_passed',performance_result=False,server_started=False,
        trace=plan['trace'],batch_forecast=plan['batch_forecast'],input_fingerprint=plan['input_fingerprint']),indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
