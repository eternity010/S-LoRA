"""Cross-window prefill prediction using frozen fits from a prior diagnostic."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from . import batch_cost_analysis as cost
from .common import sha256, write_json, write_jsonl
from .performance_replay import require


PROTOCOL = 'frozen-prefill-cost-validation-v1'


def load_reference(path):
    path = Path(path).resolve()
    saved = json.loads(path.read_text())
    require(saved.get('protocol') == cost.PROTOCOL and saved.get('status') == 'completed'
            and saved.get('performance_result') is False and saved.get('beta_fitted') is False,
            'Expected a completed fixed-beta reference analysis')
    provenance = saved['provenance']
    directory = Path(provenance['directory'])
    require(provenance['input_sha256'] and all(sha256(directory / name) == digest
            for name,digest in provenance['input_sha256'].items()), 'Reference evidence changed')
    require(provenance['analysis_source_sha256'] == sha256(cost.__file__),
            'Reference analysis implementation changed')
    rows,start,duration,verified = cost.load_run(directory)
    require(verified['run_id'] == provenance['run_id'] and verified['beta'] == provenance['beta'],
            'Reference identity differs')
    rebuilt, _ = cost.analyze(rows,start,duration)
    rebuilt = json.loads(json.dumps(rebuilt))
    require(all(rebuilt[key] == saved[key] for key in ('method','coverage','strata')),
            'Reference coefficients/analysis differ from reproducible training fits')
    return saved


def check_compatibility(reference, target_provenance):
    original = reference['provenance']
    require(target_provenance['run_id'] != original['run_id'], 'Target cannot be the reference run')
    plans = [json.loads((Path(p['directory'])/'manifest.json').read_text())['plan']
             for p in (original,target_provenance)]
    before,after = plans
    require(after['source_window'] != before['source_window']
            and after['trace_sha256'] != before['trace_sha256'], 'Expected a different source window')
    require(all(after[key] == before[key] for key in ('base_model','adapter_sources','adapter_mapping',
        'seed','scenario','manifest_sha256','catalog_sha256','prompt_recipe','batch_diagnostics')),
        'Target model, assets, mapping, seed or scenario differs')
    configs = [{k:v for k,v in p['identity']['config'].items() if k not in ('trace_file','workload_name')}
               for p in plans]
    require(configs[0] == configs[1] and target_provenance['beta'] == original['beta'],
            'Target topology, beta, weights or resource settings differ')


def evaluate(reference, rows):
    strata,predictions = {},[]
    for name,predicate in cost.STRATA.items():
        selected = [r for r in rows if predicate(r)]
        original = reference['strata'][name]
        entry = dict(target=cost.composition(selected),
            reference_training_batches=original['training']['batches'],models={})
        strata[name] = entry
        if len(selected) < cost.MIN_HOLDOUT or original['status'] != 'compared':
            entry['status'] = 'insufficient_samples'
            continue
        for model,feature in cost.FEATURES.items():
            fit = {k:v for k,v in original['models'][model].items()
                   if k not in ('holdout','holdout_by_worker')}
            metrics,workers,predicted = cost.evaluate(selected,feature,fit)
            fit.update(validation=metrics,validation_by_worker=workers)
            entry['models'][model] = fit
            predictions.extend(dict(p,stratum=name,model=model) for p in predicted)
        entry['status'] = 'evaluated_without_refit'
    checks = {}
    for name,preferred,other in [('single','rwpt','tc'),('multi','tc','rwpt')]:
        entry = strata[name]
        for metric in ('mape_pct','mae_ms'):
            checks[f'{name}_{preferred}_lower_{metric}'] = (None if not entry['models'] else
                entry['models'][preferred]['validation'][metric] < entry['models'][other]['validation'][metric])
    conclusion = ('insufficient_samples' if any(v is None for v in checks.values()) else
                  'reproduced' if all(checks.values()) else 'not_reproduced')
    return dict(protocol=PROTOCOL,status='completed',performance_result=False,beta_fitted=False,
        target_fitted_parameters=0,capacity_updated=False,routing_updated=False,
        method='All target batches, including final drain; use original training coefficients without refitting',
        target_batches=len(rows),strata=strata,direction_checks=checks,conclusion=conclusion,
        limitations=['An additional window/session on the same hardware, not universal validation',
            'Prediction error is for prefill RPC wall time, not decode or end-to-end routing performance',
            'Single/multi and inferred kernel branch groups can be confounded and overlap',
            'No beta search or target coefficient fitting; hypothesis failure is a valid diagnostic result',
            'No confidence intervals or causal kernel/rank attribution']),predictions


def markdown(report):
    lines = ['# Frozen Cross-Window Prefill Validation','',
        'Reference coefficients are unchanged; zero parameters are fitted on the target window.','',
        '| Stratum | Target batches | TC MAPE | RWPT MAPE | TC MAE (ms) | RWPT MAE (ms) |',
        '|---|---:|---:|---:|---:|---:|']
    for name,entry in report['strata'].items():
        if not entry['models']:
            lines.append(f"| {name} | {entry['target']['batches']} | insufficient samples | | | |")
            continue
        tc,rwpt = [entry['models'][key]['validation'] for key in ('tc','rwpt')]
        lines.append(f"| {name} | {entry['target']['batches']} | {tc['mape_pct']:.2f}% | "
            f"{rwpt['mape_pct']:.2f}% | {tc['mae_ms']:.2f} | {rwpt['mae_ms']:.2f} |")
    lines += ['',f"Directional finding: **{report['conclusion']}**.",'','## Limitations','']
    lines += ['- '+value for value in report['limitations']]
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-analysis',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args = parser.parse_args(argv)
    reference = load_reference(args.reference_analysis)
    rows,_,_,target = cost.load_run(args.run_dir)
    check_compatibility(reference,target)
    report,predictions = evaluate(reference,rows)
    report.update(reference_analysis=str(args.reference_analysis.resolve()),
        reference_analysis_sha256=sha256(args.reference_analysis),reference=reference['provenance'],
        target=target,validation_source_sha256=sha256(__file__))
    for provenance in (reference['provenance'],target):
        require(all(sha256(Path(provenance['directory'])/name) == digest
                    for name,digest in provenance['input_sha256'].items()), 'Input changed during validation')
    output = (args.output_dir or args.run_dir/'analyses'/('frozen-cost-'+uuid4().hex)).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'validation.json',report)
    write_jsonl(output/'validation_predictions.jsonl',predictions)
    (output/'report.md').write_text(markdown(report))
    print(f'Frozen cross-window validation: {output}\n'+markdown(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
