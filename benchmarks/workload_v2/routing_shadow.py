"""CPU preparation and managed diagnostic replay of same-state TC/RWPT choices."""

import argparse
import json
from pathlib import Path

from slora.server.router.routing_shadow import METRICS, PROTOCOL
from slora.server.router.rwpt import rank_weighted_prompt_tokens

from . import functional_replay
from .performance_replay import finite, json_digest, prepare_plan, require, validate_plan


def prepare(dataset, trace, training_trace, gpu_ids='0,1', *, actual_metric='rwpt_active',
            beta=.00954, rwpt_w2=.4, num_token=15000, cpu_adapter_cache=False, tokenizer=None):
    require(actual_metric in METRICS, 'Choose TC-Active or RWPT-Active as the executed policy')
    require(finite(rwpt_w2) and rwpt_w2 > 0, 'rwpt_w2 must be finite and positive')
    _, training, tokenizer = prepare_plan(dataset, training_trace, gpu_ids,
        beta=beta, w2=rwpt_w2, tokenizer=tokenizer)
    require(training['source_window'] == 'w00', 'Scale calibration must use the w00 training window')
    raw = sum(row['input_len'] for row in training['requests'])
    weighted = sum(rank_weighted_prompt_tokens(row['input_len'], row['rank'], beta)
                   for row in training['requests'])
    tc_w2 = round(rwpt_w2 * weighted / raw, 6)
    require(finite(tc_w2) and tc_w2 > 0, 'Rounded TC weight must remain positive')
    config, plan, tokenizer = prepare_plan(dataset, trace, gpu_ids,
        load_metric=actual_metric, beta=beta, w2=tc_w2 if actual_metric == METRICS[0] else rwpt_w2,
        num_token=num_token, cpu_adapter_cache=cpu_adapter_cache, tokenizer=tokenizer)
    require(plan['source_window'] != 'w00', 'Use a separate window for diagnostic replay')
    require(all(plan[key] == training[key] for key in ('manifest_sha256', 'catalog_sha256', 'seed', 'scenario')),
            'Training and diagnostic traces must share dataset, catalog, seed and rank scenario')
    settings = dict(protocol=PROTOCOL, actual_metric=actual_metric,
        tc_w2=tc_w2, rwpt_w2=rwpt_w2, w1=1.0, beta=beta,
        max_report_age_s=5.0,
        calibration=dict(trace=training_trace, trace_sha256=training['trace_sha256'],
            manifest_sha256=training['manifest_sha256'], source_window='w00',
            scenario=training['scenario'], seed=training['seed'], requests=len(training['requests']),
            raw_prompt_tokens=raw, rwpt_tokens=weighted, ratio=weighted / raw,
            rule='tc_w2=round(rwpt_w2*sum(floor(input_len*(1+beta*rank)))/sum(input_len),6)',
            role='Aggregate scale matching, not optimal TC tuning or instantaneous pressure matching'))
    identity = dict(plan['identity'], routing_shadow=settings)
    plan.update(routing_shadow=settings, identity=identity, input_fingerprint=json_digest(identity))
    validate_plan(plan)
    return config, plan, tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=functional_replay.DEFAULT_DATASET)
    parser.add_argument('--trace', default='traces/w01_seed2027_production_reference_8rps.jsonl')
    parser.add_argument('--training-trace', default='traces/w00_seed2027_production_reference_8rps.jsonl')
    parser.add_argument('--actual-metric', choices=METRICS, default='rwpt_active')
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--beta', type=float, default=.00954)
    parser.add_argument('--rwpt-w2', type=float, default=.4)
    parser.add_argument('--num-token', type=int, default=15000)
    parser.add_argument('--cpu-adapter-cache', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--run', action='store_true')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--output-dir', type=Path)
    output.add_argument('--output-root', type=Path, default=Path('/home/hzheng/rankflow-results/diagnostics'))
    args = parser.parse_args(argv)
    config, plan, tokenizer = prepare(args.dataset, args.trace, args.training_trace, args.gpu_ids,
        actual_metric=args.actual_metric, beta=args.beta, rwpt_w2=args.rwpt_w2,
        num_token=args.num_token, cpu_adapter_cache=args.cpu_adapter_cache)
    if args.run:
        from .performance_run import run
        _, code = run(config, plan, tokenizer, output_dir=args.output_dir, output_root=args.output_root)
        return code
    print(json.dumps(dict(status='cpu_preflight_passed', performance_result=False, server_started=False,
        gpu_environment_checked=False, actual_metric=config.load_metric, routing_shadow=plan['routing_shadow'],
        trace=plan['trace'], input_fingerprint=plan['input_fingerprint']), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
