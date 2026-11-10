"""Real-model LoRA smoke checks, not a performance benchmark."""

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .cache_validation import read_records
from .gpu_validation import analyze_dispatch_evidence, wait_for_dispatch_drain

if __package__.startswith('benchmarks.'):
    from ..rank_profile.check_adapter import inspect_adapter
else:
    from rank_profile.check_adapter import inspect_adapter


RANKS = {16, 64, 128}


def build_smoke_plan(config, base_model, adapter_dirs, tokenizer=None):
    config.validate()
    if config.workload_type not in ('inference-smoke', 'inference-multi-smoke'):
        raise ValueError('Expected an inference smoke workload')
    multi = config.workload_type == 'inference-multi-smoke'
    model_dir = Path(base_model)
    model = json.loads((model_dir / 'config.json').read_text())
    if (model.get('rms_norm_eps') != 1e-5 or model.get('max_position_embeddings') != 4096
            or model.get('intermediate_size') != 11008):
        raise ValueError('Smoke suite expects the prepared LLaMA-2-7B model; set SLORA_REAL_MODEL')
    selected, sources = {}, {}
    for _, alias in adapter_dirs:
        source = Path(re.sub(r'-\d+$', '', alias))
        rank = json.loads((source / 'adapter_config.json').read_text())['r']
        if rank not in RANKS or (rank in sources and source != sources[rank]):
            raise ValueError('Use exactly one native adapter template per rank: 16/64/128')
        sources[rank] = source
        selected.setdefault(rank, alias)
    if set(selected) != RANKS:
        raise ValueError('Smoke suite requires rank-16/64/128; set SLORA_REAL_ADAPTER_DIRS')
    checks = [inspect_adapter(sources[r], model_dir, 'meta-llama/Llama-2-7b-hf', r)
              for r in sorted(RANKS)]
    if sum(r * 4 for r in RANKS) >= config.num_token * config.max_lora_ratio:
        raise ValueError('Pool/LoRA budget is too small to retain all three adapters for reuse')
    if tokenizer is None:
        from slora.server.tokenizer import get_tokenizer
        tokenizer = get_tokenizer(str(model_dir), local_files_only=True)
    prefix = 'smoke-' + uuid4().hex[:12]
    cases = []
    for phase, prompt, count, output in (
        ('cold_load', 'Explain low-rank adaptation briefly.', 1, 32),
        ('resident_reuse', 'Explain low-rank adaptation briefly.', 1, 32),
        ('mixed_long', 'Hello ' * 256, 2, 64),
    ):
        length = len(tokenizer.encode(prompt))
        if not 0 < length or length + output > 2048:
            raise ValueError('Smoke request exceeds the conservative 2048-token request limit')
        if phase == 'mixed_long' and length < 200:
            raise ValueError('Long smoke prompt must reach the prefill kernel-selection threshold')
        repetitions = count * config.num_workers
        pairs = [(repeat, rank) for repeat in range(repetitions) for rank in sorted(RANKS)]
        if multi and phase != 'mixed_long':
            pairs.sort(key=lambda pair: (pair[1], pair[0]))
        for repeat, rank in pairs:
            cases.append(dict(request_id=f'{prefix}-{phase}-{rank}-{repeat}', phase=phase,
                              rank=rank, adapter_dir=selected[rank], prompt=prompt,
                              input_len=length, output_len=output))
    return dict(cases=cases, asset_checks=checks, base_model=str(model_dir),
                num_workers=config.num_workers, gpu_ids=config.gpu_ids,
                allow_shared_gpu=config.allow_shared_gpu,
                routing=dict(w1=config.routing_w1, w2=config.routing_w2,
                             w3=config.routing_w3, load_metric=config.load_metric),
                base_config_sha256=hashlib.sha256((model_dir / 'config.json').read_bytes()).hexdigest(),
                performance_result=False, base_weight_identity_rechecked=False)


def validate_tokens(tokens, output_len, vocab_size=32000, *, require_nonempty_text=True):
    if len(tokens) != output_len:
        raise ValueError(f'Expected {output_len} tokens, received {len(tokens)}')
    for index, event in enumerate(tokens):
        if not isinstance(event, dict) or not isinstance(event.get('token'), dict):
            raise ValueError('Malformed token event')
        token, finished = event['token'], event['finished']
        if type(token['id']) is not int or not 0 <= token['id'] < vocab_size:
            raise ValueError('Invalid output token ID')
        probability = token['logprob']
        if type(probability) not in (int, float) or not math.isfinite(probability):
            raise ValueError('Non-finite or missing sampled-token logprob')
        if not isinstance(token['text'], str):
            raise ValueError('Missing decoded token text')
        if type(finished) not in (bool, int) or finished not in (0, 1):
            raise ValueError('Request aborted or invalid finish flag')
        if bool(finished) != (index == len(tokens) - 1):
            raise ValueError('Missing, early or repeated terminal event')
    if require_nonempty_text and not ''.join(event['token']['text'] for event in tokens):
        raise ValueError('Generation returned no decoded text')


def validate_decoded_text(tokens, tokenizer):
    ids = [event['token']['id'] for event in tokens]
    text = ''.join(event['token']['text'] for event in tokens)
    decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if text != decoded:
        raise ValueError('Streamed text differs from independently decoded output token IDs')


def local_tokenizer(base_model):
    from slora.server.tokenizer import get_tokenizer
    return get_tokenizer(base_model, local_files_only=True)


async def send_smoke_request(session, server_host, case, *, require_nonempty_text=True):
    started, wall = time.monotonic(), time.time()
    record = dict(case, success=False, tokens=[], ttft=None, total_latency=None, sent_at=wall)
    body = dict(req_id=case['request_id'], lora_dir=case['adapter_dir'], inputs=case['prompt'],
                parameters=dict(do_sample=False, ignore_eos=True, max_new_tokens=case['output_len']))
    try:
        async with session.post(server_host + '/generate_stream', json=body) as response:
            response.raise_for_status()
            async for line in response.content:
                if not line.startswith(b'data:'):
                    continue
                event = json.loads(line[5:].strip())
                if record['ttft'] is None:
                    record['ttft'] = time.monotonic() - started
                record['tokens'].append(event)
            validate_tokens(record['tokens'], case['output_len'], require_nonempty_text=require_nonempty_text)
            record['success'] = True
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {error}'
    record['total_latency'] = time.monotonic() - started
    record['finished_at'] = time.time()
    record['generated_text'] = ''.join(
        e['token']['text'] for e in record['tokens']
        if isinstance(e, dict) and isinstance(e.get('token'), dict)
        and isinstance(e['token'].get('text'), str))
    return record


async def send_group(server_host, cases, timeout):
    import aiohttp
    async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(
            total=timeout, sock_connect=10)) as session:
        return await asyncio.gather(*(send_smoke_request(session, server_host, case) for case in cases))


def wait_valid_report(directory, timeout, empty=False, num_workers=1):
    deadline = time.monotonic() + timeout
    while True:
        latest = {r['source_worker_id']: r for r in read_records(Path(directory) / 'worker_router.jsonl')
                  if r.get('event') == 'worker_report'}
        if all(wid in latest and latest[wid].get('cache_state_valid') is True
               and latest[wid].get('applied_cache_state_valid') is True
               and latest[wid].get('effective_queue_length') == 0
               and latest[wid].get('pending_sequences') == []
               and (not empty or (latest[wid].get('cached_adapters') == []
                                  and latest[wid].get('applied_cached_adapters') == []))
               for wid in range(num_workers)):
            return latest
        if time.monotonic() >= deadline:
            raise TimeoutError('No drained, valid Router cache report after smoke checkpoint')
        time.sleep(.05)


def _analyze_smoke(evidence, tokenizer=None):
    errors, missing, warnings = [], [], []
    num_workers = evidence['plan'].get('num_workers', 1)
    workers = set(range(num_workers))
    multi = num_workers > 1
    cases = {c['request_id']: c for c in evidence['plan']['cases']}
    records = evidence['records']
    if len(records) != len(cases) or {r['request_id'] for r in records} != set(cases):
        errors.append('HTTP request coverage differs from the smoke plan')
    routes = {r['request_id']: r for r in evidence['routes'] if r.get('request_id') in cases}
    if len(routes) != len(cases) or sum(r.get('request_id') in cases for r in evidence['routes']) != len(cases):
        errors.append('Router request coverage missing or duplicated')
    baseline = {}
    coverage = {wid: dict(cold_load=set(), resident_reuse=set(), mixed_batch=False, long_prefill=set())
                for wid in workers}
    for record in records:
        case = cases.get(record['request_id'])
        if case is None:
            errors.append('Unplanned HTTP request')
            continue
        try:
            if not record['success']:
                raise ValueError(record.get('error', 'HTTP generation failed'))
            validate_tokens(record['tokens'], case['output_len'])
            if tokenizer is not None:
                validate_decoded_text(record['tokens'], tokenizer)
            if not ''.join(event['token']['text'] for event in record['tokens']).strip():
                warnings.append(f'{record["request_id"]}: whitespace-only generation; not a semantic quality pass')
            route = routes[record['request_id']]
            wid = route.get('selected_worker')
            if (route.get('adapter_dir') != case['adapter_dir']
                    or type(wid) is not int or wid not in workers):
                raise ValueError('Router selected an unexpected adapter/worker')
            worker = route['workers'][str(wid)]
            if multi:
                expected = dict(evidence['plan']['routing'])
                if case['phase'] != 'mixed_long':
                    expected['w1'] = 0.0
                if any(route.get('routing_' + key if key != 'load_metric' else key) != value
                       for key, value in expected.items()):
                    raise ValueError('Unconfirmed routing weights/metric for the smoke phase')
            if case['phase'] in ('cold_load', 'resident_reuse'):
                hit = case['phase'] == 'resident_reuse'
                if worker.get('cache_state_valid') is not True or worker.get('has_adapter') is not hit:
                    raise ValueError('Cold load / resident reuse was not witnessed')
                ids = [e['token']['id'] for e in record['tokens']]
                key = (wid, case['rank'])
                if hit and key not in baseline:
                    missing.append(f'Worker {wid} rank {case["rank"]}: no cold baseline for reuse')
                elif hit and baseline[key] != ids:
                    raise ValueError('Identical single-request greedy output changed after cache reuse')
                baseline[key] = ids
                coverage[wid][case['phase']].add(case['rank'])
        except (KeyError, ValueError, TypeError) as error:
            errors.append(f'{record["request_id"]}: {error}')
    received, terminal = [], []
    for row in evidence['worker_records']:
        request_id = row.get('request_id')
        wid = row.get('worker_id', 0)
        if type(wid) is not int or wid not in workers:
            errors.append('Worker log contains an unexpected worker ID')
            continue
        if row.get('_log_worker_id', wid) != wid:
            errors.append('Worker ID differs from its log file')
        if row['event'] == 'received' and request_id in cases:
            received.append(request_id)
            case = cases[request_id]
            if (row['rank'], row['input_len'], row['adapter_dir']) != (
                    case['rank'], case['input_len'], case['adapter_dir']):
                errors.append('Worker received wrong rank, adapter or prompt length')
            if routes.get(request_id, {}).get('selected_worker') != wid:
                errors.append('Worker receive location differs from Router dispatch')
        elif row['event'] == 'terminal' and request_id in cases:
            terminal.append(request_id)
            if not row['success']:
                errors.append('Worker reported failed generation')
            if routes.get(request_id, {}).get('selected_worker') != wid:
                errors.append('Worker terminal location differs from Router dispatch')
        elif row['event'] == 'lifecycle':
            groups = row['requests']
            for group in groups.values():
                for request in group:
                    case = cases.get(request['request_id'])
                    if case and (request['rank'], request['input_len'], request['adapter_dir']) != (
                            case['rank'], case['input_len'], case['adapter_dir']):
                        errors.append('Lifecycle rank, adapter or original prompt length changed')
                    if case and routes.get(request['request_id'], {}).get('selected_worker') != wid:
                        errors.append('Lifecycle membership differs from Router dispatch')
            active = [r for r in groups['active'] if r['request_id'] in cases
                      and cases[r['request_id']]['phase'] == 'mixed_long']
            if row['stage'] == 'active' and {r['rank'] for r in active} == RANKS:
                coverage[wid]['mixed_batch'] = True
            prefill = [r for r in groups['prefilling'] if r['request_id'] in cases
                       and cases[r['request_id']]['phase'] == 'mixed_long']
            # The serving branch also requires at least two sequences and max rank >= 64.
            if (row['stage'] == 'after_prefill' and len(prefill) >= 2
                    and max(r['rank'] for r in prefill) >= 64
                    and max(r['input_len'] for r in prefill) >= 200):
                coverage[wid]['long_prefill'].update(r['rank'] for r in prefill)
    for ids, name in ((received, 'received'), (terminal, 'terminal')):
        if len(ids) != len(cases) or set(ids) != set(cases):
            errors.append(f'Worker {name} coverage missing or duplicated')
    for wid, covered in coverage.items():
        for phase in ('cold_load', 'resident_reuse'):
            if covered[phase] != RANKS:
                missing.append(f'Worker {wid}: missing {phase} ranks {sorted(RANKS - covered[phase])}')
        if not covered['mixed_batch']:
            missing.append(f'Worker {wid}: no actual active GPU batch containing ranks 16/64/128')
        if covered['long_prefill'] != RANKS:
            missing.append(f'Worker {wid}: not all ranks observed in long Triton-prefill batches')
    if multi:
        updates = evidence.get('routing_updates', [])
        for name in ('balance', 'restore'):
            if not any(update.get('stage') == name and update.get('success') is True for update in updates):
                errors.append(f'Multiworker routing config {name} was not confirmed')
    if not evidence.get('reset_confirmed'):
        errors.append('Initial cache reset was not confirmed')
    dispatch = evidence.get('dispatch', {})
    errors.extend(dispatch.get('errors', []))
    missing.extend(dispatch.get('missing_coverage', []))
    if not dispatch:
        missing.append('No drained dispatch accounting evidence')
    if evidence.get('runtime_error'):
        errors.append(evidence['runtime_error'])
    if evidence.get('restore_error'):
        errors.append(evidence['restore_error'])
    return dict(status='failed' if errors else ('incomplete' if missing else 'passed'),
                errors=errors, missing_coverage=missing, warnings=warnings,
                completed_requests=sum(r['success'] for r in records),
                mixed_rank_batch=all(c['mixed_batch'] for c in coverage.values()),
                long_prefill_ranks=sorted(set.union(*(c['long_prefill'] for c in coverage.values()))),
                worker_coverage={str(wid): {key: sorted(value) if isinstance(value, set) else value
                                          for key, value in covered.items()}
                                 for wid, covered in coverage.items()},
                text_decode_checked=tokenizer is not None, validation_policy='protocol-and-decoding-v2',
                allow_shared_gpu=evidence['plan'].get('allow_shared_gpu', False),
                performance_result=False, numerical_scope='sampled-token logprobs only; not full-logit equivalence')


def analyze_smoke(evidence, tokenizer=None):
    try:
        return _analyze_smoke(evidence, tokenizer)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return dict(status='failed', errors=[f'Malformed smoke evidence: {error}'],
                    missing_coverage=[], performance_result=False)


def read_worker_records(directory, num_workers):
    return [dict(row, _log_worker_id=wid) for wid in range(num_workers)
            for row in read_records(Path(directory) / f'worker_{wid}.jsonl')]


def run_inference_smoke(runner, config, base_model, adapter_dirs):
    if not runner._current_diagnostics_dir:
        raise ValueError('Inference smoke requires a validation diagnostics directory')
    directory = Path(runner._current_diagnostics_dir)
    plan = getattr(runner, '_inference_smoke_plan', None) or build_smoke_plan(config, base_model, adapter_dirs)
    num_workers = config.num_workers
    multi = num_workers > 1
    root = Path(__file__).resolve().parents[2]
    paths = ['benchmarks/routing_experiment/inference_smoke.py', 'benchmarks/routing_experiment/runner.py',
             'benchmarks/routing_experiment/config.py', 'benchmarks/routing_experiment/suite.py',
             'benchmarks/rank_profile/check_adapter.py', 'slora/server/router/gpu_worker.py',
             'slora/server/router/model_infer/model_rpc.py', 'slora/server/router/dispatch_tracker.py',
             'slora/models/peft/lora_unordered_batch_infer.py',
             'slora/models/peft/triton_kernel/lora/lora_prefill.py']
    manifest = dict(config=asdict(config), plan=plan, performance_result=False,
                    gpu_preflight=getattr(runner, '_gpu_preflight', None),
                    source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths})
    (directory / 'inference_smoke_manifest.json').write_text(json.dumps(manifest, indent=2))
    evidence = dict(plan=plan, records=[], reset_confirmed=False, worker_records=[], routes=[])
    if multi:
        evidence['routing_updates'] = []

    def update_routing(stage):
        parameters = dict(w1=0.0 if stage == 'balance' else config.routing_w1,
                          w2=config.routing_w2, w3=config.routing_w3,
                          load_metric=config.load_metric, reset_stats=False)
        receipt = dict(stage=stage, parameters=parameters, success=False)
        try:
            receipt['success'] = runner._update_routing_config(**parameters) is True
        except Exception as error:
            receipt['error'] = f'{type(error).__name__}: {error}'
        evidence['routing_updates'].append(receipt)
        return receipt['success']

    started = time.monotonic()
    tokenizer = None
    routing_dirty = False
    try:
        tokenizer = local_tokenizer(plan['base_model'])
        if not runner._reset_adapter_cache():
            raise RuntimeError('Initial cache reset failed')
        wait_valid_report(directory, config.duration, empty=True, num_workers=num_workers)
        evidence['reset_confirmed'] = True
        if multi:
            routing_dirty = True
            if not update_routing('balance'):
                raise RuntimeError('Could not confirm balanced warmup routing config')
        for phase in ('cold_load', 'resident_reuse', 'mixed_long'):
            cases = [c for c in plan['cases'] if c['phase'] == phase]
            groups = [cases] if phase == 'mixed_long' else [[c] for c in cases]
            if multi and phase != 'mixed_long':
                groups = [[c for c in cases if c['rank'] == rank] for rank in sorted(RANKS)]
            if multi and phase == 'mixed_long':
                if not update_routing('restore'):
                    raise RuntimeError('Could not restore normal routing before mixed-rank phase')
                routing_dirty = False
            for group in groups:
                print(f'     Inference smoke: {phase}, ranks={[c["rank"] for c in group]}')
                records = asyncio.run(send_group(runner.server_host, group, config.duration))
                evidence['records'].extend(records)
                (directory / 'inference_smoke_evidence.json').write_text(json.dumps(evidence, indent=2))
                if not all(r['success'] for r in records):
                    raise RuntimeError('HTTP smoke request failed; inspect request records')
                wait_for_dispatch_drain(directory, len(evidence['records']), num_workers, timeout=config.duration)
                wait_valid_report(directory, config.duration, num_workers=num_workers)
    except Exception as error:
        evidence['runtime_error'] = f'{type(error).__name__}: {error}'
    finally:
        if routing_dirty and not update_routing('restore'):
            evidence['restore_error'] = 'Failed to restore routing config after multiworker smoke failure'
    try:
        evidence['dispatch'] = analyze_dispatch_evidence(directory, len(plan['cases']), num_workers)
    except Exception as error:
        evidence['dispatch'] = dict(errors=[f'Dispatch evidence analysis failed: {error}'], missing_coverage=[])
    evidence['worker_records'] = read_worker_records(directory, num_workers)
    evidence['routes'] = read_records(directory / 'route_decisions.jsonl')
    (directory / 'inference_smoke_evidence.json').write_text(json.dumps(evidence, indent=2))
    summary = analyze_smoke(evidence, tokenizer=tokenizer)
    path = directory / 'inference_smoke_summary.json'
    path.write_text(json.dumps(summary, indent=2))
    print(f'     Real-model inference smoke: {summary["status"]}; {path}')
    if summary['status'] != 'passed':
        raise RuntimeError('Inference smoke did not pass; inspect inference_smoke_summary.json')
    stats = runner._calculate_benchmark_stats(evidence['records'], time.monotonic() - started, config.req_rate)
    return dict(stats, performance_result=False, inference_smoke_status=summary['status'])


def reanalyze_smoke(directory):
    """Recheck saved raw evidence without changing the original verdict or starting a server."""
    directory = Path(directory)
    evidence = json.loads((directory / 'inference_smoke_evidence.json').read_text())
    num_workers = evidence['plan'].get('num_workers', 1)
    names = ['inference_smoke_evidence.json', 'inference_smoke_summary.json',
             'inference_smoke_manifest.json', 'worker_router.jsonl', 'route_decisions.jsonl']
    names.extend(f'worker_{wid}.jsonl' for wid in range(num_workers))
    source_hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
    original_summary = json.loads((directory / names[1]).read_text())
    tokenizer = local_tokenizer(evidence['plan']['base_model'])
    cases = {case['request_id']: case for case in evidence['plan']['cases']}
    reclassified = []
    legacy_error = 'ValueError: Generation returned only empty/whitespace text'
    for record in evidence['records']:
        if record.get('success') is False and record.get('error') == legacy_error:
            case = cases[record['request_id']]
            validate_tokens(record['tokens'], case['output_len'])
            validate_decoded_text(record['tokens'], tokenizer)
            record['original_success'], record['original_error'] = record['success'], record.pop('error')
            record['success'] = True
            reclassified.append(record['request_id'])
    if (reclassified and all(record.get('success') is True for record in evidence['records'])
            and evidence.get('runtime_error') == 'RuntimeError: HTTP smoke request failed; inspect request records'):
        evidence['original_runtime_error'] = evidence.pop('runtime_error')
    evidence['worker_records'] = read_worker_records(directory, num_workers)
    evidence['routes'] = read_records(directory / 'route_decisions.jsonl')
    evidence['dispatch'] = analyze_dispatch_evidence(directory, len(cases), num_workers)
    summary = analyze_smoke(evidence, tokenizer)
    summary.update(original_status=original_summary['status'],
                   reclassified_request_ids=reclassified, offline_reanalysis=True)
    model = Path(evidence['plan']['base_model'])
    tokenizer_paths = [model / name for name in ('tokenizer.json', 'tokenizer.model',
                      'tokenizer_config.json', 'special_tokens_map.json') if (model / name).is_file()]
    receipt = dict(input_sha256=source_hashes,
                   analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   tokenizer_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in tokenizer_paths},
                   reason='Whitespace is valid decoded content, not proof of a protocol or numerical failure; '
                          'semantic quality and full-logit equivalence remain untested.')
    output = directory / 'inference_smoke_reanalysis_v2'
    output.mkdir(exist_ok=False)
    for name, value in [('evidence.json', evidence), ('summary.json', summary), ('receipt.json', receipt)]:
        (output / name).write_text(json.dumps(value, indent=2))
    return summary, output
