"""Real eviction witnesses and three-way cache equality, not a performance run."""

import hashlib
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4


class CoverageUnavailable(RuntimeError):
    pass


def build_cache_plan(config, adapter_dirs, total_cells):
    config.validate()
    if config.workload_type != 'cache-validation':
        raise ValueError('Expected cache-validation workload')
    ranks = {}
    for _, adapter in adapter_dirs:
        path = Path(re.sub(r'-\d+$', '', adapter)) / 'adapter_config.json'
        ranks[adapter] = int(json.loads(path.read_text())['r'])
    high = [adapter for adapter, rank in ranks.items() if rank == 64]
    low = [adapter for adapter, rank in ranks.items() if rank == 16]
    # The production loader checks existing residency against 90% of the pool.
    count = math.ceil(total_cells * .9 / (64 * 4))
    if not low or count > len(high) or count * 256 > total_cells:
        raise CoverageUnavailable('Not enough rank-64 aliases / pool cells for internal eviction')
    return dict(fill=high[:count], trigger=low[0], total_cells=total_cells,
                expected_fill_cells=count * 256, ranks=ranks)


def read_records(path):
    if not Path(path).exists():
        return []
    # A writer may still be appending the last line. Never accept partial JSON.
    lines = Path(path).read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith('\n')]


def applied_report(directory, sequence):
    for row in reversed(read_records(Path(directory) / 'worker_router.jsonl')):
        if (row.get('event') == 'worker_report' and row.get('source_worker_id') == 0
                and row.get('applied_seq', 0) >= sequence):
            return row
    return None


class CacheControl:
    def __init__(self, directory, timeout):
        self.directory, self.timeout = Path(directory), timeout

    def execute(self, operation, adapter=None):
        command = dict(id=uuid4().hex, operation=operation, adapter=adapter)
        target = self.directory / 'cache_command_0.json'
        if target.exists():
            raise RuntimeError('An unacknowledged cache command already exists')
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(command))
        temporary.replace(target)
        deadline = time.monotonic() + self.timeout
        result_path = self.directory / 'cache_result_0.json'
        result = None
        while time.monotonic() < deadline:
            if result is None and result_path.exists():
                candidate = json.loads(result_path.read_text())
                if candidate.get('id') == command['id']:
                    result = dict(candidate, command=command)
                    if not result.get('success'):
                        return result
            if result is not None:
                report = applied_report(self.directory, result['report_seq'])
                if report is not None:
                    result['router_report'] = report
                    return result
            time.sleep(.05)
        # A timeout has unknown outcome; never replay a mutation automatically.
        raise TimeoutError(f'Cache command/report barrier timed out: {command}')


def analyze_cache_evidence(evidence):
    try:
        return _analyze_cache_evidence(evidence)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return dict(status='failed', errors=[f'Malformed cache evidence: {error}'],
                    missing_coverage=[], performance_result=False)


def _analyze_cache_evidence(evidence):
    errors, missing = [], []
    stages = evidence.get('stages', [])
    indexed = {stage['name']: stage for stage in stages}
    for stage in stages:
        name = stage['name']
        if not stage.get('success'):
            errors.append(f'{name}: cache operation failed: {stage.get("error")}')
            continue
        state = stage['after']
        backend = state.get('backend') or {}
        resident = backend.get('adapter_cells_by_dir')
        if (not isinstance(resident, dict) or any(
                not isinstance(key, str) or type(value) is not int or value <= 0
                for key, value in resident.items())):
            errors.append(f'{name}: invalid backend residency snapshot')
            continue
        keys = set(resident)
        if (stage.get('worker_id', 0) != 0 or state.get('cache_state_valid') is not True
                or state.get('queue_length') != 0
                or state.get('resident_adapter_cells') != resident
                or set(state.get('worker_cache', [])) != keys
                or set(state.get('reported_cache', [])) != keys):
            errors.append(f'{name}: backend/Worker cache mismatch or not drained')
        if (sorted(backend.get('adapter_cells', [])) != sorted(resident.values())
                or sum(resident.values()) + backend.get('available_cells', -1)
                != backend.get('total_cells')):
            errors.append(f'{name}: idle allocator accounting mismatch')
        report = stage.get('router_report', {})
        watermark = stage.get('report_seq', 0)
        if (type(watermark) is not int or watermark <= 0
                or report.get('source_worker_id') != 0
                or report.get('applied_seq', 0) < watermark
                or report.get('applied_cache_state_valid') is not True
                or report.get('cache_state_valid') is not True
                or set(report.get('applied_cached_adapters', [])) != keys
                or set(report.get('cached_adapters', [])) != keys):
            errors.append(f'{name}: Router cache mismatch / missing applied-report barrier')
    for name in ('reset_initial', 'load_trigger', 'after_reload', 'after_reuse', 'reset_final'):
        if name not in indexed:
            missing.append(f'Missing phase: {name}')
    for name in ('reset_initial', 'reset_final'):
        if name in indexed and indexed[name].get('after', {}).get('backend', {}).get('adapter_cells_by_dir'):
            errors.append(f'{name}: reset did not clear the backend')
    evicted = []
    trigger = indexed.get('load_trigger', {})
    if 'before' in trigger and 'after' in trigger:
        before, after = trigger['before']['backend'], trigger['after']['backend']
        old, new = before['adapter_cells_by_dir'], after['adapter_cells_by_dir']
        evicted = sorted(set(old) - set(new))
        added = set(new) - set(old)
        if trigger.get('operation') != 'load':
            errors.append('Eviction witness did not use the normal loader')
        plan = evidence.get('plan', {})
        if set(old) != set(plan.get('fill', [])) or any(value != 256 for value in old.values()):
            errors.append('Pre-trigger residency differs from the rank-64 fill plan')
        if not evicted:
            missing.append('No real internal eviction observed')
        if evidence.get('plan', {}).get('trigger') not in new:
            errors.append('Trigger adapter is not resident after loading')
        if sum(old.values()) < .9 * before['total_cells']:
            missing.append('Internal loader threshold was not reached')
        if (after['available_cells'] - before['available_cells']
                != sum(old[key] for key in evicted) - sum(new[key] for key in added)):
            errors.append('Internal eviction did not balance freed and allocated cells')
    requests = evidence.get('requests', [])
    if len(requests) != 2:
        missing.append('Need both evicted-reload and resident-reuse HTTP requests')
    for index, request in enumerate(requests):
        if (not request.get('success') or request.get('output_tokens') != 16
                or not request.get('finished')):
            errors.append(f'Request {index}: incomplete HTTP generation')
        route = request.get('route', {})
        worker = route.get('workers', {}).get('0', {})
        hit = index == 1
        if (route.get('request_id') != request.get('request_id')
                or route.get('adapter_dir') != request.get('adapter_dir')
                or route.get('selected_worker') != 0
                or worker.get('cache_state_valid') is not True
                or worker.get('has_adapter') is not hit
                or worker.get('cache_bonus') != (route.get('routing_w1') if hit else 0)
                or worker.get('report_seq', 0) < request.get('before_report_seq', float('inf'))):
            errors.append(f'Request {index}: incorrect cache decision or stale Router report')
        snapshot_name = 'after_reload' if hit else 'load_trigger'
        snapshot = indexed.get(snapshot_name, {}).get('after', {}).get('backend', {})
        present = request.get('adapter_dir') in snapshot.get('adapter_cells_by_dir', {})
        if present != hit:
            errors.append(f'Request {index}: pre-request backend residency contradicts hit/miss')
        if request.get('adapter_dir') not in evicted:
            errors.append(f'Request {index}: selected adapter was not genuinely evicted')
    if len({r.get('adapter_dir') for r in requests}) > 1:
        errors.append('Reload and reuse did not request the same adapter')
    if evidence.get('runtime_error'):
        errors.append(evidence['runtime_error'])
    if evidence.get('coverage_unavailable'):
        missing.append(evidence['coverage_unavailable'])
    return dict(status='failed' if errors else ('incomplete' if missing else 'passed'),
                errors=errors, missing_coverage=missing, evicted_adapters=evicted,
                checked_snapshots=len(stages), completed_requests=sum(r.get('success', False) for r in requests),
                performance_result=False)


def send_probe(session, server_host, adapter, timeout):
    request_id = 'cache-check-' + uuid4().hex
    started = time.time()
    record = dict(request_id=request_id, adapter_dir=adapter, success=False,
                  output_tokens=0, finished=False, ttft=None, total_latency=None)
    body = dict(req_id=request_id, lora_dir=adapter, inputs='Explain low-rank adaptation briefly.',
                parameters=dict(do_sample=False, ignore_eos=True, max_new_tokens=16))
    try:
        with session.post(server_host + '/generate_stream', json=body, stream=True,
                          timeout=(10, timeout)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if time.time() - started > timeout:
                    raise TimeoutError('HTTP generation deadline exceeded')
                if not line.startswith(b'data:'):
                    continue
                token = json.loads(line[5:])
                if record['ttft'] is None:
                    record['ttft'] = time.time() - started
                record['output_tokens'] += 1
                record['finished'] = token.get('finished', False)
                if token.get('finished') == -1:
                    raise RuntimeError('Generation aborted by server')
        record['success'] = record['output_tokens'] == 16 and bool(record['finished'])
    except Exception as error:
        record['error'] = str(error)
    record['total_latency'] = time.time() - started
    return record


def run_cache_validation(runner, config, base_model, adapter_dirs):
    import requests

    directory = runner._current_diagnostics_dir
    if directory is None:
        raise RuntimeError('Cache validation requires a private diagnostics directory')
    directory = Path(directory)
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), root / 'routing_experiment/runner.py']
    sources += [root / 'routing_experiment' / path for path in ('config.py', 'suite.py')]
    sources += [root.parent / 'slora/server/router' / path for path in (
        'cache_validation.py', 'gpu_worker.py', 'dp_manager.py', 'worker_state_reporter.py',
        'adapter_aware_router.py', 'worker_state.py', 'worker_state_cache.py',
        'dispatch_tracker.py', 'replica_manager.py', 'validation_log.py',
        'model_infer/infer_adapter.py', 'model_infer/model_rpc.py')]
    manifest = dict(config=asdict(config), base_model=base_model, performance_result=False,
                    sources={str(path.relative_to(root.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sources})
    (directory / 'cache_validation_manifest.json').write_text(json.dumps(manifest, indent=2))
    control = CacheControl(directory, config.duration)
    evidence = dict(stages=[], requests=[])

    def stage(name, operation, adapter=None):
        result = dict(control.execute(operation, adapter), name=name)
        evidence['stages'].append(result)
        (directory / 'cache_validation_evidence.json').write_text(json.dumps(evidence, indent=2))
        if not result.get('success'):
            raise RuntimeError(f'{name}: {result.get("error")}')
        print(f'     Cache validation: {name}, report_seq={result["report_seq"]}')
        return result

    started = time.monotonic()
    try:
        initial = stage('reset_initial', 'reset')
        plan = build_cache_plan(config, adapter_dirs, initial['after']['backend']['total_cells'])
        evidence['plan'] = plan
        for index, adapter in enumerate(plan['fill']):
            stage(f'fill_{index + 1:02d}', 'preload', adapter)
        loaded = stage('load_trigger', 'load', plan['trigger'])
        before = loaded['before']['backend']['adapter_cells_by_dir']
        after = loaded['after']['backend']['adapter_cells_by_dir']
        evicted = sorted(set(before) - set(after))
        if not evicted:
            raise CoverageUnavailable('No internal eviction occurred; do not count this run as passed')
        adapter = evicted[0]
        with requests.Session() as session:
            session.trust_env = False
            checkpoint = loaded
            for name in ('after_reload', 'after_reuse'):
                if name == 'after_reuse' and adapter not in checkpoint['after']['backend']['adapter_cells_by_dir']:
                    raise CoverageUnavailable('Finish-time policy evicted the reloaded adapter; no reuse witness')
                record = send_probe(session, runner.server_host, adapter, config.duration)
                record['before_report_seq'] = checkpoint['report_seq']
                evidence['requests'].append(record)
                if not record['success']:
                    raise RuntimeError(f'HTTP probe failed: {record}')
                checkpoint = stage(name, 'snapshot')
                routes = read_records(directory / 'route_decisions.jsonl')
                record['route'] = next((row for row in routes if row.get('request_id') == record['request_id']), {})
        stage('reset_final', 'reset')
    except CoverageUnavailable as error:
        evidence['coverage_unavailable'] = str(error)
    except Exception as error:
        evidence['runtime_error'] = str(error)
    (directory / 'cache_validation_evidence.json').write_text(json.dumps(evidence, indent=2))
    summary = analyze_cache_evidence(evidence)
    summary_path = directory / 'cache_validation_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f'     Cache residency validation: {summary["status"]}; {summary_path}')
    if summary['status'] != 'passed':
        raise RuntimeError(f'Cache validation {summary["status"]}; inspect {summary_path}')
    return runner._calculate_benchmark_stats(evidence['requests'], time.monotonic() - started, config.req_rate)
