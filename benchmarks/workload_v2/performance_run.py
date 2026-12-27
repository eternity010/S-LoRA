"""Managed single-run lifecycle for workload-v2 performance measurements."""

import asyncio
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from .common import RANKS, sha256
from .performance_replay import (finite, json_digest, prepare_w2_sweep, replay_requests,
                                 require, summarize, validate_plan)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = Path('/home/hzheng/rankflow-results/runs')


class SnapshotPending(RuntimeError):
    pass


class GPUInterference(RuntimeError):
    pass


class RunInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(f'Interrupted by signal {signum}')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git_identity():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                text=True, check=True, timeout=5).stdout.strip()
        diff = subprocess.run(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT, capture_output=True,
                              check=True, timeout=5).stdout
        import hashlib
        return dict(commit=commit, tracked_worktree_dirty=bool(diff),
                    tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
                    note='Relevant untracked sources are recorded individually in source_sha256')
    except (OSError, subprocess.SubprocessError) as error:
        return dict(commit=None, error=str(error))


def atomic_write(path, value, *, jsonl=False):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name, delete=False) as handle:
            temporary = Path(handle.name)
            if jsonl:
                for row in value:
                    handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            else:
                json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
                handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def check_port(host, port):
    require(host in ('127.0.0.1', 'localhost') and type(port) is int and 1024 <= port <= 65535,
            'Managed runs require a localhost unprivileged port')
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # Match the HTTP server's reuse policy without rejecting its old TIME_WAIT sockets.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', port))


def expected_adapters(config, plan):
    templates = [str(Path(plan['adapter_sources'][rank]).resolve()) for rank in RANKS]
    # The existing launcher registers complete template groups, including its unused tail.
    return [f'{template}-{index}' for index in range(config.num_adapters // len(templates) + 1)
            for template in templates]


def check_snapshot(stats, config, plan, run_id, barrier_wall, *, expected_count,
                   min_expected_count=None, empty_cache=False, epoch=None, router_pid=None, max_age=5):
    snapshot = stats.get('performance_snapshot', {})
    if snapshot.get('run_id') != run_id:
        if epoch is not None:
            raise ValueError('Performance server identity changed')
        raise SnapshotPending('Waiting for this run\'s server receipt')
    require(snapshot.get('version') == 1, 'Unsupported performance receipt version')
    require(snapshot.get('routing_shadow_settings') == plan.get('routing_shadow'),
            'Server routing shadow settings differ')
    require(snapshot.get('batch_forecast_settings') == plan.get('batch_forecast'),
            'Server batch forecast settings differ')
    require(snapshot.get('resource_shadow_settings') == plan.get('resource_shadow'),
            'Server resource shadow settings differ')
    require(isinstance(snapshot.get('routing_epoch'), str) and snapshot['routing_epoch'], 'Missing routing epoch')
    require(type(snapshot.get('router_pid')) is int and snapshot['router_pid'] > 0, 'Missing router PID')
    if epoch is not None:
        require(snapshot['routing_epoch'] == epoch and snapshot['router_pid'] == router_pid,
                'Router restarted or was replaced during measurement')
    cache_requested = plan.get('startup', {}).get('cpu_adapter_cache', False)
    require(snapshot.get('cpu_adapter_cache_requested', False) is cache_requested,
            'Server CPU adapter cache option differs')
    batch_budget = plan.get('startup', {}).get('batch_max_tokens')
    if batch_budget is not None:
        require(snapshot.get('serving_limits', {}).get('batch_max_tokens') == batch_budget,
                'Server prefill batch budget differs')
    require(stats.get('routing_strategy') == config.routing_strategy
            and stats.get('num_workers') == config.num_workers
            and stats.get('gpu_ids') == [int(gpu) for gpu in config.gpu_ids.split(',')], 'Server topology differs')
    require(snapshot.get('model_dir') == str(Path(plan['base_model']).resolve()), 'Wrong base model path')
    aliases = expected_adapters(config, plan)
    require(snapshot.get('registered_adapters_sha256') == json_digest(aliases)
            and snapshot.get('registered_adapter_count') == len(aliases), 'Server adapter mapping differs')
    expected_repl_enabled = config.replication_mode != 'off'
    require(snapshot.get('num_token') == config.num_token
            and snapshot.get('max_lora_ratio') == config.max_lora_ratio
            and snapshot.get('replication_enabled') is expected_repl_enabled,
            'Server memory/replication config differs')
    routing = snapshot.get('routing', {})
    require(routing.get('profiled_rank_beta') == config.profiled_rank_beta
            and routing.get('load_metric') == config.load_metric, 'Server beta/load metric differs')
    if 'routing_capacity' in routing:
        require(routing['routing_capacity'] == config.routing_capacity,
                'Server routing capacity differs')
    else:
        require(config.routing_capacity is None, 'Server omitted configured routing capacity')
    if 'capacity' in routing:
        require(finite(routing['capacity']) and routing['capacity'] > 0,
                'Server pressure capacity is invalid')
        if config.routing_capacity is not None and config.load_metric in ('rwpt', 'rwpt_active', 'active_requests'):
            require(routing['capacity'] == config.routing_capacity,
                    'Server pressure capacity differs')
    else:
        require(config.routing_capacity is None, 'Server omitted configured pressure capacity')
    if config.routing_strategy == 'adapter-aware':
        require(all(routing.get(key) == getattr(config, 'routing_' + key) for key in ('w1', 'w2', 'w3')),
                'Applied routing weights differ')
    if 'resource_routing_mode' in routing:
        require(routing['resource_routing_mode'] == config.resource_routing_mode,
                'Server resource routing mode differs')
    else:
        require(config.resource_routing_mode == 'off', 'Server omitted configured resource routing mode')
    if 'replication_mode' in routing:
        require(routing['replication_mode'] == config.replication_mode,
                'Server replication mode differs')
    else:
        require(config.replication_mode == 'off', 'Server omitted configured replication mode')
    timestamp = stats.get('timestamp')
    if (not finite(timestamp) or timestamp < barrier_wall or not 0 <= time.time() - timestamp <= max_age):
        raise SnapshotPending('Stats receipt is not fresh enough')
    routed = stats.get('total_requests')
    require(type(routed) is int and routed >= 0, 'Invalid routed request count')
    require(routed <= expected_count, 'Unexpected extra requests reached the managed server')
    require(stats.get('failed_requests') == 0, 'Router reported failed dispatches')
    if routed < (expected_count if min_expected_count is None else min_expected_count):
        raise SnapshotPending('Routing counts have not reached the replay count')
    counts = stats.get('worker_request_counts', {})
    require(set(counts) == {str(i) for i in range(config.num_workers)}
            and all(type(v) is int and v >= 0 for v in counts.values())
            and sum(counts.values()) == routed, 'Worker routing counts do not balance')
    workers = snapshot.get('workers', {})
    if set(workers) != {str(i) for i in range(config.num_workers)}:
        raise SnapshotPending('Missing Worker receipts')
    for worker in workers.values():
        if cache_requested:
            startup = worker.get('adapter_startup')
            if not isinstance(startup, dict):
                raise SnapshotPending('Missing Worker adapter startup receipt')
            require(startup.get('requested') is True, 'Worker CPU cache option differs')
            require(all(finite(startup.get(key)) and startup[key] >= 0
                        for key in ('base_load_s', 'adapter_load_s')), 'Invalid Worker startup timings')
            require(startup.get('registered_adapters') == len(aliases), 'Worker startup adapter count differs')
        if worker.get('profiled_rank_beta') is None:
            raise SnapshotPending('Missing Worker beta metadata')
        require(worker['profiled_rank_beta'] == config.profiled_rank_beta, 'Worker beta differs from Router beta')
        for key in ('queue_length', 'waiting', 'prefilling', 'active', 'cached_adapter_count',
                    'pending_dispatch_count', 'uncertain_dispatch_count', 'report_seq'):
            require(type(worker.get(key)) is int and worker[key] >= 0, 'Invalid Worker receipt: ' + key)
        fresh = all(finite(worker.get(key)) and worker[key] >= barrier_wall
                    and 0 <= time.time() - worker[key] <= max_age
                    for key in ('worker_report_time', 'router_received_time'))
        if (not fresh or worker['report_seq'] == 0 or worker.get('is_healthy') is not True
                or worker.get('cache_state_valid') is not True):
            raise SnapshotPending('Worker state is stale, unhealthy or cache-unknown')
        if config.routing_strategy == 'adapter-aware':
            require(worker.get('routing_epoch') == snapshot['routing_epoch'], 'Worker epoch differs')
            ack, issued = worker.get('ack_dispatch_seq'), worker.get('issued_dispatch_seq')
            require(type(ack) is int and type(issued) is int and 0 <= ack <= issued, 'Invalid dispatch watermark')
            # Rolled-back sequences need not be acknowledged; no outstanding reservation is allowed.
        if any(worker[key] for key in ('queue_length', 'waiting', 'prefilling', 'active',
                                       'pending_dispatch_count', 'uncertain_dispatch_count')):
            raise SnapshotPending('Worker or dispatch ledger has not drained')
        if empty_cache and worker['cached_adapter_count']:
            raise SnapshotPending('Cold-cache reset not yet observed')
    return snapshot


def wait_snapshot(runner, config, plan, run_id, barrier_wall, *, timeout=60, **kwargs):
    deadline, last = time.monotonic() + timeout, 'No server stats'
    while True:
        require(runner.server_process is not None and runner.server_process.poll() is None,
                'Owned server exited while waiting for a receipt')
        try:
            response = runner._local_http.get(runner.server_host + '/routing_stats', timeout=min(5, timeout))
            response.raise_for_status()
            stats = response.json()
            check_snapshot(stats, config, plan, run_id, barrier_wall, **kwargs)
            return stats
        except SnapshotPending as error:
            last = str(error)
        except (OSError, json.JSONDecodeError) as error:
            last = str(error)
        if time.monotonic() >= deadline:
            raise TimeoutError('Server receipt timed out: ' + last)
        time.sleep(.1)


class GPUObserver:
    """Sample ownership on selected GPUs, never signal any observed process."""
    def __init__(self, gpu_ids, pgid):
        self.selected = set(gpu_ids.split(','))
        self.pgid, self.samples = pgid, []
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,driver_version',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=10)
        rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        require(all(len(row) == 5 for row in rows), 'Malformed GPU inventory')
        self.inventory = [dict(zip(('index', 'uuid', 'name', 'memory_total_mib', 'driver_version'), row)) for row in rows]
        self.ids = {row['uuid']: row['index'] for row in self.inventory}
        require(self.selected <= set(self.ids.values()), 'Selected GPU missing from inventory')

    def sample(self):
        stamp = dict(at_utc=utc_now(), processes=[], errors=[])
        owned_gpus = set()
        try:
            result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=10)
            for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
                if not row:
                    continue
                require(len(row) == 2, 'Malformed GPU process record')
                pid, gpu = int(row[0]), self.ids.get(row[1])
                require(gpu is not None, 'Unrecognized GPU UUID; cannot establish isolation')
                try:
                    owned = os.getpgid(pid) == self.pgid and Path(f'/proc/{pid}').stat().st_uid == os.getuid()
                except OSError:
                    owned = False
                if gpu in self.selected or owned:
                    stamp['processes'].append(dict(pid=pid, gpu_id=gpu, owned=owned))
                    if owned:
                        owned_gpus.add(gpu)
                    if not owned or gpu not in self.selected:
                        stamp['errors'].append(f'Unowned or wrong-device GPU process: {pid} on GPU {gpu}')
            if not self.selected <= owned_gpus:
                stamp['errors'].append('Missing owned CUDA process on selected GPUs')
        except Exception as error:
            stamp['errors'].append(f'GPU observation failed: {type(error).__name__}: {error}')
        self.samples.append(stamp)
        if stamp['errors']:
            raise GPUInterference('; '.join(stamp['errors']))
        return stamp


async def monitored_replay(runner, plan, records, observer, request_timeout, interval):
    await asyncio.to_thread(observer.sample)
    stop = asyncio.Event()

    async def watch():
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                await asyncio.to_thread(observer.sample)

    client = asyncio.create_task(replay_requests(runner.server_host, plan, timeout_s=request_timeout, records=records))
    watcher = asyncio.create_task(watch())
    try:
        done, _ = await asyncio.wait((client, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            await watcher
            raise RuntimeError('GPU observation stopped unexpectedly')
        result = await client
        stop.set()
        await watcher
        await asyncio.to_thread(observer.sample)
        return result
    finally:
        stop.set()
        if not client.done():
            client.cancel()
        await asyncio.gather(client, watcher, return_exceptions=True)


def run(config, plan, tokenizer, *, output_dir=None, output_root=DEFAULT_OUTPUT_ROOT,
        host='127.0.0.1', port=38000, startup_timeout=4200, request_timeout=600,
        drain_timeout=60, gpu_poll_interval=5, runner_factory=None, observer_factory=None,
        port_checker=check_port, w2_values=None):
    from ..routing_experiment.runner import ExperimentRunner

    validate_plan(plan)
    config.validate()
    require(host in ('127.0.0.1', 'localhost') and type(port) is int and 1024 <= port <= 65535,
            'Managed runs require a localhost unprivileged port')
    require(plan['identity']['config'] == asdict(config), 'Config differs from CPU plan')
    require(config.allow_shared_gpu is False and config.enable_replication is False,
            'Performance runs require exclusive GPUs and replication disabled')
    shadow = plan.get('routing_shadow')
    batch_diagnostics = plan.get('batch_diagnostics')
    batch_forecast = plan.get('batch_forecast')
    resource_shadow = plan.get('resource_shadow')
    if resource_shadow is not None:
        from slora.server.router.resource_shadow import validate_settings
        from slora.server.router.worker_state import RoutingConfig
        validate_settings(resource_shadow, RoutingConfig(strategy=config.routing_strategy, load_metric=config.load_metric,
            w1=config.routing_w1, w2=config.routing_w2, w3=config.routing_w3,
            profiled_rank_beta=config.profiled_rank_beta, routing_capacity=config.routing_capacity))
        require(shadow is None and batch_diagnostics is None and batch_forecast is None and w2_values is None,
                'Resource shadow cannot be combined with other probes or w2 sweeps')
    if batch_forecast is not None:
        from slora.server.router.batch_forecast import validate_settings
        validate_settings(batch_forecast)
        require(batch_diagnostics is not None and shadow is None and w2_values is None
                and batch_forecast['beta'] == config.profiled_rank_beta,
                'Batch forecast requires matching batch diagnostics without shadow/sweeps')
    diagnostic = shadow is not None or batch_diagnostics is not None or resource_shadow is not None
    if config.resource_routing_mode != 'off':
        require(not diagnostic, 'Production resource_routing_mode cannot be combined with diagnostic shadow probes')
    if config.replication_mode != 'off':
        require(not diagnostic, 'Production replication_mode cannot be combined with diagnostic shadow probes')
    if batch_diagnostics is not None:
        from slora.server.router.prefill_diagnostics import PROTOCOL as BATCH_PROTOCOL
        require(shadow is None and w2_values is None, 'Batch diagnostics cannot be combined with shadow/w2 sweeps')
        require(batch_diagnostics == dict(protocol=BATCH_PROTOCOL, beta=config.profiled_rank_beta,
                timing='model_rpc_prefill_wall', scope='all_prefill_batches'), 'Invalid batch diagnostic settings')
    if shadow is not None:
        from slora.server.router.routing_shadow import validate_settings
        from slora.server.router.worker_state import RoutingConfig
        validate_settings(shadow, RoutingConfig(strategy=config.routing_strategy,
            load_metric=config.load_metric, w1=config.routing_w1, w2=config.routing_w2,
            w3=config.routing_w3, profiled_rank_beta=config.profiled_rank_beta,
            routing_capacity=config.routing_capacity))
        require(w2_values is None, 'Routing shadow diagnostics do not support w2 sweeps')
    variants = prepare_w2_sweep(config, plan, w2_values) if w2_values is not None else [(config, plan)]
    sweeping = w2_values is not None
    config, plan = variants[0]
    max_transport_failures = 0 if diagnostic else min(3, len(plan['requests']) // 100)
    for name, value in dict(startup_timeout=startup_timeout, request_timeout=request_timeout,
                            drain_timeout=drain_timeout, gpu_poll_interval=gpu_poll_interval).items():
        require(finite(value) and value > 0, name + ' must be finite and positive')
    require(gpu_poll_interval >= 1, 'GPU sampling interval must be at least one second')
    run_id = 'run-' + uuid4().hex
    output = Path(output_dir).resolve() if output_dir else Path(output_root).resolve() / run_id
    output.mkdir(parents=True, exist_ok=False)
    sources = set(plan['identity']['client_source_sha256']) | {
        'benchmarks/workload_v2/performance_run.py', 'benchmarks/launch_server.py', 'benchmarks/exp_suite.py',
        'benchmarks/routing_experiment/runner.py', 'slora/server/router/dp_manager.py',
        'slora/server/api_server.py', 'slora/server/router/worker_state_reporter.py',
        'slora/server/router/gpu_worker.py', 'slora/server/router/req_queue.py',
        'slora/server/router/dispatch_tracker.py', 'slora/server/router/model_infer/model_rpc.py',
        'slora/server/router/adapter_aware_router.py', 'slora/server/router/worker_state.py',
        'slora/server/router/rwpt.py', 'slora/server/router/routing_shadow.py',
        'slora/models/peft/lora_adapter.py', 'slora/models/peft/cpu_adapter_cache.py',
        'slora/models/peft/layer_weights/hf_load_utils.py', 'slora/models/peft/layer_weights/lora_layer_weight.py',
        'slora/models/peft/lora_unordered_batch_infer.py',
        'slora/models/peft/triton_kernel/lora/lora_prefill.py'}
    if shadow is not None:
        sources.add('benchmarks/workload_v2/routing_shadow.py')
    sources.add('slora/server/router/prefill_diagnostics.py')
    sources.add('slora/server/router/batch_forecast.py')
    sources.add('slora/server/router/resource_shadow.py')
    sources.add('slora/server/router/resource_routing.py')
    if batch_diagnostics is not None:
        sources.add('benchmarks/workload_v2/batch_diagnostics.py')
    if batch_forecast is not None:
        sources.add('benchmarks/workload_v2/batch_forecast.py')
    if resource_shadow is not None:
        sources.add('benchmarks/workload_v2/resource_shadow.py')
    packages = {}
    for name in ('torch', 'transformers', 'tokenizers', 'numpy', 'aiohttp', 'triton'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    manifest = dict(run_id=run_id, created_at=utc_now(), python=sys.executable, packages=packages,
                    git=git_identity(),
                    plan=plan, protocol='managed-performance-v1', cache_protocol='fresh-server-cold-adapter-cache',
                    max_transport_failures=max_transport_failures,
                    startup=plan.get('startup', {}),
                    measured_logs=dict(debug=False, validation=False, routing_decisions=False),
                    source_sha256={name: sha256(ROOT / name) for name in sorted(sources)},
                    gpu_observation=dict(interval_s=gpu_poll_interval, scope='sampled, not a GPU reservation'),
                    database_registration=False, result_authority='summary.json')
    if sweeping:
        manifest.update(protocol='managed-w2-sweep-v1', cache_protocol='reused-server-reset-adapter-cache',
                        w2_values=list(w2_values))
    if shadow is not None:
        manifest.update(protocol='managed-routing-shadow-v1', routing_shadow=shadow)
        manifest['measured_logs']['routing_shadow'] = True
    if batch_diagnostics is not None:
        manifest.update(protocol='managed-prefill-batch-diagnostics-v1', batch_diagnostics=batch_diagnostics)
        manifest['measured_logs']['prefill_batches'] = True
    if batch_forecast is not None:
        manifest.update(protocol='managed-' + batch_forecast['protocol'],batch_forecast=batch_forecast)
        manifest['measured_logs']['batch_forecast'] = True
    if resource_shadow is not None:
        manifest.update(protocol='managed-' + resource_shadow['protocol'], resource_shadow=resource_shadow)
        manifest['measured_logs']['resource_shadow'] = True
    summary = dict(run_id=run_id, status='running', phase='preparing', errors=[],
                   performance_result=False, cleanup_confirmed=False)
    trials = []
    for index, (selected, selected_plan) in enumerate(variants):
        trial_id = 'run-' + uuid4().hex if sweeping else run_id
        trial_output = output / 'trials' / trial_id if sweeping else output
        trial_manifest, trial_summary = manifest, summary
        if sweeping:
            trial_output.mkdir(parents=True, exist_ok=False)
            trial_manifest = dict(manifest, run_id=trial_id, server_run_id=run_id,
                plan=selected_plan, trial_index=index, result_authority='../../summary.json',
                shared_server_manifest='../../manifest.json', shared_server_log='../../server_log.txt')
            trial_summary = dict(run_id=trial_id, status='planned', phase='pending', errors=[],
                performance_result=False, cleanup_confirmed=False, server_run_id=run_id)
            atomic_write(trial_output / 'manifest.json', trial_manifest)
            atomic_write(trial_output / 'summary.json', trial_summary)
        trials.append(dict(config=selected, plan=selected_plan, output=trial_output,
                           manifest=trial_manifest, summary=trial_summary, records=[], receipts={},
                           measured=None, gpu_start=0, gpu_end=0))
    if sweeping:
        manifest['trials'] = [dict(run_id=t['manifest']['run_id'], w2=t['config'].routing_w2,
            relative_path=t['output'].relative_to(output).as_posix()) for t in trials]
    atomic_write(output / 'manifest.json', manifest)
    atomic_write(output / 'summary.json', summary)
    runner, observer, records, receipts, measured = None, None, [], {}, None
    old_handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    batch_budget = plan.get('startup', {}).get('batch_max_tokens')
    environment = dict(SLORA_REAL_MODEL=plan['base_model'],
        SLORA_REAL_ADAPTER_DIRS=':'.join(plan['adapter_sources'][rank] for rank in RANKS),
        SLORA_PERFORMANCE_RUN_ID=run_id, TOKENIZERS_PARALLELISM='false', DEBUG='0',
        SLORA_REPLAY_BATCH_MAX_TOKENS=str(batch_budget) if batch_budget is not None else None,
        SLORA_CPU_ADAPTER_CACHE='1' if plan.get('startup', {}).get('cpu_adapter_cache', False) else '0',
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', ''),
        PYTHONPATH=str(ROOT) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''),
        SLORA_VALIDATION_DIR=None, SLORA_ROUTING_DEBUG_FILE=None, SLORA_CACHE_VALIDATION=None)
    # A normal performance run must also suppress inherited shadow instrumentation.
    environment['SLORA_ROUTING_SHADOW'] = (json.dumps(dict(path=str(output / 'routing_shadow.jsonl'), settings=shadow))
                                         if shadow is not None else None)
    environment['SLORA_PREFILL_BATCH_DIAGNOSTICS'] = (json.dumps(dict(directory=str(output / 'prefill_batches'),
        run_id=run_id, settings=batch_diagnostics)) if batch_diagnostics is not None else None)
    environment['SLORA_BATCH_FORECAST_SHADOW'] = (json.dumps(dict(path=str(output/'batch_forecast.jsonl'),
        run_id=run_id,settings=batch_forecast)) if batch_forecast is not None else None)
    environment['SLORA_RESOURCE_SHADOW'] = (json.dumps(dict(path=str(output/'resource_shadow.jsonl'),
        directory=str(output/'admissions'), run_id=run_id, settings=resource_shadow))
        if resource_shadow is not None else None)
    old_environment = {key: os.environ.get(key) for key in environment}
    cleaning, signal_number, active_replay_task = False, None, None
    current_summary, current_output = summary, output

    def interrupted(number, frame):
        nonlocal signal_number
        if cleaning:
            return
        signal_number = number
        if active_replay_task is not None:
            active_replay_task.cancel()
        else:
            raise RunInterrupted(number)

    async def execute_replay():
        nonlocal active_replay_task
        active_replay_task = asyncio.current_task()
        try:
            return await monitored_replay(runner, plan, records, observer, request_timeout, gpu_poll_interval)
        finally:
            active_replay_task = None

    def checkpoint(phase):
        summary['phase'] = phase
        atomic_write(output / 'summary.json', summary)
        if sweeping and current_summary is not summary:
            current_summary['phase'] = phase
            atomic_write(current_output / 'summary.json', current_summary)

    def fail(status, validation, error):
        for target in (summary, current_summary) if current_summary is not summary else (summary,):
            target.update(status=status, validation_status=validation)
            target['errors'].append(error)

    try:
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        runner = (runner_factory or ExperimentRunner)(output_dir=str(output), model_setting='Real',
            server_host=f'http://{host}:{port}', benchmarks_dir=str(ROOT / 'benchmarks'),
            debug=False, validation_log=False, allow_shared_gpu=False)
        for number in old_handlers:
            signal.signal(number, interrupted)
        runner._acquire_runtime_lock()
        port_checker(host, port)
        checkpoint('starting')
        runner._start_server(config)
        require(runner._gpu_preflight.get('allow_shared_gpu') is False
                and runner._gpu_preflight.get('observed_occupants') == [], 'Exclusive GPU preflight was not confirmed')
        manifest['server_process_group'] = runner._server_pgid
        manifest['gpu_preflight'] = runner._gpu_preflight
        atomic_write(output / 'manifest.json', manifest)
        runner._wait_for_server(timeout=startup_timeout)
        require(runner._validation_enabled is False and runner._current_routing_debug_file is None,
                'Heavy diagnostics unexpectedly enabled')
        observer = (observer_factory or GPUObserver)(config.gpu_ids, runner._server_pgid)
        observer.sample()
        previous, session_identity = None, None
        for index, trial in enumerate(trials):
            config, plan = trial['config'], trial['plan']
            records, receipts, measured = trial['records'], trial['receipts'], None
            current_summary, current_output = trial['summary'], trial['output']
            current_summary.update(status='running', phase='preparing', trial_started_at=utc_now())
            trial['gpu_start'] = len(observer.samples)
            trial['gpu_end'] = None
            if sweeping:
                summary.update(active_trial=current_summary['run_id'], active_w2=config.routing_w2)
                print(f'w2 trial {index + 1}/{len(trials)}: w2={config.routing_w2}, '
                      f'results={current_output}', flush=True)
            checkpoint('preparing_trial')
            observer.sample()
            if previous is not None:
                # Verify the old counters and old weights before resetting either one.
                wait_snapshot(runner, previous['config'], previous['plan'], run_id, time.time(),
                    timeout=drain_timeout, expected_count=previous['receipts']['after']['total_requests'],
                    epoch=session_identity['routing_epoch'], router_pid=session_identity['router_pid'])
            if config.routing_strategy == 'adapter-aware':
                require(runner._update_routing_config(w1=config.routing_w1, w2=config.routing_w2,
                        w3=config.routing_w3, load_metric=config.load_metric, reset_stats=True),
                        'Routing update not confirmed')
            require(runner._reset_adapter_cache(), 'Cold-cache reset not confirmed')
            barrier = time.time()
            before = wait_snapshot(runner, config, plan, run_id, barrier,
                timeout=drain_timeout, expected_count=0, empty_cache=True,
                **(dict(epoch=session_identity['routing_epoch'], router_pid=session_identity['router_pid'])
                   if session_identity is not None else {}))
            require(all(before.get(name) == 0 for name in ('cache_hits', 'cache_misses', 'cache_unknowns')),
                    'Cache observation counters were not reset')
            identity = before['performance_snapshot']
            require(str(identity['router_pid']) in runner._get_slora_pids(),
                    'Receipt is not from an owned router process')
            session_identity = identity
            receipts['before'] = before
            if batch_diagnostics is not None:
                from .batch_diagnostics import read_headers
                receipts['batch_headers'] = read_headers(output / 'prefill_batches', config,
                    batch_diagnostics, run_id, runner._get_slora_pids(),
                    before['performance_snapshot'].get('serving_limits'))
            if batch_forecast is not None:
                from .batch_forecast import read_header
                receipts['forecast_header'] = read_header(output/'batch_forecast.jsonl',batch_forecast,
                    run_id,before['performance_snapshot']['router_pid'])
            if resource_shadow is not None:
                from .resource_shadow import read_headers
                receipts['resource_headers'] = read_headers(output, config, resource_shadow, run_id,
                    before['performance_snapshot']['router_pid'], runner._get_slora_pids(),
                    before['performance_snapshot'].get('serving_limits'))
            checkpoint('replaying')
            measured = asyncio.run(execute_replay())
            trial['measured'] = measured
            client_summary = summarize(plan, measured['records'], measured['elapsed_s'], tokenizer,
                                       max_transport_failures=max_transport_failures)
            current_summary['client'] = client_summary
            degraded = client_summary['status'] == 'degraded'
            require(client_summary['status'] == 'passed' or degraded,
                    'Client completeness/protocol/timing checks failed')
            checkpoint('draining')
            minimum = {'min_expected_count': client_summary['completed_requests']} if degraded else {}
            receipts['after'] = wait_snapshot(runner, config, plan, run_id, time.time(), timeout=drain_timeout,
                expected_count=len(plan['requests']), epoch=identity['routing_epoch'], router_pid=identity['router_pid'],
                **minimum)
            observer.sample()
            trial['gpu_end'] = len(observer.samples)
            require(all(sha256(ROOT / name) == digest for name, digest in manifest['source_sha256'].items()),
                    'Source files changed during the run')
            ending_git = git_identity()
            require(all(ending_git.get(key) == manifest['git'].get(key)
                        for key in ('commit', 'tracked_diff_sha256')), 'Git source identity changed during the run')
            metrics = dict(client_summary['metrics'])
            after = receipts['after']
            for name in ('cache_hits', 'cache_misses', 'cache_unknowns'):
                require(type(after.get(name)) is int and after[name] >= 0, 'Missing/invalid cache observation counts')
                metrics[name] = after[name]
            require(sum(metrics[name] for name in ('cache_hits', 'cache_misses', 'cache_unknowns'))
                    == after['total_requests'], 'Cache observations do not cover routed requests')
            observed = after['cache_hits'] + after['cache_misses']
            metrics['cache_hit_rate'] = after['cache_hits'] / observed if observed else None
            current_summary.update(status='degraded' if degraded else 'completed',
                validation_status='degraded' if degraded else 'passed', metrics=metrics,
                worker_request_counts=after['worker_request_counts'], measured_finished_at=utc_now(),
                metric_definitions=dict(client_summary['metric_definitions'],
                    cache_hit_rate='hits/(hits+misses), unknown observations excluded; null if denominator is zero'))
            if config.resource_routing_mode != 'off':
                rr_stats = after['performance_snapshot'].get('resource_routing')
                require(type(rr_stats) is dict and rr_stats.get('mode') == config.resource_routing_mode,
                        'Missing/invalid server resource_routing receipt')
                current_summary['resource_routing'] = rr_stats
            if config.replication_mode != 'off':
                rep_stats = after['performance_snapshot'].get('replication')
                require(type(rep_stats) is dict and rep_stats.get('mode') == config.replication_mode,
                        'Missing/invalid server replication receipt')
                current_summary['replication'] = rep_stats
                worker_preload = {
                    key: value['preload_stats']
                    for key, value in after['performance_snapshot']['workers'].items()
                    if isinstance(value.get('preload_stats'), dict)
                }
                if worker_preload:
                    current_summary['worker_preload_stats'] = worker_preload
            if plan.get('startup', {}).get('cpu_adapter_cache', False):
                current_summary['adapter_startup'] = {key:value['adapter_startup']
                    for key,value in after['performance_snapshot']['workers'].items()}
                current_summary['cpu_cache_fallback_workers'] = [key for key,value in current_summary['adapter_startup'].items()
                    if value.get('disabled_after_error') or value.get('supported') is False]
            if sweeping:
                # Preserve evidence now, but only the final cleaned batch can validate a trial.
                atomic_write(current_output / 'request_records.jsonl',
                             sorted(records, key=lambda r: r['trace_req_id']), jsonl=True)
                atomic_write(current_output / 'server_receipts.json', receipts)
                atomic_write(current_output / 'summary.json', current_summary)
            previous = trial
        if any(trial['summary']['status'] == 'degraded' for trial in trials):
            summary.update(status='degraded', validation_status='degraded')
        else:
            summary.update(status='completed', validation_status='passed')
    except (RunInterrupted, KeyboardInterrupt, asyncio.CancelledError) as error:
        signal_number = signal_number or getattr(error, 'signum', signal.SIGINT)
        fail('interrupted', 'incomplete', str(error) or 'Interrupted')
    except GPUInterference as error:
        fail('invalid', 'failed', str(error))
    except Exception as error:
        fail('failed', 'failed', f'{type(error).__name__}: {error}')
    finally:
        cleaning = True
        if runner is not None:
            try:
                runner._stop_server()
                summary['cleanup_confirmed'] = True
            except Exception as error:
                summary['status'] = 'failed'
                summary['errors'].append(f'Cleanup failed: {type(error).__name__}: {error}')
            finally:
                try:
                    runner._local_http.close()
                except Exception as error:
                    summary['status'] = 'failed'
                    summary['errors'].append(f'HTTP session close failed: {error}')
        for number, handler in old_handlers.items():
            signal.signal(number, handler)
        for key, value in old_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if shadow is not None and summary['status'] == 'completed':
            try:
                from slora.server.router.routing_shadow import analyze
                report = analyze(output / 'routing_shadow.jsonl', records, shadow)
                atomic_write(output / 'routing_shadow_summary.json', report)
                require(report['status'] == 'passed', 'No comparable multi-worker shadow decisions')
                summary['routing_shadow'] = report
            except Exception as error:
                summary.update(status='failed', validation_status='failed')
                summary['errors'].append(f'Shadow validation failed: {type(error).__name__}: {error}')
        if batch_diagnostics is not None and summary['status'] == 'completed':
            try:
                from .batch_diagnostics import analyze
                report = analyze(output / 'prefill_batches', config, plan, records,
                    receipts['batch_headers'], receipts['after']['worker_request_counts'])
                atomic_write(output / 'batch_diagnostics_summary.json', report)
                summary['batch_diagnostics'] = dict(status=report['status'], requests=report['requests'],
                    prefill_batches=report['prefill_batches'],
                    groups={name:report['groups'][name] for name in ('single_vs_multi', 'branch')})
            except Exception as error:
                summary.update(status='failed', validation_status='failed')
                summary['errors'].append(f'Batch diagnostic validation failed: {type(error).__name__}: {error}')
        if batch_forecast is not None and summary['status'] == 'completed':
            try:
                from .batch_forecast import analyze
                report,details = analyze(output/'batch_forecast.jsonl',batch_forecast,run_id,
                    receipts['before']['performance_snapshot']['router_pid'],records,output/'prefill_batches')
                atomic_write(output/'batch_forecast_summary.json',report)
                atomic_write(output/'batch_forecast_comparisons.jsonl',details,jsonl=True)
                summary['batch_forecast'] = {key:report[key] for key in ('status','requests','predicted_requests',
                    'coverage','abstention_reasons','coarse_forecast','exact_membership_rate','branch_accuracy')}
                if 'paired_comparison' in report:
                    summary['batch_forecast']['paired_comparison'] = report['paired_comparison']
            except Exception as error:
                summary.update(status='failed',validation_status='failed')
                summary['errors'].append(f'Batch forecast validation failed: {type(error).__name__}: {error}')
        if resource_shadow is not None and summary['status'] == 'completed':
            try:
                from .resource_shadow import analyze
                report, details = analyze(output, config, plan, records, receipts['resource_headers'],
                    receipts['after']['worker_request_counts'], cache_counts=receipts['after'])
                atomic_write(output/'resource_shadow_summary.json', report)
                atomic_write(output/'resource_shadow_outcomes.jsonl', details, jsonl=True)
                summary['resource_shadow'] = {key: report[key] for key in ('status', 'requests',
                    'comparable_coverage', 'actionable_coverage', 'choice_changes', 'choice_change_rate',
                    'risk_distinguishes_candidates', 'fallback_reasons', 'selected_risk_outcomes')}
                if 'policy' in report:
                    summary['resource_shadow'].update({key: report[key] for key in ('policy', 'strict_proposals',
                        'applied_switches', 'switched_cache_transitions', 'actual_admission')})
            except Exception as error:
                summary.update(status='failed', validation_status='failed')
                summary['errors'].append(f'Resource shadow validation failed: {type(error).__name__}: {error}')
        successful = summary['status'] == 'completed' and summary['cleanup_confirmed']
        if diagnostic:
            summary['diagnostic_result'] = successful
            if 'metrics' in summary:
                summary['diagnostic_client_metrics'] = summary.pop('metrics')
        summary.update(finished_at=utc_now(), observed_requests=sum(len(t['records']) for t in trials),
                       performance_result=successful and not diagnostic)
        manifest['gpu_inventory'] = observer.inventory if observer is not None else []
        if measured is not None and not sweeping:
            manifest['replay_start_utc'] = measured['replay_start_utc']
        try:
            if sweeping:
                manifest['shared_artifacts'] = {
                    path.relative_to(output).as_posix(): dict(sha256=sha256(path), size_bytes=path.stat().st_size)
                    for path in [output/'server_log.txt', *sorted((output/'logs').glob('*'))] if path.is_file()}
                for trial in trials:
                    child, child_manifest, child_output = trial['summary'], trial['manifest'], trial['output']
                    child.update(cleanup_confirmed=summary['cleanup_confirmed'], finished_at=summary['finished_at'],
                        observed_requests=len(trial['records']),
                        performance_result=summary['performance_result'] and child['status'] == 'completed',
                        batch_status=summary['status'], batch_errors=list(summary['errors']))
                    if child['status'] == 'planned':
                        child.update(status='not_run', validation_status='not_run')
                    child['phase'] = 'finished'
                    for key in ('server_process_group', 'gpu_preflight', 'gpu_inventory'):
                        if key in manifest:
                            child_manifest[key] = manifest[key]
                    if trial['measured'] is not None:
                        child_manifest['replay_start_utc'] = trial['measured']['replay_start_utc']
                    child_manifest['gpu_sample_range'] = [trial['gpu_start'], trial['gpu_end']]
                    atomic_write(child_output / 'request_records.jsonl',
                                 sorted(trial['records'], key=lambda r: r['trace_req_id']), jsonl=True)
                    atomic_write(child_output / 'server_receipts.json', trial['receipts'])
                    atomic_write(child_output / 'gpu_observations.json',
                        observer.samples[trial['gpu_start']:trial['gpu_end']] if observer is not None else [])
                    atomic_write(child_output / 'manifest.json', child_manifest)
                    atomic_write(child_output / 'summary.json', child)
                summary['trials'] = [dict(run_id=t['manifest']['run_id'], w2=t['config'].routing_w2,
                    status=t['summary']['status'], performance_result=t['summary']['performance_result'],
                    metrics=t['summary'].get('metrics', {}),
                    relative_path=t['output'].relative_to(output).as_posix()) for t in trials]
            else:
                atomic_write(output / 'request_records.jsonl', sorted(records, key=lambda r: r['trace_req_id']), jsonl=True)
                atomic_write(output / 'server_receipts.json', receipts)
            if shadow is not None:
                manifest['shadow_artifacts'] = {name: dict(sha256=sha256(output / name),
                    size_bytes=(output / name).stat().st_size)
                    for name in ('routing_shadow.jsonl', 'routing_shadow_summary.json')
                    if (output / name).is_file()}
            if batch_diagnostics is not None:
                manifest['batch_artifacts'] = {path.relative_to(output).as_posix():
                    dict(sha256=sha256(path), size_bytes=path.stat().st_size)
                    for path in [output/'batch_diagnostics_summary.json', *sorted((output/'prefill_batches').glob('worker_*.jsonl'))]
                    if path.is_file()}
            if batch_forecast is not None:
                manifest['forecast_artifacts'] = {name:dict(sha256=sha256(output/name),size_bytes=(output/name).stat().st_size)
                    for name in ('batch_forecast.jsonl','batch_forecast_summary.json','batch_forecast_comparisons.jsonl')
                    if (output/name).is_file()}
            if resource_shadow is not None:
                manifest['resource_artifacts'] = {path.relative_to(output).as_posix():
                    dict(sha256=sha256(path), size_bytes=path.stat().st_size)
                    for path in [output/'resource_shadow.jsonl', output/'resource_shadow_summary.json',
                        output/'resource_shadow_outcomes.jsonl', *sorted((output/'admissions').glob('worker_*.jsonl'))]
                    if path.is_file()}
            atomic_write(output / 'gpu_observations.json', observer.samples if observer is not None else [])
            atomic_write(output / 'manifest.json', manifest)
            summary['phase'] = 'finished'
            atomic_write(output / 'summary.json', summary)
        except Exception as error:
            summary.update(status='failed', performance_result=False)
            if diagnostic:
                summary['diagnostic_result'] = False
            summary['errors'].append(f'Persistence failed: {type(error).__name__}: {error}')
            try:
                atomic_write(output / 'summary.json', summary)
            except Exception:
                pass
    print('Run: ' + run_id + '\nResults: ' + str(output), flush=True)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    completed = (summary['performance_result'] or summary.get('diagnostic_result')
                 or (summary['status'] == 'degraded' and summary['cleanup_confirmed']))
    exit_code = 0 if completed else (128 + signal_number if signal_number else 1)
    return summary, exit_code
