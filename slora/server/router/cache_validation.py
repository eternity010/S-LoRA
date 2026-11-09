"""Private, opt-in commands for drained cache-residency GPU validation."""

import json
import os
from uuid import UUID


async def observe_cache(worker):
    # Observe independently: refreshing Worker metadata here would mask the bug.
    async with worker._get_adapter_memory_lock():
        backend = await worker.model_rpc.check_lora_memory()
        state = worker._get_state_for_reporter()
        return dict(backend=backend,
                    resident_adapter_cells=worker.resident_adapter_cells,
                    worker_cache=sorted(worker.adapter_cache),
                    reported_cache=sorted(state['cached_adapters']),
                    cache_state_valid=state['cache_state_valid'],
                    queue_length=state['queue_length'])


async def process_cache_command(worker):
    recorder = getattr(worker, '_validation_log', None)
    if os.environ.get('SLORA_CACHE_VALIDATION') != '1' or recorder is None:
        return False
    directory = recorder.path.parent
    command_path = directory / f'cache_command_{worker.worker_id}.json'
    if not command_path.exists():
        return False
    result = dict(id=None, success=False, worker_id=worker.worker_id)
    try:
        command = json.loads(command_path.read_text())
        command_path.unlink()
        result['id'] = command['id']
        UUID(command['id'])
        seen = getattr(worker, '_cache_validation_seen', set())
        if command['id'] in seen:
            raise ValueError('Duplicate cache command; mutation will not be replayed')
        seen.add(command['id'])
        worker._cache_validation_seen = seen
        if len(seen) > 256:
            raise ValueError('Cache validation command limit exceeded')
        operation = command['operation']
        result['operation'] = operation
        if operation not in ('snapshot', 'reset', 'preload', 'load'):
            raise ValueError('Unknown cache validation operation')
        if (not worker._uses_verified_cache_snapshot()
                or getattr(getattr(worker, 'args', None), 'no_lora', False)):
            raise ValueError('Cache validation requires pooled, non-BMM LoRA')
        if (worker.current_batch or worker.prefilling_batch
                or worker.req_queue.waiting_req_list):
            raise ValueError('Worker is busy; cache command was not executed')
        adapter = command.get('adapter')
        if operation in ('preload', 'load') and (
                not isinstance(adapter, str) or adapter not in worker.lora_ranks):
            raise ValueError('Adapter is not registered')
        result['before'] = await observe_cache(worker)
        if operation == 'reset':
            response = await worker.reset_adapter_cache()
        elif operation == 'preload':
            response = await worker.handle_preload_adapter(adapter, protection_sec=0)
        elif operation == 'load':
            async with worker._get_adapter_memory_lock():
                response = dict(success=await worker._load_adapters({adapter}) is True)
        else:
            response = dict(success=True)
        result['after'] = await observe_cache(worker)
        result['operation_result'] = response
        if not response.get('success'):
            raise RuntimeError(f'Production cache operation failed: {response}')
        if worker.state_reporter is None or not await worker.state_reporter.report_now():
            raise RuntimeError('Cache observation could not be reported')
        result['report_seq'] = worker.state_reporter._report_sequence
        result['success'] = True
    except Exception as error:
        result['error'] = str(error)
        command_path.unlink(missing_ok=True)
    worker._write_validation_event('cache_probe', **result)
    target = directory / f'cache_result_{worker.worker_id}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result))
    temporary.replace(target)
    return True
