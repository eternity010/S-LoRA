"""Owned subprocess for the fixed-batch diagnostic; no HTTP server or router."""

import argparse
import json
import math
from pathlib import Path
import signal
import time
from uuid import uuid4

from .mixed_prefill import schedule, validate_plan
from ..workload_v2.performance_replay import require
from ..workload_v2.performance_run import atomic_write


def install_engine_timer(module, torch, observations):
    original = module.LoraUnorderedBatchInfer

    class TimedEngine(original):
        def __init__(self, model, adapters, **kwargs):
            self.diagnostic_ranks = [adapter.r for adapter in adapters]
            super().__init__(model, adapters, **kwargs)

        def forward(self, **kwargs):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            # Drain setup work before recording the engine-only interval.
            torch.cuda.synchronize()
            wall = time.perf_counter()
            start.record()
            logits = super().forward(**kwargs)
            end.record()
            end.synchronize()
            wall_ms = (time.perf_counter() - wall) * 1000
            require(bool(torch.isfinite(logits).all().item()), 'Nonfinite engine logits')
            observations.append(dict(engine_cuda_ms=float(start.elapsed_time(end)), engine_wall_ms=wall_ms,
                rank_order=self.diagnostic_ranks, batch_size=kwargs['batch_size'],
                total_tokens=kwargs['total_token_num'], runtime_max_rank=self.max_lora_dim,
                runtime_max_input_len=self.max_b_seq_len,
                branch_from_runtime_dimensions=('triton_prefill' if self.max_b_seq_len >= 200
                    and self.max_lora_dim >= 64 and kwargs['batch_size'] >= 2 else 'bgmv')))
            return logits

    module.LoraUnorderedBatchInfer = TimedEngine
    return original


def check_residency(server, plan):
    memory = server.exposed_check_lora_memory()
    require(memory is not None and memory.get('adapter_cells_by_dir') == plan['resident_cells'],
            'All six warmed adapters must remain resident')
    return dict(memory['adapter_cells_by_dir'])


def measure_one(server, torch, observations, plan, case, order, phase, repetition):
    from slora.server.io_struct import Req
    from slora.server.sampling_params import SamplingParams

    batch_id = 'fixed-prefill-' + uuid4().hex
    requests = [Req(case['adapter_dirs'][i], batch_id + f'-{j}',
        list(plan['prompts'][str(case['input_len'])]),
        SamplingParams(do_sample=False, ignore_eos=True, max_new_tokens=1)).to_rpc_obj()
        for j, i in enumerate(order)]
    resident_before = check_residency(server, plan)
    free_before = int(server.model.mem_manager.can_use_mem_size)
    created = False
    try:
        started = time.perf_counter()
        server.exposed_add_batch(batch_id, requests, 'fp16')
        created = True
        torch.cuda.synchronize()
        init_ms = (time.perf_counter() - started) * 1000
        batch = server.cache[batch_id]
        input_lengths = list(batch.input_lengths)
        adapter_order = list(batch.adapter_dirs)
        require(input_lengths == [case['input_len']] * case['batch_size']
                and adapter_order == [case['adapter_dirs'][i] for i in order]
                and batch.nopad_total_token_num == case['raw_tokens'], 'Engine batch shape differs from plan')
        observations.clear()
        started = time.perf_counter()
        outputs = server.exposed_prefill_batch(batch_id)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - started) * 1000
        require(len(observations) == 1, 'Expected exactly one LoRA engine forward')
        timing = observations[0]
        require(timing['rank_order'] == [case['ranks'][i] for i in order], 'Loaded adapter ranks differ')
        require(set(outputs) == {r['request_id'] for r in requests}, 'Incomplete first-token generation')
        tokens = [dict(id=outputs[r['request_id']][0], logprob=outputs[r['request_id']][1]['logprob']) for r in requests]
        require(all(type(t['id']) is int and 0 <= t['id'] < 32000 and math.isfinite(t['logprob']) for t in tokens),
                'Invalid generated token/logprob')
    finally:
        started = time.perf_counter()
        if created and batch_id in server.cache:
            server.exposed_remove_batch(batch_id)
        torch.cuda.synchronize()
        cleanup_ms = (time.perf_counter() - started) * 1000
    resident_after = check_residency(server, plan)
    free_after = int(server.model.mem_manager.can_use_mem_size)
    require(free_after == free_before == plan['num_token'] - sum(plan['resident_cells'].values()),
            'KV cells leaked between independent batches')
    return dict(timing, case_id=case['case_id'], phase=phase, repetition=repetition,
        input_lengths=input_lengths, adapter_order=adapter_order, request_ids=[r['request_id'] for r in requests],
        init_batch_wall_ms=init_ms, prefill_wall_ms=prefill_ms, cleanup_wall_ms=cleanup_ms,
        resident_before=resident_before, resident_after=resident_after,
        free_cells_before=free_before, free_cells_after=free_after, output_tokens=tokens)


def execute(plan, output):
    import torch
    from slora.common.configs.config import setting
    from slora.server.input_params import InputParams
    from slora.server.router.model_infer import model_rpc

    validate_plan(plan)
    require(torch.cuda.device_count() == 1, 'Worker must see only the selected GPU')
    torch.cuda.set_device(0)
    setting['max_req_total_len'] = plan['max_req_total_len']
    params = InputParams(max_req_total_len=2048, max_total_token_num=plan['num_token'], pool_size_lora=0,
        batch_max_tokens=plan['batch_max_tokens'], running_max_req_size=128, swap=True, prefetch=False,
        prefetch_size=0, scheduler='slora', profile=False, batch_num_adapters=None, enable_abort=False,
        dummy=False, no_lora_compute=False, no_lora_swap=False, no_kernel=False, no_mem_pool=False,
        bmm=False, no_lora=False, fair_weights=None, evict_interval_threshold=.9, evict_interval_ratio=.5,
        evict_idle_threshold=.8, evict_idle_ratio=.7, max_lora_ratio=.2)
    server = model_rpc.ModelRpcServer()
    aliases = [alias for group in plan['aliases'].values() for alias in group]
    initialization = server.exposed_init_model(0, 1, plan['model'], aliases, plan['num_token'], 'HF', [], params, None)
    actual = {alias: server.adapters[server.adapter_id[alias]].r * 4 for alias in aliases}
    require(actual == plan['resident_cells'], 'Registered native ranks differ from prepared assets')
    server.exposed_load_adapters(aliases)
    torch.cuda.synchronize()
    check_residency(server, plan)
    observations = []
    original = install_engine_timer(model_rpc, torch, observations)
    receipt = dict(status='ready', gpu_name=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)), input_params=vars(params),
        initialization=initialization, registered_adapter_cells=actual, fingerprint=plan['fingerprint'])
    atomic_write(output / 'worker_status.json', receipt)
    count = 0
    try:
        with (output / 'measurements.jsonl').open('x') as handle:
            for phase, repetition, case, order in schedule(plan):
                row = measure_one(server, torch, observations, plan, case, order, phase, repetition)
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                count += 1
                if count % len(plan['cases']) == 0:
                    print(f'{phase} block {repetition + 1}: {count} total batches recorded', flush=True)
        require(not server.cache, 'A batch remains active at completion')
        validate_plan(plan)
        atomic_write(output / 'worker_status.json', dict(receipt, status='completed', batches=count))
        # Keep the CUDA context alive until the parent makes its final ownership observation.
        deadline = time.monotonic() + 120
        while not (output / 'release.json').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Parent did not acknowledge final GPU observation')
            time.sleep(.1)
    finally:
        model_rpc.LoraUnorderedBatchInfer = original


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    try:
        execute(plan, output)
    except (Exception, KeyboardInterrupt) as error:
        atomic_write(output / 'worker_status.json', dict(status='failed', error=f'{type(error).__name__}: {error}'))
        raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
