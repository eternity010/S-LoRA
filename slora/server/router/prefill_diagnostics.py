"""Default-off metadata for real prefill batches; no CUDA events or extra barriers."""

import json
import logging
import math
import os
from pathlib import Path
import time

from .rwpt import rank_weighted_prompt_tokens


PROTOCOL = 'prefill-batch-diagnostics-v1'
ENVIRONMENT = 'SLORA_PREFILL_BATCH_DIAGNOSTICS'
logger = logging.getLogger(__name__)


def capture_batch(server, batch_id, beta):
    batch = server.cache[batch_id]
    lengths = list(batch.input_lengths)
    if len(lengths) != len(batch.requests) or len(batch.adapter_dirs) != len(lengths) or not lengths:
        raise ValueError('Prefill batch membership differs')
    requests = []
    for request, adapter, length in zip(batch.requests, batch.adapter_dirs, lengths):
        rank = server.adapters[server.adapter_id[adapter]].r
        if type(length) is not int or length <= 0 or type(rank) is not int or rank <= 0:
            raise ValueError('Invalid prefill length/rank')
        requests.append(dict(request_id=request['request_id'], adapter_dir=adapter,
                             input_len=length, rank=rank))
    total, maximum = sum(lengths), max(lengths)
    if batch.nopad_total_token_num != total or batch.nopad_max_len_in_batch != maximum:
        raise ValueError('Prefill batch dimensions differ from engine input')
    max_rank = max(r['rank'] for r in requests)
    return dict(batch_id=str(batch_id), requests=requests, batch_size=len(requests),
        total_prompt_tokens=total, max_input_len=maximum, min_input_len=min(lengths), max_rank=max_rank,
        distinct_adapters=len(set(batch.adapter_dirs)),
        rwpt=sum(rank_weighted_prompt_tokens(r['input_len'], r['rank'], beta) for r in requests),
        branch_from_dimensions=('triton_prefill' if len(requests) >= 2 and maximum >= 200
                                and max_rank >= 64 else 'bgmv'))


class PrefillBatchLog:
    def __init__(self, options, server, worker_id, gpu_id, beta):
        settings = options['settings']
        if (settings.get('protocol') != PROTOCOL or settings.get('beta') != beta
                or not math.isfinite(beta) or beta < 0 or server.world_size != 1
                or settings.get('timing') != 'model_rpc_prefill_wall'
                or settings.get('scope') != 'all_prefill_batches'):
            raise ValueError('Unsupported prefill diagnostic settings/backend')
        params = server.input_params
        if (not params.swap or params.scheduler == 'peft' or any(getattr(params, key) for key in
                ('no_lora', 'no_kernel', 'no_lora_compute', 'bmm', 'no_mem_pool'))):
            raise ValueError('Prefill diagnostics require the normal pooled LoRA engine')
        self.worker_id, self.beta, self.sequence, self.errors = worker_id, beta, 0, 0
        self.path = Path(options['directory']) / f'worker_{worker_id}.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = dict(event='header', sequence=0, protocol=PROTOCOL, worker_id=worker_id,
            gpu_id=gpu_id, pid=os.getpid(), run_id=options['run_id'], settings=settings,
            backend=dict(world_size=server.world_size, batch_max_tokens=params.batch_max_tokens,
                         num_token=params.max_total_token_num, max_req_total_len=params.max_req_total_len))
        with self.path.open('x') as handle:
            handle.write(json.dumps(header, allow_nan=False) + '\n')

    @classmethod
    def from_environment(cls, server, worker_id, gpu_id, beta):
        value = os.environ.get(ENVIRONMENT)
        return cls(json.loads(value), server, worker_id, gpu_id, beta) if value else None

    def failed(self):
        self.errors += 1
        if self.errors <= 3:
            logger.exception('Prefill diagnostic record failed; coverage validation will reject this run')

    def forward(self, server, batch_id):
        try:
            record = capture_batch(server, batch_id, self.beta)
        except Exception:
            self.failed()
            return server.forward(batch_id, is_prefill=True)
        started = time.perf_counter()
        # Always execute exactly once. Real inference errors retain their existing handling.
        outputs = server.forward(batch_id, is_prefill=True)
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            if set(outputs) != {r['request_id'] for r in record['requests']}:
                raise ValueError('Prefill outputs do not cover this batch')
            self.sequence += 1
            record.update(event='prefill', sequence=self.sequence, worker_id=self.worker_id,
                          model_rpc_prefill_wall_ms=elapsed_ms, timestamp=time.time())
            with self.path.open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False) + '\n')
        except Exception:
            self.failed()
        return outputs
