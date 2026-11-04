from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from slora.server.io_struct import Batch, Req
from slora.server.router.gpu_worker import GPUWorker
from slora.server.router.response_merger import ResponseMerger
from slora.server.sampling_params import SamplingParams


def make_worker(lengths):
    requests = [Req('adapter', f'request-{i}', [1, 10, 20],
                    SamplingParams(max_new_tokens=length, ignore_eos=True, stop_sequences=[]))
                for i, length in enumerate(lengths)]
    batch = Batch('batch', requests)
    worker = GPUWorker.__new__(GPUWorker)
    worker.worker_id = 0
    worker.args = SimpleNamespace(eos_id=2)
    worker.current_batch = None
    worker.prefilling_batch = batch
    worker._cooperative_checkpoint = AsyncMock()
    worker._write_validation_state = Mock()
    worker._make_error_responses = Mock(side_effect=AssertionError('unexpected inference failure'))
    prepared = False

    async def prepare():
        nonlocal prepared
        if prepared:
            return None, None
        prepared = True
        return batch, None

    def next_tokens(active):
        return {req.request_id: (100 + len(req.output_ids),
                                {'id': 100 + len(req.output_ids), 'logprob': -0.1})
                for req in active.reqs}

    async def prefill(batch_id):
        assert batch_id == batch.batch_id
        return next_tokens(batch)

    async def decode(active):
        return next_tokens(active)

    async def finish(active, has_finished):
        if has_finished:
            active.filter_finished()
            if active.is_clear() and worker.current_batch is active:
                worker.current_batch = None

    worker._prepare_new_batch = prepare
    worker.model_rpc = SimpleNamespace(prefill_batch=AsyncMock(side_effect=prefill))
    worker._infer_batch = AsyncMock(side_effect=decode)
    worker._handle_finish_req = finish
    return worker, requests


@pytest.mark.asyncio
@pytest.mark.parametrize('lengths', [[1], [2], [16], [1, 3, 16]])
async def test_prefill_and_decode_deliver_every_token_once(lengths):
    worker, requests = make_worker(lengths)
    responses = []
    for _ in range(max(lengths) + 1):
        responses.extend(await worker._process_requests())
        if worker.current_batch is None:
            break
    else:
        raise AssertionError('worker did not drain')

    by_request = defaultdict(list)
    for response in responses:
        by_request[response['request_id']].append(response)

    merger = ResponseMerger.__new__(ResponseMerger)
    for req, length in zip(requests, lengths):
        delivered = by_request[req.request_id]
        assert len(delivered) == length
        assert [response['metadata']['completion_tokens'] for response in delivered] == list(range(1, length + 1))
        assert [response['output_ids'][-1] for response in delivered] == req.output_ids
        assert [response['finished'] for response in delivered] == [False] * (length - 1) + [True]
        detoken_tokens = [item for response in delivered
                          for item in merger._convert_to_detoken_format(response).reqs_infs]
        assert [item[1] for item in detoken_tokens] == req.output_ids
        assert [item[2]['id'] for item in detoken_tokens] == req.output_ids


@pytest.mark.asyncio
async def test_first_response_is_the_prefill_token():
    worker, requests = make_worker([16])
    responses = await worker._process_requests()
    assert responses[0]['metadata']['completion_tokens'] == 1
    assert responses[0]['metadata']['gen_metadata']['id'] == 100
    assert responses[0]['output_ids'] == requests[0].prompt_ids + [100]
    assert responses[0]['finished'] is False
