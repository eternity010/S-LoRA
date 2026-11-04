import asyncio
import contextlib
import json
from unittest.mock import Mock

import pytest
import pytest_asyncio

from slora.server import api_server
from slora.server.httpserver.manager import HttpServerManager
from slora.server.io_struct import BatchAbortReq, BatchStrOut
from slora.server.sampling_params import SamplingParams


class Receiver:
    def __init__(self):
        self.messages = asyncio.Queue()

    async def recv_pyobj(self):
        return await self.messages.get()


@pytest_asyncio.fixture
async def manager():
    result = HttpServerManager.__new__(HttpServerManager)
    result.tokenizer = Mock()
    result.tokenizer.encode.return_value = [1, 10, 20]
    result.total_token_num = 4096
    result.max_req_input_len = 1024
    result.max_req_total_len = 2048
    result.send_to_router = Mock()
    result.recv_from_detokenization = Receiver()
    result.req_id_to_out_inf = {}
    return result


async def collect(manager, request_id):
    return [item async for item in manager.generate(
        'adapter', 'prompt', SamplingParams(max_new_tokens=16, ignore_eos=True), request_id)]


async def registered(manager, *request_ids):
    for _ in range(30):
        if all(request_id in manager.req_id_to_out_inf for request_id in request_ids):
            return
        await asyncio.sleep(0)
    raise AssertionError('request did not register')


def token_batch(*request_ids, empty_token=False):
    batch = BatchStrOut()
    for index in range(16):
        for request_id in request_ids:
            text = '' if empty_token and index == 3 else f'{index} '
            batch.reqs_infs.append((request_id, text, {'id': index}, index == 15, False))
    return batch


async def stop(task):
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize('separate_batches', [False, True])
async def test_burst_keeps_all_token_chunks_and_metadata(manager, separate_batches):
    receiver = asyncio.create_task(manager.handle_loop())
    consumer = asyncio.create_task(collect(manager, 'request'))
    try:
        await registered(manager, 'request')
        batch = token_batch('request')
        if separate_batches:
            for item in batch.reqs_infs:
                single = BatchStrOut()
                single.reqs_infs.append(item)
                manager.recv_from_detokenization.messages.put_nowait(single)
        else:
            manager.recv_from_detokenization.messages.put_nowait(batch)
        chunks = await asyncio.wait_for(consumer, 1)
        assert len(chunks) == 16
        assert ''.join(text for text, _, _ in chunks) == ''.join(f'{i} ' for i in range(16))
        assert [metadata['id'] for _, metadata, _ in chunks] == list(range(16))
        assert all(metadata['prompt_tokens'] == 3 for _, metadata, _ in chunks)
        assert [finished for _, _, finished in chunks] == [False] * 15 + [True]
        assert not manager.req_id_to_out_inf
    finally:
        await stop(consumer)
        await stop(receiver)


@pytest.mark.asyncio
async def test_interleaved_requests_have_independent_buffers(manager):
    receiver = asyncio.create_task(manager.handle_loop())
    consumers = [asyncio.create_task(collect(manager, name)) for name in ['a', 'b']]
    try:
        await registered(manager, 'a', 'b')
        manager.recv_from_detokenization.messages.put_nowait(token_batch('a', 'b'))
        for chunks in await asyncio.wait_for(asyncio.gather(*consumers), 1):
            assert [metadata['id'] for _, metadata, _ in chunks] == list(range(16))
        assert not manager.req_id_to_out_inf
    finally:
        for task in consumers:
            await stop(task)
        await stop(receiver)


@pytest.mark.asyncio
async def test_empty_text_token_is_not_dropped(manager):
    receiver = asyncio.create_task(manager.handle_loop())
    consumer = asyncio.create_task(collect(manager, 'request'))
    try:
        await registered(manager, 'request')
        manager.recv_from_detokenization.messages.put_nowait(token_batch('request', empty_token=True))
        chunks = await asyncio.wait_for(consumer, 1)
        assert len(chunks) == 16
        assert chunks[3][0] == ''
        assert chunks[3][1]['id'] == 3
    finally:
        await stop(consumer)
        await stop(receiver)


@pytest.mark.asyncio
async def test_abort_wakes_waiting_consumer(manager):
    consumer = asyncio.create_task(collect(manager, 'request'))
    try:
        await registered(manager, 'request')
        await manager.abort('request')
        assert await asyncio.wait_for(consumer, 1) == [('', {}, -1)]
        assert not manager.req_id_to_out_inf
        assert manager.send_to_router.send_pyobj.call_count == 2
    finally:
        await stop(consumer)


@pytest.mark.asyncio
@pytest.mark.parametrize('batch_abort', [False, True])
async def test_backend_abort_does_not_affect_other_requests(manager, batch_abort):
    receiver = asyncio.create_task(manager.handle_loop())
    consumers = [asyncio.create_task(collect(manager, name)) for name in ['a', 'b']]
    try:
        await registered(manager, 'a', 'b')
        if batch_abort:
            message = BatchAbortReq(['a'])
        else:
            message = BatchStrOut()
            message.reqs_infs.append(('a', '', {}, True, True))
        manager.recv_from_detokenization.messages.put_nowait(message)
        manager.recv_from_detokenization.messages.put_nowait(token_batch('b'))
        aborted, completed = await asyncio.wait_for(asyncio.gather(*consumers), 1)
        assert aborted == [('', {}, -1)]
        assert len(completed) == 16
        assert not manager.req_id_to_out_inf
    finally:
        for task in consumers:
            await stop(task)
        await stop(receiver)


@pytest.mark.asyncio
async def test_cancelled_consumer_is_removed(manager):
    consumer = asyncio.create_task(collect(manager, 'request'))
    await registered(manager, 'request')
    await stop(consumer)
    assert not manager.req_id_to_out_inf


@pytest.mark.asyncio
async def test_failed_submission_does_not_leak_request_buffer(manager):
    manager.send_to_router.send_pyobj.side_effect = RuntimeError('send failed')
    with pytest.raises(RuntimeError, match='send failed'):
        await collect(manager, 'request')
    assert not manager.req_id_to_out_inf


@pytest.mark.asyncio
async def test_late_tokens_after_completion_are_ignored(manager):
    receiver = asyncio.create_task(manager.handle_loop())
    consumer = asyncio.create_task(collect(manager, 'request'))
    try:
        await registered(manager, 'request')
        manager.recv_from_detokenization.messages.put_nowait(token_batch('request'))
        assert len(await asyncio.wait_for(consumer, 1)) == 16
        manager.recv_from_detokenization.messages.put_nowait(token_batch('request'))
        await asyncio.sleep(0)
        assert not manager.req_id_to_out_inf
        assert not receiver.done()
    finally:
        await stop(consumer)
        await stop(receiver)


class Request:
    async def json(self):
        return {'inputs': 'prompt', 'lora_dir': 'adapter', 'req_id': 'request',
                'parameters': {'max_new_tokens': 16, 'ignore_eos': True, 'return_details': True}}

    async def is_disconnected(self):
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize('streaming', [False, True])
async def test_api_keeps_all_16_tokens_in_a_burst(manager, monkeypatch, streaming):
    monkeypatch.setattr(api_server, 'httpserver_manager', manager, raising=False)
    monkeypatch.setattr(api_server, 'isFirst', False)
    receiver = asyncio.create_task(manager.handle_loop())

    async def call_api():
        if not streaming:
            response = await api_server.generate(Request())
            return json.loads(response.body)
        response = await api_server.generate_stream(Request())
        return [json.loads(chunk.decode().removeprefix('data:'))
                async for chunk in response.body_iterator]

    consumer = asyncio.create_task(call_api())
    try:
        await registered(manager, 'request')
        manager.recv_from_detokenization.messages.put_nowait(token_batch('request', empty_token=True))
        result = await asyncio.wait_for(consumer, 1)
        if streaming:
            assert len(result) == 16
            assert [item['token']['id'] for item in result] == list(range(16))
            assert result[-1]['finished'] is True
        else:
            assert result['count_output_tokens'] == 16
            assert len(result['tokens']) == 16
            assert [item['id'] for item in result['tokens']] == list(range(16))
            assert result['generated_text'] == [''.join('' if i == 3 else f'{i} ' for i in range(16))]
    finally:
        await stop(consumer)
        await stop(receiver)
