import zmq
import zmq.asyncio
import asyncio
import uvloop
from typing import Union

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
from ..tokenizer import get_tokenizer
from ..io_struct import BatchStrOut, AbortReq, BatchAbortReq


class HttpServerManager:
    def __init__(
        self,
        model_weightdir,
        tokenizor_mode,
        router_port,
        httpserver_port,
        total_token_num,
        max_req_input_len,
        max_req_total_len,
        trust_remote_code,
        dummy=False,
    ):
        context = zmq.asyncio.Context(2)
        self.send_to_router = context.socket(zmq.PUSH)
        # 设置 SNDHWM 为 0 表示无限制，防止消息丢失
        self.send_to_router.setsockopt(zmq.SNDHWM, 0)
        self.send_to_router.connect(f"tcp://127.0.0.1:{router_port}")

        self.recv_from_detokenization = context.socket(zmq.PULL)
        self.recv_from_detokenization.bind(f"tcp://127.0.0.1:{httpserver_port}")

        try: 
            self.tokenizer = get_tokenizer(model_weightdir, tokenizor_mode, trust_remote_code=trust_remote_code) 
        except:
            if dummy:
                self.tokenizer = get_tokenizer("huggyllama/llama-7b", tokenizor_mode) 

        self.req_id_to_out_inf = {}  # request_id -> asyncio.Queue of token chunks

        self.total_token_num = total_token_num
        self.max_req_input_len = max_req_input_len
        self.max_req_total_len = max_req_total_len

    async def generate(self, adapter_dir, prompt, sampling_params, request_id):

        prompt_ids = self.tokenizer.encode(prompt)
        prompt_tokens = len(prompt_ids)
        if prompt_tokens > self.max_req_input_len:
            raise ValueError(
                f"the input prompt token len {prompt_tokens} is too long > {self.max_req_input_len}"
            )
        req_total_len = prompt_tokens + sampling_params.max_new_tokens
        if req_total_len > self.max_req_total_len:
            raise ValueError(
                f"the req token total len (input len + output len) is too long > max_req_total_len:{self.max_req_total_len}"
            )
        if req_total_len + 1 > self.total_token_num:
            raise ValueError(
                f"the req token total len + 1 (input len + output len + 1) is too long > max_total_token_num:{self.total_token_num}"
            )
        
        sampling_params.stop_sentences_to_token_ids(self.tokenizer)

        # Keep every token: Event wakeups can coalesce before HTTP drains them.
        outputs = asyncio.Queue()
        self.req_id_to_out_inf[request_id] = outputs
        try:
            self.send_to_router.send_pyobj((adapter_dir, prompt_ids, sampling_params, request_id))
            timeout_count = 0
            while True:
                try:
                    out_str, metadata, finished = await asyncio.wait_for(outputs.get(), timeout=5)
                    timeout_count = 0
                except asyncio.TimeoutError:
                    timeout_count += 1
                    if timeout_count % 12 == 0:
                        print(f"[HttpServerManager] Request {request_id[:8]}... waiting (no response for {timeout_count * 5}s)")
                    continue
                if request_id not in self.req_id_to_out_inf:
                    yield "", {}, -1
                    break
                if len(metadata) != 0 or finished:
                    metadata = dict(metadata)
                    if metadata:
                        metadata["prompt_tokens"] = prompt_tokens
                    yield out_str, metadata, finished
                if finished:
                    break
        finally:
            if self.req_id_to_out_inf.get(request_id) is outputs:
                del self.req_id_to_out_inf[request_id]
        return

    async def abort(self, request_id):
        abort_req = AbortReq(req_id=request_id)
        self.send_to_router.send_pyobj(abort_req)
        self._abort_request_locally(request_id)
        return

    def _abort_request_locally(self, request_id):
        outputs = self.req_id_to_out_inf.pop(request_id, None)
        if outputs is not None:
            outputs.put_nowait(("", {}, -1))

    async def handle_loop(self):
        while True:
            recv_ans:Union(BatchStrOut, BatchAbortReq) = await self.recv_from_detokenization.recv_pyobj()
            assert isinstance(recv_ans, (BatchStrOut, BatchAbortReq)), f"error recv type {type(recv_ans)}"
            if isinstance(recv_ans, BatchStrOut):
                for req_id, text, metadata, finished, abort in recv_ans.reqs_infs:
                    try:
                        if not abort:
                            outputs = self.req_id_to_out_inf.get(req_id)
                            if outputs is None:
                                continue
                            outputs.put_nowait((text, metadata, finished))
                        else:
                            self._abort_request_locally(req_id)
                    except:
                        pass
            elif isinstance(recv_ans, BatchAbortReq):
                for req_id in recv_ans.reqs:
                    self._abort_request_locally(req_id)

        return
