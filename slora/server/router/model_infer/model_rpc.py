import asyncio
import json
import os
import numpy as np
import rpyc
import torch
import traceback
import time
from collections import defaultdict

from datetime import timedelta
from tqdm import tqdm
from typing import Dict, List, Tuple
from rpyc.utils.classic import obtain

from transformers.configuration_utils import PretrainedConfig
from slora.server.router.model_infer.infer_batch import InferBatch

from slora.common.configs.config import setting
from slora.models.llama.model import LlamaTpPartModel
from slora.models.llama2.model import Llama2TpPartModel
from slora.models.peft.lora_adapter import LoraTpPartAdapter
from slora.models.peft.lora_unordered_batch_infer import LoraUnorderedBatchInfer
from slora.models.peft.lora_single_batch_infer import LoraPEFTBatchInfer
from slora.models.bmm.lora_bmm_infer import LoraBmmInfer
from slora.server.router.model_infer.infer_adapter import InferAdapter
from slora.server.router.model_infer.naive_infer_adapter import NaiveInferAdapter
from slora.utils.infer_utils import set_random_seed
from slora.utils.infer_utils import calculate_time, mark_start, mark_end
from slora.utils.model_utils import get_model_config
from .post_process import sample


class ModelRpcServer(rpyc.Service):

    def exposed_init_model(self, rank_id, world_size, weight_dir, adapter_dirs,
                           max_total_token_num, load_way, mode, input_params,
			   prefetch_stream):
        import torch
        import torch.distributed as dist
        if world_size != 1:
            trans_list = [obtain(e) for e in (rank_id, world_size, weight_dir, adapter_dirs,
                                              max_total_token_num, load_way, mode)]
            rank_id, world_size, weight_dir, adapter_dirs, max_total_token_num, load_way, mode = trans_list

        self.tp_rank = rank_id
        self.world_size = world_size
        self.load_way = load_way
        self.mode = mode
        self.input_params = input_params
        self.prefetch_stream = prefetch_stream
        # Spawned workers do not inherit the API process's batch buffer size.
        setting['max_req_total_len'] = getattr(input_params, 'max_req_total_len', setting['max_req_total_len'])

        self.cache = {}

        # 数据并行模式（world_size=1）不需要 NCCL 分布式训练
        # 只有张量并行模式（world_size>1）才需要初始化 NCCL 进程组
        if world_size > 1:
            dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{setting["nccl_port"]}', rank=rank_id, world_size=world_size)
        torch.cuda.set_device(rank_id)

        model_cfg = get_model_config(weight_dir, dummy=input_params.dummy)

        base_load_start = time.perf_counter()
        try:
            self.model_type = model_cfg["model_type"]
            if self.model_type == "llama":
                if "num_key_value_heads" in model_cfg.keys():
                    self.model = Llama2TpPartModel(rank_id, world_size, weight_dir,
                                                    max_total_token_num,
                                                    mem_adapter_size=input_params.pool_size_lora,
                                                    load_way=load_way, mode=mode,
                                                    dummy=input_params.dummy)
                    
                else:
                    self.model = LlamaTpPartModel(rank_id, world_size, weight_dir,
                                                    max_total_token_num,
                                                    mem_adapter_size=input_params.pool_size_lora,
                                                    load_way=load_way, mode=mode,
                                                    dummy=input_params.dummy)
            else:
                raise Exception(f"can not support {self.model_type} now")
        except Exception as e:
            print("#" * 16)
            print("load model error:", str(e), e, type(e))
            raise e

        base_load_s = time.perf_counter() - base_load_start
        ''' init adapters '''
        # TODO support TP for adapters
        # print("adapter_dirs", adapter_dirs)
        self.adapters = []
        self.adapter_id = {}
        cpu_cache = None
        cache_requested = os.environ.get('SLORA_CPU_ADAPTER_CACHE') == '1'
        supported = (world_size == 1 and input_params.swap and not input_params.dummy
                     and not input_params.no_lora_swap and not input_params.no_mem_pool
                     and not input_params.bmm and not getattr(input_params, 'no_lora', False))
        if cache_requested and supported:
            from slora.models.peft.cpu_adapter_cache import CPUAdapterCache
            cpu_cache = CPUAdapterCache()
        elif cache_requested:
            print('[CPUAdapterCache] Unsupported execution mode; using original loader', flush=True)
        adapter_load_start = time.perf_counter()
        for adapter_dir in tqdm(adapter_dirs, desc="load adapters"):
            self.adapter_id[adapter_dir] = len(self.adapters)
            cache_kwargs = {'cpu_cache': cpu_cache} if cpu_cache is not None else {}
            self.adapters.append(LoraTpPartAdapter(rank_id, world_size, adapter_dir, model_cfg,
                                                   swap=input_params.swap, dummy=input_params.dummy,
                                                   no_lora_swap=input_params.no_lora_swap,
                                                   prefetch_stream=prefetch_stream, **cache_kwargs))
        adapter_load_s = time.perf_counter() - adapter_load_start
        print(f'[Startup] base_load_s={base_load_s:.3f}, adapter_load_s={adapter_load_s:.3f}', flush=True)
        self.adapter_id[None] = len(self.adapters)
        self.adapters.append(None)

        if input_params.no_mem_pool:
            head_num = self.model.config["num_attention_heads"]
            self.infer_adapter = NaiveInferAdapter.init(self.model.config["num_hidden_layers"],
                                                        head_num,
                                                        self.model.config["hidden_size"] // head_num)
        else:
            self.infer_adapter = InferAdapter.init(self.model.mem_manager,
                                                   prefetch_stream)
        ''' finish init adapters '''
        
        set_random_seed(2147483647)
        if cache_requested:
            report = cpu_cache.report() if cpu_cache is not None else dict(requested=True, supported=False)
            report.update(base_load_s=base_load_s, adapter_load_s=adapter_load_s,
                          registered_adapters=len(adapter_dirs))
            print('[CPUAdapterCache] ' + json.dumps(report, sort_keys=True), flush=True)
            return {'cpu_adapter_cache': report}
        return


    @torch.no_grad()
    def exposed_load_adapters(self, adapter_dirs, prefetch=False):
        if not self.input_params.bmm:
            adapters = []
            for adapter_dir in adapter_dirs:
                if adapter_dir is not None:
                    adapters.append(self.adapters[self.adapter_id[adapter_dir]])
            
            # 收集当前所有活跃批次使用的 adapters，作为保护列表
            # 这样在加载新 adapters 触发淘汰时，不会淘汰正在使用的 adapters
            active_adapters = set()
            for batch in self.cache.values():
                if hasattr(batch, 'adapter_dirs'):
                    active_adapters.update(batch.adapter_dirs)
            
            self.infer_adapter.load_adapters(
                adapters, 
                prefetch=prefetch,
                active_batch_adapters=active_adapters if not prefetch else None
            )
        else:
            for adapter_dir in adapter_dirs:
                if adapter_dir is not None:
                    self.adapters[self.adapter_id[adapter_dir]].load_to_gpu(prefetch=prefetch, bmm=True)
            print(f"load {len(adapter_dirs)} on gpu")
            # total_num = 0
            # for adapter in self.adapters:
            #     if adapter is not None:
            #         total_num += 1 if adapter.is_on_gpu() else 0
            # print(f"total {total_num} on gpu")


    @torch.no_grad()
    def exposed_offload_adapters(self, reserve_dirs=None, prefetch=False):
        if not self.input_params.bmm:
            self.infer_adapter.offload_adapters(reserve_dirs if reserve_dirs is not None else [])
        else:
            reserve_dirs = reserve_dirs if reserve_dirs is not None else []
            for adapter_dir, id in self.adapter_id.items():
                if adapter_dir is not None and adapter_dir not in reserve_dirs:
                    self.adapters[id].offload_from_gpu()

    def _sync_active_request_counts(self):
        """根据 self.cache 中真实在跑的批次精确同步 infer_adapter.current_request_count。"""
        infer_adapter = getattr(self, 'infer_adapter', None)
        input_params = getattr(self, 'input_params', None)
        if (
            infer_adapter is None
            or not hasattr(infer_adapter, 'sync_active_request_counts')
            or getattr(input_params, 'bmm', False)
            or getattr(input_params, 'no_mem_pool', False)
        ):
            return
        counts = {}
        for batch in getattr(self, 'cache', {}).values():
            for adapter_dir in getattr(batch, 'adapter_dirs', ()) or ():
                if adapter_dir is not None:
                    counts[adapter_dir] = counts.get(adapter_dir, 0) + 1
        infer_adapter.sync_active_request_counts(counts)

    @torch.no_grad()
    def exposed_update_adapter_stats(self, adapter_dirs):
        """
        更新适配器使用统计信息
        
        参数:
            adapter_dirs: 当前批次中使用的适配器目录列表
        """
        if self.world_size != 1:
            adapter_dirs = obtain(adapter_dirs)
        if not self.input_params.bmm and not self.input_params.no_mem_pool:
            self.infer_adapter.update_adapter_stats_batch(adapter_dirs)
            self._sync_active_request_counts()

    @torch.no_grad()
    def exposed_decrease_request_counts(self, adapter_dirs):
        """
        减少适配器的当前请求计数（请求完成时调用）
        
        参数:
            adapter_dirs: 完成请求使用的适配器目录列表
        """
        if self.world_size != 1:
            adapter_dirs = obtain(adapter_dirs)
        if not self.input_params.bmm and not self.input_params.no_mem_pool:
            # 统计每个适配器的请求数
            from collections import Counter
            adapter_counts = Counter(adapter_dirs)
            for adapter_dir, count in adapter_counts.items():
                self.infer_adapter.decrease_request_count(adapter_dir, count)

    @torch.no_grad()
    def exposed_check_lora_memory(self):
        """
        查询 LoRA 内存使用情况
        
        返回:
            内存使用情况字典，包含 total_cells, used_cells, usage_ratio 等信息
            如果未使用内存池，返回 None
        """
        if not self.input_params.bmm and not self.input_params.no_mem_pool:
            return self.infer_adapter.get_lora_memory_usage()
        return None

    @torch.no_grad()
    def exposed_trigger_threshold_eviction(self, preserve_dirs=None, threshold=0.9, evict_ratio=0.2, max_lora_ratio=None, pending_adapter_counts=None):
        """
        手动触发阈值淘汰
        
        参数:
            preserve_dirs: 需要保留的适配器目录列表
            threshold: 淘汰阈值（0-1），默认 0.9 (90%)
            evict_ratio: 淘汰比例（0-1），默认 0.2 (20%)
            max_lora_ratio: LoRA 最大占用比例（0-1），用于固定 LoRA 的空间上限
            pending_adapter_counts: 队列中等待各 adapter 的请求数 {adapter_dir: count}
        
        返回:
            淘汰结果字典，包含 evicted, evicted_count, cells_freed 等信息
            如果未使用内存池，返回 None
        """
        if self.world_size != 1:
            preserve_dirs = obtain(preserve_dirs) if preserve_dirs is not None else None
            pending_adapter_counts = obtain(pending_adapter_counts) if pending_adapter_counts is not None else None
        
        if not self.input_params.bmm and not self.input_params.no_mem_pool:
            preserve_set = set(preserve_dirs) if preserve_dirs else None
            
            # 更新队列等待请求数（用于评分）
            if pending_adapter_counts:
                self.infer_adapter.pending_adapter_counts = pending_adapter_counts
            else:
                self.infer_adapter.pending_adapter_counts = {}
            
            # 调试日志：打印 RPC 端接收到的保护列表
            if preserve_set:
                print(f"   [RPC] 接收到保护列表: {len(preserve_set)} 个适配器")
            
            return self.infer_adapter.check_and_evict_by_threshold(
                threshold=threshold,
                evict_ratio=evict_ratio,
                preserve_adapters=preserve_set,
                max_lora_ratio=max_lora_ratio
            )
        return None


    # @calculate_time(show=True, min_cost_ms=0.1)
    def exposed_add_batch(self, batch_id, reqs, dtype):
        if self.world_size != 1:
            batch_id, reqs, dtype = obtain(batch_id), obtain(reqs), obtain(dtype)
        import torch
        if dtype == "fp16":
            dtype = torch.float16
        else:
            assert False, "error dtype"
        batch_data = InferBatch.init_batch(batch_id, reqs, dtype, torch.cuda.current_device(), self.model.mem_manager, self.model.vocab_size)
        self.cache[batch_id] = batch_data
        self._sync_active_request_counts()
        return
    
    # @calculate_time(show=True, min_cost_ms=300)
    # @calculate_time(show=True, min_cost_ms=0)
    def exposed_prefill_batch(self, batch_id):
        recorder = getattr(self, '_prefill_batch_log', None)
        if recorder is not None:
            return recorder.forward(self, batch_id)
        return self.forward(batch_id, is_prefill=True)

    # @calculate_time(show=True, min_cost_ms=200)
    # @calculate_time(show=True, min_cost_ms=0)
    def exposed_decode_batch(self, batch_id):
        return self.forward(batch_id, is_prefill=False)

    # @calculate_time(show=True, min_cost_ms=0.1)
    def exposed_filter_batch(self, batch_id, req_id_list):
        if self.world_size != 1:
            batch_id, req_id_list = obtain(batch_id), obtain(req_id_list)
        # print("filter old size:", len(batch.reqs), "new size:", len(req_id_list))
        batch = self.cache.pop(batch_id)
        filter_batch = batch.filter(req_id_list)
        del batch
        self.cache[batch_id] = filter_batch
        self._sync_active_request_counts()
        return

    # @calculate_time(show=True, min_cost_ms=0.1)
    def exposed_merge_batch(self, batch_id1, batch_id2):
        batch1 = self.cache.pop(batch_id1)
        batch2 = self.cache.pop(batch_id2)
        m_batch = InferBatch.merge(batch1, batch2)
        del batch1
        del batch2
        self.cache[batch_id1] = m_batch
        self._sync_active_request_counts()
        return

    # @calculate_time(show=True, min_cost_ms=10)
    def exposed_remove_batch(self, batch_id):
        batch = self.cache.pop(batch_id)
        batch.free_self()
        del batch
        self._sync_active_request_counts()
        # torch.cuda.empty_cache()
        return
    
    def forward(self, batch_id, is_prefill):
        batch: InferBatch = self.cache.pop(batch_id)
        # print(batch.requests)
        # print([req["request_id"] for req in batch.requests])
        kwargs = {
            "batch_size": len(batch),
            "total_token_num": batch.nopad_total_token_num,
            "max_len_in_batch": batch.nopad_max_len_in_batch,
            "input_ids": batch.input_ids,
            "b_loc": batch.nopad_b_loc,
            "b_start_loc": batch.nopad_b_start_loc,
            "b_seq_len": batch.nopad_b_seq_len,
            "is_prefill": is_prefill
        }

        # assert False, f"{kwargs}"

        assert len(batch.adapter_dirs) == len(batch), "batch.adapter_dirs != batch"

        # always use lora batch infer
        if (self.input_params.no_lora or self.input_params.no_kernel or
            self.input_params.scheduler == "peft" or set(batch.adapter_dirs) == {None}):
            engine = self.model
        else:
            adapters = [self.adapters[self.adapter_id[adapter_dir]] for adapter_dir in batch.adapter_dirs]
            if self.input_params.no_lora_compute:
                engine = LoraUnorderedBatchInfer(self.model, adapters)
            elif self.input_params.bmm:
                torch.cuda.empty_cache()
                compressed_dirs = [batch.adapter_dirs[0]]
                adapter_sep = [0]
                cnt = 1
                for i in range(1, len(batch.adapter_dirs)):
                    if batch.adapter_dirs[i] == batch.adapter_dirs[i-1]:
                        cnt += 1
                    else:
                        compressed_dirs.append(batch.adapter_dirs[i])
                        adapter_sep.append(adapter_sep[-1] + cnt)
                        cnt = 1
                adapters = [self.adapters[self.adapter_id[adapter_dir]] for adapter_dir in compressed_dirs]
                engine = LoraBmmInfer(self.model, adapters, adapter_sep)
            else:
                engine = LoraUnorderedBatchInfer(self.model, adapters, infer_adapter=self.infer_adapter)
            kwargs["no_lora_compute"] = self.input_params.no_lora_compute
            # kwargs["no_lora_copy"] = self.input_params.no_lora_copy 

        logits = engine.forward(**kwargs)
        next_token_ids, next_token_probs = sample(logits, batch)
        next_token_ids = next_token_ids.detach().cpu().numpy()
        next_token_logprobs = torch.log(next_token_probs).detach().cpu().numpy()
        output_dict = {}
        new_input_ids = []        
        for i, (r, all_input_ids, next_token_id, next_token_logprob) in enumerate(zip(batch.requests, batch.all_input_ids, next_token_ids, next_token_logprobs)):
            # all_input_ids_tensor = torch.tensor(all_input_ids, dtype=torch.long, device="cuda")
            all_input_ids.append(int(next_token_id))
            # all_input_ids_tensor = None
            new_input_ids.append(next_token_id)
            batch.all_input_ids[i] = all_input_ids
            batch.input_lengths[i] += 1
            batch.out_token_id_counts[i][next_token_id] += 1
            metadata = {
                'id': int(next_token_id),
                'logprob': float(next_token_logprob),
            }
            output_dict[r['request_id']] = (int(next_token_id), metadata)
        
        batch.input_ids = torch.tensor(new_input_ids, dtype=torch.long).cuda()
        batch.nopad_b_start_loc = batch.nopad_b_start_loc + torch.arange(0, len(batch), dtype=torch.int32, device="cuda")
        batch.nopad_total_token_num += len(batch)
        batch.nopad_max_len_in_batch += 1
        batch.nopad_b_seq_len += 1
        self.cache[batch.batch_id] = batch
        return output_dict

    def _profile_adapter_prefill(self, adapter, batch_size, max_input_len):
        engine = LoraUnorderedBatchInfer(self.model, [adapter]*batch_size, infer_adapter=self.infer_adapter)
        self._profile_prefill(batch_size, max_input_len, adapter_engine=engine, rank_size=adapter.r)
    
    def _profile_prefill(self, batch_size, max_input_len, adapter_engine=None, rank_size=None):
        # warm up
        input_len = max_input_len
        test_data = np.vstack([np.arange(1, input_len+1) for _ in range(batch_size)])
        test_data = test_data.reshape(-1)
        test_data = torch.from_numpy(test_data).cuda()
        engine = self.model if adapter_engine is None else adapter_engine

        
        b_loc = torch.zeros(batch_size, input_len, dtype=torch.long, device="cuda")
        b_start_loc = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
        b_seq_len = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
        for i in range(batch_size):
            b_loc[i, 0:input_len] = i * input_len + torch.arange(0, input_len, dtype=torch.int32, device="cuda")
            b_start_loc[i] = i * input_len
            b_seq_len[i] = input_len

        total_token_num = input_len * batch_size
        logics = engine.forward(batch_size, 
                                    total_token_num, 
                                    input_len, 
                                    test_data,
                                    b_loc,
                                    b_start_loc,
                                    b_seq_len,
                                    is_prefill=True)
        prob_out = torch.softmax(logics, dim=-1)
        predict_ids = torch.argmax(prob_out, dim=1, keepdim=True)
        predict_ids = predict_ids.detach().cpu().numpy()
        
        max_len_in_batch = input_len
        for i in range(batch_size):
            self.model.mem_manager.free(b_loc[i, max_len_in_batch - b_seq_len[i]:max_len_in_batch])
            
        b_loc = None
        b_start_loc = None
        b_seq_len = None
        
        import torch.distributed as dist
        dist.barrier()
        torch.cuda.synchronize()

        prefill_start_time = time.time()

        b_loc = torch.zeros(batch_size, input_len, dtype=torch.long, device="cuda")
        b_start_loc = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
        b_seq_len = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
        for i in range(batch_size):
            b_start_loc[i] = i * input_len
            b_seq_len[i] = input_len

        total_token_num = batch_size * input_len
        logics = engine.forward(batch_size, total_token_num, input_len, test_data,
                                                    b_loc, b_start_loc, b_seq_len, is_prefill=True)
        prob_out = torch.softmax(logics, dim=-1)
        predict_ids = torch.argmax(prob_out, dim=1, keepdim=True)
        predict_ids = predict_ids.detach().cpu().numpy()

        torch.cuda.synchronize()
        if adapter_engine is None:
            self.base_prefill[batch_size][input_len] = time.time() - prefill_start_time
        else:
            self.adapter_prefill[rank_size][batch_size][input_len] = time.time() - prefill_start_time
        
        max_len_in_batch = input_len
        for i in range(batch_size):
            self.model.mem_manager.free(b_loc[i, max_len_in_batch - b_seq_len[i]:max_len_in_batch])
        
        return
    
    def exposed_profile_prefill(self):
        max_bs = self.model.mem_manager.tot_size // 2048
        print(max_bs)
        max_input_len = 1024
        self.base_prefill = defaultdict(dict)
        self.adapter_prefill = defaultdict(dict)
        for adapter in self.adapters:
            if adapter is None:
                continue
            if adapter.r in self.adapter_prefill:
                continue
            else:
                self.adapter_prefill[adapter.r] = defaultdict(dict)
                self.infer_adapter.load_adapters([adapter], prefetch=False)
                torch.cuda.synchronize()
                for bs in range(2, max_bs+1, 2):
                    for input_len in tqdm(range(32, max_input_len+1, 32), desc=f"profile prefill bs={bs}, adapter={adapter.r}"):
                        if bs not in self.base_prefill or input_len not in self.base_prefill[bs]:
                            self._profile_prefill(bs, input_len)
                        self._profile_adapter_prefill(adapter, bs, input_len)
                self.infer_adapter.offload_adapters([])
        return self.base_prefill, self.adapter_prefill

    def exposed_unmerge_adapter(self):
        print("len adapters:", len(self.infer_adapter.adapter_dirs))
        assert len(self.infer_adapter.adapter_dirs) == 1
        print("unmerge:", self.infer_adapter.adapter_dirs)
        engine = LoraPEFTBatchInfer(self.model, infer_adapter=self.infer_adapter)
        engine.unmerge_adapter()

    def exposed_merge_adapter(self):
        print("len adapters:", len(self.infer_adapter.adapter_dirs))
        assert len(self.infer_adapter.adapter_dirs) == 1
        print("merge:", self.infer_adapter.adapter_dirs)
        engine = LoraPEFTBatchInfer(self.model, infer_adapter=self.infer_adapter)
        engine.merge_adapter()

    def exposed_preload_adapter(
        self,
        adapter_dir,
        preserve_sec=30.0,
        waiting_adapters=None,
        redundant_adapters=None,
        max_lora_ratio=None,
        active_peak_kv_cells=0,
        kv_headroom_cells=0,
        max_protected_replica_cells=None,
        allow_non_redundant_eviction=True,
        singleton_min_idle_sec=0.0,
    ):
        """
        预加载 adapter 到显存（安全预算感知的副本预取原语）

        1. 若底层 InferAdapter 支持 preload_adapter，则执行峰值 KV 护栏 +
           max_lora_ratio 守卫 + 跨卡冗余优先的按需精确淘汰加载；
        2. 兼容精简测试替身（回退到 load_adapters + add_protection）；
        3. 返回结构化结果与耗时/淘汰观测指标。
        """
        try:
            if getattr(self, 'world_size', 1) != 1:
                waiting_adapters = obtain(waiting_adapters) if waiting_adapters is not None else None
                redundant_adapters = obtain(redundant_adapters) if redundant_adapters is not None else None

            if adapter_dir not in self.adapter_id:
                return {"success": False, "skipped": False, "reason": "unknown_adapter", "error": f"Unknown adapter: {adapter_dir}"}

            adapter = self.adapters[self.adapter_id[adapter_dir]]
            if adapter is None:
                return {"success": False, "skipped": False, "reason": "null_adapter", "error": f"Adapter is None: {adapter_dir}"}

            # 收集活跃批次使用的 adapters 作为硬保护列表，并同步精确活跃请求计数
            self._sync_active_request_counts()
            active_adapters = set()
            for batch in self.cache.values():
                if hasattr(batch, 'adapter_dirs'):
                    active_adapters.update(batch.adapter_dirs)

            if hasattr(self.infer_adapter, 'preload_adapter'):
                return self.infer_adapter.preload_adapter(
                    adapter,
                    preserve_sec=preserve_sec,
                    active_batch_adapters=active_adapters,
                    waiting_adapters=set(waiting_adapters) if waiting_adapters else None,
                    redundant_adapters=set(redundant_adapters) if redundant_adapters else None,
                    max_lora_ratio=max_lora_ratio,
                    active_peak_kv_cells=active_peak_kv_cells,
                    kv_headroom_cells=kv_headroom_cells,
                    max_protected_replica_cells=max_protected_replica_cells,
                    allow_non_redundant_eviction=allow_non_redundant_eviction,
                    singleton_min_idle_sec=singleton_min_idle_sec,
                )

            self.infer_adapter.load_adapters(
                [adapter],
                prefetch=False,
                active_batch_adapters=active_adapters,
            )

            # 加入淘汰保护列表
            if hasattr(self.infer_adapter, 'add_protection'):
                self.infer_adapter.add_protection(adapter_dir, preserve_sec)

            return {"success": True, "skipped": False, "reason": None, "error": None}
        except Exception as e:
            return {"success": False, "skipped": False, "reason": "exception", "error": str(e)}


class ModelRpcClient:
    def __init__(self, model_rpc, world_size, rpc_server_process=None):
        self.model: ModelRpcServer = model_rpc
        self.world_size = world_size
        self.rpc_server_process = rpc_server_process
        self.use_rpc = self.world_size != 1
        if self.use_rpc:
            def async_wrap(f):
                f = rpyc.async_(f)
                async def _func(*args, **kwargs):
                    ans = f(*args, **kwargs)
                    await asyncio.to_thread(ans.wait)
                    # raise if exception
                    return ans.value
                return _func
            self._init_model = async_wrap(self.model.init_model)
            self._load_adapters = rpyc.async_(self.model.load_adapters)
            self._offload_adapters = rpyc.async_(self.model.offload_adapters)
            self._update_adapter_stats = rpyc.async_(self.model.update_adapter_stats)
            self._decrease_request_counts = rpyc.async_(self.model.decrease_request_counts)
            self._check_lora_memory = rpyc.async_(self.model.check_lora_memory)
            self._trigger_threshold_eviction = rpyc.async_(self.model.trigger_threshold_eviction)
            self._unmerge_adapter = rpyc.async_(self.model.unmerge_adapter)
            self._merge_adapter = rpyc.async_(self.model.merge_adapter)
            self._add_batch = async_wrap(self.model.add_batch)
            self._prefill_batch = async_wrap(self.model.prefill_batch)
            self._decode_batch = async_wrap(self.model.decode_batch)
            self._filter_batch = async_wrap(self.model.filter_batch)
            self._merge_batch = async_wrap(self.model.merge_batch)
            self._remove_batch = async_wrap(self.model.remove_batch)
            self._profile_prefill = async_wrap(self.model.profile_prefill)
            self._preload_adapter = async_wrap(self.model.preload_adapter)
        else:
            self._init_model = self.model.exposed_init_model
            self._load_adapters = self.model.exposed_load_adapters
            self._offload_adapters = self.model.exposed_offload_adapters
            self._update_adapter_stats = self.model.exposed_update_adapter_stats
            self._decrease_request_counts = self.model.exposed_decrease_request_counts
            self._check_lora_memory = self.model.exposed_check_lora_memory
            self._trigger_threshold_eviction = self.model.exposed_trigger_threshold_eviction
            self._merge_adapter = self.model.exposed_merge_adapter
            self._unmerge_adapter = self.model.exposed_unmerge_adapter
            self._add_batch = self.model.exposed_add_batch
            self._prefill_batch = self.model.exposed_prefill_batch
            self._decode_batch = self.model.exposed_decode_batch
            self._filter_batch = self.model.exposed_filter_batch
            self._merge_batch = self.model.exposed_merge_batch
            self._remove_batch = self.model.exposed_remove_batch
            self._profile_prefill = self.model.exposed_profile_prefill
            self._preload_adapter = self.model.exposed_preload_adapter
        return

    async def init_model(self, rank_id, world_size, weight_dir, adapter_dirs,
                         max_total_token_num, load_way, mode, input_params,
			 prefetch_stream):
        ans : rpyc.AsyncResult = self._init_model(rank_id, world_size, weight_dir, adapter_dirs,
                                                  max_total_token_num, load_way, mode, input_params,
						  prefetch_stream)
        if self.use_rpc:
            await ans
            return
        else:
            return ans


    async def load_adapters(self, reqs, prefetch=False):
        self._load_adapters(reqs, prefetch=prefetch)


    async def offload_adapters(self, reserved_reqs=None, prefetch=False):
        self._offload_adapters(reserved_reqs, prefetch=prefetch)
    
    async def clear_all_adapters(self):
        """
        清空所有已加载的 adapters，释放 GPU 内存
        
        用于实验间的 cache 重置，确保实验公平性。
        """
        ans = self._offload_adapters([])
        if self.use_rpc:
            await asyncio.to_thread(ans.wait)
            return ans.value
        return ans
    
    async def update_adapter_stats(self, adapter_dirs):
        """更新适配器使用统计信息"""
        self._update_adapter_stats(adapter_dirs)
    
    async def decrease_request_counts(self, adapter_dirs):
        """减少适配器的当前请求计数"""
        self._decrease_request_counts(adapter_dirs)
    
    async def check_lora_memory(self):
        """查询 LoRA 内存使用情况"""
        ans = self._check_lora_memory()
        if self.use_rpc:
            await asyncio.to_thread(ans.wait)
            return ans.value
        else:
            return ans
    
    async def trigger_threshold_eviction(self, preserve_dirs=None, threshold=0.9, evict_ratio=0.2, max_lora_ratio=None, pending_adapter_counts=None):
        """手动触发阈值淘汰"""
        ans = self._trigger_threshold_eviction(preserve_dirs, threshold, evict_ratio, max_lora_ratio, pending_adapter_counts)
        if self.use_rpc:
            await asyncio.to_thread(ans.wait)
            return ans.value
        else:
            return ans
    
    async def unmerge_adapter(self):
        self._unmerge_adapter()
    
    async def merge_adapter(self):
        self._merge_adapter()


    async def init_batch(self, batch_id, reqs):
        ans = self._add_batch(batch_id, reqs, "fp16")
        if self.use_rpc:
            await ans
            return
        else:
            return

    async def prefill_batch(self, batch_id):
        ans = self._prefill_batch(batch_id)
        if self.use_rpc:
            return await ans
        else:
            return ans

    async def decode_batch(self, batch_id):
        ans = self._decode_batch(batch_id)
        if self.use_rpc:
            return await ans
        else:
            return ans

    async def filter_batch(self, batch_id, req_id_list):
        ans = self._filter_batch(batch_id, req_id_list)
        if self.use_rpc:
            await ans
            return
        else:
            return 

    async def merge_batch(self, batch_id1, batch_id2):
        ans = self._merge_batch(batch_id1, batch_id2)
        if self.use_rpc:
            await ans
            return
        else:
            return

    async def remove_batch(self, batch_id):
        ans = self._remove_batch(batch_id)
        if self.use_rpc:
            await ans
            return
        else:
            return
    
    async def profile_prefill(self):
        ans = self._profile_prefill()
        if self.use_rpc:
            return await ans
        else:
            return ans

    async def preload_adapter(
        self,
        adapter_dir,
        preserve_sec=30.0,
        *,
        waiting_adapters=None,
        redundant_adapters=None,
        max_lora_ratio=None,
        active_peak_kv_cells=0,
        kv_headroom_cells=0,
        max_protected_replica_cells=None,
        allow_non_redundant_eviction=True,
        singleton_min_idle_sec=0.0,
    ):
        """
        预加载 adapter 到显存（安全预算感知的副本预取原语）

        Args:
            adapter_dir: adapter 目录路径
            preserve_sec: 淘汰保护时长（秒），默认 30
            waiting_adapters: Worker 等待队列中正在等待的 adapter 列表（硬保护）
            redundant_adapters: Router 视角下跨卡已存在冗余副本的 adapter 列表（优先淘汰）
            max_lora_ratio: LoRA 最大占用比例（0-1）
            active_peak_kv_cells: 当前运行/预填充批次的未来峰值 KV 需求
            kv_headroom_cells: 预取后需保留给后续请求的额外 KV 安全余量
            max_protected_replica_cells: 可选的受保护副本子配额上限（cells）
            allow_non_redundant_eviction: 无冗余副本可踢时是否允许淘汰低分闲置单副本
            singleton_min_idle_sec: 冷孤本护盾时长（秒），仅允许淘汰闲置 >= 该时长的单副本

        Returns:
            结构化结果字典（success, skipped, reason, error, load_time_ms, evicted_* 等）
        """
        ans = self._preload_adapter(
            adapter_dir,
            preserve_sec,
            waiting_adapters=waiting_adapters,
            redundant_adapters=redundant_adapters,
            max_lora_ratio=max_lora_ratio,
            active_peak_kv_cells=active_peak_kv_cells,
            kv_headroom_cells=kv_headroom_cells,
            max_protected_replica_cells=max_protected_replica_cells,
            allow_non_redundant_eviction=allow_non_redundant_eviction,
            singleton_min_idle_sec=singleton_min_idle_sec,
        )
        if self.use_rpc:
            return await ans
        else:
            return ans


def _init_env(port):
    from rpyc.utils.server import ThreadedServer
    t = ThreadedServer(ModelRpcServer(), port=port, protocol_config={"allow_pickle": True})
    t.start()
    return


async def start_model_process(port, world_size):
    # 单卡时不使用 rpc
    if world_size == 1:
        return ModelRpcClient(ModelRpcServer(), world_size)
    
    import multiprocessing
    proc = multiprocessing.Process(target=_init_env, args=(port,))
    proc.start()
    await asyncio.sleep(2)
    repeat_count = 0
    while repeat_count < 20:
        try:
            con = rpyc.connect("localhost", port, config={"allow_pickle": True})
            break
        except BaseException:
            await asyncio.sleep(1)
        repeat_count += 1
    if repeat_count == 20:
        raise Exception("init rpc env error!")

    assert proc.is_alive()
    return ModelRpcClient(con.root, world_size, rpc_server_process=proc)
