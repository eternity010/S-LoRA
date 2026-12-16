"""Unit tests for the hardened budget-aware LoRA preload execution mechanism."""

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from slora.server.io_struct import Batch, Req
from slora.server.sampling_params import SamplingParams
from slora.server.router.dp_manager import DataParallelRouterManager
from slora.server.router.gpu_worker import GPUWorker
from slora.server.router.model_infer.infer_adapter import InferAdapter
from slora.server.router.model_infer.model_rpc import ModelRpcClient, ModelRpcServer
from slora.server.router.req_queue import ReqQueue


class FakeMemManager:
    def __init__(self, tot_size: int, live_kv_cells: int = 0):
        self.tot_size = tot_size
        self.cache_size = tot_size
        self.live_kv_cells = live_kv_cells
        self.adapter_cells = 0

    @property
    def can_use_mem_size(self) -> int:
        return max(0, self.tot_size - self.live_kv_cells - self.adapter_cells)

    def alloc(self, need_size: int):
        if need_size > self.can_use_mem_size:
            raise RuntimeError(
                f"warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size}"
            )
        self.adapter_cells += need_size
        return torch.arange(need_size, dtype=torch.long)

    def free(self, locs):
        self.adapter_cells = max(0, self.adapter_cells - len(locs))


def make_fake_infer_adapter(
    tot_size: int = 15000,
    live_kv_cells: int = 0,
    initial_adapters=None,
    scores=None,
):
    """Build a real InferAdapter instance with CPU-only load/offload storage."""
    ia = InferAdapter.__new__(InferAdapter)
    ia.mem_manager = FakeMemManager(tot_size=tot_size, live_kv_cells=live_kv_cells)
    ia.adapter_dirs = []
    ia.idx_map = {}
    ia.a_len = torch.empty(0, dtype=torch.long)
    ia.a_start = torch.empty(0, dtype=torch.long)
    ia.a_loc = torch.empty(0, dtype=torch.long)
    ia.a_scaling = torch.empty(0, dtype=torch.float16)
    ia.prefetch_tag = {}
    ia.cur_tag = 0
    ia.usage_timestamps = {}
    ia.usage_window = 300
    ia.last_access_time = {}
    ia.current_request_count = {}
    ia.load_time = {}
    ia.adapter_scores = {}
    ia.score_update_counter = {}
    ia.pending_adapter_counts = {}
    ia.protected_replicas = {}

    fixed_scores = dict(scores or {})
    load_calls = []

    def fake_load_adapters(
        adapters,
        prefetch=False,
        enable_threshold_eviction=True,
        threshold=0.9,
        evict_ratio=0.2,
        max_lora_ratio=None,
        active_batch_adapters=None,
    ):
        load_calls.append(
            {
                "adapters": [a.lora_dir for a in adapters if a is not None],
                "enable_threshold_eviction": enable_threshold_eviction,
                "max_lora_ratio": max_lora_ratio,
            }
        )
        now = time.time()
        for adapter in adapters:
            if adapter is None or adapter.lora_dir in ia.idx_map:
                continue
            cells = int(adapter.r * 4)
            ia.mem_manager.alloc(cells)
            ia.idx_map[adapter.lora_dir] = len(ia.adapter_dirs)
            ia.adapter_dirs.append(adapter.lora_dir)
            ia.a_len = torch.cat((ia.a_len, torch.tensor([cells], dtype=torch.long)))
            ia.load_time[adapter.lora_dir] = now
            ia.last_access_time[adapter.lora_dir] = now
            ia.usage_timestamps[adapter.lora_dir] = []
            ia.current_request_count[adapter.lora_dir] = 0
            ia.adapter_scores[adapter.lora_dir] = fixed_scores.get(adapter.lora_dir, 0.5)

    def fake_offload_adapters(reserve_adapter_dirs):
        reserve_set = set(reserve_adapter_dirs)
        kept_dirs = []
        kept_lens = []
        freed = 0
        for i, d in enumerate(ia.adapter_dirs):
            cell_len = int(ia.a_len[i].item())
            if d in reserve_set:
                kept_dirs.append(d)
                kept_lens.append(cell_len)
            else:
                freed += cell_len
                ia.protected_replicas.pop(d, None)
                ia.current_request_count.pop(d, None)
                ia.adapter_scores.pop(d, None)
                ia.last_access_time.pop(d, None)
        ia.adapter_dirs = kept_dirs
        ia.idx_map = {d: i for i, d in enumerate(kept_dirs)}
        ia.a_len = torch.tensor(kept_lens, dtype=torch.long) if kept_lens else torch.empty(0, dtype=torch.long)
        if freed > 0:
            ia.mem_manager.free(torch.empty(freed, dtype=torch.long))

    def fake_get_adapters_by_score(ascending=True):
        pairs = [(d, fixed_scores.get(d, ia.adapter_scores.get(d, 0.5))) for d in ia.adapter_dirs]
        pairs.sort(key=lambda item: item[1], reverse=not ascending)
        return pairs

    ia.load_adapters = fake_load_adapters
    ia.offload_adapters = fake_offload_adapters
    ia.get_adapters_by_score = fake_get_adapters_by_score

    for adapter_dir, rank in (initial_adapters or []):
        fake_load_adapters([SimpleNamespace(lora_dir=adapter_dir, r=rank)])
    load_calls.clear()
    return ia, load_calls


def make_req(req_id: str, adapter_dir: str, input_len: int, max_output_len: int, out_len: int = 0):
    params = SamplingParams(max_new_tokens=max_output_len)
    params.stop_sequences = []
    req = Req(adapter_dir, req_id, [1] * input_len, params)
    req.output_ids = [2] * out_len
    return req


def test_preload_idempotent_when_already_resident_extends_protection():
    ia, load_calls = make_fake_infer_adapter(initial_adapters=[("hot", 128)])
    ia.add_protection("hot", 20.0)
    first_expiry = ia.protected_replicas["hot"]

    # Shorter renewal must NOT shorten an existing longer protection window
    res1 = ia.preload_adapter(SimpleNamespace(lora_dir="hot", r=128), preserve_sec=5.0)
    assert res1["success"] is True
    assert res1["already_resident"] is True
    assert res1["evicted_adapters"] == []
    assert load_calls == []
    assert ia.protected_replicas["hot"] == first_expiry

    # Longer renewal extends expiry cleanly without reloading
    res2 = ia.preload_adapter(SimpleNamespace(lora_dir="hot", r=128), preserve_sec=60.0)
    assert res2["success"] is True
    assert res2["already_resident"] is True
    assert load_calls == []
    assert ia.protected_replicas["hot"] > first_expiry


def test_preload_enforces_peak_kv_and_headroom_guard_against_oom():
    # Pool 15000, live KV 9000 (looks like 5488 free!), but future peak KV is 13500
    # and we require 1200 headroom -> only 300 cells allowed for LoRA < 512 needed.
    ia, load_calls = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=9000,
        initial_adapters=[("idle_a", 128)],
    )
    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot_r128", r=128),
        preserve_sec=10.0,
        max_lora_ratio=0.2,
        active_peak_kv_cells=13500,
        kv_headroom_cells=1200,
    )
    assert res["success"] is False
    assert res["skipped"] is True
    assert res["reason"] == "insufficient_kv_headroom"
    assert res["evicted_adapters"] == []
    assert "idle_a" in ia.idx_map  # untouched
    assert "hot_r128" not in ia.idx_map
    assert load_calls == []


def test_preload_respects_max_lora_ratio_with_exact_need_eviction():
    # Pool 15000, max_lora_ratio=0.2 -> 3000 cells LoRA cap.
    # Loaded: 5 x 512 + 1 x 256 = 2816 cells.
    # Adding 512 -> 3328 cells, need to free exactly 328 cells.
    ia, load_calls = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=4000,
        initial_adapters=[
            ("a1", 128),
            ("a2", 128),
            ("a3", 128),
            ("a4", 128),
            ("a5", 128),
            ("b1", 64),
        ],
        scores={"a1": 0.1, "a2": 0.2, "a3": 0.3, "a4": 0.4, "a5": 0.5, "b1": 0.6},
    )
    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot_r128", r=128),
        preserve_sec=8.0,
        max_lora_ratio=0.2,
        active_peak_kv_cells=5000,
        kv_headroom_cells=2048,
    )
    assert res["success"] is True
    assert res["skipped"] is False
    # Exact-need eviction removes only lowest-score 512-cell adapter a1 (not 20%-70% sweep!)
    assert res["evicted_adapters"] == ["a1"]
    assert res["evicted_cells"] == 512
    assert res["post_lora_cells"] == 2816
    assert res["post_lora_cells"] <= 3000
    assert "hot_r128" in ia.idx_map
    assert load_calls[-1]["enable_threshold_eviction"] is False


def test_preload_prefers_redundant_adapters_over_singletons():
    # Both idle_singleton (lower score 0.05) and idle_dup (higher score 0.80) are idle.
    # Because idle_dup is redundant across GPUs, it MUST be evicted first to keep unique coverage.
    ia, _ = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=3000,
        initial_adapters=[
            ("idle_singleton", 128),
            ("idle_dup", 128),
            ("keep1", 128),
            ("keep2", 128),
            ("keep3", 128),
            ("keep4", 64),
        ],
        scores={
            "idle_singleton": 0.05,
            "idle_dup": 0.80,
            "keep1": 0.90,
            "keep2": 0.91,
            "keep3": 0.92,
            "keep4": 0.93,
        },
    )
    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot_r128", r=128),
        preserve_sec=8.0,
        redundant_adapters={"idle_dup"},
        max_lora_ratio=0.2,
    )
    assert res["success"] is True
    assert res["evicted_adapters"] == ["idle_dup"]
    assert res["evicted_redundant_count"] == 1
    assert "idle_singleton" in ia.idx_map
    assert "idle_dup" not in ia.idx_map
    assert "hot_r128" in ia.idx_map


def test_preload_protects_active_waiting_and_protected_and_aborts_atomically():
    # 5 x 512 + 1 x 64 = 2624 cells resident, max_lora_ratio=0.2 -> cap 3000.
    # Need to free 2624 + 512 - 3000 = 136 cells.
    # All 512-cell adapters are protected (active / waiting / protected_replica / request_count>0);
    # only tiny_r16 (64 cells) is evictable (< 136 needed) -> must abort WITHOUT evicting tiny_r16!
    ia, load_calls = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=2000,
        initial_adapters=[
            ("active_a", 128),
            ("waiting_b", 128),
            ("protected_c", 128),
            ("busy_cnt_d", 128),
            ("prefetch_e", 128),
            ("tiny_r16", 16),
        ],
        scores={"tiny_r16": 0.01},
    )
    ia.add_protection("protected_c", 30.0)
    ia.current_request_count["busy_cnt_d"] = 1
    ia.prefetch_tag["prefetch_e"] = ia.cur_tag

    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot_r128", r=128),
        preserve_sec=10.0,
        active_batch_adapters={"active_a"},
        waiting_adapters={"waiting_b"},
        max_lora_ratio=0.2,
    )
    assert res["success"] is False
    assert res["skipped"] is True
    assert res["reason"] == "insufficient_evictable_lora_cells"
    assert res["cells_needed"] == 136
    assert res["evictable_cells"] == 64
    assert res["evicted_adapters"] == []
    # Atomic abort: even tiny_r16 was NOT evicted!
    assert "tiny_r16" in ia.idx_map
    assert "hot_r128" not in ia.idx_map
    assert load_calls == []


def test_preload_enforces_optional_protected_replica_sub_budget():
    ia, _ = make_fake_infer_adapter(tot_size=15000, live_kv_cells=2000)

    r1 = ia.preload_adapter(
        SimpleNamespace(lora_dir="rep1", r=128),
        preserve_sec=10.0,
        max_lora_ratio=0.2,
        max_protected_replica_cells=1024,
    )
    r2 = ia.preload_adapter(
        SimpleNamespace(lora_dir="rep2", r=128),
        preserve_sec=10.0,
        max_lora_ratio=0.2,
        max_protected_replica_cells=1024,
    )
    r3 = ia.preload_adapter(
        SimpleNamespace(lora_dir="rep3", r=128),
        preserve_sec=10.0,
        max_lora_ratio=0.2,
        max_protected_replica_cells=1024,
    )
    assert r1["success"] is True
    assert r2["success"] is True
    assert r3["success"] is False
    assert r3["skipped"] is True
    assert r3["reason"] == "replica_budget_full"
    assert "rep3" not in ia.idx_map

    # Once rep1 protection expires, rep3 fits cleanly
    ia.protected_replicas["rep1"] = time.time() - 1.0
    r3_retry = ia.preload_adapter(
        SimpleNamespace(lora_dir="rep3", r=128),
        preserve_sec=10.0,
        max_lora_ratio=0.2,
        max_protected_replica_cells=1024,
    )
    assert r3_retry["success"] is True
    assert "rep3" in ia.idx_map


def test_preload_allow_non_redundant_eviction_false_skips_when_only_singletons():
    ia, _ = make_fake_infer_adapter(
        tot_size=15000,
        initial_adapters=[("s1", 128), ("s2", 128), ("s3", 128), ("s4", 128), ("s5", 128)],
    )
    # 2560 + 512 = 3072 > 3000, and none are redundant
    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot", r=128),
        preserve_sec=8.0,
        redundant_adapters=set(),
        max_lora_ratio=0.2,
        allow_non_redundant_eviction=False,
    )
    assert res["success"] is False
    assert res["skipped"] is True
    assert res["reason"] == "insufficient_evictable_lora_cells"
    assert len(ia.adapter_dirs) == 5


@pytest.mark.asyncio
async def test_worker_end_to_end_peak_kv_waiting_protection_and_stats(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    ia, _ = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=4000,
        initial_adapters=[
            ("active_ad", 128),
            ("wait_ad", 128),
            ("dup_ad", 128),
            ("cold_ad", 128),
            ("keep_ad", 128),
        ],
        scores={
            "active_ad": 0.9,
            "wait_ad": 0.01,  # very low score, must still be protected via waiting_req_list!
            "cold_ad": 0.02,
            "dup_ad": 0.50,
            "keep_ad": 0.80,
        },
    )

    server = ModelRpcServer.__new__(ModelRpcServer)
    server.world_size = 1
    server.input_params = SimpleNamespace(bmm=False, no_mem_pool=False)
    server.adapters = [
        SimpleNamespace(lora_dir="active_ad", r=128),
        SimpleNamespace(lora_dir="wait_ad", r=128),
        SimpleNamespace(lora_dir="dup_ad", r=128),
        SimpleNamespace(lora_dir="cold_ad", r=128),
        SimpleNamespace(lora_dir="keep_ad", r=128),
        SimpleNamespace(lora_dir="hot_new", r=128),
    ]
    server.adapter_id = {a.lora_dir: idx for idx, a in enumerate(server.adapters)}
    server.cache = {
        "b0": SimpleNamespace(adapter_dirs=["active_ad"]),
    }
    server.infer_adapter = ia
    client = ModelRpcClient(server, world_size=1)

    worker = GPUWorker.__new__(GPUWorker)
    worker.worker_id = 0
    worker.args = SimpleNamespace(
        no_lora=False,
        max_lora_ratio=0.2,
        preload_kv_headroom_cells=2048,
    )
    worker.model_rpc = client
    worker.lora_ranks = {a.lora_dir: a.r for a in server.adapters}
    worker._adapter_memory_lock = None
    worker._adapter_memory_retry_at = 0.0
    worker.adapter_cache = {d: True for d in ia.adapter_dirs}
    worker.resident_adapter_cells = {d: 512 for d in ia.adapter_dirs}
    worker.actual_adapter_memory_usage = 2560
    worker.actual_adapter_size = 2560
    worker.state_reporter = SimpleNamespace(report_now=AsyncMock())

    # Active batch: 2 decoding requests (input 1000 + out 50, max_out 250 -> left 199)
    # + prefilling request (input 1500, out 0, max_out 200 -> has_run 1501, left 199)
    # Peak KV: all 3 have left=199 -> 199 * 3 + (1050 + 1050 + 1501) = 4198 cells
    worker.current_batch = Batch(
        "b0",
        [
            make_req("r1", "active_ad", 1000, 250, out_len=50),
            make_req("r2", "active_ad", 1000, 250, out_len=50),
        ],
    )
    worker.prefilling_batch = Batch(
        "b1",
        [make_req("r3", "active_ad", 1500, 200, out_len=0)],
    )
    worker.req_queue = ReqQueue(15000, 8192, 64)
    worker.req_queue.append(make_req("w1", "wait_ad", 500, 100, out_len=0))

    assert worker._compute_active_peak_kv_cells() == 4198

    # 2560 + 512 = 3072 > 3000 -> must evict dup_ad (redundant), keeping wait_ad & cold_ad
    res = await worker.handle_preload_adapter(
        "hot_new",
        protection_sec=10.0,
        redundant_adapters=["dup_ad"],
    )
    assert res["success"] is True
    assert res["evicted_adapters"] == ["dup_ad"]
    assert res["evicted_redundant_count"] == 1
    assert "wait_ad" in worker.resident_adapter_cells
    assert "hot_new" in worker.resident_adapter_cells
    assert "dup_ad" not in worker.resident_adapter_cells
    assert worker.state_reporter.report_now.await_count == 1

    # Second call for same resident adapter -> idempotent, no extra state report
    res2 = await worker.handle_preload_adapter("hot_new", protection_sec=15.0)
    assert res2["success"] is True
    assert res2["already_resident"] is True
    assert worker.state_reporter.report_now.await_count == 1

    # Duplicate inflight preload is skipped immediately
    worker._inflight_preloads.add("dup_ad")
    res3 = await worker.handle_preload_adapter("dup_ad", protection_sec=10.0)
    assert res3["success"] is False
    assert res3["skipped"] is True
    assert res3["reason"] == "already_inflight"
    worker._inflight_preloads.discard("dup_ad")

    stats = worker.get_preload_stats()
    assert stats["attempts"] == 3
    assert stats["succeeded"] == 2
    assert stats["already_resident"] == 1
    assert stats["skipped"] == 1
    assert stats["skip_reasons"] == {"already_inflight": 1}
    assert stats["evicted_adapters_total"] == 1
    assert stats["evicted_redundant_total"] == 1
    assert stats["evicted_cells_total"] == 512
    assert "128" in stats["load_time_ms_by_rank"]
    assert stats["load_time_ms_by_rank"]["128"]["count"] == 1


@pytest.mark.asyncio
async def test_dp_manager_send_preload_auto_attaches_redundant_hints():
    mgr = DataParallelRouterManager.__new__(DataParallelRouterManager)
    mgr.num_workers = 2
    mgr.router = SimpleNamespace(
        adapter_to_workers={
            "dup_a": {0, 1},
            "only_w0": {0},
            "only_w1": {1},
            "dup_b": {0, 1},
        }
    )
    sent = []

    class FakeSender:
        async def send_json(self, payload):
            sent.append(payload)

    mgr.request_senders = [FakeSender(), FakeSender()]

    assert mgr.get_redundant_adapters_for_worker(1) == ["dup_a", "dup_b"]

    res = await mgr.send_preload_to_worker(
        1,
        "only_w0",
        protection_sec=8.0,
        max_lora_ratio=0.2,
        kv_headroom_cells=2048,
        max_protected_replica_cells=1024,
        singleton_min_idle_sec=4.0,
    )
    assert res["success"] is True
    assert len(sent) == 1
    assert sent[0] == {
        "type": "preload_adapter",
        "adapter_dir": "only_w0",
        "protection_sec": 8.0,
        "redundant_adapters": ["dup_a", "dup_b"],
        "allow_non_redundant_eviction": True,
        "max_lora_ratio": 0.2,
        "kv_headroom_cells": 2048,
        "max_protected_replica_cells": 1024,
        "singleton_min_idle_sec": 4.0,
    }


def test_preload_singleton_min_idle_shield_protects_warm_singletons_but_allows_cold_and_redundant():
    now = time.time()
    ia, _ = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=2000,
        initial_adapters=[
            ("warm_singleton", 128),
            ("cold_singleton", 128),
            ("keep1", 128),
            ("keep2", 128),
            ("keep3", 128),
        ],
        scores={
            "warm_singleton": 0.01,  # lowest score, but accessed 1s ago -> must be shielded!
            "cold_singleton": 0.50,  # accessed 10s ago -> cold enough to evict!
            "keep1": 0.90,
            "keep2": 0.91,
            "keep3": 0.92,
        },
    )
    ia.last_access_time["warm_singleton"] = now - 1.0
    ia.last_access_time["cold_singleton"] = now - 10.0
    for k in ("keep1", "keep2", "keep3"):
        ia.last_access_time[k] = now - 0.5

    # 2560 + 512 = 3072 > 3000 -> must evict cold_singleton instead of lower-score warm_singleton
    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot1", r=128),
        preserve_sec=8.0,
        max_lora_ratio=0.2,
        singleton_min_idle_sec=4.0,
    )
    assert res["success"] is True
    assert res["evicted_adapters"] == ["cold_singleton"]
    assert "warm_singleton" in ia.idx_map

    # Now ALL remaining singletons are warm (< 4s) and hot1 is protected -> must abort atomically!
    res_abort = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot2", r=128),
        preserve_sec=8.0,
        max_lora_ratio=0.2,
        singleton_min_idle_sec=4.0,
    )
    assert res_abort["success"] is False
    assert res_abort["skipped"] is True
    assert res_abort["reason"] == "insufficient_evictable_lora_cells"
    assert res_abort["evicted_adapters"] == []
    assert "warm_singleton" in ia.idx_map

    # If warm_singleton is marked redundant (exists on another GPU), Tier 1 evicts it immediately
    # without being blocked by the singleton idle shield!
    res_dup = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot2", r=128),
        preserve_sec=8.0,
        redundant_adapters={"warm_singleton"},
        max_lora_ratio=0.2,
        singleton_min_idle_sec=4.0,
    )
    assert res_dup["success"] is True
    assert res_dup["evicted_adapters"] == ["warm_singleton"]
    assert res_dup["evicted_redundant_count"] == 1
    assert "hot2" in ia.idx_map


def test_decode_step_stats_do_not_leak_current_request_count_and_allow_preload_eviction():
    """Regression: repeated decode update_adapter_stats_batch + single finish must not ghost-protect idle adapters."""
    from slora.server.router.model_infer.model_rpc import ModelRpcServer

    ia, _ = make_fake_infer_adapter(
        tot_size=15000,
        live_kv_cells=3742,
        initial_adapters=[
            ("idle_a", 128),
            ("idle_b", 128),
            ("idle_c", 128),
            ("idle_d", 128),
            ("active_e", 128),
        ],
        scores={"idle_a": 0.1, "idle_b": 0.2, "idle_c": 0.3, "idle_d": 0.4, "active_e": 0.9},
    )
    ia.usage_window = 60.0
    ia.usage_timestamps = {}
    ia.score_update_counter = {}

    # 1. Simulate 50 decode steps where idle_a and active_e run, then idle_a finishes (1 decrease call)
    for _ in range(50):
        ia.update_adapter_stats_batch(["idle_a", "active_e"])
    assert ia.current_request_count["idle_a"] == 1  # never leaked to 50!
    assert ia.current_request_count["active_e"] == 1

    ia.decrease_request_count("idle_a", 1)
    assert ia.current_request_count["idle_a"] == 0

    # 2. Simulate ModelRpcServer._sync_active_request_counts when only active_e remains in self.cache
    rpc = ModelRpcServer.__new__(ModelRpcServer)
    rpc.infer_adapter = ia
    rpc.input_params = SimpleNamespace(bmm=False, no_mem_pool=False)
    rpc.cache = {1: SimpleNamespace(adapter_dirs=["active_e", "active_e"])}
    rpc._sync_active_request_counts()
    assert ia.current_request_count["active_e"] == 2
    assert ia.current_request_count["idle_a"] == 0
    assert ia.current_request_count["idle_b"] == 0

    # Make idle_a cold (> 4s) and verify preload_adapter (needs 72 cells over 3000) succeeds by evicting idle_a!
    now = time.time()
    ia.last_access_time["idle_a"] = now - 10.0
    for k in ("idle_b", "idle_c", "idle_d", "active_e"):
        ia.last_access_time[k] = now - 1.0

    res = ia.preload_adapter(
        SimpleNamespace(lora_dir="hot_r128", r=128),
        preserve_sec=8.0,
        active_batch_adapters={"active_e"},
        max_lora_ratio=0.2,
        active_peak_kv_cells=3742,
        kv_headroom_cells=512,
        singleton_min_idle_sec=4.0,
    )
    assert res["success"] is True
    assert res["evicted_adapters"] == ["idle_a"]
    assert "hot_r128" in ia.idx_map



