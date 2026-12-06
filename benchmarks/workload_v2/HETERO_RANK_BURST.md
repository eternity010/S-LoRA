# Heterogeneous Rank-Burst Benchmark & Two-Layer Routing Ablation

记录日期：2026-12-06。

本文档归档同构双卡 L40（LLaMA-2-7B + 100 个混合 Rank-16/64/128 LoRA Adapter）下：
1. **保亲和统一显存池准入护栏（`--resource-routing-mode guard`）** 的四步机理与稳态兜底验证；
2. **反混淆异构突发恢复基准（`controlled_hetero_rank_burst_200s_v1`）** 的构造依据与审计不变量；
3. **四组正式无探针消融结果（`RR` / `TC` / `RankFlow` / `RankFlow + Guard`）**、分阶段拆解与真实请求级案例回放。

---

## 1. 背景：稳态边界诊断与保亲和显存护栏修正

在 `w00 / 10 RPS`（超载区，$\rho \approx 1.09 > 1$）与 `w02 / 8 RPS`（`num_token=15000` 稳态临界区）的前置排查中确认了两条物理边界：
1. **状态盲区修复**：在 [`gpu_worker.py`](../../slora/server/router/gpu_worker.py) 的 `_prepare_new_batch()` 与 `_evict_adapters()` 释放 `_adapter_memory_lock` 后立即调用 `state_reporter.report_now()`，并将默认请求快照上限升至 `256`，使路由端统一显存池状态可比覆盖率从 `30.8%~41.8%` 提升至 **`99.5%~99.9%`**（提交 `9de016e`）。
2. **跨卡重复副本污染与保亲和修正（提交 `b82403e`）**：
   - 恢复 `99.5%` 覆盖率后，原版无门槛 `guard` 在 `w02 / 8 RPS` 上连续触发 `34` 次 `1/0 -> 0/1` 跨卡硬切，使同一 Adapter 在双卡重复驻留、挤压单卡仅约 11 个槽位的有效缓存容量，缓存命中数从 `742` 跌至 `710`，P90 TTFT 反升至 `3.216s`。
   - 修正后的 [`resource_routing.py`](../../slora/server/router/resource_routing.py) 实施**四步保亲和准入感知路由**：
     1. **因果对齐状态拼合**：合并 Worker 原子快照（`resident_adapter_cells`、池空闲页、在跑/等待序列）与 Router 在途派发账本（`DispatchTracker`）；
     2. **同源准入沙盒推演**：直接调用 `ReqQueue` 包络算法，计算候选请求进入后的历史 KV 峰值 $P_i$、保缓存预算 $B^{\text{keep}}_i$ 与最大回收预算 $B^{\text{max}}_i$；
     3. **三级风险与透支缺口量化**：划分为 `lower`（$P_i < B^{\text{keep}}_i$）、`eviction_dependent`（$B^{\text{keep}}_i \le P_i < B^{\text{max}}_i$）、`higher`（$P_i \ge B^{\text{max}}_i$），并计算透支缺口 $\Delta_i = P_i - B^{\text{max}}_i$；
     4. **双模态修正**：
        - **同缓存无损精排（`0/0`、`1/1` 或 `0/1` 升命中）**：零缓存损失下，若基线卡处于 `higher`，优先改派至低风险等级卡；若双卡同处 `higher`（`all_budgets_tight`），当候选卡缺口至少小 `1024` cells 时改派至低缺口卡；
        - **跨缓存紧急熔断（`1/0` 破命中）**：默认拦截以保护集群唯一缓存工作集；仅当命中卡严重透支（$\Delta_{i^*} \ge 2048$ cells）、目标冷卡 `lower` 且免淘汰富余 $\ge 1536$ cells、且距上次跨卡破缓存满 `2.0s` 冷却时才放行。

**稳态 `w02 / 8 RPS / num_token=15000` 兜底复验**：
- 修前 `rankflow_guard`（`run-67f1370802cd437887b0218a5abd49bb`）：命中 `710` (`49.31%`)，破缓存硬切 `34` 次，P50 `1.019s`，P90 `3.216s`。
- 修后 `rankflow_guard`（`run-8da798b3996e42e5a29f23f6a31cb54b`，目录 `/home/hzheng/rankflow-results/runs/formal-8rps-w02-nt15000-gpu01/rankflow_guard`）：命中恢复至 **`737` (`51.18%`)**（与 `tc` 的 `742` / `51.53%` 持平），拦截 `40` 次浅层破缓存、仅放行 `2` 次紧急分流 + `76` 次同缓存无损优选，P50 降至 **`0.839s`（`-17.7%`）**，P90 降至 **`2.783s`（`-13.5%`）**，消除了稳态负优化。

---

## 2. 异构突发恢复基准（`azure_llama2_v2_hetero_rank_burst_200s`）

生成器：[`prepare_hetero_rank_burst.py`](prepare_hetero_rank_burst.py)（提交 `db8c487`，审计入口 [`audit.py`](audit.py)）。

### 2.1 数据来源与统计依据
- **真实请求行溯源**：从公开 `AzureLLMInferenceTrace_conv_1week.csv`（SHA-256: `a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941`）前 250,000 行中无放回抽取完整 `(ContextTokens, GeneratedTokens)` 行，零裁剪、零拼凑。
- **Azure 原始分位数锚点**（总长 `<= 4096` 子集）：`ContextTokens` P25/P50/P75 为 `543 / 727 / 2064`；`GeneratedTokens` P25/P50/P75/P90 为 `13 / 40 / 88 / 358`（对应 Splitwise ISCA'24 指出的判别短输出簇与开放长生成簇）。
- **时间轴与负载率设计**：单条轨迹时长 **`200 s`**、共 **`1000` 条请求**（全程平均 **`5.0 RPS`**，约占双卡容量的 `~75%`，留有充分恢复余量）：
  - `warmup`：`8 s`，`40` 条（`5.0 RPS`）；
  - `8` 轮循环：每轮 **`8 s` 突发期**（`64` 条 = **`8.0 RPS`**，8 秒峰值输入 `11,231 tokens/s`，约合双卡瞬时容量的 `~150%`）+ **`16 s` 恢复期**（`56` 条 = **`3.5 RPS`**）。
- 包含三个独立随机种子变体：`seed 2027 / 2028 / 2029`（manifest SHA-256: `04c1d5d6a45377890ff69cf9a01d5e4346cc9b556213648829b9696368f5361d`）。

### 2.2 反长度混淆不变量（Anti-Confounder Invariant）
此前旧版 `prepare_paired_bursts.py` / `prepare_burst_recovery.py` 将长输入绑定给 `rank-128`，使 `TC` 仅靠输入长度就能顺带识别重请求。本基准在突发期显式构造**反向输入长度配比**，并由 `audit.py` 强制校验：

| 角色 | 条数/轨迹 | LoRA Rank | 输入长度区间（`seed 2027` 均值） | 输出长度区间（均值） | 单条真实算力均值（RWPT） | 单权重显存占槽 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `warmup` | `40` | `64` | `340 ~ 661` (`548.7`) | `8 ~ 46` (`22.5`) | `883.2` | `256` cells |
| **`specialist_r128`** | `208` (26/轮) | **`128`** | **`900 ~ 1348` (`1128.8`)** | **`120 ~ 260` (`180.8`)** | **`2506.7`** | **`512` cells** |
| **`extraction_r16`** | `304` (38/轮) | **`16`** | **`1250 ~ 1750` (`1543.7`)** | **`8 ~ 32` (`14.1`)** | **`1778.9`** | **`64` cells** |
| `background` | `448` (56/轮) | `16/64/128` | `301 ~ 748` (`550.5`) | `8 ~ 48` (`23.8`) | `892.0` | `64~512` cells |

突发期内 `specialist_r128` 的原始输入长度比 `extraction_r16` **短 26.9%**，但真实 prefill 算力重 **40.9%**、LoRA 显存占槽大 **8 倍**、decode 占池步数长 **12.8 倍**。

---

## 3. 四组正式消融实验结果（`seed 2027`，GPUs `0,1`）

### 3.1 实验配置与证据索引
- 代码基线：分支 `scheduler-opt`，提交 `db8c487`，全部四组均为无诊断探针正式回放（`performance_result: true`，`validation_status: "passed"`，`1000/1000` 零失败）。
- 公共服务配置：`--gpu-ids 0,1 --cpu-adapter-cache --num-token 15000`（`batch_max_tokens = 8192`），`beta = 0.00954`，`w1 = 1.0, w2 = 0.4`（RankFlow 组 `--routing-capacity 8993.4`）。
- 原始证据目录：`/home/hzheng/rankflow-results/runs/formal-hetero-burst-seed2027/{rr,tc,rankflow,rankflow_guard}`
- 导出汇总表：`/home/hzheng/rankflow-results/exports/hetero_burst_seed2027_ablation/{ablation_metrics.csv,ablation_summary.json}`

| 策略组 | `run_id` | 命中数（命中率） | Offloads | Avg TTFT | P50 TTFT | **P90 TTFT** | **P95 TTFT** | **P99 TTFT** | 总延迟 P90 / P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RR`** (`round-robin`) | `run-b45f101ab97544c2a6b9f9762e2ee33a` | `338` (`33.8%`) | `598` | `1.859s` | `0.610s` | `5.426s` | `5.980s` | `7.637s` | `11.18s` / `16.07s` |
| **`TC`** (`token_count`) | `run-b1701373878245eaae1ce85f6eab6480` | `499` (`49.9%`) | `476` | `1.614s` | `0.543s` | `5.036s` | `5.951s` | `9.483s` | `11.74s` / `16.29s` |
| **`RankFlow`** (`rwpt_active, off`) | `run-e5bba91e88154fd0bf99d4891402846d` | `488` (`48.8%`) | `478` | `1.528s` | `0.594s` | **`4.496s`** | `5.579s` | `7.970s` | `11.25s` / `15.77s` |
| **`RankFlow + Guard`** (`rwpt_active, guard`) | `run-878dcdf171d243a9a5aa39d8c2b27fb1` | **`498` (`49.8%`)** | `482` | **`1.500s`** | **`0.565s`** | **`4.616s`** | **`5.318s`** | **`6.981s`** | **`10.97s` / `15.18s`** |

### 3.2 分阶段与分角色 TTFT 拆解

| 统计范围 | `RR` (Avg / P90 / P95 / P99) | `TC` (Avg / P90 / P95 / P99) | `RankFlow` (Avg / P90 / P95 / P99) | **`RankFlow + Guard`** (Avg / P90 / P95 / P99) | `RF+Guard` 相对 `TC` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **突发期 `burst`** (`n=512`) | `2.060 / 5.636 / 6.070 / 8.212s` | `1.995 / 5.370 / 6.132 / 9.447s` | `1.935 / 4.852 / 6.111 / 8.506s` | **`1.830 / 5.027 / 5.833 / 8.108s`** | Avg `-8.3%`，P99 `-14.2%` |
| **恢复期 `recovery`** (`n=448`) | `1.777 / 5.006 / 5.778 / 7.433s` | `1.306 / 4.217 / 5.641 / 9.534s` | `1.182 / 3.787 / 4.982 / 6.667s` | **`1.240 / 3.824 / 4.695 / 5.621s`** | P95 `-16.8%`，**P99 `-41.0%`** |
| **高阶生成 `specialist_r128`** (`n=208`) | `1.928 / 5.417 / 5.901 / 7.532s` | `2.646 / 6.031 / 8.275 / 9.641s` | `2.379 / 5.567 / 6.574 / 8.782s` | **`1.961 / 5.079 / 5.645 / 6.969s`** | **Avg `-25.9%`，P95 `-31.8%`** |
| **轻量抽取 `extraction_r16`** (`n=304`) | `2.151 / 5.803 / 6.104 / 8.683s` | `1.550 / 4.804 / 5.569 / 8.936s` | `1.631 / 4.318 / 5.341 / 7.492s` | `1.740 / 5.013 / 5.854 / 8.241s` | P99 `-7.8%` |

### 3.3 核心消融结论与案例证据
1. **`TC` 的显存准入死锁现象**：`TC` 虽比 `RR` 高出 `16.1 pp` 缓存命中率，但其全局 P99 TTFT（`9.483s`）反而比无亲和的 `RR`（`7.637s`）恶化 `1.85s`。以第 6 轮突发（Cycle C5，`128s~139s`，`#640~#712`）为例：`#642`（租户 65，`rank-128`，输入 `962`）进 GPU 后门口 `waiting = 0`，`#643`（租户 78，`rank-16`，输入 `1558`）落在另一卡，`TC` 在 `#644` 到来时将主重型租户 62（`rank-128`，19 条请求）再次叠入同一张卡，导致 26 条长输出 `rank-128` 请求塞满单卡 `15,000` 显存池，`#702` 与恢复期短请求 `#704`（仅 `605` tokens）分别在门口死等 **`11.89s` 与 `12.04s`**（`RF+Guard` 下仅 **`3.02s` 与 `5.68s`**）。
2. **第 1 层（`TC -> RankFlow`）的独立贡献**：不开显存护栏（完全不读取 `output_len` 预算），仅靠 `rwpt_active` 即把全局 P90 TTFT 从 `5.036s` 降至 **`4.496s`（`-10.7%`）**、P99 降至 `7.970s`（`-16.0%`），证明异构算力与活跃批次感知本身具备显著独立收益。
3. **第 2 层（`RankFlow -> RankFlow + Guard`）的叠加贡献**：可比覆盖率 **`99.9%`**（`999/1000`），共执行 `39` 次改派（`26` 次双紧缺口避障 + `9` 次同缓存跨档 = **`35` 次零缓存损失改派**，`4` 次紧急破缓存分流）并拦截 `19` 次浅层破缓存：
   - 缓存命中数从 `488` 回升至 **`498`**（追平 `TC` 的 `499`）；
   - 突发期中位 TTFT 从 `1.013s` 压回 **`0.719s`**，全局 P95 再降 `-4.7%`（相对 `TC` **`-10.6%`**），全局 P99 再降 **`-0.99s`**（`7.970s -> 6.981s`，相对 `TC` **`-26.4%`**），`specialist_r128` 端到端 P99 总延迟从 `TC` 的 `23.27s` 降至 **`17.09s`（`-26.5%`）**。
4. **向第 3 层（动态副本复制）的衔接信号**：`blocked_cache_breaks = 19` 明确标出了单卡 `rank-128` 热点处于 `higher` 阻塞、另一卡处于 `lower` 空闲但受单副本亲和锁死的冲突次数，是下一步第 3 层异步预复制直接消解的目标。

---

## 4. 复现命令与局限说明

```bash
conda activate slora
cd /home/hzheng/S-LoRA

DATASET=benchmarks/workload_v2/outputs/azure_llama2_v2_hetero_rank_burst_200s
TRACE=traces/w00_seed2027_hetero_rank_burst_200s_5rps.jsonl
OUT_ROOT=/home/hzheng/rankflow-results/runs/formal-hetero-burst-seed2027

# 1) RankFlow + Guard
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 0,1 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy adapter-aware --load-metric rwpt_active \
    --w1 1.0 --w2 0.4 --routing-capacity 8993.4 --resource-routing-mode guard --num-token 15000 \
    --output-dir "$OUT_ROOT/rankflow_guard"

# 2) RankFlow (Layer 1 only)
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 0,1 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy adapter-aware --load-metric rwpt_active \
    --w1 1.0 --w2 0.4 --routing-capacity 8993.4 --resource-routing-mode off --num-token 15000 \
    --output-dir "$OUT_ROOT/rankflow"

# 3) TC Baseline
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 0,1 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy adapter-aware --load-metric token_count \
    --w1 1.0 --w2 0.4 --num-token 15000 \
    --output-dir "$OUT_ROOT/tc"

# 4) RR Baseline
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 0,1 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy round-robin --num-token 15000 \
    --output-dir "$OUT_ROOT/rr"
```

**当前局限与后续核验项**：
- 当前四组消融已完成 `seed 2027` 首轮正式验证；定稿前建议在 `seed 2028 / 2029` 上以反序补跑 `TC` vs `RankFlow + Guard` 以给出三随机种子均值与波动范围。
- 若需直接统计 `TC` 的 Worker 端 `first_memory_rejections` 精确次数，可通过带准入探针的诊断入口单独采集（不与无探针性能结果混算）。
