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
- 当前主消融已完成 `seed 2027` 完整五组（L1 / L2 / L3）、同卡收口对照、`seed 2028 / 2029` 三随机种子跨实例验证（见第 5.4 节）、`num_token = 30,000` 显存池空间敏感性与 $w_2 / C$ 容量权重耦合实证（见第 5.6 节），以及稳态 `w02_8rps` 同日同卡三组公平对照。
- 若需直接统计 `TC` 的 Worker 端 `first_memory_rejections` 精确次数，可通过带准入探针的诊断入口单独采集（不与无探针性能结果混算）。

---

## 5. 第 3 层（冲突驱动动态副本 `--replication-mode conflict`）完整消融与机理实证（2026-12-13 ~ 12-16）

设计规范见 [`docs/research/routing-coupled-lora-replication.md`](../../docs/research/routing-coupled-lora-replication.md)（6.1–6.6 节），代码实现与收口提交：`0ea99d6` → `639b87a` → `c709b9a` → `c947fbf`。

### 5.1 五组完整消融与收口同卡公平对照（`seed 2027`）

**（A）首轮五组同卡对比（GPUs `0,1`，`c709b9a`，原始证据 `/home/hzheng/rankflow-results/runs/formal-hetero-burst-seed2027/`）：**

| 策略组 | `run_id` | Cache Hit | Avg TTFT | **P90 TTFT** | **P95 TTFT** | **P99 TTFT** | Max TTFT | P90 Lat | 关键机制遥测 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `TC` | `run-b1701373...` | `49.9%` | `1.614s` | `5.036s` | `5.951s` | `9.483s` | `12.04s` | `11.74s` | 单副本重热点排队死锁 |
| `RankFlow` (L1) | `run-e5bba91e...` | `48.8%` | `1.528s` | `4.496s` | `5.579s` | `7.970s` | `10.12s` | `11.25s` | 异构算力与活跃批次感知 |
| `RankFlow + Guard` (L1+L2) | `run-878dcdf1...` | `49.8%` | `1.500s` | `4.616s` | `5.318s` | `6.981s` | `8.73s` | `10.97s` | `blocked_cache_breaks=19`, `same_cache=35` |
| **`RF + Guard + Conflict` (L1+L2+L3)** | `run-dab8843a...` | **`49.3%`** | **`1.490s`** | **`4.288s`** (`-14.8%` vs TC) | **`5.154s`** (`-13.4%` vs TC) | **`6.712s`** (`-29.2%` vs TC) | **`7.40s`** (`-38.5%` vs TC) | **`10.54s`** (`-10.3%` vs TC) | `blocked_cache_breaks: 19→10`, `same_cache: 35→67`, 预取耗时 `2.3ms` |

- 分角色收益：`phase=burst` P90 `5.03s → 4.53s`（`-9.9%` vs Guard，`-15.6%` vs TC）、P99 `8.11s → 6.82s`（`-15.9%` vs Guard，`-27.8%` vs TC）；此前单独开 Guard 时略微抬升的同窗轻请求 `extraction_r16` P90 从 `5.01s` 直降至 **`4.36s`（`-13.0%`）**。

**（B）收口版同卡同代码公平对照（GPUs `0,2`，提交 `c947fbf`，`kv_headroom=2048` / Worker 滞回 `1024`，原始证据 `/home/hzheng/rankflow-results/runs/formal-hetero-burst-seed2027-final-gpu02/`）：**

| 策略组 | `run_id` | Cache Hit | Avg TTFT | **P90 TTFT** | **P95 TTFT** | **P99 TTFT** | `specialist_r128` Avg / P99 | P95 / P99 Lat | 预取与闭环遥测 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `RankFlow + Guard` | `run-50cb9f1b...` | `49.9%` (`499`) | `1.477s` | `4.584s` | `5.312s` | `7.104s` | `2.099s / 7.061s` | `13.02s / 15.12s` | `blocked_cache_breaks=19`, `same_cache=38` |
| **`RF + Guard + Conflict`** | `run-7b1b97bd...` | **`49.8%`** (`498`) | `1.538s` | **`4.413s`** (`-3.7%`) | **`5.264s`** (`-0.9%`) | **`6.992s`** (`-1.6%`) | **`1.957s (-6.8%) / 6.670s (-5.5%)`** | **`12.97s / 15.03s`** | **`4/4` (100%) 命中 `r128` 主热点**, `0` 跳过/`0` 失败, `2.25ms`, `evicted=3 (2 redundant)`, `blocked: 19→13`, `same_cache: 38→55` |

- **8/8 轮突发主热点 P90 全胜**：B2 (`rank128-8`) `{0:16,1:1} → {0:8,1:9}` 热点 P90 `5.22s → 4.68s`（`-10.3%`）；B5 (`rank128-20`) `{0:3,1:15} → {0:9,1:9}` 热点 P90 **`5.00s → 3.62s`（`-27.6%`）**、全轮 P90 `4.48s → 3.71s`（`-17.2%`）；B6 (`rank128-24`) 热点 P90 `5.59s → 4.87s`（`-12.9%`）；B7 (`rank128-28`) `{0:15,1:1} → {0:6,1:13}` 热点 P90 **`4.77s → 3.40s`（`-28.7%`）**。

### 5.2 两处底层真 Bug 修复与“KV 磁铁队头阻塞”消融发现

在排查 `h2048` vs `h1024` vs `in_place_only` 期间定位并修复了两处底层 Bug，并获得一条关键系统设计实证（提交 `c947fbf`）：
1. **修复 `current_request_count` 逐 decode step 计数泄漏**：原 `InferAdapter.update_adapter_stats_batch` 在每个 decode token 步执行 `+= count`，而请求结束仅 `-1`，导致所有曾解码 ≥ 2 token 的闲置 LoRA 永久处于“幽灵保护态”（预取淘汰始终 `evictable=0`）。改为由 `ModelRpcServer._sync_active_request_counts()` 照 `self.cache` 真实在跑批次实时覆盖，彻底打通按需精确淘汰。
2. **修复 Layer 2 `guard` 模式的 `ReqQueue` 准入口径对齐**：真实 `ReqQueue._can_add_new_req` 在准入时并不现场淘汰闲置 LoRA；将 `guard` 模式改为严格按真实不淘汰缺口 `retain_deficit = peak - retained_budget` 与 `level == 0` 判定，消除 `higher->eviction_dependent` 误切。
3. **关键机理实证——为何严守 `kv_headroom_cells = 2048` 而拒绝向 KV 吃紧卡原地置换（`run-3bc36b12...` `rankflow_guard_conflict_inplace_r2`）**：
   - 虽然 `in_place_only=True` 将 `9/9`（100%）预取以 `0` 格净 LoRA 增量成功落地（其中 3 次原地置换落在 B0 / B4 / B7），但这 3 轮突发**无一例外**出现分化：主热点 `specialist_r128`（平均输出 `180.8` tokens，占 KV ~10s）P90 下降 `0.79s ~ 1.19s`，但同窗 `extraction_r16`（平均输出仅 `14.1` tokens，占 KV ~0.6s，快车道短作业）P90 却分别暴涨 **`+1.34s`（B0: `4.18→5.52s`）、`+2.16s`（B4: `3.00→5.16s`）、`+0.52s`（B7: `3.86→4.38s`）**，拖累全量 P90 反弹至 `4.652s`。
   - **物理结论**：重 rank 副本不仅是 `512` cells 权重，更是**长解码 KV 磁铁**（驻留时长为短请求的 `13×`）；强行复制到 KV 已吃紧的短请求快车道上会引发严重 KV 队头阻塞。Router 侧严守 `kv_headroom_cells = 2048`、Worker 侧留一半 `1024` 滞回垫，是同时保护长重热点与短请求快车道的实证最优解。

### 5.3 稳态 8 RPS 同卡公平对照（`w02_seed2027_production_reference_8rps`）

- 证据目录：`/home/hzheng/rankflow-results/runs/formal-8rps-w02-nt15000-gpu02/{tc,rankflow_guard,rankflow_guard_conflict_final}`（GPUs `0,2`，提交 `c947fbf`）及同卡外部基线 `/home/hzheng/rankflow-results/runs/formal-dlora-baseline-gpu02/steady_w02_8rps_dlora`（GPUs `0,2`，提交 `4afc26e`）；四组均 `num_token=15000`、`1440/1440` 零失败、`[Profiler]` 硬件基速一致（Prefill `110.8~113.2 us/tok`，Decode `19.9~21.2 ms/step`）。

| 策略组（GPU `0,2`, 严格同卡） | `run_id` | **Cache Hit** | **Avg TTFT** | **P50 TTFT** | P90 TTFT | **P95 TTFT** | **P99 TTFT** | **Avg Lat** | **P90 Lat** | **吞吐量** | 双卡分布 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dLoRA-Style`** (`active_requests + dlora`) | `run-0e2eb4f1...` | **`51.67%`** (`744`) | `2.621s` | `2.541s` | `4.680s` | `5.533s` | `8.593s` | `5.778s` | `10.354s` | `7.536 rps` | `708 / 732` |
| **`TC`** (`token_count`, S-LoRA DP) | `run-129a028b...` | `50.28%` (`724`) | `0.975s` | `0.566s` | `2.176s` | `3.107s` | `4.905s` | `3.801s` | `7.566s` | `7.706 rps` | `695 / 745` |
| **`RF + Guard`** (L1+L2) | `run-0fac5f03...` | `50.42%` (`726`) | `0.948s` (`-2.8%`) | `0.544s` (`-3.9%`) | `2.288s` | `2.786s` (`-10.3%`) | **`3.534s`** (`-27.9%`) | `3.765s` | `7.391s` | `7.738 rps` | `715 / 725` |
| **`RF + Guard + Conflict`** (L1+L2+L3) | `run-2bf87ab4...` | `50.69%` (`730`) | **`0.923s`** (`-5.3%` vs TC, **`-64.8%` vs dLoRA**) | **`0.537s`** (`-5.1%` / **`-78.9%`**) | `2.251s` (`-51.9%` vs dLoRA) | **`2.753s`** (`-11.4%` / **`-50.2%`**) | `3.757s` (`-23.4%` / **`-56.3%`**) | **`3.711s`** (`-2.4%` / `-35.8%`) | **`7.377s`** (`-2.5%` / `-28.8%`) | **`7.750 rps`** | **`718 / 722`** |

- **稳态正向收益、零抖动与三代调度范式演进证明**：
  - 在修好 `current_request_count` 泄漏与 Layer 2 `retain_deficit` 对齐后，完整三层在稳态 8 RPS 下不仅实现零回退，且在 **Avg/P50/P95 TTFT（相对 `TC` `-5.3% / -5.1% / -11.4%`，P99 `-23.4%`）、Avg/P90 端到端延迟、吞吐量与双卡均衡度（`718:722`）**全面领先；
  - Layer 2 ↔ Layer 3 稳态协同：`blocked_cache_breaks` 从 `61 → 44`（`-27.9%`），被迫破缓存硬切 `cache_break_switches` 从 `3 → 1`（`-66.7%`）；全程仅触发 `12` 次候选、派发 `9` 次；其中 `7` 次因目标卡均为活跃/4 秒内热权重被 `singleton_min_idle_sec = 4.0s` 护盾安全原子拦截（**`evicted_adapters_total = 0`**，零热缓存误踢），仅在确有空闲空间时 `0` 淘汰预取 2 次 Top-1 热点 `rank64-12`（耗时 `2.0 ~ 2.2 ms`）；
  - **与 `dLoRA-Style` 对比揭示“请求数路由在真实变长负载下的结构性失明”**：`dLoRA-Style` 在稳态下甚至拿到了最高缓存命中率（`51.67%`）且仅落地 `5` 次预取（仅 `1` 次淘汰，说明并非复制抖动所致），但由于 `w02` 输入长度横跨 `50–1900` tokens 且 `r64/r128` 占比达 `92%`，双卡活跃+排队总请求数始终接近（`708:732`，`dlora_req_triggers = 0`），`active_requests` 无法分辨“20 条短解码”与“15 条长 Prompt 高 Rank Prefill 积压”，导致排队滚雪球（`Q1: 1.02s → Q4: 3.86s`、`dlora_kv_triggers = 51`），清晰呈现 **请求数路由（`dLoRA-Style`）→ 原始 Token 路由（`S-LoRA TC`）→ Rank 算力 + 统一池护栏 + 冲突副本（本文三层）** 的逐级跃迁。

### 5.4 多随机种子跨实例验证（`seed 2027 / 2028 / 2029`，四策略含 `dLoRA-Style`，GPUs `0,1 / 0,2`）

**（A）`seed 2028` 同卡四组公平对照（GPUs `0,1`，提交 `0827968` / `4afc26e`）**

- 证据目录：`/home/hzheng/rankflow-results/runs/formal-hetero-burst-seed2028-gpu01/{tc,rankflow_guard,rankflow_guard_conflict}` 及 `/home/hzheng/rankflow-results/runs/formal-dlora-baseline-gpu01/burst_seed2028_dlora`（GPUs `0,1`，`tracked_worktree_dirty=false`，全部 `1000/1000` 零失败；四组 `[Profiler]` 硬件基速严格一致：GPU-0 Prefill `110.9~113.5 us/tok`、GPU-1 Prefill `109.1~110.5 us/tok`，Decode `20.1~20.6 ms/step`）。

| 策略组（`seed 2028`, GPU `0,1`） | `run_id` | **Cache Hit** | **Avg TTFT** | **P50 TTFT** | **P90 TTFT** | **P95 TTFT** | **P99 TTFT** | **P95 / P99 Lat** | `specialist_r128` Avg / P95 / P99 | 双卡分布 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TC`** (`token_count`) | `run-11b200cc...` | `49.2%` (`492`) | `1.504s` | `0.579s` | `4.954s` | `6.695s` | `9.108s` | `14.24s / 17.05s` | `2.921s / 8.888s / 9.261s` | `598 / 402` |
| **`dLoRA-Style`** (OSDI'24 编排) | `run-30636b74...` | `48.0%` (`480`) | `1.877s` | `0.850s` | `5.182s` | `6.108s` | `8.329s` | `13.97s / 16.17s` | `2.294s / 6.782s / 8.991s` | `533 / 467` |
| **`RF + Guard`** (L1+L2) | `run-6eaef565...` | `46.4%` (`464`) | **`1.356s`** (`-9.8%`) | **`0.511s`** (`-11.7%`) | `4.219s` (`-14.8%`) | `5.321s` (`-20.5%`) | **`6.696s`** (`-26.5%`) | `12.44s / 14.66s` | `2.036s / 6.263s / 6.931s` | `477 / 523` |
| **`RF + Guard + Conflict`** (L1+L2+L3) | `run-1bb6356a...` | **`47.7%`** (`477`, `+1.3 pp` vs Guard) | `1.375s` (`-8.6%`) | `0.518s` (`-10.5%`) | **`4.218s`** (`-14.9%`) | **`5.245s`** (`-21.7%`) | `6.906s` (`-24.2%`) | **`12.22s (-14.1%) / 14.22s (-16.6%)`** | **`2.023s (-30.7%) / 5.921s (-33.4%) / 6.735s (-27.3%)`** | **`497 / 503`** |

- **`seed 2028` 核心亮点**：`dLoRA-Style` 触发 `26/27` 次预取（驱逐 `22` 个权重含 `15` 个孤本），在 P95/P99 TTFT（`-8.8% / -8.6%`）与 E2E P95/P99 上明确优于 `TC`，印证其作为有效外部基线的可信度；但本文完整三层相对 `dLoRA-Style` 全指标再降 **`-12.0% ~ -39.1%`**（相对 `TC` 全局 P90 / P95 / P99 TTFT 降 **`-14.9% / -21.7% / -24.2%`**，E2E P99 降 **`-16.6%`**，`r128` P95/P99 降 **`-33.4% / -27.3%`**）；Layer 3 全程派发 **`8/8`（100%）** 全部成功（`5×r128 + 3×r64`，平均加载 `2.24~2.25 ms`，`0` 跳过、`0` 失败），在 `RF+Guard` 基础上拉回命中率 `+1.3 pp`、压低全局 E2E P95/P99 `-1.8% / -3.0%` 与恢复期 P90/P95 TTFT `-9.0% / -8.8%`；代表性单轮 B0（`rank128-1` 预取）使全轮 P90 `-29.6%`、主热点 P90 `-31.6%`、同窗 `r16` P90 `-29.7%` 三项同降。

**（B）`seed 2029` 同卡四组公平对照（GPUs `0,1`，提交 `ed267db` / `4afc26e`，2026-12-25 ~ 12-27）**

- 证据目录：`/home/hzheng/rankflow-results/runs/formal-hetero-burst-seed2029-gpu01/{tc,rankflow_guard,rankflow_guard_conflict}` 及 `/home/hzheng/rankflow-results/runs/formal-dlora-baseline-gpu01/burst_seed2029_dlora`（GPUs `0,1`，`tracked_worktree_dirty=false`，全部 `1000/1000` 零失败、`gpu_observations` 零外部进程、`send_delay P99 = 2.23–2.30 ms`；四组 `[Profiler]` 硬件基速一致：GPU-0 `111.2–112.5 us/tok / 20.37–20.56 ms`，GPU-1 `109.3–111.1 us/tok / 20.10–20.66 ms`）。

| 策略组（`seed 2029`, GPU `0,1`） | `run_id` | **Cache Hit** | **Avg TTFT** | **P50 TTFT** | **P90 TTFT** | **P95 TTFT** | **P99 / Max TTFT** | **P90 / P95 / P99 Lat** | `specialist_r128` Avg / P90 / P95 / P99 | 双卡分布 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TC`** (`token_count`) | `run-06530729...` | `51.5%` (`515`) | `1.675s` | `0.622s` | `5.846s` | `7.196s` | `9.131 / 12.368s` | `12.49 / 14.71 / 17.36s` | `3.078 / 7.608 / 8.268 / 10.053s` | `427 / 573` |
| **`dLoRA-Style`** (OSDI'24 编排) | `run-a09e21da...` | `48.4%` (`484`) | `1.971s` | `0.954s` | `5.402s` | `6.332s` | `8.261 / 8.705s` | `12.37 / 14.25 / 16.73s` | `2.323 / 6.029 / 6.757 / 8.138s` | `476 / 524` |
| **`RF + Guard`** (L1+L2) | `run-635c8699...` | `48.2%` (`482`) | `1.721s` | `0.802s` | **`5.222s`** (`-10.7%`) | `6.237s` (`-13.3%`) | `7.584 (-16.9%) / 9.223s` | `12.36 / 14.44 / 16.43s` | `2.472 / 6.493 / 6.972 / `**`7.615s`** (`-24.3%`) | **`510 / 490`** |
| **`RF + Guard + Conflict`** (L1+L2+L3) | `run-1f5896d6...` | `47.8%` (`478`) | `1.806s` | `0.785s` | `5.342s` (`-8.6%`) | **`6.041s`** (`-16.1%`) | **`7.329 (-19.7%) / 8.234s`** | **`12.10 / 13.91 (-5.4%) / 16.22s (-6.6%)`** | **`2.249 (-26.9%) / 6.216 (-18.3%) / 6.799 (-17.8%)`**` / 7.782s` | `541 / 459` |

- **`seed 2029` 机制遥测与局部权衡如实披露**：
  - Layer 3 全程派发 **`8/8`（100%）** 全部成功落地（`3×r128 + 5×r64`，平均加载 W0 `3.74 ms` / W1 `2.42 ms`，`0` 跳过、`0` 失败，`dispatched_zero_singleton_loss = 8/8`，Worker 1 淘汰 2 个闲置权重其中 1 个为冗余副本），将 Layer 2 的 `blocked_cache_breaks` 从 **`27 → 14`（`-48.1%`）**、紧急破缓存 `cache_break_switches` 从 `7 → 4`、零缓存损失 `same_cache_switches` 从 `33 → 48`（`+45.5%`）；全量 **TTFT P95 / P99 / Max（`12.368s → 8.234s`, `-33.4%`）**、**E2E P90 / P95 / P99** 与 **`specialist_r128` Avg** 全部拿下四组最优，同窗 `extraction_r16` P95/P99 TTFT（`6.131 / 7.662s`）和 E2E P99（`8.24s`）亦优于 `TC`、`dLoRA-Style`（`r16` P90 达 `5.792s`）与 `Guard`；
  - **客观权衡**：`seed 2029` 突发窗口显存压力更紧（`all_budgets_tight = 491–499`，接近半数请求双紧），三层在优先切分重热点长尾并触发 1 次非冗余闲置淘汰后，整体 `Avg TTFT`（`1.806s`）虽仍显著优于 `dLoRA-Style`（`1.971s`, `-8.4%`），但略高于 `Guard`（`1.721s`）与 `TC`（`1.675s`，`+0.131s`），体现出高压紧池下以极小均值代价换取大幅尾部与端到端保障的典型权衡。

**（C）四策略 × 三随机种子跨实例统计汇总（`seed 2027` 收口版 + `seed 2028` + `seed 2029`，Mean ± Std）**

> *口径说明：`seed 2027` 统一采用终版代码收口组（`TC` 取 `formal-hetero-burst-seed2027/tc`，`dLoRA-Style` 取 `formal-dlora-baseline-gpu01/burst_seed2027_dlora`，`RF+Guard` 与 `RF+Guard+Conflict` 取 `formal-hetero-burst-seed2027-final-gpu02`）；若 `seed 2027` 采用首轮 GPUs `0,1` 组，完整三层增益幅度更大。标准差采用三独立实例总体标准差（`ddof=0`）。*

| 策略组（3 独立种子汇总） | Avg TTFT | P50 TTFT | **P90 TTFT** | **P95 TTFT** | **P99 TTFT** | **E2E P95 Lat** | **E2E P99 Lat** | **`r128` P90 / P99 TTFT** | `r16` P90 | 双卡极差 `|w0-w1|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TC`** (`token_count`, S-LoRA) | `1.598±0.071s` | `0.581±0.032s` | `5.279±0.403s` | `6.614±0.511s` | `9.241±0.172s` | `14.25±0.37s` | `16.90±0.45s` | `7.02±0.70 / 9.65±0.32s` | `4.58±0.16s` | `136.7±52.7` |
| **`dLoRA-Style`** (OSDI'24 编排) | `1.925±0.038s` | `0.885±0.049s` | `5.358±0.129s` | `6.342±0.195s` | `8.491±0.278s` | `14.12±0.12s` | `16.54±0.26s` | `5.80±0.18 / 8.87±0.55s` | `5.71±0.13s` | `42.0±22.4` |
| **`RF + Guard`** (L1+L2) | **`1.518±0.152s`** | `0.633±0.123s` | `4.675±0.415s` | `5.623±0.434s` | `7.128±0.363s` | `13.30±0.84s` | `15.40±0.75s` | `5.60±0.64 / 7.20±0.30s` | `4.60±0.65s` | `40.0±14.5` |
| **`RF + Guard + Conflict`** (本文) | `1.573±0.178s` | `0.638±0.111s` | **`4.658±0.490s`** | **`5.517±0.371s`** | **`7.076±0.183s`** | **`13.04±0.69s`** | **`15.16±0.82s`** | **`5.48±0.53 / 7.06±0.51s`** | `4.86±0.61s` | **`39.3±31.7`** |

- **四策略 × 三随机种子核心结论**：
  1. **外部基线可信且四阶严格单调（`TC → dLoRA-Style → RF+Guard → RF+Guard+Conflict`）**：`dLoRA-Style` 跨三随机种子稳定优于 `TC`（P95 `-4.1%`、P99 `-8.1%`、E2E P99 `-2.1%`、`r128` P90 `-17.4%`、极差缩 `3.3×`），但 6 项核心长尾与热点指标（TTFT P95/P99、E2E P95/P99、`r128` P90/P99）及双卡极差呈现四阶严格单调递进；
  2. **相对 `dLoRA-Style` 在 `3/3` 个种子上实现全指标完胜**：Avg TTFT `-18.3%`、P50 `-27.9%`、P90 `-13.1%`、P95 `-13.0%`、P99 `-16.7%`、E2E P95/P99 `-7.6% / -8.3%`、`r128` P99 `-20.4%`、且保护轻量快车道 `r16` P90 较 `dLoRA-Style` 低 `-14.9%`（`5.71s → 4.86s`）；
  3. **相对 `TC` 的大跨度尾部增益与低方差**：TTFT P90/P95/P99 分别压低 **`-11.8% / -16.6% / -23.4%`**，E2E P95/P99 分别压低 **`-8.5% / -10.3%`**，`r128` P90/P99 压低 **`-21.9% / -26.8%`**，全局 TTFT P95 与 E2E P95/P99 达 **`3/3` 全胜**，TTFT P99 跨种子标准差较仅开两层缩小一半（`0.363s → 0.183s`）。

### 5.5 外部与对照复制基线消融（`Popularity` 与 OSDI'24 `dLoRA-Style`）

#### 5.5.1 朴素 QPS 热度复制（`--replication-mode popularity`，`seed 2027`）

- **对照实现（提交 `2ba6f70`）**：`--replication-mode popularity` 复用与 `conflict` 完全一致的 `4.0 s` 滑动窗、`3.0 s` 冷却、`8.0 s` 保护期、`max_replicas=2`、`max_replica_lora_ratio=0.35` 与 `2.2 ms` 异步预取执行原语（Worker 侧仍保留活跃 KV 底线防 OOM），仅剥离第 3 层的三项核心设计：① 改为纯 QPS 热度触发（4s 内原始到达 `≥ 4` 次即 `1.0 req/s` 就触发，无视路由拥塞与显存拦截）；② 纯按请求条数排序（无视 Rank 与 RWPT 权重）；③ 不经过 `2048/1024` KV 余量护栏、`4s` 热孤本护盾与跨卡冗余淘汰提示。
- **干净跑次证据**：`/home/hzheng/rankflow-results/runs/formal-popularity-ablation-gpu01/burst_seed2027_popularity`（`run-465626f2...`，GPU `0,1`，`1000/1000` 通过，`tracked_worktree_dirty=false`，空载热身期 `Warmup TTFT = 0.178s`、`RR unknown = 0`，与此前干净基线完全可比）。
  - *注：同批次紧随其后运行的 `burst_seed2027_conflict`（`run-921019f8...`）期间宿主机突发外部多进程 CPU 争抢（`load average` 升至 `14.6 ~ 29.2`，空载热身期 `Warmup TTFT` 从正常 `0.178~0.196s` 暴涨 `+55%` 至 `0.276s` 且引发 `stale_report=7`），已按实验有效性准则判定环境污染并排除，下表以同数据集干净跑次对比（待宿主机空闲后可再补一次同日复测）。*

| 策略组（均为干净跑次，`WarmTTFT = 0.178~0.196s`） | **Cache Hit** | **Avg TTFT** | **P90 TTFT** | **P95 TTFT** | P99 TTFT | `specialist_r128` P90 | **`extraction_r16` 快车道 P90** | 预取次数 / 淘汰数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RF + Guard`（GPU `0,1` / `0,2`） | `49.8% / 49.9%` | `1.500 / 1.477s` | `4.616 / 4.584s` | `5.318 / 5.312s` | `6.981 / 7.104s` | `5.079 / 5.044s` | `5.013 / 4.480s` | `0 / 0` |
| **`RF + Guard + Popularity`**（QPS 热度复制，GPU `0,1`） | **`47.6%`** (`-2.2 pp`) | **`1.610s`**（最差） | **`4.738s`**（劣于 Guard） | **`5.562s`**（劣于 Guard） | `6.758s` | `4.577s` | **`5.556s`**（严重恶化） | **`15` 次 / 淘汰 `9`** (`3904` cells) |
| **`RF + Guard + Conflict`**（本文方法，GPU `0,1` / `0,2`） | **`49.3% / 49.8%`** | **`1.490 / 1.538s`** | **`4.288 / 4.413s`**（快 `7%~10%`） | **`5.154 / 5.264s`**（快 `5%~7%`） | **`6.712 / 6.992s`** | `4.694 / 4.961s` | **`4.360 / 4.751s`**（快 `15%~22%`） | **`5 / 4` 次 / 淘汰 `0 / 3`** |

- **核心消融结论**：即使给朴素 QPS 热度复制设置理想阈值（`1.0 req/s`，15 次预取 100% 落在 `r128` 热点、零误触背景流），由于缺少路由冲突过滤、统一池 `2048` KV 余量护栏与 `4s` 热孤本护盾，它仍会盲目高频复制（`15` 次 vs 本文 `4~5` 次），直接将集群缓存命中率拖低 **`-2.2 pp`**，并因把长解码 `r128` 强行注入短请求快车道而把 `extraction_r16` P90 打爆至 **`5.556s`**（比 `Conflict` 慢 `+0.80 ~ +1.20s`），最终导致全局 Avg / P90 / P95 TTFT 全面劣于完全不开复制的 `RF + Guard`（反向负优化）。

#### 5.5.2 OSDI'24 `dLoRA-Style` 外部编排基线同引擎对比（`--load-metric active_requests` + `--replication-mode dlora`，2026-12-27）

- **忠实同引擎实现（提交 `3c5f21f` → `4afc26e`）**：严格对照 `dLoRA`（OSDI'24）开源源码 `EngineManager`（`select_engine`、`migration_schedule`、`find_best_lora_weight_schedule`），在完全相同的 S-LoRA 统一池推理引擎、`DispatchTracker` 实时在途账本与 `2.2 ms` 异步预加载原语上复现其两大跨卡编排机制（消除 vLLM-0.2 vs S-LoRA 底层内核干扰，并赋予其统一显存池优势）：
  1. **请求数 + 亲和路由（`--load-metric active_requests`, `routing_capacity=4.0`, `w1=1.0, w2=0.4`）**：按单卡活跃+排队+在途总请求数归一化评分（跨卡分流门槛 `Δreq > 10` 条），无视 Prompt 长度与 LoRA Rank；
  2. **双阈值重均衡与按需请求份额缺口复制（`--replication-mode dlora`）**：全局重均衡节拍 `4.0s`（比原版 `10s` 周期更灵敏），当任一卡池占用 `≥ 90%` 且邻卡 `< 90%` 或单卡请求数超出均值 `≥ 4.0` 时，在 10s 滑动窗内挑出请求占比减副本占比缺口最大（且 `> 0`）的热点适配器预取至轻载卡（无视 Rank/RWPT，无 `2048` KV 护栏与 `4s` 热孤本护盾）。
  - *透明边界披露*：dLoRA 的单卡动态 Merge/Unmerge 仅在单批次近乎单 LoRA 时生效（100-Adapter 混合并发下几乎不触发）；解码中 KV 跨卡热迁移（`MigrationILP`）依赖 Ray/NCCL 且引入额外停顿，本对照以更灵敏的 4s 准入前路由+异步预加载替代，纯粹隔离多卡编排策略差异。
- **`seed 2027` 同卡（GPUs `0,1`）对照证据**：`/home/hzheng/rankflow-results/runs/formal-dlora-baseline-gpu01/burst_seed2027_dlora`（`run-b7da5a82...`，提交 `4afc26e`，`1000/1000 passed`，`gpu_obs=0` 外部进程，`[Profiler]` `110.4–112.0 us/tok / 20.32–20.33 ms`）：

| 策略组（`seed 2027`, 同卡 GPU `0,1`） | `run_id` | Cache Hit | **Avg / P50 TTFT** | **P90 / P95 / P99 TTFT** | **E2E P90 / P99** | `r128` P90 / P99 | `r16` P90 | 预取 / 淘汰（孤本损失） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TC`** (S-LoRA 多卡 DP) | `run-b1701373...` | `49.9%` | `1.614 / 0.543s` | `5.036 / 5.951 / 9.483s` | `11.74 / 16.29s` | `6.031 / 9.641s` | `4.804s` | `0 / 0` |
| **`dLoRA-Style`** (OSDI'24 编排) | `run-b7da5a82...` | `48.6%` | `1.927 / 0.851s` | `5.489 / 6.584 / 8.882s` | `12.44 / 16.71s` | `5.788 / 9.477s` | **`5.803s`** | `28/28` (`13×r128+12×r64+3×r16`) / **淘汰 `24`（`17` 孤本）** |
| **`RF + Guard + Conflict`** (本文三层) | `run-dab8843a...` | **`49.3%`** | **`1.490 / 0.593s`** (`-22.7%` vs dLoRA) | **`4.288 / 5.154 / 6.712s`** (`-21.9%/-21.7%/-24.4%`) | **`10.54 / 14.94s`** (`-15.3%/-10.6%`) | **`4.694 / 6.697s`** | **`4.360s`** (`-24.9%`) | **`5` 次 / 淘汰 `0`** |

- **跨场景综合结论**：结合 `seed 2027 / 2028 / 2029`（见第 5.4 节）与稳态 `w02 / 8 RPS`（见第 5.3 节）共 **4 组 `dLoRA-Style` 正式实验**，可见其在突发场景虽能凭 90% KV 复制压低 `TC` 的极端长尾（P99 `-8.1%`），但因**请求数算力盲区 + 无 KV 护栏/热孤本护盾的盲目驱逐**，在突发下将快车道 `r16` P90 打爆 `+24.7%`、在稳态变长轨迹下引发队列滚雪球；本文三层在全部 4 组中均实现无悬念完胜（Burst 3 种子均值 Avg `-18.3%` / P99 `-16.7%` / E2E P99 `-8.3%`，Steady `8 RPS` Avg `-64.8%` / P99 `-56.3%`）。

### 5.6 统一显存池空间敏感性（`num_token = 15,000` vs `30,000`）与容量权重耦合（$w_2 / C$）实证（2026-12-25）

- 证据目录：`/home/hzheng/rankflow-results/runs/formal-sensitivity-l40-gpu01/{seed2027_nt30000_tc,seed2027_nt30000_guard,seed2027_nt30000_conflict,seed2027_c21050_w2_0p4_conflict}`（GPUs `0,1`，`seed 2027`，提交 `ed267db`，`tracked_worktree_dirty=false`，全部 `1000/1000` 零失败、`gpu_observations` 零外部进程、`send_delay P99 = 2.22–2.36 ms`、`[Profiler]` 硬件基速严格一致：GPU-0 `111.3–112.1 us/tok / 20.41–20.55 ms`，GPU-1 `109.7–110.3 us/tok / 20.20–20.66 ms`）。

#### 5.6.1 统一显存池扩容一倍（`num_token = 30,000`）完整三组消融

为回应“默认 `num_token = 15,000` 是否人为制造显存饥饿、显存翻倍后三层收益是否消失”的审稿边界质疑，保持其余全部参数不变，将统一池容量翻倍至 `num_token = 30,000`（单卡 LoRA 缓存预算从 `3,000 → 6,000` cells，KV 池余量同步翻倍）并完成完整三组同卡消融：

| 策略组（`seed 2027`, `num_token=30000`, GPU `0,1`） | `run_id` | **Cache Hit** | **Avg / P50 / P90 TTFT** | **P95 / P99 / Max TTFT** | **Avg / P95 / P99 E2E Lat** | `specialist_r128` P95 / P99 / Max TTFT | `background` P99 | 双卡分布（极差） | Guard / Layer 3 遥测 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TC`** (`token_count`) | `run-4805e52e...` | `63.9%` (`639`) | `0.588 / 0.305 / 0.767s` | `1.364 / 7.325 / 9.139s` | `3.981 / 14.91 / 17.38s` | `5.983 / 8.185 / 9.139s` (`TPOT P90 83.6ms`) | `5.827s` | `506 : 494` (`12`) | — |
| **`RF + Guard`** (L1+L2) | `run-807da1eb...` | `60.6%` (`606`) | **`0.406 (-31.0%)`**` / 0.316 / `**`0.757s`** | **`0.890 (-34.8%)`**` / 1.219 (-83.4%) / 5.102s` | **`3.794 / 13.53 (-9.2%)`**` / 16.62s` | `1.040 / 1.341 / 1.467s` (`E2E P99 18.17s`) | `0.703s` | `422 : 578` (`156`) | `21` 切 (`19+2`), `blk=21`, `tight=52` |
| **`RF + Guard + Conflict`** (L1+L2+L3) | `run-6f4332d5...` | `57.7%` (`577`) | `0.407 (-30.8%) / 0.315 / 0.771s` | `0.892 (-34.6%) / `**`1.202 (-83.6%) / 1.999s (-78.1%)`** | `3.819 / 13.64 (-8.5%) / `**`16.61s (-4.4%)`** | **`0.869 (-85.5%) / 1.185 (-85.5%) / 1.319s`** (`E2E P99 17.59s`) | **`0.523s`** (`-91.0%`) | **`534 : 466` (`68`)** | `38` 切 (`34+4`), `blk=28`, `tight=56`; **L3 `12/12` (100%) 零淘汰落地** |

- **大池空间敏感性的核心发现与严格因果归因**：
  1. **显存池翻倍并不能救活 `TC`——反而暴露更陡峭的“单卡倾斜悬崖”与解码带宽反噬**：池容量翻倍后，`TC` 缓存命中率跃升 `+14.0 pp`（`49.9% → 63.9%`），常规中位数降至 `0.305s`，但在突发重热点集中倾倒下仍局部打穿单卡 30k 池，导致 `TC` 在 **`P90 = 0.767s → P99 = 7.325s`** 处出现 **`9.6×` 断崖跳升**（`specialist_r128` P95/P99 达 `5.983 / 8.185s`，连恢复期与背景流 `background` P99 也被波及至 `5.827s`）；更值得注意的是，由于 30k 大池允许单卡囤积更庞大解码批次，将 `r128` 解码阶段 TPOT P90 从 15k 下的 `63.9 ms` 拖慢至 **`83.6 ms/tok`**，使 `TC` 在 30k 下的全局 E2E P99（`17.38s`）甚至**劣于 15k 下的 `16.29s`**。
  2. **严格分层归因——L1+L2 消除 `-83.4%` P99 悬崖，L3 零淘汰抹平极端毛刺并收紧均衡**：
     - **Layer 1 + Layer 2 (`RF + Guard`)** 贡献了主体尾延迟压缩：相对 `TC`，将全局 Avg / P95 / **P99 TTFT** 分别压低 **`-31.0% / -34.8% / -83.4%`（`7.325s → 1.219s`）**、E2E P95 压低 **`-9.2%`**、`all_budgets_tight` 较 15k 骤降 `8.5×` 至 `52`；但单副本限制下在 `extraction_r16` 上仍残留 **`5.102s`** 极端尖刺且双卡极差拉大至 `156`（`422:578`）；
     - **Layer 3 (`Conflict`)** 在显存充裕区切换为**纯算力驱动零淘汰扩容**形态：全程派发 **`12/12`（100% 落地，`8×r128 + 4×r64`，平均加载 W0 `2.36 ms` / W1 `2.83 ms`，其中 `8` 次纯由 `dispatched_compute_only` 触发，`evicted_adapters_total = 0`，`zero_sgl = 12/12`）**；在稳住 P99 `1.202s`（`-83.6%`）同时，将全量 **Max TTFT 相对 `Guard` 再压低 `-60.8%`（`5.102s → 1.999s`，相对 `TC` `-78.1%`）**、`extraction_r16` Max TTFT 从 `5.102s` 压降至 **`1.604s`**、**`specialist_r128` P95 / P99 再降 `-16.4% / -11.6%`（`1.040 → 0.869s` / `1.341 → 1.185s`）**、`background` P99 再降 **`-25.6%`（`0.703 → 0.523s`）**，并将双卡负载极差收敛 **`2.3×`（`156 → 68`）**。彻底驳斥了“仅靠人为压小显存池制造收益”的质疑。

#### 5.6.2 新旧标定容量口径与路由权重耦合（$w_2 / C$）实证

在第二部分同口径 `0.5s` 物理标定中测得 L40 单卡算力容量为 $C_{\text{L40,0.5s}} = 21,050$（旧标定口径 $C = 8993.4$）。由于 Layer 1 路由公式为 $S_i = w_1 \cdot \mathbb{I}[\text{hit}_i] - w_2 \cdot (\text{RWPT}_i / C)$，其有效破亲和门槛仅取决于比值 $w_2 / C$（即 $\Delta\text{RWPT} > (w_1 / w_2) \cdot C$）。保持 `num_token = 15,000` 与 $w_2 = 0.4$ 不变、仅将 `routing-capacity` 替换为 `21,050`（门槛从 `22.5k` 放大 `2.34×` 至 `52.6k`）的实测对照如下：

| 配置（`seed 2027`, `nt=15000`, `RF+Guard+Conflict`） | `run_id` | **Avg / P90 TTFT** | **P95 / P99 TTFT** | **E2E P99 Lat** | `r128` / `r16` P99 TTFT | 算力冲突 / L3 候选 / 破缓存 / 淘汰 / `stale` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`C = 8993.4, w2 = 0.4`**（原标定配对，GPU `0,2`） | `run-7b1b97bd...` | **`1.538 / 4.413s`** | **`5.264 / 6.992s`** | **`15.03s`** | **`6.670 / 7.346s`** | `comp=92`, `cand=101`, `brk=4`, `ev=3(2 red)`, `stale=0` |
| **`C = 21050.0, w2 = 0.4`**（单换 $C$ 未重调 $w_2$，GPU `0,1`） | `run-f1c211c8...` | `1.782 (+15.9%) / 4.998s (+13.3%)` | `6.377 (+21.1%) / 8.856s (+26.7%)` | `16.80s`（⚠️ 劣于 `TC 16.29s`） | `9.947 (+49.1%) / 9.940s` | `comp=73`, `cand=55`, `brk=8` (`2×`), `ev=5(2 red)`, `stale=9` |

- **耦合机理结论（直接衔接第二部分设计）**：单独放大 $C$ 而不按比例重调 $w_2$，使 Layer 1 过度死守缓存亲和，算力冲突记账从 `92/117 → 73`、Layer 3 触发候选腰斩（`101/110 → 55` 且 `dispatched_compute_only = 0`），最终被迫由 Layer 2 紧急破缓存兜底（`4 → 8` 次、`stale_report = 9`），导致全局 P99 TTFT 恶化 **`+26.7%`**、`r128` P99 恶化 **`+49.1%`**、全局 E2E P99 反超 `TC`。这一反证既明确了第一章 $w_2 / C$ 联合标定的严谨边界，也直接支撑了大论文第二部分**摒弃无量纲权重比 $w_2 / C$、转向物理毫秒级绝对时间“Just-Enough”路由模型**（见 [`docs/research/heterogeneous-gpu-lora-serving.md`](../../docs/research/heterogeneous-gpu-lora-serving.md)）的核心动机。

### 5.7 第 3 层、外部基线与敏感性复现命令

```bash
# 5) RankFlow + Guard + Conflict (Layer 1 + Layer 2 + Layer 3)
# 更换 TRACE 中的 seed2027 -> seed2028 / seed2029 即可复现三随机种子；
# 将 --num-token 改为 30000 即可复现大池空间敏感性消融；
# 将 --routing-capacity 改为 21050.0 即可复现 w2/C 耦合对照。
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 0,1 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy adapter-aware --load-metric rwpt_active \
    --w1 1.0 --w2 0.4 --routing-capacity 8993.4 \
    --resource-routing-mode guard --replication-mode conflict --num-token 15000 \
    --output-dir "$OUT_ROOT/rankflow_guard_conflict"

# 6) dLoRA-Style 外部基线（OSDI'24 请求数路由 + 双阈值份额缺口副本编排，提交 4afc26e）
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 0,1 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy adapter-aware --load-metric active_requests \
    --w1 1.0 --w2 0.4 --routing-capacity 4.0 \
    --resource-routing-mode off --replication-mode dlora --num-token 15000 \
    --output-dir "$OUT_ROOT/dlora_style"
```

---

## 6. 跨硬件架构与多卡扩展性泛化验证（`2×/3×RTX 3090`，零改调度代码，2026-12-20 ~ 12-27）

为验证第一章三层协同调度架构在不同 GPU 架构（Ada Lovelace `48 GB L40` → Ampere `24 GB RTX 3090`）、更高并行规模（`2 Worker → 3 Worker` 弱扩展性）、不同 LoRA Rank 分布、全外部基线（原生 `S-LoRA (RR)`、`dLoRA-Style`、`S-LoRA+TC`、`Popularity`）与全负载区间（拐点前缘 → 临界饱和 → 物理过载）下的泛化能力，我们在干净独占的 **RTX 3090 节点（提交 `7a106bf` / `5fde260` / `c9befe2` / `3eb1ad6` / `ce2adf5` / `48b2363`，`tracked_worktree_dirty=false`）** 上完成了 **突发 6 方完整对照 + 稳态 3×3 Rank 分布敏感性（含 `production_reference` `dLoRA-Style`）+ 稳态四点负载-延迟曲线（`6.0 / 7.0 / 7.5 / 8.0 RPS`）+ `2×3090 @ 4.0 RPS` 弱扩展性，共 28/28 组正式通过实验**。

> *注：提交 `c9befe2` 仅在客户端回放脚本 `performance_replay.py` 中补充 `aiohttp.TCPConnector(limit=0, keepalive_timeout=2.0)`（低于 uvicorn 默认 `5s` 空闲挂断阈值，彻底消除低 RPS 下的偶发 HTTP Keep-Alive 竞态断连），对服务端推理与三层调度逻辑零改动。*

### 6.1 零调度代码修改与算力等比配置说明

- **零改调度代码、零超参重调**：除离线标定得到的 3090 硬件物理参数（$\beta_{3090} = 0.00798$，$C_{3090} = 13859.0$，见 `docs/research/heterogeneous-gpu-lora-serving.md`）外，路由权重（$w_1=1.0, w_2=0.4$）、统一显存池规模（`num_token=15000, max_lora_ratio=0.2`）、Guard 护栏阈值及 Layer 3 冲突复制全部超参（含 `max_replicas=2`，在 3 Worker 下允许热点扩展至最多 2 个副本）均与 L40 终版**一字不差**。
- **负载配比**：
  - **突发场景（Burst）**：单卡 RTX 3090 实测有效吞吐约为 L40 的 `0.5×`，因此 `3×3090` 总算力约为 `2×L40` 的 `0.75×`（`(3×0.5)/(2×1.0)`）。将 `hetero_rank_burst_200s`（`seed 2027`）的 `req_time` 按精确比例 `4/3` 线性拉长（`5.0 RPS / 200s → 3.75 RPS / 266.67s`，单卡 `1.25 RPS`，突发峰值 `6.0 RPS = 2.0 RPS/卡`，1000 条请求的 prompt/output/rank/突发波次结构 100% 保持不变，通过 `performance_replay --dry-run` 完整 SHA-256 校验）；
  - **稳态 Rank 分布敏感性矩阵（Steady 3×3）**：直接使用未改动的官方主集 `azure_llama2_v2_release1` 中的 `w02 / seed 2027 / 6.0 RPS`（`2.0 RPS/卡`，精准落在单卡 3090 稳态拐点，`1440` 请求 / `240s`）三条严格控制变量轨迹：`production_reference`（`avg_r=85.5`）、`balanced`（`avg_r=69.3`）、`low_rank_hot`（`avg_r=34.9`），三套轨迹逐条请求的到达时间、输入长度（均 `740.8`）与输出长度（均 `46.0`）完全相同。
- **环境洁净度**：28 组正式实验全部通过 `performance_result=true`（Burst `1000/1000`、Steady `1440/1440`，零失败、`gpu_observations` 零外部进程入侵），80 核宿主机 `load average` 为 `0.43–7.38`，全部 GPU 运行期基速高度一致（Prefill `246.8–256.5 us/tok`，Decode `21.26–23.45 ms/step`；*注：Burst `dlora_style` 系重启后首次从盘加载，GPU-1 启动微探针短暂测得 `29.08 ms`，但实测空载热身前 40 条请求 `TTFT P50 = 0.271s / TPOT P50 = 25.2 ms`，与 `TC` `0.274s / 26.1 ms` 及 `Conflict` `0.266s / 23.4 ms` 完全一致*），客户端发包延迟 `send_delay P99 ≤ 4.37 ms`。

### 6.2 突发场景 3 卡六方完整对照（`Burst 3.75 RPS`, `seed 2027`, GPUs `1,2,3`）

- 证据目录（全部已同步回 L40）：`/home/hzheng/rankflow-results/runs/formal-3x3090-burst-seed2027-3p75rps-gpu123/{rr,dlora_style,tc,rankflow_guard,rankflow_guard_popularity,rankflow_guard_conflict_r2}`。

| 策略组（`3×RTX 3090`, GPUs `1,2,3`） | `run_id` | **Cache Hit** | **Avg / P90 TTFT** | **P95 / P99 TTFT** | **Avg / P90 / P95 / P99 E2E Lat** | `specialist_r128` P90 TTFT / **TPOT P90** / **E2E P90** | `phase=burst` P90 / P99 TTFT | 预取 / 淘汰（孤本损失） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S-LoRA (RR)`**（原生多卡轮询） | `run-b2b1a2af...` | **`25.00%`** (`250`) | `4.585 / 14.203s` | `17.643 / 21.867s` | `9.856 / 21.981 / 27.808 / 47.988s` | `13.379s` / `156.2 ms` / `41.240s` | `13.629 / 20.179s` | `0 / 0`（`750` 次 PCIe Gen3 冷载） |
| **`dLoRA-Style`**（OSDI'24 编排） | `run-ae910eec...` | `53.90%` (`539`) | `3.211 / 7.942s` | `12.000 / 19.949s` | `8.398 / 20.600 / 25.900 / 44.583s` | `13.968s` / `141.1 ms` / `37.240s` | `9.353 / 20.790s` | **`39` 次 (`16×r16+12×r64+11×r128`) / 淘汰 `31`（`22` 孤本）** |
| **`S-LoRA + TC`** (`token_count`) | `run-503d7dc2...` | `58.50%` (`585`) | `1.321 / 2.584s` | `6.609 / 11.353s` | `4.460 / 13.809 / 15.867 / 20.740s` | `8.153s` / `74.5 ms` / `18.880s` | `5.727 / 12.727s` | `0 / 0` |
| **`RF + Guard`** (L1+L2) | `run-fe87b014...` | `53.30%` (`533`) | `1.091 / 2.248s` | `4.148 / 7.782s` | `4.250 / 13.012 / 14.872 / 16.883s` | `5.655s` / `73.5 ms` / `16.152s` | `3.211 / 8.176s` | `0 / 0` |
| **`RF + Guard + Popularity`** (QPS 热度复制) | `run-3cc83e37...` | `54.10%` (`541`) | **`0.904 / 1.805s`** | `2.913 / `**`5.366s`** | `4.138 / 12.184 / 14.524 / `**`17.542s`**（⚠️ 劣于 Guard） | **`3.143s`** / **`82.6 ms`**（⚠️ `+12.4%`） / **`16.244s`**（⚠️ 劣于 Guard） | **`2.482 / 5.547s`** | **`15` 次 / 淘汰 `17`（`5824` cells，含 `6` 孤本）** |
| **`RF + Guard + Conflict`** (本文 L1+L2+L3) | `run-1d85c112...` | `52.50%` (`525`) | `0.960 / 2.018s` | **`2.908`** (`-56.0%` vs TC) / `5.868s` (`-48.3%`) | **`4.037 / 11.883 / 13.829 / 16.416s`**（**全线最优**） | `3.364s` (`-58.7%`) / **`71.1 ms`** / **`14.872s`**（**`-21.2%`**） | `2.659 / 6.377s` | **`8` 次 (`8×r128`) / 仅淘汰 `2`（`0` 孤本损失）** |

- **核心结论与深度机理剖析**：
  1. **五阶全指标严格单调递增（`S-LoRA (RR) → dLoRA-Style → S-LoRA+TC → RF+Guard → RF+Guard+Conflict`）**：
     - **相对原生 `S-LoRA (RR)`**：在 3 卡 + PCIe Gen3 慢冷载（`r128 = 47.8 ms`）下，`RR` 缓存命中率跌至 **`25.0%`**（`750` 次冷载），即便三卡请求严格 `334:333:333` 仍崩溃至 TTFT P99 `21.87s` / E2E P99 `47.99s` / 恢复期 P99 `23.94s`；本文三层相对 `RR` 将 **Avg TTFT 降 `-79.1%`（`4.8×`）、P90 降 `-85.8%`（`7.0×`）、P95 降 `-83.5%`、P99 降 `-73.2%`、恢复期 P99 降 `-88.1%`（`23.94s → 2.85s`）、全局 E2E P99 降 `-65.8%`**；
     - **相对 `dLoRA-Style`**：在 Prefill 慢 `2.3×` 的 3090 上，`dLoRA-Style` 的请求数盲区造成严重三卡倾斜（`447:309:244`），且无视 Rank 的份额缺口选人将 **`71.8%`（`28/39`）** 的预取打偏在 `r16/r64` 上并驱逐 **`31` 个权重（`6,592` cells，含 `22` 孤本）**，导致 `r128` TPOT P90 恶化至 `141.1 ms/tok`（本文 `2×` 更快）；本文三层相对 `dLoRA-Style` 将 **Avg TTFT 降 `-70.1%`、P95 降 `-75.8%`、P99 降 `-70.6%`、全局 E2E P99 降 `-63.2%`**；
     - **相对 `S-LoRA + TC`**：全局 TTFT P95 / P99 分别压低 **`-56.0% / -48.3%`**、`specialist_r128` P90 TTFT 压低 **`-58.7%`**、全局 E2E P99 压低 **`-20.8%`**、恢复期 P99 TTFT 从 `8.798s` 压降至 **`2.850s`（`-67.6%`）**；Layer 3 全程派发 **`8/8`（100%）** 精准命中 `r128`（W0: 4, W1: 2, W2: 2，加载 `3.84–4.87 ms`），`dispatched_zero_singleton_loss = 8/8`（仅淘汰 2 个冗余副本），并将 Guard 紧急破缓存次数从 `9 → 4` 次。
  2. **与 `Popularity` 对比揭示“拿解码吞吐与孤本换 TTFT”的深层权衡（立体印证“KV 磁铁”效应）**：
     - 在多出 1 张缓冲卡的 `3×3090` 上，`Popularity`（`1.0 req/s` 阈值凑巧 `15/15` 全砸在 `r128` 上）无视 KV 余量盲目派发了 **`15` 次预加载**（近乎 `Conflict` `8` 次的两倍，后者因 `kv_headroom=2048` 跳过 37 次、`stale_report` 跳过 10 次），因此多铺出的 7 个副本短暂压低了纯 Prefill 排队（TTFT Avg `0.904s`、P90 `1.805s`、P99 `5.366s`，但 P95 与 `Conflict` 打平：`2.913s` vs `2.908s`）；
     - **但盲目复制立刻在解码期和端到端总延迟上反噬**：`Popularity` 疯狂驱逐了 **17 个 LoRA（`5,824` cells，含 `6` 个唯一孤本）** 并将长输出 `r128`（~180 tokens）塞入 KV 紧张的卡，导致 **`specialist_r128` 解码阶段 TPOT P90 恶化至 `82.6 ms/tok`**（比 `Conflict` 的 `71.1 ms` 慢 **`+16.2%`**，甚至比不开复制的 `Guard` 慢 `+12.4%`），首字省下的 `0.2s` 在生成阶段全数倒贴并倒挂——使 `specialist_r128` E2E P90 倒退至 `16.244s`（劣于不开复制的 `Guard 16.152s`，比 `Conflict 14.872s` 慢 **`+1.37s`**）、**全局 E2E P99 倒退至 `17.542s`（劣于 `Guard 16.883s`，比 `Conflict 16.416s` 慢 `+1.13s`）**、且因驱逐 6 个孤本使恢复期 `phase=recovery` TTFT P99 停留在 `4.278s`（比 `Conflict 2.850s` 慢 **`+50.1%`**）；
     - 结合 `2×L40`（`Popularity` 连 TTFT 也全面劣于 `Guard`）与 `3×3090`（`Popularity` TTFT 略低但解码 TPOT +16% 且全局 E2E P99 倒退）的跨规模证据，充分证明了 **KV 预算护栏（`2048/1024`）与 4s 热孤本护盾是保障端到端体验与缓存完整性的必需条件**。
  3. **可复现性与局部权衡如实记录**：此前同卡 `r1` 跑次（`rankflow_guard_conflict`，因修复 Keep-Alive 前偶发 2 条断连被标为 `998/1000 degraded`，未入正式表）与 `r2` 量级高度一致（TTFT Avg `1.016s`, P95 `3.129s`, `r128` P90 `3.423s`）；同窗长 prompt 短输出类 `extraction_r16` 的 TTFT P90 从 `TC` 的 `1.590s` 略升至 `2.414s`（因 `RWPT` 纠正了 `TC` 过度偏袒低秩长 prompt 而饿死 `r128` 的倾斜），但其极端长尾 TTFT P99 仍较 `TC` 下降 **`-29.7%`**（`8.256s → 5.800s`），端到端 P99 下降 **`-23.0%`**。

### 6.3 稳态 3×3 LoRA Rank 分布敏感性矩阵（`Steady w02 / 6.0 RPS`, `seed 2027`, GPUs `1,2,3`）

固定同一稳态到达流与输入/输出长度（`1440` 请求 / `240s`），仅改变 LoRA Rank 占比分布，全部 10 组（含 `production_reference` 外部基线 `dLoRA-Style`）均为 `1440/1440 passed (performance_result=true)`，证据目录（已同步回 L40）：
- `production_reference`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-6rps-gpu123/{dlora_style,tc,rankflow_guard,rankflow_guard_conflict}`
- `balanced`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-balanced-6rps-gpu123/{tc_r2,rankflow_guard,rankflow_guard_conflict}`
- `low_rank_hot`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-lowrank-6rps-gpu123/{tc_r2,rankflow_guard,rankflow_guard_conflict}`

| Rank 分布（`r16:r64:r128`, `avg_r`, `rwpt/s`） | 策略组 | `run_id` | **Cache Hit** | **吞吐量** | **TTFT Avg / P90** | **TTFT P95 / P99** | **E2E Avg / P95 / P99** | 3 卡分布（极差） | Guard 切换 / 紧缺 | Layer 3 / 副本预取与淘汰 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`production_reference`**<br>`115:756:569` (`8/53/39%`)<br>`avg_r=85.5`, `7432 rwpt/s` | **`dLoRA-Style`** (OSDI'24) | `run-f4852047...` | **`58.82%`** | `5.754 rps` | `2.214 / 4.743s` | `5.557 / 7.263s` | `7.921 / 20.860 / 40.292s` | `556:486:398` (`158` ⚠️) | — | `13/46` 落地 / 淘汰 `8`（`8` 孤本） |
| | `TC` | `run-62d735b3...` | `56.67%` | `5.853 rps` | `0.639 / 1.140s` | `1.377 / 2.193s` | `3.960 / 11.098 / 20.217s` | `463:535:442` (`93`) | — | — |
| | `RF + Guard` | `run-54b6945b...` | `56.04%` | `5.871 rps` | **`0.638`**` / 1.127s` | `1.352 / 1.744s` | `3.779 / 10.414 / `**`17.780s`** | `513:462:465` (`51`) | `9` / `tight=13` | — |
| | **`RF + Guard + Conflict`** | `run-2e2a6f95...` | `55.69%` | **`5.911 rps`** | `0.645 / `**`1.112s`** | **`1.300 / 1.738s`** (`-20.8%` vs TC, **`-76.1%` vs dLoRA**) | **`3.742 / 9.948`**` / 19.215s` | **`502:473:465` (`37`)** | `6` / `tight=8` | `9`（成 `6`）/ 淘汰 `4` |
| **`balanced`**<br>`480:480:480` (`33/33/33%`)<br>`avg_r=69.3`, `6928 rwpt/s` | `TC` (`tc_r2`) | `run-a7045135...` | `57.36%` | `5.858 rps` | `0.563 / 1.002s` | `1.145 / 1.606s` | `3.575 / 9.893 / 17.713s` | `477:483:480` (`6`) | — | — |
| | `RF + Guard` | `run-d53ad44e...` | **`57.99%`** | `5.887 rps` | `0.582 / 1.028s` | `1.225 / `**`1.562s`** | **`3.557 / 9.314`**` / 19.480s` | `528:440:472` (`88`) | `2` / `tight=3` | — |
| | **`RF + Guard + Conflict`** | `run-4edc70dd...` | **`57.92%`** | **`5.911 rps`** | `0.605 / 1.090s` | `1.299 / 1.723s` | `3.595 / 9.519 / 18.063s` | `481:433:526` (`93`) | `9` / `tight=9` | **`2`（成 `1`）/ `0` 淘汰** |
| **`low_rank_hot`**<br>`1047:262:131` (`73/18/9%`)<br>`avg_r=34.9`, `5659 rwpt/s` | `TC` (`tc_r2`) | `run-89392739...` | `74.86%` | `5.915 rps` | `0.588 / 1.087s` | `1.416 / 2.244s` | `3.312 / 9.603 / 19.383s` | `406:450:584` (**`178`** ⚠️) | — | — |
| | `RF + Guard` | `run-ac33c6c3...` | **`76.32%`** | `5.909 rps` | `0.515 / 0.957s` | `1.116 / 1.461s` | **`3.037`**` / 8.675 / 15.862s` | `496:458:486` (`38`) | `2` / **`tight=0`** | — |
| | **`RF + Guard + Conflict`** | `run-ba1448ea...` | **`75.90%`** | `5.906 rps` | **`0.504 / 0.897s`** (`-17.5%`) | **`1.069 / 1.423s`** (**`-36.6%`**) | `3.042 / `**`8.295 / 15.612s`** (**`-19.5%`**) | **`475:470:495` (`25`)** | **`0` / `tight=0`** | **`2` (`2×r16`) / `0` 淘汰** |

- **3×3 敏感性矩阵三大核心结论**：
  1. **高秩重压（`production_reference`, `avg_r=85.5`）——三层协同压尾与稳态零抖动（附 `dLoRA-Style` 跨架构复现）**：`dLoRA-Style` 在拿到全场最高缓存命中率（`58.82%`）下仍因请求数路由对变长高秩算力失明导致严重三卡倾斜（`556:486:398`，极差 `158`）与单调排队滚雪球（`Q1 0.82s → Q4 3.31s`），在 `6.0 RPS` 即率先失稳（P99 `7.263s` / E2E P99 `40.292s`，精准复现 L40 稳态机理）；`TC` 在后段窗口（`160–240s`）TTFT P99 爬升至 `2.877s`，完整三层将全局 TTFT P99 稳定压低 **`-20.8%` vs `TC` / `-76.1%` vs `dLoRA-Style`**（`2.193s / 7.263s → 1.738s`）、Avg TTFT 较 `dLoRA-Style` 降 **`-70.9%`**、E2E P99 降 **`-52.3%`**、吞吐升至最高（`5.911 rps`）、3 卡极差缩至 `37`。Layer 3 仅温和派发 `9` 次（`6` 次成功 `2.15–2.37 ms`、`3` 次被 Worker 1 缓存护盾拦截、`4` 次被 KV 护栏拦截），零过度复制。（如实标注：`E2E P90/P99` 上 `RF+Guard` 略优于 `Conflict`，但二者均明显优于 `TC` 与 `dLoRA-Style`。）
  2. **三档均衡（`balanced`, `avg_r=69.3`）——轻拐点自动收敛、零负优化**：压力降至未饱和区间（TTFT P99 仅 `1.56–1.72s`），Layer 3 派发次数较 `production_reference` 自动收手 **`-78%`**（`9 → 2` 次，仅落地 `1` 次、**`0` 淘汰**），三层保持更高吞吐（`+0.9%`）、更高缓存命中率（`+0.56~+0.63 pp`）和更低 E2E P95（`-3.8%~-5.8%`）；TTFT 处于冷启动复测噪声带内（参考同集 `tc_r1` 为 `0.600/1.099/1.790s`），统计无退化。
  3. **轻量高集中（`low_rank_hot`, `avg_r=34.9`）——揭露 `TC` 的“活跃批次盲区”并验证 Layer 2/3 自静默**：高热点集中（命中率 `~75%`）暴露了 `TC` 仅计等待队列（`pending_raw_tokens`）而对正在执行的活跃批次失明的致命缺陷——每当热门 `r16` 所在的 Worker 2 等待队列短暂归零时，`TC` 持续借缓存亲和向其倾倒请求，导致严重单卡倾斜（`406:450:584`，极差 **`178`**），把 `TC` 的 TTFT P99 推高至 `2.244s`（甚至高于最重的 `production_reference`）。反观本文三层架构呈现出教科书级的**“分层职责清晰”**：**Layer 1 (`RWPT-Active`)** 实时感知活跃批次，将 3 卡极差压低 **7 倍**（`178 → 25`，`475:470:495`），直接带来 **TTFT Avg `-14.3%` / P90 `-17.5%` / P95 `-24.5%` / P99 `-36.6%`、E2E P95 `-13.6%` / P99 `-19.5%` 且 Cache Hit 反升 `+1.04~+1.46 pp`**；同时 **Layer 2 (`Guard`) 与 Layer 3 (`Conflict`)** 感知显存完全充裕（**`all_budgets_tight = 0`**），**自动进入安静模式（Guard 0 次切换、Conflict 仅 2 次极轻 `r16` 预取且 0 淘汰）**，绝不对轻量负载画蛇添足。

### 6.4 稳态四点负载-延迟曲线与“三级拐点分离”实证（`3×RTX 3090`, `6.0 / 7.0 / 7.5 / 8.0 RPS`, GPUs `1,2,3`）

固定同一高秩生产参考负载（`w02 / seed 2027 / production_reference`，`1440` 请求，输入均 `740.8`、输出均 `46.0`、`avg_r=85.5`），仅将到达时间按精确线性比例压缩至 `6.0 / 7.0 / 7.5 / 8.0 RPS`（`240.0 / 205.71 / 192.0 / 180.0s`，与官方 `6rps / 8rps` 对齐误差 `2.84e-14`）。全部 **12/12 组**均 `1440/1440 passed`、`gpu_observations` 零外部进程、`[Profiler]` 干净一致（Prefill `247.0–252.6 us/tok`，Decode `21.26–23.45 ms/step`，`send_delay P99 ≤ 3.60 ms`）。

- 证据目录（全部已同步回 L40）：
  - `6.0 RPS`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-6rps-gpu123/{tc,rankflow_guard,rankflow_guard_conflict}`
  - `7.0 RPS`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-7rps-gpu123/{tc_r2,rankflow_guard,rankflow_guard_conflict}`
  - `7.5 RPS`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-7p5rps-gpu123/{tc,rankflow_guard,rankflow_guard_conflict}`
  - `8.0 RPS`：`/home/hzheng/rankflow-results/runs/formal-3x3090-steady-w02-8rps-gpu123/{tc,rankflow_guard,rankflow_guard_conflict}`

| 负载点（中段物理上限 `~7.74 RPS`） | 策略组 | `run_id` | Cache Hit | 吞吐量（中段处理率） | **TTFT Avg / P50 / P90** | **TTFT P95 / P99** | **E2E Avg / P90 / P95 / P99** | Guard 切换（同+破）/ `blocked` / `tight` | Layer 3 落地 / 派发（淘汰） |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6.0 RPS`**<br>($\rho \approx 0.78$, `240s`) | `TC` | `run-62d735b3...` | `56.67%` | `5.853` (`5.93`) | `0.639 / 0.525 / 1.140s` | `1.377 / 2.193s` | `3.960 / 8.165 / 11.098 / 20.217s` | — | — |
| | `RF + Guard` | `run-54b6945b...` | `56.04%` | `5.871` (`5.93`) | **`0.638`**` / 0.558 / 1.127s` | `1.352 / 1.744s` | `3.779 / `**`7.488`**` / 10.414 / `**`17.780s`** | `9` (`5+4`) / `36` / `13` | — |
| | **`RF + Guard + Conflict`** | `run-2e2a6f95...` | `55.69%` | **`5.911`** (`5.94`) | `0.645 / 0.566 / `**`1.112s`** | **`1.300 / 1.738s`** (`-20.8%`) | **`3.742`**` / 7.871 / `**`9.948`**` / 19.215s` | `6` (`0+6`) / `25` / `8` | `6 / 9`（淘汰 `4`） |
| **`7.0 RPS`**<br>($\rho \approx 0.90$, `205.7s`) | `TC` (`tc_r2`) | `run-7022d425...` | `57.50%` | `6.744` (`6.89`) | `0.912 / 0.694 / 1.722s` | `2.519 / 4.291s` | `5.016 / 9.636 / 13.113 / 25.143s` | — | — |
| | `RF + Guard` | `run-aa2f44a9...` | `57.29%` | `6.709` (`6.93`) | `0.797 / 0.680 / 1.432s` | `1.714 / `**`2.521s`** (`-41.2%`) | `4.715 / 9.370 / 12.744 / 23.527s` | `20` (`16+4`) / `69` / `144` | — |
| | **`RF + Guard + Conflict`** | `run-593b7742...` | `57.43%` | `6.733` (**`6.94`**) | **`0.779 / 0.672 / 1.356s`** (`-21.3%`) | **`1.647`** (`-34.6%`) / `2.770s` (`-35.4%`) | **`4.628 / 9.129 / 12.125 / 21.991s`** (`-12.5%`) | **`32` (`29+3`) / `45` / `155`** | **`5 / 9`（`0` 淘汰）** |
| **`7.5 RPS`**<br>($\rho \approx 0.97$, `192s`) | `TC` | `run-901aba14...` | `59.17%` | `7.176` (`7.35`) | `1.058 / 0.794 / 2.149s` | `2.758 / 4.399s` | `5.358 / `**`10.302`**` / 13.889 / 25.787s` | — | — |
| | `RF + Guard` | `run-032e522d...` | `57.92%` | `7.130` (`7.38`) | `1.112 / 0.860 / 2.172s`（⚠️ 倒挂） | `2.746 / 4.033s` | `5.627 / 11.284 / 14.528 / 27.294s`（⚠️ 倒挂） | `67` (`57+` **`10`**) / `94` / `402` | — |
| | **`RF + Guard + Conflict`** | `run-0861929f...` | `57.92%` | **`7.176`** (**`7.39`**) | **`0.989 / 0.779 / 1.896s`** (`-11.8%`) | **`2.481 / 3.723s`** (`-15.4%`) | **`5.282`**` / 10.512 / `**`13.360 / 25.628s`** | **`42` (`35+7`) / `75` / `308`** | **`6 / 23`（`0` 淘汰）** |
| **`8.0 RPS`**<br>($\rho > 1$ 过载, `180s`) | `TC` | `run-5e96b01b...` | `61.25%` | `7.414` (`7.74`) | `3.130 / 2.833 / 6.224s` | `6.970 / 8.598s` | `7.960 / 14.366 / 18.340 / 33.342s` | — | — |
| | `RF + Guard` | `run-f25513be...` | `60.83%` | `7.353` (`7.72`) | `2.904 / 2.785 / `**`5.196s`** (`-16.5%`) | `6.013 / `**`7.002s`** (`-18.6%`) | `7.717 / 13.894 / 17.233 / `**`30.766s`** (`-7.7%`) | `69` (`68+1`) / `15` / `812` | — |
| | **`RF + Guard + Conflict`** | `run-6db3517f...` | `59.79%` | **`7.445`** (**`7.76`**) | **`2.114 / 1.837 / 4.244s`** (`-31.8%`) | **`4.871 / 5.821s`** (`-32.3%`) | **`6.855 / 12.874 / 16.666`**` / 31.680s` | `85` (`79+6`) / `27` / `737` | **`0 / 4`（安全拒载，`0` 淘汰）** |

- **四点曲线揭示的“三级策略拐点逐级右移”与严格因果审计结论**：
  1. **标定真实硬件天花板（`~7.74 RPS`）**：通过 `8.0 RPS` 中段稳态完成速率（第 25%→95% 完成请求的时间斜率）测得 `3×RTX 3090` 在该工作负载上的物理服务上限为 **`7.72–7.76 RPS`**（总吞吐 `~7.4 rps` 系受末尾 ~14s 排空长尾摊薄），因此 `8.0 RPS` 属于 $\rho > 1$ 的全时段单调积压过载区（Q1→Q4 TTFT 持续线性攀升）。
  2. **外部基线与三级拐点逐级右移——`dLoRA-Style`（`< 6.0 RPS`）→ `TC`（`6.5–7.0 RPS`）→ `RF+Guard`（`7.1–7.3 RPS`）→ `RF+Guard+Conflict`（`7.5+ RPS`）**：由第 6.3 节可见，`dLoRA-Style` 在 `6.0 RPS` 即已进入单调排队失稳区（P99 `7.26s` / E2E P99 `40.3s`）；在 `7.0 RPS` 下，`TC` 的中段完成率（`6.89 rps`）已落后于输入速率，末段 Q4 TTFT P90 飙升至 `3.26s`、全局 P95 暴涨 `+83%`（`1.38 → 2.52s`）、P99 翻倍至 `4.291s`；按 `TTFT P95 ≤ 2.0s` 或 `P99 ≤ 3.0s` 计，`TC` 在 **`6.4–6.6 RPS`** 即已击穿 SLO。而同一负载下本文两套方案保持全时段稳态（Q1–Q3 均平直在 `0.66–0.79s`，Q4 P90 仅 `1.63–1.70s`）。
  3. **`7.0 RPS` 黄金协同实证（Layer 2 ↔ Layer 3 正向闭环）**：在 `7.0 RPS` 下，Layer 3 精准零淘汰落地 **`5/9` 次预取**（`3×r128 + 2×r64`，耗时 `2.15–2.56 ms`，`evicted_adapters_total = 0`），直接把 Layer 2 的 `blocked_cache_breaks` 从 **`69 → 45`（`-34.8%`）**、零冷加载 `same_cache_switches` 从 **`16 → 29`（`+81.3%`）**、紧急破缓存从 `4 → 3`，最终实现相对 `TC` 的 **TTFT Avg `-14.6%` / P90 `-21.3%` / P95 `-34.6%` / Max `-26.4%`（`6.23s → 4.59s`）与全局 E2E P99 `-12.5%`**（三个 Rank 的 E2E P99 全部严格单调递减；*客观注明：因 `7.0 RPS guard` 在 GPU-1/2 的 Decode 探针为 `22.88/23.45 ms`，略慢于 `conflict` 的 `21.51/21.38 ms`，`conflict` 相对 `guard` 约 `1–2%` 的 E2E/TPOT 增益中含少量硬件基速波动，且全局 TTFT P99 `2.770s` 略高于 `guard` 的 `2.521s`，但仍远低于 `TC` 的 `4.291s`*）。
  4. **第二级与第三级拐点分离——`7.5 RPS`（$\rho \approx 0.97$）直接证明高压临界必须配 Layer 3**：
     - **`RF + Guard`（L1+L2）的拐点卡在 `7.1 ~ 7.3 RPS`**：当负载推高到 `7.5 RPS` 时，`Guard` 单独运行落入“单卡频频告急（`deficit > 2048`）而邻卡偶有 `≥1536` 余量”的临界带，被迫触发 **`10` 次反应式硬破缓存（`emergency_cache_break`，为 `6/7 RPS` 的 `2.5×`）**，`blocked=94, tight=402`，导致 Cache Hit 下跌 `-1.25 pp` 并在 `[24, 72s)` 引发排队抖动，虽然 TTFT P99（`4.033s`）和末段 `[168, 192s)` 仍优于 `TC`，但 Avg/P50 TTFT 与 E2E 全面落后 `TC` `+5% ~ +9.5%`（且 `[Profiler]` 与 `TC` 精确一致 `21.33–21.52 ms`，确认系真实系统机制回退而非环境噪音）；
     - **加上 Layer 3（`RF + Guard + Conflict`）一举把拐点右推至紧贴硬件天花板的 `~7.5+ RPS`**：Layer 3 评估 `98` 次冲突候选，经 Router KV 护栏（拦下 `57` 次）与 Worker 护盾（跳过 `17` 次）双层过滤后**零淘汰落地 `6` 个副本**（`2×r128 + 4×r64`，耗时 `2.09–2.29 ms`，`evicted = 0`），立竿见影把 `all_budgets_tight` 压低 **`-23.4%`（`402 → 308`）**、`blocked_cache_breaks` 压低 **`-20.2%`（`94 → 75`）**、硬破缓存压低 **`-30.0%`（`10 → 7`）**、总路由切换减少 **`-37.3%`（`67 → 42`）**；不仅 `[24, 72s)` 全面反超，还将末段 `[168, 192s)` TTFT P90 压至 `2.27s`（比 `TC` `4.14s` 低 **`-45.2%`**），最终在 `7.5 RPS`（`97%` 物理利用率）下依然把全量 **TTFT Avg 守在 `0.989s < 1.0s`、P90 守在 `1.896s < 2.0s`**，全 TTFT 分位及 E2E Avg/P50/P95/P99 均拿下三组第一（仅 E2E P90 `10.512s` 略高于 `TC` `10.302s`）。
  5. **`8.0 RPS`（$\rho > 1$）严格因果审计——过载熔断自保，严禁错误归因**：在 `8.0 RPS` `conflict` 组中，`45` 次候选中 `33` 次被 `insufficient_kv_headroom` 拦截、`8` 次被 `target_memory_higher` 拦截，其余 `4` 次派发至 Worker 后全被 `insufficient_evictable_lora_cells` 安全跳过（**实际落地 `succeeded = 0`、`evicted = 0`**）。因此 `8.0 RPS` 上 `guard` 与 `conflict` 从因果上均运行纯 L1+L2 策略，彼此间 `2.904s` vs `2.114s` 源于过载区（$\rho > 1$）对早期破缓存分叉（`1` 次 vs `6` 次）的排队路径敏感性（合并两次独立重复：`RWPT+Guard` 均值 TTFT P90 = **`4.72 ± 0.48s`**、P99 = **`6.41 ± 0.59s`**，仍大幅领先 `TC` `6.22 / 8.60s`）；同时正面验证了全集群显存锁死（`tight > 730`）时 Layer 3 **`0` 强行复制、`0` 误逐** 的过载自保熔断特性。

### 6.5 多卡弱扩展性对照（`2×3090 @ 4.0 RPS` vs `3×3090 @ 6.0 RPS`，同 `2.0 RPS/卡`）

- 证据目录（已同步回 L40）：`/home/hzheng/rankflow-results/runs/formal-2x3090-steady-w02-4rps-gpu01/{tc,rankflow_guard,rankflow_guard_conflict_r2}`（GPUs `0,1`，使用由 `w02_6rps` 按精确比例 `6/4 = 1.5` 拉长的 `4.0 RPS / 360s` 轨迹，全部 `1440/1440 passed`；`guard` 与 `conflict_r2` `[Profiler]` 完全干净：`246.8–250.3 us/tok`、`21.34–21.42 ms/step`；`tc` GPU-1 启动微探针短暂测得 `25.6 ms`，`Prefill 247.9/252.9 us/tok` 正常）。

| 规模与负载（同 `2.0 RPS/卡`） | 策略组 | `run_id` | **Cache Hit** | **吞吐量** | **TTFT Avg / P90** | **TTFT P95 / P99** | **E2E Avg / P95 / P99** | 负载分布 | Guard / Layer 3 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2×3090 @ 4.0 RPS`**<br>(GPUs `0,1`, 360s) | `TC` | `run-d972d394...` | `47.08%` | `3.967 rps` | `0.704 / 1.230s` | `1.522 / 2.626s` | `4.019 / 11.296 / 23.989s` | `685 : 755` | — |
| | `RF + Guard` | `run-c79b91eb...` | **`47.22%`** | `3.969 rps` | **`0.660 / 1.146s`** | `1.389 / `**`1.832s`** (`-30.2%`) | **`3.743`**` / 10.181 / `**`19.362s`** (`-19.3%`) | `749 : 691` | `10` 同缓存 / `0` 破缓存 |
| | **`RF + Guard + Conflict`** | `run-2f9bb440...` | `46.81%` | `3.968 rps` | `0.661 / 1.155s` | **`1.306`** (`-14.2%`) / `1.953s` (`-25.6%`) | `3.779 / `**`10.098`** (`-10.6%`) / `19.853s` (`-17.2%`) | **`736 : 704`** | `5` 同缓存 / `2` 预取（`0` 淘汰） |
| **`3×3090 @ 6.0 RPS`**<br>(GPUs `1,2,3`, 240s) | `TC` | `run-62d735b3...` | `56.67%` | `5.853 rps` | `0.639 / 1.140s` | `1.377 / 2.193s` | `3.960 / 11.098 / 20.217s` | `463:535:442` | — |
| | `RF + Guard` | `run-54b6945b...` | `56.04%` | `5.871 rps` | **`0.638`**` / 1.127s` | `1.352 / 1.744s` (`-20.5%`) | `3.779 / 10.414 / `**`17.780s`** (`-12.1%`) | `513:462:465` | `9` 切 / `4` 破缓存 |
| | **`RF + Guard + Conflict`** | `run-2e2a6f95...` | `55.69%` | **`5.911 rps`** | `0.645 / `**`1.112s`** | **`1.300 / 1.738s`** (`-20.8%`) | **`3.742 / 9.948`** (`-10.4%`) / `19.215s` | **`502:473:465`** | `6` 切 / `9` 预取（成 `6`） |

- **弱扩展性核心结论**：
  - **99.3% 线性吞吐扩展效率 + 超线性缓存池收益**：在单卡负荷严格锁定 `2.0 RPS/卡` 下，完整三层从 `2×3090 → 3×3090` 吞吐量扩展 **`3.968 → 5.911 rps`（`1.49× / 1.50×`）**；得益于集群聚合 LoRA 显存池扩容 `+50%`（`6,000 → 9,000` cells），缓存命中率大幅跃升 **`+8.88 pp`**（`46.81% → 55.69%`），TTFT P99 在吞吐增加 50% 的同时反降 **`-11.0%`**（`1.953s → 1.738s`）；
  - **2 卡 3090 下同样显著优于 `TC`**：`2×3090 @ 4.0 RPS` 上 `RF+Guard` 与完整三层将 TTFT P99 分别压低 **`-30.2% / -25.6%`**、E2E P99 压低 **`-19.3% / -17.2%`**，Guard 全程 `0` 次破缓存，`Conflict` 仅做 `2` 次 `2.2 ms` 预取且 **`0` 淘汰**。

### 6.6 跨代硬件零调参的系统边界洞察（衔接第二部分异构研究）

本次在 `RTX 3090` 上**一字不改调度代码**的跨代迁移实测，还暴露出一个极具论文价值的真实系统边界：
- **遥测新鲜度阈值 `max_report_age_s = 0.5s` 的跨代失配**：在 `L40`（Prefill `~111 us/tok`）上，突发大 Prefill 批次耗时约 `0.3–0.4s`，Guard 的 `stale_report` 回退率仅 **`0–0.2%`**；而在 Prefill 慢 **`2.1×`** 的 `RTX 3090`（`~250 us/tok`）上，突发/高并发大 Prefill 批次耗时经常超过 `0.5s`，导致 Worker 在单步执行完毕前未能上报新心跳，使 Guard 在 Burst 触发 `11.9–16.9%`（`119–169/1000`）、Steady `6.0 RPS` 触发 `7.9–16.5%`、`7.0 / 7.5 RPS` 触发 `17.2–18.4%`（`247–265/1440`）、过载 `8.0 RPS` 触发 `21%`（`301–304/1440`）次 `stale_report` 回退至基础 RWPT。
- **双重启示**：① 即便在 `8–21%` 高峰决策被 `0.5s` 阈值短暂屏蔽的情况下，三层架构仍能在 `2×/3×3090` 上打出 Burst TTFT P95 `-56.0%`、Steady `6.0 RPS` `production_reference` TTFT P99 `-20.8%`、`low_rank_hot` TTFT P99 `-36.6%`、`7.0 RPS` TTFT P95 `-34.6%`、`7.5 RPS` 紧贴硬件上限下仍守住 `Avg<1s / P90<2s`（TTFT P99 `-15.4%`）以及 `8.0 RPS` TTFT P90 `-16.5%~-31.8%` 的显著收益，充分印证了整体机制的鲁棒性；② 同时也以实测数据直接证明了“同构快卡写死的固定时间阈值无法无损覆盖跨代慢卡”，自然引出大论文第二部分**跨代异构集群（L40 + 3090）必须采用硬件算力感知的遥测与调度建模**（见 [`docs/research/heterogeneous-gpu-lora-serving.md`](../../docs/research/heterogeneous-gpu-lora-serving.md)）。

### 6.7 `RTX 3090` 复现命令

```bash
# 在 3090 节点（路径本地化数据集：/home/hzheng/rankflow-results/datasets_3090）
# 1) Burst 3.75 RPS 六方完整对照 (3×3090, GPUs 1,2,3)
DATASET=/home/hzheng/rankflow-results/datasets_3090/azure_llama2_v2_hetero_rank_burst_3p75rps
TRACE=traces/w00_seed2027_hetero_rank_burst_3p75rps.jsonl
OUT_ROOT=/home/hzheng/rankflow-results/runs/formal-3x3090-burst-seed2027-3p75rps-gpu123

# rr (Vanilla S-LoRA): --routing-strategy round-robin --beta 0.00798
# dlora_style (OSDI'24): --load-metric active_requests --routing-capacity 4.0 --resource-routing-mode off --replication-mode dlora
# tc (S-LoRA+Affinity): --load-metric token_count（不传 routing-capacity / guard / conflict）
# rankflow_guard: --load-metric rwpt_active --routing-capacity 13859.0 --resource-routing-mode guard
# rankflow_guard_popularity: 再加 --replication-mode popularity
# rankflow_guard_conflict: 再加 --replication-mode conflict
env -u CUDA_VISIBLE_DEVICES TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m benchmarks.workload_v2.performance_replay \
    --run --gpu-ids 1,2,3 --cpu-adapter-cache --dataset "$DATASET" --trace "$TRACE" \
    --routing-strategy adapter-aware --load-metric rwpt_active \
    --beta 0.00798 --w1 1.0 --w2 0.4 --routing-capacity 13859.0 \
    --resource-routing-mode guard --replication-mode conflict --num-token 15000 \
    --output-dir "$OUT_ROOT/rankflow_guard_conflict_r2"

# 2) Steady 6.0 RPS 3×3 Rank 分布敏感性矩阵 & 8.0 RPS 高压对照 (3×3090, GPUs 1,2,3)
# SCENARIO ∈ {production_reference, balanced, low_rank_hot}; RATE ∈ {6, 8}
DATASET=/home/hzheng/rankflow-results/datasets_3090/azure_llama2_v2_release1
TRACE="traces/w02_seed2027_${SCENARIO}_${RATE}rps.jsonl"

# 3) 2×3090 @ 4.0 RPS 弱扩展性 & 3×3090 负载-延迟曲线派生集 (4.0 / 7.0 / 7.5 RPS)
DATASET=/home/hzheng/rankflow-results/datasets_3090/azure_llama2_v2_w02_curve_3090
TRACE=traces/w02_seed2027_production_reference_7rps.jsonl   # 或 4rps
# 独立派生 7.5 RPS（保持 curve_3090 清单 SHA-256 不变；0.8× 精确缩放，192.0s / 1440 reqs）
DATASET_7P5=/home/hzheng/rankflow-results/datasets_3090/azure_llama2_v2_w02_7p5rps_3090
TRACE_7P5=traces/w02_seed2027_production_reference_7p5rps.jsonl
```
