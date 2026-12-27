# RankFlow / S-LoRA 文档总入口

> **更新日期**：2026-12-27  
> **当前系统基线**：分支 `scheduler-opt`（第一部分：同构多卡 `2×L40` 37 组主实验/三随机种子/外部 `dLoRA-Style` 基线/大池敏感性与 $w_2/C$ 耦合实证 + `2×/3×RTX 3090` 28 组跨硬件架构泛化、全外部基线、弱扩展性与四点拐点曲线实验，共 **65 组**正式归档通过实验；第二部分：跨代异构 GPU 多节点集群 `L40 + 3090 [+ 可选 4090]` 选题与同口径物理标定已就绪）。  
> **三层协同架构（第一部分，已定稿）**：
> 1. **Layer 1（异构算力感知路由）**：`RWPT-Active`（L40：$\beta = 0.00954, C = 8993.4$；3090：$\beta = 0.00798, C = 13859.0$；$w_1 = 1.0, w_2 = 0.4$）；
> 2. **Layer 2（保亲和统一显存池准入护栏）**：`--resource-routing-mode guard`（按 `retain_deficit` 防单卡显存死锁、拦截浅层破缓存）；
> 3. **Layer 3（冲突驱动预算感知动态副本）**：`--replication-mode conflict`（4s 统一冲突账本 + 亚线性显存惩罚选人 + `2048/1024` KV 滞回 + 4s 热孤本护盾 + 8s 短保护期）。

---

## 一、论文核心五件套（写论文最常查阅）

| 文档 | 状态 | 核心内容 |
| :--- | :---: | :--- |
| **[heterogeneous-gpu-lora-serving.md](research/heterogeneous-gpu-lora-serving.md)** | **第二部分选题与设计基线** | **大论文第二部分正式选题提纲与架构设计**（另含精排 [PDF](research/heterogeneous-gpu-lora-serving.pdf) / [DOCX](research/heterogeneous-gpu-lora-serving.docx)）：跨代异构多节点（`1×L40 + 1/2/3×3090` 基本盘，可选扩展 `4090` 三级异构）+ 1 Gbps 物理排雷、2024–2026 文献空白、**L40 + 3090 严格同口径五维标定齐备**（含 L40 `0.5s` 容量 `21,050` vs 3090 `13,859`、PCIe Gen4 `31.8 ms` vs Gen3 `47.8 ms`、Batched Decode `bs=4–8` 追平）+ 实验 A 甜点/连坐拖垮 + 实验 C `18.5k` 显存上限 / `H_KV` 拐点 / `2×3090 DP` 扩展与 Decode 盲区、纯 DP 架构、非对称路由与分层驻留设计、5 组基线与路线 |
| **[HETERO_RANK_BURST.md](../benchmarks/workload_v2/HETERO_RANK_BURST.md)** | **当前有效（主力数据）** | **三层正式消融、外部基线对比、跨硬件泛化、扩展性与敏感性总表（共 65 组正式归档通过实验）**：`2×L40`（37 组）含突发七方对比（`RR / TC / dLoRA-Style / RF / RF+Guard / Popularity / RF+Guard+Conflict`）、**四策略 × `seed 2027 / 2028 / 2029` 三随机种子跨实例汇总（6 项长尾指标四阶严格单调，相对 `dLoRA-Style` 3/3 种子全指标完胜）**、**`w02 / 8 RPS` 稳态四组对照（含 `dLoRA-Style` 稳态对比，Avg `-64.8%` / P99 `-56.3%`）**、**`num_token=30,000` 大池空间敏感性三组消融（TTFT P99 `-83.6%` / Max `-78.1%`，L3 12/12 零淘汰）**、**$w_2/C$ 容量权重耦合实证**与“KV 磁铁”反证；以及 **`2×/3×RTX 3090`（28 组）**（Burst `3.75 RPS` 六方完整对照含 `S-LoRA (RR)`、`dLoRA-Style` 与 `Popularity` TPOT/E2E 深度分析 + Steady `6.0 RPS` 3×3 Rank 分布敏感性矩阵与 `dLoRA-Style` + **四点负载-延迟曲线 `6.0 / 7.0 / 7.5 / 8.0 RPS` 四级拐点分离与过载自保实证** + `2×3090 @ 4 RPS` vs `3×3090 @ 6 RPS` 99.3% 弱扩展性对照 + `stale_report` 跨代边界洞察） |
| **[DATASETS_CATALOG.md](../benchmarks/workload_v2/DATASETS_CATALOG.md)** | **当前有效（实验设置）** | **论文数据集总手册**：两套核心主集（`release1` 81 条稳态矩阵、`hetero_rank_burst_200s` 反混淆突发集）的溯源 SHA-256、时间窗口分位数、Rank 分布配额、三随机种子核验、历史探索集归档及论文披露清单 |
| **[routing-coupled-lora-replication.md](research/routing-coupled-lora-replication.md)** | **当前有效（第 6 节为终版）** | **Layer 3 设计规范**：MoE 副本文献调研、创新点边界、第 6 节定稿算法与全部默认超参表（`window=4s`, `deadband=0.4`, `alpha=0.5`, `kv_headroom=2048/1024`, `singleton_min_idle=4s`, `protection=8s`） |
| **[batch-aware-prefill-cost-model.md](research/batch-aware-prefill-cost-model.md)** | **演进记录（衔接 L1→L2）** | **研究演进笔记**：记录从“下一批次 prefill 耗时预测（忙碌期覆盖率仅 ~20%）”收缩转向“Layer 2 统一显存池准入护栏”的理论与实证转折 |

---

## 二、参数标定与动机诊断（论文“参数来源 / 动机实验”证据）

| 文档 | 状态 | 支撑的论文参数或动机 |
| :--- | :---: | :--- |
| **[LLAMA2_L40_CALIBRATION.md](../benchmarks/rank_profile/LLAMA2_L40_CALIBRATION.md)** | 已冻结标定 | 单卡 L40 上 LLaMA-2-7B 异构 Rank 斜率拟合：$\beta = 0.00954$（$R^2 = 0.9969$） |
| **[CAPACITY_CALIBRATION.md](../benchmarks/workload_v2/CAPACITY_CALIBRATION.md)** | 已冻结标定 | 单卡标定算力容量 $C = 8993.4$ 的测量与校准过程 |
| **[W2_SWEEP.md](../benchmarks/workload_v2/W2_SWEEP.md)** | 已冻结标定 | 路由亲和-负载权重 $w_2 = 0.4$ 的单服务热更新扫描结果 |
| **[RESOURCE_SHADOW.md](../benchmarks/workload_v2/RESOURCE_SHADOW.md)** | 已冻结诊断 | Layer 2 保亲和显存护栏上线前的影子诊断与显存透支现象定位 |
| **[ROUTING_SHADOW.md](../benchmarks/workload_v2/ROUTING_SHADOW.md)** | 已冻结诊断 | 同状态快照下 `TC` 与 `RWPT` 路由决策分歧的对比诊断 |
| **[BATCH_DIAGNOSTICS.md](../benchmarks/workload_v2/BATCH_DIAGNOSTICS.md)** | 已冻结诊断 | 真实 Trace 下的 Prefill 批次结构、BGMV/Triton 分支与耗时分析 |
| **[BATCH_FORECAST.md](../benchmarks/workload_v2/BATCH_FORECAST.md)** | 已冻结诊断 | 下一批次 Prefill 影子预测覆盖率验证 |
| **[MIXED_PREFILL.md](../benchmarks/rank_profile/MIXED_PREFILL.md)** | 已冻结诊断 | 混合 Rank Prefill 内核行为分析（另见 [RANK128_SUPPORT.md](../benchmarks/rank_profile/RANK128_SUPPORT.md)） |

---

## 三、评测框架与数据集生成规范（复现与工程入口）

| 文档 | 状态 | 用途 |
| :--- | :---: | :--- |
| **[PERFORMANCE_REPLAY.md](../benchmarks/workload_v2/PERFORMANCE_REPLAY.md)** | **当前有效** | 正式性能回放入口（`performance_replay.py --run`）、全部三层 CLI 参数、严格 SSE 指标协议（`client-metrics-v1`）与 GPU 独占校验规范 |
| **[workload_v2/README.md](../benchmarks/workload_v2/README.md)** | **当前有效** | `rankflow-workload-v2.1` 数据集生成规则、精确分词配方与 `audit.py` 审计命令 |
| **[RELEASE1.md](../benchmarks/workload_v2/RELEASE1.md)** | 已冻结记录 | `azure_llama2_v2_release1` 81 份稳态轨迹的原始提取日志与审计结果 |
| **[CPU_ADAPTER_CACHE.md](../benchmarks/workload_v2/CPU_ADAPTER_CACHE.md)** | **当前有效** | `--cpu-adapter-cache` 仅加速冷启动 CPU 模板准备，不影响 GPU 运行期与实验公平性 |
| **[FUNCTIONAL_REPLAY.md](../benchmarks/workload_v2/FUNCTIONAL_REPLAY.md)** | 已冻结验收 | 全量 trace 功能正确性与逐 token 解码验收入口 |
| **[LLAMA2_BETA_COMPARISON.md](../benchmarks/LLAMA2_BETA_COMPARISON.md)** | 已冻结验收 | 正式 DP 下旧/新 $\beta$（`0.00845` vs `0.00954`）配对对照方案 |

---

## 四、底层多卡数据并行架构与关键修复归档

### `design/` — 多卡数据并行设计文档（历史归档，已完成实施）
- [数据并行实现方案.md](design/%E6%95%B0%E6%8D%AE%E5%B9%B6%E8%A1%8C%E5%AE%9E%E7%8E%B0%E6%96%B9%E6%A1%88.md) — 多 Worker 数据并行整体架构与通信设计
- [SLora数据并行与优化.md](design/SLora%E6%95%B0%E6%8D%AE%E5%B9%B6%E8%A1%8C%E4%B8%8E%E4%BC%98%E5%8C%96.md) — 张量并行 vs 数据并行对比与优化分析

### `changelog/` — 底层系统修复与阶段记录（历史归档）
- [Phase1-代码修改记录-精简版.md](changelog/Phase1-%E4%BB%A3%E7%A0%81%E4%BF%AE%E6%94%B9%E8%AE%B0%E5%BD%95-%E7%B2%BE%E7%AE%80%E7%89%88.md)（完整版：[Phase1-代码修改记录.md](changelog/Phase1-%E4%BB%A3%E7%A0%81%E4%BF%AE%E6%94%B9%E8%AE%B0%E5%BD%95.md)）
- [2026-11-04-token-delivery-fixes.md](changelog/2026-11-04-token-delivery-fixes.md) — 输出 Token 完整性修复（FIX-04 / FIX-05）
- [2026-11-09-cache-residency-consistency.md](changelog/2026-11-09-cache-residency-consistency.md) — 缓存目录与真实驻留快照一致性同步（CHECK-02）
- [2026-11-15-performance-port-preflight.md](changelog/2026-11-15-performance-port-preflight.md) — 端口预检与配对回放修复
- [BUGFIX_BATCH_MERGE.md](changelog/BUGFIX_BATCH_MERGE.md) — 数据并行模式下的批次合并 Bug 修复

---

## 五、根目录早期研究笔记（背景参考，写论文请以第一、二节为准）

以下根目录文件为早期探索、计划记录或旧版背景笔记，**部分构想与数字已被新版三层实现及 `workload_v2` 正式实验取代**，仅作历史背景查阅：

- [RANKFLOW_IMPROVEMENT_PLAN.md](../RANKFLOW_IMPROVEMENT_PLAN.md) — 2026-11~12 阶段性整改与研究流水日志（截至 12-06，不含第 3 层最终结果）
- [PROJECT_STRUCTURE.md](../PROJECT_STRUCTURE.md) — 仓库目录结构说明
- [paper_notes.md](../paper_notes.md) / [thesis_second_contribution_candidates.md](../thesis_second_contribution_candidates.md) — 早期论文框架与第二创新点构思
- [hot_adapter_replication_design.md](../hot_adapter_replication_design.md) — 早期副本机制预思考（已被 [routing-coupled-lora-replication.md](research/routing-coupled-lora-replication.md) 第 6 节取代）
- [README.md](../README.md) / [README_CN.md](../README_CN.md) — 项目顶层简介
