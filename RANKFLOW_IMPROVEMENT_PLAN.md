# RankFlow 后续修正与研究计划

记录日期：2026-11-03。

本记录承接代码复查和研究方向讨论，用于逐项处理问题。已复现的问题、
尚待验证的实现风险、研究假设分别记录，不能相互替代。

2026-11-04 补充：[FIX-04 / FIX-05：输出 token 完整性修复及 L40 单卡复验](docs/changelog/2026-11-04-token-delivery-fixes.md)。
这两项不替代 CHECK-01/CHECK-02 的独立验收，后续各自验证结果见对应小节。

## 当前基线与推进原则

2026-11-15：准备同状态 TC/RWPT 影子决策诊断，见
[ROUTING_SHADOW.md](benchmarks/workload_v2/ROUTING_SHADOW.md)。
在既有生产统计参考场景上，先区分“rank 信息很少改变选择”和“选择改变但无收益”。
诊断从同一派发账本补齐两种乐观负载，复用真实评分，记录候选、平分、缓存及状态新鲜度；
不执行影子派发，不修改实际路由公式或旧数据集。诊断轮次不作为正式性能结果。
2026-11-16：用户完成 RWPT/TC 实际执行各一轮，均为 1440/1440 请求、零失败；
离线重算、实际选择一致性及源码/证据哈希检查通过。最终选择分歧率分别为
11.74% / 12.01%，详细路径与口径见上述文档。诊断的时序扰动和成本模型准确性
仍未验证，不将诊断延迟计入正式性能比较。

2026-11-17：新增[批次感知 prefill 成本预测建模草稿](docs/research/batch-aware-prefill-cost-model.md)。
区分已知批次的估时、派发时的可预测性及真实路由收益三层验证。前者已观察到跨窗口方向复现；
首轮 GPU 影子回放 1440/1440 完成，覆盖率 17.64%；预测样本中 77.17% 的耗时误差在 30% 内，
以全部请求为分母为 13.61%。900 个忙碌状态请求被弃权，成为下一步主要检查对象。
第二版补齐 prefilling 元数据、按当前 prefill 加一次 decode 推演下一次准入；同快照保留原版预测。
635 项相关 CPU 回归通过；随后第二版 GPU 回放完成，同轮覆盖率从 18.96% 增至 20.28%，
新增 19 个预测中 12 个耗时误差在 30% 内，整体命中覆盖仅增 0.83 个百分点。尚未接入实际路由。
实现、首轮结果和命令见 [BATCH_FORECAST.md](benchmarks/workload_v2/BATCH_FORECAST.md)。

2026-11-18：按讨论将下一版目标收缩为资源约束下的派发后压力/候选排序，不重建未来批次。
新增默认关闭的资源影子入口、统一池 CPU 计数快照和轻量首次准入日志；复用真实预算算法，
区分保留缓存可容纳、依赖乐观回收、保守预算偏紧及未知状态，不将风险等同于真实阻塞。
真实路由、beta/w2/C 和旧 beta 套件未改。702 项相关 CPU 回归与真实资产/1440 请求预检通过。
首轮 L40 双卡 GPU 影子诊断完成 1440/1440，可比较占 41.81%，仅 19 次建议改派；
其中 12 次原选择首次显存预算不通过，13 次建议从缓存命中改为未命中。未执行改派，
下一步验证实际改派能否抵消缓存局部性损失，不作为已有性能收益。
边界、命令和验收口径见 [RESOURCE_SHADOW.md](benchmarks/workload_v2/RESOURCE_SHADOW.md)。

最小真实策略 A/B 已实现、默认关闭。两组用相同诊断，仅 B 组允许从高风险改派到低风险，
且要求全部候选状态可信；不改变正常默认路由、beta/w2/C 或显存准入。
已完成 A->B 和 B->A 两个顺序：两对均为 1440/1440、零失败。资源策略 P90 TTFT
分别下降 20.5% 和 17.1%，缓存命中率下降 1.53 和 0.28 个百分点；仍属于带诊断日志的
探索性结果，尚未作为最终性能结论。

- 仓库：`/home/hzheng/S-LoRA`。
- 分支：`scheduler-opt`。
- 基线提交：`63ee224966b68b9b5c6487518066614084a19399`。
- 复查前工作区干净；此前已核对本地提交与远端一致。
- 仓库尚无正式冻结标签；上述提交作为本轮修正前的版本依据。
- 本轮先完成代码复查、FIX-01/FIX-02 实现和 CPU 回归；用户随后运行首轮 GPU
  验证，发现独立的 prompt 列表共享问题。修复后用户执行 run2，三项修复通过
  当前两卡默认内存池路径的正确性套件；诊断、证据及适用范围见下文。
- FIX-01 已独立保存为 `cf58f22`；FIX-02、FIX-03、验证套件及验收记录随本轮
  后续提交一并保存。run2 的 13 份关键源码哈希与该批代码一致。
- 先修正实现，再建立当前版本的有效基线，随后只推进一个主要方法改进方向。
- 不预设修复必然提高性能，也不通过选择有利负载点来代替完整验证。
- 热点 adapter 主动复制暂缓研究，未启用或调整复制决策；FIX-02 仅补齐既有
  预加载入口的显存账目刷新和准入同步。

## 论文主线（2026-11-30）

### 第一部分：同构 GPU 上的 RankFlow 路由

研究问题是，在相同硬件和模型上，rank 加权与活跃请求负载能否在混合 LoRA
工作负载下改善调度，同时在高负载下保持接近基线的表现。主对照为 RR、TC
（`token_count`）与完整 RankFlow（`rwpt_active` 加 adapter 缓存亲和）。当前
机制验证沿用 L40 的 `beta=0.00954`、`C=132284` 和 `w2=0.4`。其中 `C` 是
旧 `batch_max_tokens=3072` 配置下的校准候选，当前回放的组批上限为 8192。

- 第一轮使用 300 秒 `fixed` 修复版，平均 4.56 RPS，共九轮 8 秒突发与 24 秒
  恢复。RR 已观察到突发前的待首 token 积压没有逐轮增长。原 RR/RF 各有 1/2 条
  连接错误，结束缓存统计缺失。下一步用容错提交 `883076b` 在 GPU 1、2 上按
  RF、RR 顺序重跑，比较突发 P95 TTFT、恢复末的待首 token 请求数，以及路由时
  缓存命中率、统计覆盖和 Worker 的 GPU adapter 加载次数。
- 第二轮复用时间线和 adapter 序列，在每个突发内重新分配同一批 Azure 输入与
  输出长度对，让不同 rank 组的长度分布接近。用同一条新 trace 做 TC/RF 对照，
  测量长度差异受控时的收益，随后在 `irregular` 时间线上复验。

### 第一部分扩充路线与校准勘误（2026-12-04/05）

当前复盘发现，仅靠 `rwpt_active` 相对 `TC` 优势偏弱主要来自三点：
1. L40 上 `beta=0.00954` 时 `ROUTING_SHADOW` 的同状态选卡分歧率仅约 12%，多数差异被 `w1=1.0` 亲和性掩盖；
2. 真正拉高 P90/P95 TTFT 的另外两个瓶颈未进入正式路由：**统一内存池 KV 准入阻塞** 与 **亲和性锁死（Affinity Trap）下的局部拥塞**；
3. 此前标定的 `C=132,284` 存在校准工具 Bug（见 [CAPACITY_CALIBRATION.md](benchmarks/workload_v2/CAPACITY_CALIBRATION.md)）：`capacity_sweep.py` 的 `make_phase_trace()` 将切片时间戳误除以整个 180 s 源时长，导致名义 5.5–8.0 RPS 实际变成 ~32 RPS 脉冲轰炸；将该虚高 `C` 直接配合旧 `w2=0.4` 使用，使打破缓存亲和的阈值放大到 `ΔRWPT* = 330,710`，基本压废了负载惩罚项。

**收束后的第一部分三层主线（同构 3×L40，计算—显存联合路由与动态副本协同）**：
- **第 1 层（已有底座）**：`RWPT-Active` + 因果精确状态闭环（FIX-01/02/03 + CHECK-01/02）。
- **第 2 层（稳态/高压收益主力，优先验证转正）**：**统一内存池准入风险感知路由**（基于 [`resource_shadow.py`](slora/server/router/resource_shadow.py)）。此前 `w02/8 RPS` 双顺序探索性 A/B 仅改派 11–16/1440 请求，即录得 P90 TTFT 下降 **17.1% / 20.5%**、命中率仅降 0.28–1.53 pp。推进顺序：
  - **第 0 步（当前）**：已完成单卡轻量 `capacity_sweep.py` 重扫（GPU 1，`num_token=15000`、`batch_max_tokens=8192`、`rates=2.5/3.5/4.5/5.5`），`last-stable` 标定得 **`C = 8,993.4` RWPT**（见 [CAPACITY_CALIBRATION.md](benchmarks/workload_v2/CAPACITY_CALIBRATION.md)）；下一步在 `w00_seed2027_production_reference_10rps.jsonl` 上以 `C = 8993.4`、中性 `w2 = 1.0` 跑 1 对摸底 A/B，验证泛化性与 `all_budgets_tight` 比例（见 [RESOURCE_SHADOW.md](benchmarks/workload_v2/RESOURCE_SHADOW.md)）。
  - **第 1–4 步（摸底通过后）**：剥离诊断写盘 I/O 与热路径序列化，以默认关闭的 `--resource-routing-mode {off,guard,tiered}` 正式接入 `api_server.py` 与 `performance_replay.py`，在无诊断开销下做多 RPS / 突发正式消融。
- **第 3 层（突发/偏斜创新主力，MoE 启发）**：**路由反事实冲突驱动的预算感知 LoRA 副本联动**（可选叠加集群冗余优先淘汰），借鉴 MoE 领域 CRAFT / Director / Zepp / EPLB-LPLB 思想，复用第 2 层统一内存池账目防止复制反噬 KV Cache，详细公式、MoE 文献脉络与 dLoRA / LoRAServe / Chameleon 边界见 [routing-coupled-lora-replication.md](docs/research/routing-coupled-lora-replication.md)。

**`C` 与 `w2` 的职责定位（免网格搜索超参）**：
- 在评分公式 $S_i(r) = \mathbb{I}(a \in \mathcal{C}_i) - w_2 \cdot \frac{\text{RWPT}^{\text{act}}_i}{C}$（固定 $w_1 = 1.0$）中：
  - **$C$ 是硬件/模型标定常数**：将底层 RWPT 归一化为「单卡稳定满载单位」，吸收不同 GPU 算力尺度差异；
  - **$w_2$ 是显式的策略偏好旋钮（Policy Knob），而非需对每条 trace 搜索最优值的超参**：$1 / w_2$ 直接表示「为保住一次缓存命中，最多容忍命中卡比空闲卡多承担几个稳定满载单位 $C$ 的负载」（默认中性值直接取 `w2 = 1.0`，消融时仅展示如 `0.5 / 1.0 / 2.0` 的偏好权衡与鲁棒性）；
  - 当命中卡逼近显存瓶颈或长期停留在 $(0, 1/w_2)$ 容忍带内时，分别由**第 2 层显存准入护栏**与**第 3 层异步副本联动**介入，无需扭曲全局 $w_2$。

**参数与代码修复状态（2026-12-04，CPU 回归 237 passed）**：
- 已修复 `benchmarks/workload_v2/capacity_sweep.py` 的时间戳压缩 Bug，补齐 `SLORA_REPLAY_BATCH_MAX_TOKENS` 透传与 `--num-token` 参数，并确认支持单卡 `--gpu-ids 1` 标定 `C`。
- 已修复 `benchmarks/workload_v2/resource_shadow.py` 与 `performance_run.py` 的 `batch_max_tokens` 回执校验（适配 `8192`），新增 `--num-token / --w2 / --routing-capacity` 参数；`w00/10 RPS` `--dry-run` 通过。
- `num_token` 口径：全量 100 个 adapter 占 27,520 cells，单请求均值 785 cells（P90 1,708 cells）。`15,000` cells 作为受控紧配额（~7.5 GB）与 8 RPS 同口径，若 10 RPS 下 `all_budgets_tight` 过高可增测 `20,000–24,000` cells 中配额。

**第 2 层正式转正、保亲和修正与异构突发四组消融（2026-12-06，提交 `9de016e` / `b82403e` / `db8c487`）**：
- **转正与盲区消除**：新增纯内存零写盘 [`resource_routing.py`](slora/server/router/resource_routing.py)（`--resource-routing-mode {off,guard,tiered}`），并在 [`gpu_worker.py`](slora/server/router/gpu_worker.py) 释放 `_adapter_memory_lock` 后立即 `report_now()`，使路由端可比状态覆盖率从 `30.8%~41.8%` 升至 **`99.5%~99.9%`**。
- **稳态边界与保亲和修正**：实测揭示在 100 个 adapter 远超单卡池容量时，无门槛跨卡改派会制造跨卡重复副本、挤压有效缓存容量；收紧为「同缓存零损失优选（含双紧 `>=1024` cells 缺口避障）+ 单边命中高门槛冷却熔断」后，`w02 / 8 RPS` 稳态命中数恢复至 `737`（与 `TC` `742` 持平），P90 TTFT 从修前 `3.216s` 降至 `2.783s`。
- **反混淆异构突发四组正式消融**（`azure_llama2_v2_hetero_rank_burst_200s`，`seed 2027`，GPUs `0,1`，突发期 `rank-128` 原始输入均值 `1129` 短于 `rank-16` 的 `1544`）：
  - `RR`：命中 `33.8%` | Avg `1.859s` | P90 `5.426s` | P95 `5.980s` | P99 `7.637s`；
  - `TC`：命中 `49.9%` | Avg `1.614s` | P90 `5.036s` | P95 `5.951s` | P99 `9.483s`（出现单卡显存准入死锁，P99 慢于 `RR`）；
  - `RankFlow`（仅第 1 层）：命中 `48.8%` | Avg `1.528s` | **P90 `4.496s`（相对 `TC` `-10.7%`）** | P95 `5.579s` | P99 `7.970s`；
  - **`RankFlow + Guard`（第 1+2 层）**：**命中 `49.8%`（零缓存退化）** | **Avg `1.500s`（`-7.1%`）** | **P90 `4.616s`（`-8.3%`）** | **P95 `5.318s`（`-10.6%`）** | **P99 `6.981s`（`-26.4%`）**；其中 `specialist_r128` P95 TTFT 降 **`-31.8%`**，恢复期 P99 TTFT 降 **`-41.0%`**，同时 `blocked_cache_breaks = 19` 明确标出待第 3 层异步预复制消解的单副本热点冲突。
- 完整数据表、分阶段拆解、Cycle C5 案例回放与复现命令见 [HETERO_RANK_BURST.md](benchmarks/workload_v2/HETERO_RANK_BURST.md)。

### 第二部分：异构 GPU 上的 LoRA 请求分配（研究草案）

首选场景是多种 GPU 各自运行一个完整模型副本，由统一路由器分发请求。先回答
同一对设备的相对服务能力是否随输入长度、rank 或 decode 压力而变化，以及
考虑这些差异能否同时改善尾延迟和达标吞吐。

- 逐卡 `C_i` 标定是建立异构路由基线的基础环节。同一个模型和三档 LoRA 在两类 GPU
  上分别做单卡短测。先固定共同可运行的服务配置，测
  不同输入长度与 rank 下的 prefill 时间、decode 每 token 时间，以及冷 adapter
  的加载开销。再按卡型用短压力扫描估计各自的 `C_i`，同时记录可用 KV/LoRA
  预算。`C_i` 度量负载压力，显存预算用于判断能否准入。
- 混合 GPU 上先比较按实测速度加权的 RR、共享 `C` 的 RankFlow，以及逐 GPU
  `C_i` 的 RankFlow。沿用共同的显存准入规则，比较 P95 TTFT、达标吞吐、逐卡
  积压、GPU adapter 加载次数及缓存命中率。
- 若跨卡速度比随请求类型明显变化，且这种变化会影响派发，再考虑按请求估时的
  路由改进。估计各卡的排队、执行和冷加载时间，检验何时值得将请求交给已经
  命中 adapter 的较慢副本。
- 当前主机有三张 L40。可用同卡型不同内存池预算验证资源异构的代码路径。跨卡型
  性能结论需要实际混合卡型。异构并行是另一条候选路线，适合研究单卡放不下模型
  或模型跨卡执行时的分片与通信开销。

#### Adapter 放置与复制（候选）

与下文的选择性 LoRA 计算卸载同级。先用两轮静态放置实验估计在路由已考虑逐卡
容量时，adapter 的驻留位置还能带来多少收益。选一张快卡和一张慢卡，以及两个
同 rank、显存占用相同的 adapter。`X` 是热门 adapter，`Y` 是冷门 adapter。

| 实验 | 快卡常驻 | 慢卡常驻 |
|---|---|---|
| A | `Y` | `X` |
| B | `X` | `Y` |

两轮用同一条 trace、同一套路由和逐卡 `C_i`，固定各卡的 KV 和 adapter 缓存预算
及服务配置，只交换 `X`、`Y` 的常驻位置。两组都在整轮回放中维持指定驻留。若仅在
开跑前预加载一次，则按初始布局实验解读。

记录 `X` 的逐卡请求分布、缓存命中率、冷加载次数和耗时，比较全体请求的 P95 TTFT
与达标吞吐，同时查看其他请求是否因快卡积压而等待更久。若两种布局的收益差异能
稳定复现，再研究动态放置或复制的触发条件。

#### 缓存未命中时选择性卸载 LoRA 计算（候选）

主卡已接收请求但缺少 adapter，且辅助卡已驻留该 adapter 并有余量时，考虑由
辅助卡计算 prefill 最前几层的 Q/K/V/O LoRA 增量，主卡执行基座模型并保留 KV。
与此同时优先预取后续层的 adapter 权重，目标层权重就绪后由主卡继续计算 LoRA。
辅助卡代算的层也需在主卡开始 decode 前加载到位。
是否启用该路径取决于辅助卡排队、激活往返和同步的开销能否小于可隐藏的加载等待。

先用现有双 L40 测锁页内存 H2D 和 GPU P2P 的实际拷贝耗时，以及前几层增量计算
及同步的关键路径。对比主卡逐层 H2D 预取、逐层 P2P 取权重和辅助卡计算加预取。
辅助卡可运行完整模型副本时，另对比直接把整个请求路由到已命中的辅助卡。
固定 rank、输入长度、缓存初态和辅助卡占用，检查输出正确性、冷请求 TTFT、
其他请求的 TPOT 和总传输量。双 L40 可验证机制，卡型差异带来的收益需用混合 GPU 测量。
链路带宽可用 nvbandwidth 测量，关键路径则测实际张量尺寸在计算与拷贝并发下的延迟。
[NVIDIA nvbandwidth](https://github.com/NVIDIA/nvbandwidth)

#### 相关工作与可复用部分

- AIBrix 公开逐副本容量路由。其 `load-balance` 用在途请求数估计当前负载，以平滑
  后的输出 token 速率估计容量，再考虑空闲 KV 比例。引擎排队计数权重默认是 0。
  可复用其评分做异构路由对照。在线速率受请求结构和分流量影响，`C_i` 仍以同条件
  测量为依据。
  [AIBrix 文档](https://aibrix.readthedocs.io/latest/features/model-serving/heterogeneous-gpu.html)
- Mélange 公开按输入和输出长度分桶的测量脚本及 GPU 配置求解器。可复用测量设计，
  在 RankFlow 中补测 rank、prefill 和 decode。[Mélange 仓库](https://github.com/tyler-griggs/melange-release)
- GoodServe 提供逐副本在线估时和按截止时间调度的参考。论文称源码随补充材料提供，
  下载入口待确认。[GoodServe 论文](https://arxiv.org/abs/2605.16867)
- LoRAServe 用各 rank 下满足 SLO 的吞吐作为容量，按 adapter 需求做放置。结合
  Mélange 的长度分桶，可检验不同 rank 与长度下的跨卡速度比能否用单个 `C_i` 表达。
  其分布式 adapter 池和 GPUDirect RDMA 取权重可用于设计同机 P2P 对照。已有
  `ReplicaManager` 提供驻留目录和预加载回调，P2P 数据路径待实现。论文基于 S-LoRA
  实现，作者计划在录用后公开代码和 trace，发布入口待确认。
  [LoRAServe 论文](https://arxiv.org/abs/2511.22880)
- dLoRA 的动态放置和请求迁移可作为系统对照候选。可先借用放置思路，在不同显存预算
  下依据 adapter 热度、大小及冷加载代价安排副本。本机已有 artifact，原复现脚本使用
  Ray 和 `--use-dummy-weights`，真实权重复现待验证。[dLoRA 仓库](https://github.com/LLMServe/dLoRA-artifact)
- Chameleon 在 S-LoRA 上实现了按访问频率、最近访问和大小计分的淘汰策略。可借鉴
  其思路，通过实测的逐卡冷加载时间估计缓存未命中代价，并和 adapter 显存占用一起
  用于评估副本放置。[Chameleon 会议论文](https://tianyin.github.io/pub/chameleon.pdf)
- Toppings（早期预印本名为 CaraServe）可参考 CPU 接力和逐层预取的同步设计。
  会议论文首页有 Available、Functional 和 Reproduced 徽章，下载入口待确认。
  [Toppings 会议论文](https://www.usenix.org/system/files/atc25-li-suyi-toppings.pdf)
- InfiniLoRA 可参考远端 LoRA 计算与基座计算的重叠设计。其验证范围为 MoE expert FFN，
  公开实现入口及 Q/K/V/O 的收益待确认。[InfiniLoRA 论文](https://arxiv.org/abs/2604.07173)
- PLoRA 比较了取权重、远端计算和只在远端计算 `xA`，按链路特性、rank 与批大小选策略。
  论文以近存计算硬件和模拟为主。对应到 RankFlow，待验证的问题是同机 PCIe 下，
  缓存未命中时辅助卡的短时接力能否比逐层预取进一步降低 TTFT。
  [PLoRA 论文](https://arxiv.org/abs/2608.05483)
- Hetis 可参考逐算子和链路的离线测量。传输模型以固定开销加按字节计的开销估计，
  再按运行时状态调整分工。会议版 artifact 附录注明源码未公开。
  [Hetis 会议版](https://doi.org/10.1145/3712285.3759784)
- Helix 和 HexGen 均公开了异构模型并行实现。Helix 的离散事件模拟器可用于评估分片
  和链路带宽对放置的影响，MILP 放置求解需要 Gurobi 许可证。
  [Helix 仓库](https://github.com/Thesys-lab/Helix-ASPLOS25)、
  [HexGen 仓库](https://github.com/Relaxed-System-Lab/HexGen)

## 处理顺序

| 顺序 | 编号 | 事项 | 证据状态 | 处理状态 |
|---|---|---|---|---|
| 1 | FIX-01 | 补齐 adapter 加载及 prefill 阶段的负载可见性 | run2 6978 个生命周期快照及 72 次非零 prefilling 上报通过检查 | 当前两卡套件通过 |
| 2 | FIX-02 | 修正批次准入中已驻留 adapter 的显存重复计数 | run2 观察到 9 次旧预算误拒候选，无预算校验错误 | 当前两卡套件通过 |
| 3 | FIX-03 | 隔离推理 token 缓冲区与原始 prompt | run2 49058 个请求阶段样本无 prompt 长度漂移 | 当前两卡套件通过 |
| 4 | CHECK-01 | 验证乐观预增与 Worker 上报的因果对齐 | L40 双 Worker 36/36 完成，18 次未覆盖上报的贡献被保留 | 当前双 Worker GPU 套件通过 |
| 5 | CHECK-02 | 核对 Router 缓存目录与 GPU 实际驻留集合 | L40 单卡 run2：20 个快照一致，真实淘汰 3 个 rank-64，未命中/复用请求均完成 | 当前单 Worker 专项 GPU 套件通过 |
| 6 | EXP-01 | 区分旧系数结果，建立修正后版本基线 | 已发现版本与数据时间差异 | 待处理 |
| 7 | METHOD-01 | 评估资源约束下的派发后压力路由 | 已知批次估时跨窗口复现；资源影子 GPU 验收通过，19/1440 次建议改派 | 真实路由未改；下一步为最小 A/B |

CHECK 项先做最小复现，确认问题后再确定修复范围。每完成一项，更新本表、
记录提交与验证结果，再进入下一项，不把多个机制改动混在同一次性能比较中。

## FIX-01：prefill 阶段负载统计空窗

### 证据与原因

相关代码：

- `slora/server/router/req_queue.py`：`generate_new_batch()`。
- `slora/server/router/gpu_worker.py`：`_process_requests()`、`_get_state_for_reporter()`。

请求生成新批次时已经离开 `waiting_req_list`，但新批次在完成 adapter 加载、
初始化和 prefill 后，才加入或合并到 `current_batch`。
状态采集只遍历等待队列和 `current_batch`，因此遗漏了中间阶段的请求。
这些阶段存在协作让出和状态上报机会，遗漏可能传递到 Router。

CPU 模拟使用 100 个 prompt tokens、rank 16、beta=0.00845 的单请求，
执行真实的队列准入和 Worker 调度路径，以模拟 RPC 替代 GPU 执行：

| 阶段 | Waiting RWPT | Active RWPT | 可见请求数 |
|---|---:|---:|---:|
| 等待中 | 113 | 0 | 1 |
| 已准入、尚未 prefill | 0 | 0 | 0 |
| prefill 调用期间 | 0 | 0 | 0 |
| 完成后 | 0 | 0 | 0 |

这证明统计遗漏存在；尚未测量它在真实 trace 中的持续时间和性能影响。

### 修正目标与验收

- 明确 waiting、已准入/加载/prefill、后续执行、完成等阶段的统计归属。
- 未完成请求在各阶段持续可见，阶段转换不丢失也不重复贡献。
- RWPT Active、Token Count Active 和请求数统计使用一致的请求集合。
- 覆盖已有执行批次时新增批次、单 token 完成、prefill 失败等路径。
- 保留 waiting-only 指标的定义，避免在修复过程中改变消融含义。
- 先用不依赖 GPU 的回归测试验证，再测量真实运行中的遗漏比例。

### 实现与验证（2026-11-03）

- Worker 新增 `prefilling_batch`，在真实队列准入后、第一次异步调用前登记，
  覆盖 adapter 加载、RPC 初始化、prefill 及 RPC 合并阶段。
- 新批次转交给 `current_batch` 后立即清除过渡引用，两步之间不让出协程；
  过渡统计排除已完成请求，失败和取消退出时也清除引用。
- 保留已有 waiting 和 current-batch 字段定义，新增 `prefilling_request_count`、
  `prefilling_raw_tokens`、`prefilling_rwpt_tokens`。
- 请求数和 Active 负载均包含过渡阶段；waiting-only 的 RWPT、Token Count
  继续只统计等待队列。未调整 beta、路由权重或批次准入逻辑。
- 新字段已贯通 WorkerState 序列化、reporter、Router 接收、状态缓存、评分及
  路由诊断记录；旧消息缺少字段时默认为零，但混用旧 Worker 无法修正其统计遗漏。

新增测试：`benchmarks/tests/test_routing_experiment/test_prefill_load_visibility.py`。
共 23 项 CPU 测试，覆盖真实 ReqQueue 准入、各阶段负载守恒、旧批次合并、
部分及单 token 完成、加载/初始化/prefill/merge/decode 失败、取消清理、
上报到 Router 评分与诊断的传递，以及旧消息兼容。
测试通过 mock 禁用 CUDA 可用性检查，未运行 GPU 推理。

100 prompt tokens、rank 16 的请求，在 waiting、加载、prefill、decode
阶段的可见总贡献均为 113 RWPT，完成后归零；与已有 rank-64 请求合并时，
总贡献保持 267 RWPT，不重复计数。

针对 Worker、RWPT、状态序列化、reporter/cache、Router/DP manager、
诊断等相关测试，最终结果为 **195 passed, 6 deselected**。
6 项排除项已在修复前的 `63ee224` 独立副本中全部复现失败：

- `test_worker_state.py` 中两项仍期望旧的热点阈值默认值 10，当前为 1e9。
- `test_gpu_worker_cooperative_scheduling.py` 中一项未设置 profiled beta，
  且仍期望理论 gamma 的旧公式。
- `test_weight_configuration_effect.py` 中三项按 queue-length 公式断言，
  但配置使用默认 RWPT 指标。

首次扩大检查还出现一项 Hypothesis 样本生成过慢的健康检查失败，单独重跑和
最终回归均通过。上述旧测试未在本次修复中修改。

仅验证统计正确性，尚未验证真实运行的性能收益。未重启已有服务器；本次修复、
测试和本记录已作为 FIX-01 独立提交 `cf58f22` 保存，未推送远端。
FIX-02 的后续实现和验证记录见下节。

## FIX-02：已驻留 adapter 显存重复计数

### 证据与原因

相关代码：

- `slora/server/router/req_queue.py`：`_init_cache_list()`、`_can_add_new_req()`。
- `slora/server/router/gpu_worker.py`：`actual_adapter_memory_usage` 的采集和传递。

`actual_adapter_size` 已包含所有已驻留 adapter 的实际占用，但准入逻辑还会
累加当前批次及候选请求的 adapter 占用，其中可能包含同一个已驻留 adapter。

CPU 模拟使用总容量 800 cells、一个已驻留 rank-64 adapter 占用 256 cells，
当前请求和候选请求均使用该 adapter：

- 两个请求的预计 KV 峰值为 398 cells。
- adapter 只计一次时可用 KV 容量为 544 cells，应可准入。
- 当前逻辑又增加 256 cells，将可用容量压到 288 cells，返回拒绝准入。

### 修正目标与验收

- adapter 占用按集合计算：实际驻留占用，加上尚未驻留且本次确实需要新增的占用。
- 同一个 adapter 被多个请求复用时只计一次；已驻留但不在当前批次的 adapter
  也不能在再次使用时重复计数。
- 核对 cells 的单位和底层分配器定义，不靠降低预留量掩盖计算问题。
- 覆盖复用已驻留 adapter、新增未驻留 adapter、混合 rank 和容量边界。
- 保留真实的容量约束，避免为了扩大并发引入显存超配。
- 性能实验关注批次准入拒绝、实际并发和延迟，不能预先承诺收益。

### 实现与验证（2026-11-03）

本项基于 FIX-01 提交 `cf58f22` 实现；实现和 CPU 验证阶段暂存工作区，
后随下文 GPU 复验通过的代码与套件一并提交。

- `InferAdapter.get_lora_memory_usage()` 新增 `adapter_cells_by_dir`，
  由同一份 `adapter_dirs` 与 `a_len` 构造；已有返回字段保留。
- 默认 `ReqQueue` 接受可选驻留映射。总占用按“快照中的实际占用 + 本轮所需但
  尚未驻留的 adapter 预留”计算；新 adapter 继续使用与底层一致的 `rank * 4`
  cells 规则，每个 adapter 仅预留一次，闲置缓存仍占用容量。
- Worker 的准入、adapter 加载及 RPC 批次注册使用同一把锁，与预加载、显式
  淘汰和清空串行化。加载前登记 `prefilling_batch`，保留 FIX-01 的连续可见性；
  RPC 批次注册后释放锁，prefill 和 decode 不持有此锁。
- 正常加载（含内部淘汰）、预加载、显式淘汰及清空后刷新驻留快照；操作部分失败
  或取消时也尝试刷新。清空操作在批次仍在途时拒绝执行。
- 驻留变更前使旧快照失效。查询失败、缺少映射或映射与占用不一致时，停止新增
  准入，已有批次继续执行；失败重试限频为约 0.5 秒，空闲等待时短暂让出协程。
  旧占用数字保留供诊断，不将查询失败替换成零占用。
- Python 3.9 的锁在 Worker 协程首次使用时创建，避免同步构造阶段绑定错误的
  事件循环。正常 decode 不增加逐步内存查询。
- 本次覆盖 RankFlow DP Worker 的默认内存池路径。旧的纯数字调用保持原行为；
  张量并行入口、其他队列、BMM 与无内存池模式没有因此获得驻留去重修复。
  旧后端缺少新增快照字段时，默认 DP 内存池路径会暂停新增准入，需要配套更新。
- 未改变 KV 峰值估计、严格小于容量的边界、batch token 上限、并发上限、
  beta、路由权重和淘汰选择策略。

新增测试：`benchmarks/tests/test_routing_experiment/test_adapter_memory_admission.py`，
共 **39 项 CPU 测试**，覆盖驻留/新增/闲置 adapter、混合 rank、共享复用、
容量边界、底层快照、查询失败和恢复、内部淘汰、预加载、清空、部分失败、
取消与两种方向的并发交错；旧接口与非内存池模式也有兼容测试。
更新了既有测试的 Worker 初始化字段、驻留快照及参数传递断言。

800-cell 复现中，已驻留 rank-64 adapter 只计 256 cells，KV 预算恢复为
544 cells，预计 KV 峰值 398 cells 的新请求可准入。总容量降至 654 cells 时，
KV 预算恰为 398 cells，仍按原严格边界拒绝；655 cells 时允许。

最终相关回归为 **267 passed, 12 deselected**，测试禁用 GPU 初始化，使用 CPU
数据与模拟 RPC。排除项均已在修复前版本确认失败：FIX-01 记录的 6 项，以及
`test_gpu_worker_reqqueue.py` 中另外 6 项（4 项没有有效推理模型仍期望正常响应，
2 项使用未配置 rank 的 `base` adapter）。新增快照接口所需的集成测试已更新，
未把接口变化导致的失败当作历史失败排除。

尚未执行 GPU 冒烟或性能对照，不能据此认定吞吐或延迟已经改善。
下一步可先联合验证 FIX-01/FIX-02，再推进 CHECK-01；CHECK-02 的 Router
缓存目录一致性仍为独立待核查项，本次准入不依赖该目录。

## GPU 验证准备（2026-11-03）

用户授权准备验证架构，本轮不启动 GPU 实验。新增 `dp-gpu-fix-validation`，
默认 GPU 0,1、两个 Worker、4096-cell 内存池；一次启动内依次完成冷加载、
驻留复用和混合 rank 容量边界验证。两卡共 36 个请求，各阶段等待全部完成后
继续，保留缓存，不作性能曲线数据。每阶段超时 120 秒。

- 修通 CLI 到实际配置的 GPU/worker 覆盖，GPU 列表可推断 worker 数；
  普通套件不显式覆盖时保留原来的 GPU 1,2,3。新增无启动副作用的 `--dry-run`。
- 只清理本 Runner 启动的进程组，不再全局匹配或强杀未知 GPU 孤儿进程。
  选定 GPU 被占用时拒绝启动；全局运行文件用互斥锁保护，发现已有 S-LoRA
  API 服务时拒绝并行运行。未知、脱离本进程组的残留不自动清理。
- Worker 验证日志默认关闭，验证套件自动打开，普通套件可用
  `--validation-log` 开启。逐请求生命周期、成功/拒绝准入预算与实际驻留快照
  分 Worker 保存；Router 单独记录实际接收并应用的 prefilling 上报。
- 验证不只检查请求成功或无 OOM：核对三阶段负载守恒、终止清零、Router
  prefilling 传递、驻留/新增集合去重、KV 预算和严格容量边界，并要求观察到
  真实内存拒绝及旧预算会拒绝、新预算允许且不受其他准入上限阻挡的候选。
  未覆盖为 `incomplete`，错误为 `failed`，均不作为成功返回。
- 保存请求计划、实际配置和关键源文件 SHA-256。成功套件跳过性能分析和作图；
  代码和预算见证不能替代修复前后相同协议的 GPU 性能对照。
- 已检查本机模型/adapter 配置和 CLI dry-run，未加载 GPU 模型。
  本轮最终相关 CPU 回归为 335 passed、6 deselected；排除的 6 项是 FIX-02
  已独立确认的 ReqQueue 历史失败。另一次更广的尝试停在旧进程管理测试：
  其模拟 Worker 不发送就绪信号，已终止该次测试，不将其计入通过结果。

运行命令、阶段和输出说明见 `benchmarks/GPU_FIX_VALIDATION.md`。FIX-02 与本轮
验证准备阶段尚未提交；后随 GPU 复验通过的代码与套件一并保存。
FIX-01 的独立提交保持不变。

## 首轮 GPU 验证与 FIX-03（2026-11-03）

用户运行 `dp-gpu-fix-validation`，GPU 0,1；诊断目录为
`benchmarks/routing_comparison_results/fix01_fix02_gpu_validation/run1/` 下的
`dp-gpu-fix-validation/diagnostics/server_20261103_172042_089730/`。
本次排查没有重新启动 GPU 模型，原始日志和失败 summary 保持不变。

### 实测结论

- 三阶段 HTTP 请求共 36 个，全部成功；两个 Worker 各接收和完成 18 个请求。
- 6920 个生命周期快照中记录到 19892 次贡献变化，全部为
  `request contribution changed across stages`，不是 19892 个失败请求。
- 同一请求接收时为 258 个输入 tokens、397 RWPT；prefill 后变为 259 个
  tokens、399 RWPT，decode 后继续增长。最大观测增量为 767 个 tokens：
  原始 514 变成 1281，rank-16 请求的 RWPT 从 583 变成 1454。
- 无缺失覆盖项；驻留复用候选检查 4191 次、新增预留检查 709 次、内存拒绝
  4862 次、旧预算误拒见证 9 次，Router 收到并应用非零 prefilling 上报 80 次。
  这些是重复采样/候选检查次数，不是独立请求数。
- 一次预算见证：池 4096 cells、驻留 384、新增预留 0、预计 KV 峰值 3711；
  新预算 3712 允许，旧预算 3328 拒绝，并且不受并发或 batch token 上限阻挡。
  这支持 FIX-02 的现场预算修正，不能证明性能改善或将整轮标记为通过。

### 根因与修复

单 GPU 的模型调用在 Worker 本地执行。`Req.to_rpc_obj()`、
`InferBatch.init_batch()` 和 `Req.prompt_ids` 原先共享同一列表；
`ModelRpcServer.forward()` 向 `all_input_ids` 追加生成 token，因而也修改了
原始 prompt。负载统计读取其动态长度，RWPT/Token Count 随 decode 增长；
响应中的 `req.prompt_ids + req.output_ids` 也有重复拼接输出的风险。

- `InferBatch.init_batch()` 为推理历史复制输入列表，推理仍正常累积生成 token，
  不再修改调用者 prompt。修改覆盖单 GPU 本地与 RPC 输入两种入口。
- Worker 的 waiting、prefilling、active、top-K 和验证记录统一读取构造请求时
  固定的 `req.input_len`；不改变 beta、w2、显存预算或路由公式。
- 验证记录额外保留 `prompt_buffer_len`，检查它等于原始输入长度；既有跨阶段
  贡献守恒检查不放宽。源文件 manifest 增加 InferBatch、model_rpc、io_struct。
- CPU 测试使用真实 `Req -> RPC 字典 -> InferBatch.init_batch`，仅将张量创建
  放到 CPU，模拟真实生成对 token 历史的追加。验证原始 prompt 不变、贡献
  守恒、完成后清零、响应不重复输出；另测三个阶段固定长度及污染检测。
  修复前复现失败，修复后相关回归 **341 passed、6 deselected**；仍为已确认
  的 6 项历史 ReqQueue 失败，未增加排除项。

首轮状态仍是 `failed`，没有通过重写旧日志或归一化旧贡献让它变成通过。
用户随后以同一配置运行 `run2`，结果见下节。该问题对历史性能数据的具体
影响尚未量化。
首轮诊断时 FIX-02、FIX-03 和验证套件尚未提交，随后完成下文 GPU 复验。

### run2：GPU 正确性验证通过

用户于 2026-11-03 执行修复后套件，诊断目录为
`benchmarks/routing_comparison_results/fix01_fix02_gpu_validation/run2/` 下的
`dp-gpu-fix-validation/diagnostics/server_20261103_173839_417643/`。
使用 GPU 0,1、两个 Worker、4096-cell 内存池，参数与三阶段协议不变。

- 原始 `validation_summary.json` 为 `passed`，errors 和 missing_coverage 均为空；
  以当前检查器只读重分析，完整 summary 与保存结果一致。
- cold_load 4/4、resident_reuse 8/8、capacity_boundary 24/24 请求成功；
  Worker 0 接收并完成 17 个，Worker 1 接收并完成 19 个，均最终排空。
- 6978 个生命周期快照通过请求集合守恒、逐请求贡献和上报总量检查；
  49058 个请求阶段样本都有 `prompt_buffer_len`，与原始 input_len 一致，
  没有 prompt 列表增长或输入长度漂移。
- 驻留复用检查 4253 次、新增预留检查 712 次、内存边界拒绝 4927 次，
  旧预算误拒候选 9 次。以上为候选检查/采样次数，不是失败请求数。
- 一次预算见证：Worker 0，池 4096、驻留 384、新增预留 0 cells；预计 KV
  峰值 3711，新预算 3712 允许，旧预算 3584 拒绝；并发和 batch token 上限
  均允许。新增预留、驻留集合去重及严格小于容量的校验均通过。
- Router 记录 72 个逐 worker 路由压力样本，实际接收并应用非零 prefilling
  上报 72 次；本套件的三阶段压力传递检查通过。
- manifest 的 13 份关键源码 SHA-256 均与检查时工作区一致。保留实际运行的
  日志、结果和 manifest，未修改原始 evidence，也未重新启动 GPU 模型。

本次通过范围是上述配置与覆盖场景的 GPU 正确性验证，不能推广为所有后端、
异常路径或性能均已验证。小内存池、长输出和各阶段突发发送刻意触发容量等待；
控制台的 0.38 req/s、平均延迟 36.349 s 不作为正式性能数据。
manifest 标记 `performance_result=false`，CLI 已跳过性能分析。

下一步先保存已验收修复的代码版本，再按计划处理 CHECK-01/CHECK-02；正式
性能对照需使用明确版本、相同硬件/trace/参数及统一缓存起始协议。
复验核对阶段仅更新验证记录，未新增代码修改或重跑 GPU 实验。经用户要求，
将 FIX-02、FIX-03、验证套件、相关测试和本记录一并提交；本次未推送远端。

## CHECK-01：乐观预增与状态上报的因果对齐

相关代码：

- `slora/server/router/dp_manager.py`：`_optimistically_update_worker_load()`、
  `_process_worker_states()`。
- `slora/server/router/adapter_aware_router.py`：`update_worker_state()`。

复查前版本派发会预增 Router 本地负载，后续上报则整体替换 Worker 状态。
如果某份上报尚未包含刚派发的请求，整体替换可能提前清除这部分预增。
现有 `report_seq` 是状态报告序号，不能单独证明某个派发请求已经被报告覆盖。

### 复现与实现（2026-11-03）

基于已提交的 `21ea7cc` 继续修改，没有启动 GPU、修改 beta/w2、显存准入或
主动复制策略。新测试先采集 queue=0 的状态，再派发一个 100-token、rank-64
请求，最后注入此前的状态；修复前实际把 queue=1 清成 0，修复后保留
queue=1、154 RWPT 和 1 个未确认请求。触发频率及性能影响仍未量化。

- 新增 `DispatchTracker`：分别保存不可被乐观预增修改的原始上报、每 Worker
  派发编号和未确认请求账本；条目记录 request_id、原始 tokens、RWPT、创建
  时间及发送结果是否不确定。评分状态由原始快照与尚未确认的贡献重新合成。
- 每次 Manager 启动生成 `routing_epoch` 并传给 Worker。普通 adapter-aware
  请求携带此标识及每 Worker 递增的 `dispatch_seq`；控制命令不占用派发编号。
  RR 保持原发送/选择语义，不使用乐观负载账本。
- Router 在发送 await 之前预记账；用协程锁保持并发调用的派发/发送顺序。
  Worker 将请求成功入队或明确拒绝后，同步推进 `ack_dispatch_seq`，与负载
  一起采集。`report_seq` 仍独立表示状态快照顺序。
- 仅接受同一会话、报告序号递增、确认水位不后退且不超出已分配编号的上报。
  只移除确认水位以内的条目，其余重新加到新快照上。重复/迟到/跨会话报告
  不更新 Router、cache 或 ReplicaManager。新版 adapter-aware 不静默回退到
  不带协议字段的旧 Worker；首次发现不兼容 Worker 时阻止向其派发。
- Router、状态缓存与 ReplicaManager 使用同一合成状态；原始上报单独保存。
  切换负载指标时从账本重算，重置统计或缓存不会清掉派发进度。
- ZMQ 明确未入队的 `Again` 撤销当次预留后最多重试三次，允许序号留下空号。
  其他发送异常/取消视为结果不确定：保留账目、不自动重发，阻止继续向该
  Worker 派发，直到后续上报确认交接。诊断日志故障不触发请求重发。
- 很快完成或失败的请求可以通过后续确认水位直接移交为零负载，不依赖
  Router 接收终止响应。采样失败不伪装为健康的空快照，不能据此清账。
  超过 10 秒仍未确认的请求在既有健康检查中告警，不按 TTL 删除账目。
  不新增可靠投递通道、自动热重启或完整取消机制；API Abort 不代表 GPU 已停止。

### 验证与下一步

新增 `benchmarks/tests/test_routing_experiment/test_dispatch_accounting.py`，共
40 项 CPU 检查，覆盖确定性交错、部分/全部确认、提前完成、两 Worker 独立
序号、发送等待期间确认、超时回滚与空号、未知结果不重试、并发顺序、协议
不兼容、序列化、采样失败和诊断故障；实际接收协程还覆盖无效请求的终止
错误响应和控制命令不推进确认水位。使用真实 Manager/Worker 的验证日志
测试对账分析器及损坏证据检测。相关回归 **381 passed、6 deselected**，仍只
排除此前独立确认的 6 项 ReqQueue 历史失败，没有新增排除项。

现有 `dp-gpu-fix-validation` 已增加派发/接收编号、原始与有效负载、确认水位
及待确认条目的日志。三个阶段不变，全部完成后最多再等 5 秒确认 Router
账本排空；失败或覆盖不足仍不能作为通过。新 manifest 标记
`dispatch_accounting=true`，并记录包括新增模块在内的 17 份关键源码。
summary 增加 `dispatch_accounting`，其中 `noncovering_reports_preserved` 表示
观察到未覆盖请求的报告且其贡献仍被保留的次数。若为零，不能声称该交错在
真实 GPU 运行中触发；对应顺序已由 CPU 确定性用例覆盖。

历史 run1/run2 原始日志和 summary 未修改；旧 run2 只证明当时 FIX-01/02/03
版本的既有套件通过，不证明新增 CHECK-01 已通过 GPU 验收。待用户使用新
输出目录运行扩展后的套件，命令见 `benchmarks/GPU_FIX_VALIDATION.md`。
本项实现、测试及说明随本次 CHECK-01 提交保存；GPU 复验仍待进行，未推送远端。

### L40 GPU 复验（2026-11-04）

用户执行扩展套件，诊断目录为
`benchmarks/routing_comparison_results/l40_check01_gpu_validation/run1/` 下的
`dp-gpu-fix-validation/diagnostics/server_20261104_212605_907583/`。
36 个请求全部完成，两个 Worker 各完成 18 个，最终确认水位均为 18，待确认
集合及合成负载归零。summary 和只读离线复检均为 `passed`，errors 与
missing_coverage 为空；17 份关键源码哈希匹配当时工作区。

实际观察到 18 次未覆盖确认的上报交错，相关请求贡献仍被保留。例如 Worker 1
仅确认编号 1，编号 2 尚未确认，Router 将队列长度从上报的 1 合成为 2，
保留额外的 397 RWPT。该次数是上报事件数，不是独立请求数。
结束前另追加了 4 条合法上报，离线统计 accepted_reports 为 3317，原 summary
为 3313，其他验收结果一致；没有改写原 summary。

这证明当时版本在该双 Worker 正确性套件中通过，不是性能收益结论，也不代替
后续 CHECK-02 版本的 GPU 验证。

## CHECK-02：缓存命中信号是否反映 GPU 实际驻留

相关代码：

- `slora/server/router/gpu_worker.py`：`_load_adapters()`、`adapter_cache`、
  `_handle_finish_req()`。
- `slora/server/router/model_infer/infer_adapter.py`：`load_adapters()`、
  `check_and_evict_by_threshold()`。
- `slora/server/router/model_infer/model_rpc.py`：`exposed_load_adapters()`。

### 核查结论（2026-11-04）

风险已确认。本轮只做代码核查与 CPU 见证测试，不修改生产代码、不运行 GPU，
不提交 Git；此前 CHECK-01 实现不在该次审计修改范围内。

底层 `InferAdapter.load_adapters()` 可以调用阈值淘汰，但淘汰结果只保存在局部
变量，没有通过 `ModelRpcServer.exposed_load_adapters()` 返回给 Worker。
Worker 的 `_load_adapters()` 在操作后刷新 `resident_adapter_cells`，却仅向
`adapter_cache` 添加新 adapter，不删除内部淘汰的目录。上报仍从后者取集合。
因此 FIX-02 的显存准入账目可以正确，而 Router 的缓存亲和性信号同时错误。

新增 `benchmarks/tests/test_routing_experiment/test_cache_residency_audit.py`：
只替换 GPU 存储和加载/淘汰，真实调用 Worker、RPC 服务入口、状态上报、
CHECK-01 对账、Router 评分和命中统计。使用空的活跃批次集合，A 可被淘汰；
内部淘汰场景的模拟驻留占用高于默认 90% 阈值，但没有运行实际 GPU 淘汰策略。
这验证的是“内部淘汰发生后，元数据是否正确同步”，不代表已测得生产触发概率。

| 场景 | 底层驻留快照 | 最终上报目录 | 结论 |
|---|---|---|---|
| 普通加载、无淘汰（对照） | A、B | A、B | 最终一致 |
| 加载 B 时内部淘汰 A | B | A、B | A 被持续误报为命中 |
| 成功预加载 B、无淘汰 | A、B | A | B 驻留但被漏报 |
| 淘汰 A 后加载失败 | 空 | A | 已淘汰项在失败后的上报中仍存在 |

另一个窗口发生在普通加载的 `_cooperative_checkpoint()`：实际驻留快照已刷新，
`adapter_cache` 尚未添加 B，就可能发出一份缺少 B 的状态；成功加载后的最后
一次上报能够补上 B，但不能清除已被内部淘汰的 A。

主问题的确定性见证：底层仅有 B，Worker 最终上报 A、B；状态经过 CHECK-01
的合法会话/确认水位检查后，Router 对不存在于底层的 A 仍给出 **1.0 分**，
并将一次路由记为 `cache_hits=1`。这证明错误内容会进入评分和命中统计，
并非只是尚未抵达的旧网络消息。该见证只使用一个候选 Worker，不据此声称
已经测得多 Worker 派发变化或性能损失。RR 的缓存观测也读取同类上报，但
RR 的轮询选择本身不使用缓存评分。

5 项审计见证全部通过；其中 1 项是正常对照，4 项用于确认现存不一致，
“通过”表示成功复现缺陷，不表示 CHECK-02 已修复。连同 CHECK-01、显存准入
和 prefill 可见性相关检查，共 **113 passed**。后续修复时应将风险见证改为
断言上报与有效驻留集合一致的回归测试，不能继续将陈旧行为当作期望结果。

尚未量化现有 max_lora_ratio=0.2 等正式配置中的触发频率、持续时间或性能
影响。预加载路径在此前关闭主动复制的正式实验中没有启用，不能用其漏报
解释那些实验。现有 GPU 套件主要检查负载和预算，尚未要求缓存集合与实际
驻留严格一致；因此先前 run2 通过也不能排除此风险。

下一步先设计缓存目录与有效驻留快照的统一更新，并覆盖加载成功、内部淘汰、
预加载、操作失败和快照查询失败等路径，再测量真实运行中的影响。

### 实现与 CPU 回归（2026-11-09）

默认 DP 内存池的目录已统一派生自有效驻留快照；`cache_state_valid` 贯通上报
和 Router 消费，查询失败不沿用旧缓存奖励，也不当成未命中。未知状态不影响
Worker 健康和 CHECK-01 的确认/负载对账。新增未知观察数量和有效观察分母。
预加载补充上报，正常加载/淘汰不再独立增删默认路径目录；BMM 和无池路径
保持原维护方式。未改变路由权重、准入预算或底层淘汰策略。

35 项 CHECK-02 专项通过，主相关回归 492 passed、8 个既有失败排除；副本管理
性质检查另有 60 passed。诊断已补充缓存目录/有效性及对应驻留快照。
本轮未启动 GPU、未提交或推送；专门的真实淘汰 GPU 验证和性能影响仍待测量。
完整边界、测试方式及后续验收见
[CHECK-02 修复记录](docs/changelog/2026-11-09-cache-residency-consistency.md)。

### CHECK-02 专项 GPU 验证准备（2026-11-09）

已新增独立套件 `dp-cache-residency-validation`，运行方法和验收边界见
`benchmarks/CACHE_RESIDENCY_VALIDATION.md`。仅一个 Worker：清空后用 15 个
rank-64 逻辑别名填至 3840/4096 cells，再通过普通加载 rank-16 adapter
触发底层内部淘汰。逐步保存后端真实驻留、Worker 目录与 Router 已应用的
匹配水位快照；请求实际被淘汰的 A 验证未命中，再请求 A 验证复用，最后清空。

控制入口只在专用验证环境中开启，不增加公共 API；观察探针不刷新元数据，
不修改生产淘汰策略。无真实淘汰或复用覆盖不足为 `incomplete`，集合/账目/请求
错误为 `failed`，不能仅凭请求成功给出通过。仍不是性能实验。

新增 42 项 CPU 协议检查通过；含既有 CHECK-02、CHECK-01、路由和准入的
主回归为 534 passed、8 deselected，排除项与前轮相同，没有新增排除。
只读核对本机模型配置和 CLI dry-run 均成功。本轮未启动 GPU，待用户运行后
检查 `cache_validation_summary.json`，再决定 CHECK-02 是否完成验收。

### CHECK-02 专项 GPU 验收通过（2026-11-09）

用户运行 `dp-cache-residency-validation`，GPU 0、一张 L40、一个 Worker，
沿用原 LLaMA-7B 及 rank-16/64 adapter，4096-cell 池；没有引入 LLaMA-2、
rank-128、主动复制或参数搜索。结果目录为
`benchmarks/routing_comparison_results/l40_check02_cache_validation/run2/`，诊断子目录
`dp-cache-residency-validation/diagnostics/server_20261109_214712_361106/`。

- 原始 summary 和独立离线重分析均为 passed，errors/missing_coverage 均为空。
- 20 个排空检查点的后端驻留映射、Worker 本地/上报目录、Router 原始及
  已应用目录一致，上报水位覆盖对应操作。初始与最终清空均为 0/4096 cells。
- 预加载 15 个 rank-64：3840 cells，剩余 256。普通加载 rank-16 真正淘汰
  3 个 rank-64（bactrian 别名 -0/-1/-2），释放 768、分配 64，最终驻留
  3136、剩余 960 cells；可用容量增加 704，与释放/分配严格相符。
- 请求被真实淘汰的 bactrian 别名 -0：第一次 Router 观察为未命中、奖励 0，
  重载后第二次为命中、奖励 1；均成功完整生成 16 tokens。重载与复用后的
  驻留均为 576 cells/3 个 adapter，最终重置为空。
- manifest 的 16 份关键源码 SHA-256 与当前 `b1d6c77` 代码逐项匹配，未覆盖
  旧 summary 或原始 evidence，没有为核查再次启动模型或改动生产代码。

这次验收只证明上述单 Worker、默认 DP 池化后端及检查点的真实淘汰路径一致性，
不证明多 Worker 性能收益、任意时刻强一致或其他后端全部正确。summary 标明
performance_result=false；两条诊断请求的吞吐/延迟不纳入正式实验曲线。
下一步为 rank-128 两条 GPU 内核路径与 LLaMA-2 单卡混合 rank 推理冒烟，再做
L40 参数校准与修正后基线。此次仅记录验收，不提交或推送 Git。

## EXP-01：版本一致性与修正后基线

### 多 rank 扩展准备（2026-11-09）

用户考虑在新实验中加入 rank-128，并明确优先选择兼容的公开已训练权重。
已有路由/负载/准入代码按配置处理 rank，BGMV 源码列有 128，但不据此宣称
当前 GPU 已完成端到端支持验证。本轮新增 CPU 兼容性工具、128 的负载与
512-cell 准入回归，并准备两条内核路径的手动 GPU 检查；profiling 准备工具
补齐 Safetensors 输入、禁止向上扩张 rank。旧实验默认模型、rank、beta 不变。

公开候选尚未确认与当前第一代 LLaMA-7B 匹配：已核实的 CCDS-Scaling
rank-128 Q/K/V/O adapter 基于 LLaMA-2-7B，未下载或冒充兼容模型。
当前尚无可用的新 rank-128 权重，GPU 和 L40/rank-128 的 beta 校准未执行。
细节、候选固定修订与后续命令见 `benchmarks/rank_profile/RANK128_SUPPORT.md`。
本轮主 CPU 回归 570 passed，16 项 GPU 检查 skipped，8 个已知历史失败排除
保持不变。原有 rank-16/64 文件通过新的 CPU 结构及形状检查；没有新权重下载，
没有 GPU 运行、Git 提交或推送。

### rank-128 首轮 GPU 验证与测试参照修正（2026-11-09）

用户在 L40 GPU 0 执行 `test/kernel/test_rank128_correctness.py`，原始结果
8 passed、8 failed。四个投影的 A 路径在 BGMV/Triton 下均通过；B 路径都在
CPU 参照矩阵乘法处报 `(1x8) @ (4096x8)` 等形状错误，尚未执行对应内核。
这是此前新增测试漏了 B 的转置，不是已观测到的 GPU 数值不一致。

核对实际 B 打包和既有多 rank 测试后，仅将参照修为
`x[:, :rank] @ packed.reshape(hidden, rank).T * scale`，未改生产实现或放宽
容差。共用参照函数补充 10 项 CPU 非方阵布局回归（五 rank 的 A/B），GPU
skip 移到 GPU 函数，保证无 GPU 时仍能发现参照错误。相关专项 92 passed、
16 skipped。修正后完整文件应为 26 passed（10 CPU + 16 GPU），尚待用户在
空闲 GPU 重跑；不把首轮 8 项 A 通过扩写成全部 kernel 通过，未启动 GPU 或提交。
原始失败附件 `de4eb6ff-708e-4a30-9205-3dce346d11db/Pasted text.txt` 保留。

### rank-128 内核复验通过（2026-11-09）

用户在同一 L40 GPU 0 重跑修正后的测试文件，提供的完整日志为
26 passed in 6.71s，无失败、跳过或排除。其中 10 项 CPU 参照及 16 项 GPU
用例全部通过；后者覆盖五种混合 rank 的 Q/K/V/O、A/B、BGMV/Triton prefill，
沿用原容差，未修改生产内核。首轮测试参照错误已闭环，历史失败日志保留。

此结论限于本测试的随机张量/形状/布局，不代表真实 LLaMA-2 + rank-16/64/128
已完成推理。下一步先做单卡真实权重的单请求、混合批次与加载/复用冒烟，再校准
beta/w2 和建立新基线。本轮仅依据用户运行日志记录验收，未再次启动 GPU、提交
或推送 Git，测试参照修正仍在工作区待提交。

### LLaMA-2 补充模型资产准备（2026-11-09）

保留当前 LLaMA-7B，新模型作为补充对象，先分离跨模型 16/64 对照与后续
rank-128 扩展。已筛出声明基于同一 `meta-llama/Llama-2-7b-hf` 的原生候选：
农业指令 rank-16、dfurman Instruct rank-64、CCDS MMLU rank-128。
三份固定修订的配置通过 CPU 检查，远程 Safetensors 头部的 32 层 Q/K/V/O、
256 个 A/B 张量和 rank 维度也通过检查；只读约 34--35 KB 头部，没有下载完整权重。

官方基础模型两份 Safetensors 的发布方 LFS SHA-256 与固定修订的 NousResearch
镜像一致，但未本地重算整文件，也未证明 tokenizer/config 逐项等同；不将镜像
作为绕过原模型许可或访问条件的依据。adapter 的许可缺失/unknown 仍须核实。

最小完整权重集合约 13.36 GiB，当前软配额仅余约 15.03 GiB，下载后余量紧张。
本轮只准备清单与方案，不下载大文件，不运行 GPU、不修改旧默认配置、不提交。
资产清单离线检查及既有 rank-128 专项共 31 passed，不能当作 GPU 通过。
固定修订、字节数、发布方 SHA、头部校验值和排除原因见
`benchmarks/rank_profile/llama2_assets.json`；后续步骤见
`benchmarks/rank_profile/LLAMA2_EXPERIMENT_PLAN.md`。

许可/空间后续复核：`/disk14T_1/hzheng` 与 `/disk14T_2/hzheng` 均属于当前用户，
权限检查可写且用户块配额未设置，后者剩余约 13.02 TiB。拟将新模型单独放入
`/disk14T_2/hzheng/models`，不需要删除旧资产腾挪 `/home`；没有创建目录或下载。
CCDS rank-128 权重许可仍不明确，新增优先候选
`EleutherAI/Llama-2-7b-hf-warmup` 的固定修订及 `checkpoint-106`：模型卡明确
声明 llama2，配置和远程 256 张量头部通过检查，仍不是整文件或 GPU 验证。
rank-16 模型卡声明 llama2，rank-64 明确限研究、无不受限再分发许可证明。
官方基础模型 gated 访问仍需用户自行确认；没有读取账号凭据或接受条款。
完整固定信息及权限边界已同步到上述 JSON/方案，旧实验默认设置不变。
许可/空间离线检查增补后，同组 CPU 测试 34 passed（1 个既有弃用提示）。

另新增 `benchmarks/rank_profile/download_llama2_adapters.py`，仅下载上述三档
LoRA，rank-128 使用 EleutherAI，三档含配置/模型卡共 832.12 MiB。固定修订和
全文件 SHA-256，curl 断点续传、校验后发布，保存每档本地检查 receipt；不下载
基础模型、不占 GPU、不修改旧默认。默认目录在数据盘，支持 dry-run、离线复查。
含 17 项下载安全测试的同组 CPU 回归为 51 passed（1 个既有弃用提示），实际
完整权重下载留给用户执行，不能把替身网络测试误记成已下载。

实际下载更新（2026-11-09）：用户通过命令级 `127.0.0.1:7890` 代理完成
rank-16/64/128 三档下载，存于 `/disk14T_2/hzheng/models/llama2-adapters/rank*`，
其中 rank-128 为 EleutherAI `checkpoint-106`，不是 CCDS。随后独立离线
`--verify-only` 退出码 0：九份权重/配置/README 文件大小及 SHA-256 全部通过，
三档各 256 个 F32 张量的全层 Q/K/V/O 结构通过。本地 receipt 记录实际来源；
原始候选 JSON 中未下载标记保留其初筛快照含义。不下载基础模型、不运行 GPU，
不将结构检查视为端到端推理通过，旧实验默认不变，未提交。

基础模型下载准备：新增 `benchmarks/rank_profile/download_llama2_model.py` 和
`llama2_base_download.json`，仅取官方固定修订的两份 Safetensors 及 10 个小文件，
约 12.554 GiB，默认目标 `/disk14T_2/hzheng/models/llama2-7b`。复用已测试的
curl 续传/发布逻辑，补充小文件 Git blob 校验和 token 经 stdin 传递，不把
token 放命令参数、认证文件或 receipt；须用户自行确认官方批准及条款。
支持 metadata-only、dry-run、离线复查；无镜像回退。检查 323 个 tensor（含
32 个 FP32 rotary buffer），不误判为全 F16。含新 24 项的 CPU 检查共
75 passed（1 个既有弃用提示）。未下载完整基础模型、未读取用户凭据、未启动
GPU、未修改实验默认或提交 Git；实际下载命令见 LLaMA-2 方案。

NousResearch 路线核查与适配：为脚本加入显式 `--source nousresearch`（默认
仍官方），固定修订 `8efe6c9b93655b934e27bd9981e3ec13e55aee9d`，默认独立目录
`/disk14T_2/hzheng/models/llama2-7b-nousresearch`。公开小文件匿名访问及 SHA-256
通过，两个大分片的发布方哈希与官方一致，但未完整下载。单独固定镜像小文件
清单，不把 tokenizer/config 的差异说成全仓库等价；排除 pad_token_id=32000
的非必需 generation_config。镜像模式不读取/发送 HF_TOKEN、失败不自动回退，
仍须用户确认许可。新增 12 项后同组 CPU 回归 87 passed（1 个既有弃用提示）。
另外真实 CPU tokenizer 加载发现当前 slora 缺 sentencepiece，auto 模式报
ImportError；未继续 slow/样例编码、未安装/升级环境，临时小文件已清理。
下载不受该缺包影响，推理验证仍待完成，未运行 GPU、切换模型默认或提交 Git。

实际基础模型完成（2026-11-09）：第二分片 curl 18 中断后由用户续传完成，
NousResearch LLaMA-2-7B 存于 `/disk14T_2/hzheng/models/llama2-7b-nousresearch`。
独立 `--source nousresearch --verify-only` 退出码 0：两个分片的本地完整
SHA-256 与固定官方发布方哈希一致，九份镜像小文件和 323-tensor 结构检查通过。
另将 rank-16/64/128 对实际本地模型 config 做 CPU 复查，三档各 256 个张量
结构及文件检查通过；不等于数值推理或 GPU 验收通过。下载 receipt 已由脚本保存，
原始 JSON 仍保留初筛快照，不把旧未下载标志当作当前本地状态。
sentencepiece 仍缺失；后续先补依赖和 CPU tokenizer 验证，再做 GPU 正确性
检查及 CHECK-02，之后才校准 beta/w2 和正式实验。未改环境、默认参数或提交。

Tokenizer 后续完成（2026-11-09）：按用户要求只补装 sentencepiece 0.2.1
二进制包（`--no-deps`），PyTorch 2.0.1+cu118、Transformers 4.30.2、tokenizers
0.13.3、protobuf 6.33.2 不变。通过真实 get_tokenizer + 本地文件离线检查，
auto/slow 各 8 个样例往返、BOS、批编码/padding 及 ID 范围通过，7 个常规样例
两模式 ID 一致；显式 `<s>` 模板样例的两模式编码有差异但各自可原样解码，
未强行修改配置。原 LLaMA-7B 另有 7 个样例 CPU 往返通过。CUDA 未初始化，
安装后相关 CPU 回归 87 passed（1 个既有弃用提示）。模型/tokenizer 文件和
运行默认未改，未提交；CPU 准备完成，GPU 推理与 CHECK-02 仍待验收。

### Git 工作区整理与本地提交（2026-11-09）

- `fd99a26`：CHECK-02 缓存驻留同步、未知状态隔离及专门淘汰验证协议。
- `3cfa03f`：原生 rank-128 结构检查、Safetensors profiling 输入、禁止向上
  扩张 rank，以及负载/准入和可选 GPU 内核回归。
- LLaMA-2 固定资产清单、官方/NousResearch 下载工具和实际环境/验证记录，
  随本次最后一组提交保存。仅提交源码、测试、元数据及文档，不打包权重、
  实验运行输出、认证文件或环境二进制；本轮不推送远端。

测试整理：删除一份只读历史快照测试文件（原 8 个用例），将必要的已选 adapter
清单检查并入下载行为测试（新增 3 个参数化用例）；保留历史许可/配额文档，
不再把这些记录中的常量当成运行正确性。去除缓存审计的一处调试打印，所有
状态/缓存/淘汰/认证/续传断言及 GPU kernel 检查仍保留，不通过删测试掩盖失败。

验证：相关 CPU 主回归 612 passed、16 skipped、8 deselected；16 项均为
显式隐藏 CUDA 后跳过的 GPU 检查，8 项为此前确认的历史失败，没有新增排除。
副本管理性质测试另有 60 passed。下载/rank 专项 82 passed 是主回归子集，
不额外相加。`git diff --check` 通过，CHECK-02 与 rank-128 的真实 GPU 验收
仍待完成，CPU 通过不代表性能收益或可直接用于正式论文结果。

### 已确认的情况

- 现有主要 modelctx2048、9 RPS 结果的时间早于新 rank 系数代码提交。
- `45cbe6b` 于 2026-07-26 将运行时代价改为离线校准系数，
  当前默认 beta=0.00845。
- 已存在 `dp-realtrace-rwpt-active-9rps-w2-search-profiled` 搜索套件。
- 本轮检查的 `09_profiled_beta/rwpt_active_9rps_w2_search/` 目录下有服务器日志，
  未发现完整的 `results.jsonl`，不能据此宣布新系数搜索已完成。

### 后续要求

- 旧数据继续保留其历史版本身份，不当作当前系数版本的复测结果。
- 运行记录包含 commit、rank 系数、路由参数、trace、硬件和缓存初始状态。
- 修复影响准入等共享行为时，对照方法也需要使用修复后的共同执行基础。
- beta 改变负载尺度后，不能直接假定旧 w2 仍最优。
- 比较 TC Active 与 RWPT Active 时检查尺度和参数校准的公平性。
- 先在已有代表性负载点建立基线；若评价适用范围，仍需包含低负载与过载情况。
- 运行次数、服务器复用和启动成本在实际开跑前统一安排，不在本记录中启动实验。

## METHOD-01：批次准入感知的请求等待代价路由

### 当前方法的局限

当前主体评分为 `U_i = w_c * H_i - w_l * L_i / B`。
当 w_c=1、w_l=0.4、B=3072 时，缓存命中允许额外约 7680 个 RWPT 单位的负载差。
这个固定交换比例不直接反映 adapter 加载耗时、批次准入条件和显存阻塞。

现有结果提示缓存命中率与延迟不总同向：6 RPS 下命中率更高但 TTFT 更差，
9 RPS 下收益较明显，10 RPS 下 P90 TTFT 有退化。这些现象是研究动机，
尚不能证明某个具体原因具有因果作用。

### 推荐研究问题

对当前请求 x，哪个 Worker 能在可接受的系统代价下更早产生首 token？

保留 RWPT 作为代价估计的输入，研究下列条件对一次派发的共同影响：

1. 请求的 prompt 长度、adapter rank 和驻留状态。
2. 当前批次、等待请求及可用 KV/adapter 空间决定的准入机会。
3. 缓存未命中的实测加载时间，以及能否与现有执行重叠。
4. 派发对当前请求等待和已有请求执行的影响。

目标是用可解释的等待/加载时间比较建立路由决策依据，减少固定权重交换比例
对不同负载的依赖。避免将具有重叠关系的加载与执行时间直接重复相加。

### 需要避免的做法

- 不把增加评分项、换非线性函数或引入复杂学习模型本身当作创新。
- 不仅向每个候选 Worker 加同一个请求代价：同构线性模型中公共项会抵消，
  不会改变选择。要证明批次或显存条件使同一请求产生不同的边际等待代价。
- 不把完整 prompt RWPT 解释成精确剩余执行时间；active 中保留它目前只是代理信号。
- 不使用最终真实输出长度等在线决策不可得的信息。
- 不将简单串行队列模型直接当作连续批处理系统的精确 TTFT 模型。
- 不用同一份历史日志直接宣称替代路由的性能；改变派发会改变后续执行状态。
- 不预先宣称文献上的新颖性；预计延迟路由已有研究，应进一步核对相关工作。

### 进入实现前的验证门槛

- 先测量加载、排队、prefill 和准入受阻分别占多少时间。
- 验证 RWPT 相近的 Worker 是否因缓存/准入状态而产生显著不同的请求等待。
- 明确相对现有路由新增的状态、计算开销和适用边界。
- 只有证据支持后才实现最小版本，并与修正后的固定加权方法进行消融。
- 是否成为独立创新点，以机制、相关工作对比和实验结果决定。

## 本轮进展

- [x] 保存代码复查、CPU 复现结论与研究方向。
- [x] FIX-01：完成修复、CPU 回归及 run2 两卡 GPU 验证。
- [x] FIX-02：完成修复、CPU 回归及 run2 两卡 GPU 验证。
- [x] FIX-03：完成 prompt 隔离、CPU 回归及 run2 两卡 GPU 验证。
- [x] CHECK-01：完成 CPU 确定性复现、因果账本实现及相关回归。
- [x] CHECK-01：完成 L40 扩展套件的双 Worker GPU 验证，实际覆盖未确认上报交错。
- [x] CHECK-02：完成代码核查及 CPU 见证，确认内部淘汰误报、预加载漏报等风险。
- [x] CHECK-02：实现缓存元数据同步修复及 CPU 回归。
- [x] CHECK-02：L40 单 Worker run2 完成真实淘汰、20 个三方一致快照及未命中/复用验证。
- [x] rank-128：L40 复验 10 项 CPU 参照 + 16 项 GPU 内核通过。
- [x] LLaMA-2 单卡真实推理：run2 原空白误判保留，修订协议/独立解码的离线复核通过，2 条质量警告。
- [x] LLaMA-2 多卡：构建独立套件，双/三 Worker 计划和逐卡覆盖的 CPU 回归完成。
- [x] LLaMA-2 双卡：run1_sharedgpu 真实运行通过，两个 Worker 各完成三档 rank 全部覆盖。
- [ ] EXP-01：建立版本明确、修正后的实验基线。
- [ ] METHOD-01：完成测量与设计，再决定是否实现。

LLaMA-2 单卡真实权重推理冒烟已离线复核，修正后性能实验与方法研究尚未完成。
已准备 `dp-llama2-inference-smoke` 独立套件：三档冷加载、驻留复用与长 prompt
混合批次共 12 个请求，具体运行命令和通过标准见
[LLAMA2_INFERENCE_SMOKE.md](benchmarks/LLAMA2_INFERENCE_SMOKE.md)。
2026-11-09 本机资产 CPU 预检与相关 223 项回归通过，未启动 GPU，不能记为推理验收完成。
2026-11-10 用户 run2 已实际运行 GPU；12 个请求、三档混合批次及派发排空覆盖齐全。
两个 rank-64 长请求真实生成换行，旧检查器因此失败。新增独立文本解码核对后，
另存 `inference_smoke_reanalysis_v2` 复核通过（2 条质量警告），原始失败文件不覆盖。
本轮仅修订检查脚本，无推理代码变更或 GPU 重跑；相关 CPU 回归 232 项通过。

2026-11-10 另行构建 `dp-llama2-multiworker-smoke`，默认双卡 24 请求，三卡为
36 请求。准备阶段临时关闭缓存奖励，完整路由阶段恢复原参数，不增加定向派发接口。
逐 Worker 检查三档冷加载/复用、混合 active、长 prefill、实际接收位置及派发排空；
未覆盖的 Worker 不得被全局覆盖抵消。失败分支也尝试恢复配置。
相关 CPU 回归 269 项通过，本机真实资产预检未初始化 CUDA，原单卡证据仍复核通过。
运行说明见 [LLAMA2_MULTIWORKER_SMOKE.md](benchmarks/LLAMA2_MULTIWORKER_SMOKE.md)，
尚未运行多卡 GPU 实验或提交本轮改动。

同日按需增加 `--allow-shared-gpu`：默认仍拒绝已有计算进程，显式开启后允许共用
GPU，记录配置许可及启动占用快照，共享/默认模式的 checkpoint 分开。
不绕过全局运行时锁或另一个 S-LoRA 服务检查，不结束、暂停外部进程；
不保证显存余量、计算隔离或性能可比性。相关 CPU 回归 276 项通过，未运行 GPU。

随后用户完成双卡 `l40_llama2_multiworker_smoke/run1_sharedgpu`：原始摘要直接
passed，24/24 HTTP 请求，Worker 0/1 各 12 个接收和成功结束；逐卡冷加载、
驻留复用贪心一致性、三档混合 active 及长 prefill 分支条件覆盖全部通过。
4 条 rank-64 长请求纯换行警告保留。全量离线独立分析与原摘要一致，10 项源码
哈希均匹配；派发 sent/received=24/24，最终排空，8 次未覆盖水位贡献保留。
本次服务进程组已清空，外部 SGLang 进程仍在；未重跑 GPU 或改写原始结果。
这仅是双卡共享环境的功能验收，不作为性能结果。三卡未实跑，L40 rank 代价校准
和正式性能基线仍待进行，详情见多卡验证说明。

2026-11-10 用户完成首轮 LLaMA-2/L40 rank profiling：TP=1、单序列、每请求一个
输出 token，rank 0/8/16/32/64/128、长度 256/512/1024，各 20 次，360 条计时完整。
按中位数 TTFT 对长度的斜率归一化再拟合 rank，候选 beta=0.00953644、R²=0.996872。
重复采样 bootstrap 区间约 [0.0092454, 0.0099703]，但不同长度区间得到
0.0083326--0.0137583，不能把区间内较高 R² 当作跨长度/批次/backend 的精确证明。
原始数据未改写，分析另存 run1/analysis_v1；没有修改默认 beta=0.00845、旧论文图
或启动新 GPU 实验。正式 DP 路径适用性和性能基线仍待检查，记录见
[LLAMA2_L40_CALIBRATION.md](benchmarks/rank_profile/LLAMA2_L40_CALIBRATION.md)。

随后构建正式 DP 的 beta 适用性对照：6 RPS pilot（仅 A），以及 AB/BA 两轮套件。
A=0.00845，B=0.00954；固定双卡、100 逻辑 adapter、15000 cells、w2=0.4 和
同一 180 秒 trace，每个配置强制 fresh server，拒绝共享 GPU 和重型生命周期日志。
输入指纹记录 trace/资产/映射/GPU/源码，另存每请求 SSE 与路由、时间分段 TTFT 和
发送延迟，不预设 6 RPS 饱和或按旧 strategy-only 图表合并 beta。
相关 CPU 回归 317 项通过，真实资产预检 1080 请求，rank 16/64/128 各 683/224/173；
A/B 输入指纹一致，未启动 GPU。具体命令见
[LLAMA2_BETA_COMPARISON.md](benchmarks/LLAMA2_BETA_COMPARISON.md)。

2026-11-10 建立独立 `benchmarks/workload_v2/`：原始 CSV 连续有效请求提取、
三档 rank 份额、rank 内 Zipf-1 热度、固定配额随机标签及全局时间缩放。
从原始一周 CSV 的 0/3600/86400 秒偏移各取 1440 请求，生成三 seed × 三场景 ×
6/8/10 RPS 共 81 个 JSONL（116640 条派生记录、4320 条独立源记录），约 35 MiB。
输出在 `workload_v2/outputs/azure_llama2_v2_release1`，全量审计 passed。
源 CSV、旧数据/图及 beta 默认值未修改；共享 trace loader 仅新增版本化精确
token prompt 配方支持，旧数据逻辑保留。371 项相关 CPU 回归通过，未启动 GPU。
注意约 34%--37% 的原始片段请求被 2048 总 token 限制过滤，需披露代表性边界；
旧 beta/外部系统客户端尚未迁移到新数据。具体规则与验收见
[新版数据集](benchmarks/workload_v2/README.md) 和 [Release 1](benchmarks/workload_v2/RELEASE1.md)。

2026-11-10 新增独立 workload-v2 功能回放入口，不接数据库、不改旧套件；
对 w00/seed2027/production_reference/6RPS 的完整 1440 请求保留到达时间与长度，
使用严格 SSE 客户端、独立 tokenizer 解码、Router/Worker 身份及派发排空检查。
CPU 回归共 398 项通过。首次启动因裸 python 落入 base 环境在发送前失败，
在新入口固定 PATH/PYTHONPATH 后，双卡共享 GPU 0/1 实际运行直接 passed。
100 adapter 全覆盖，rank 16/64/128 请求分别 115/756/569，两 Worker 各 729/711。
保留 299 个纯空白/空文本质量警告；没有据此证明语义质量或完整 logits 等价。
日志离线复核全部功能检查一致；关停阶段追加 28 次上报，原摘要不覆盖。
本次服务进程组已清空，结果在用户目录 rankflow-results/runs/ 下，数据库仍无运行
条目。没有生成性能汇总、改变默认 beta 或重做其他场景，详情见
[新数据集功能回放](benchmarks/workload_v2/FUNCTIONAL_REPLAY.md)。
