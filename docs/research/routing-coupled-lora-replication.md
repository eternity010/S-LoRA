# 路由与 LoRA 副本联动研究笔记（MoE 启发与方法设计）

> **阅读指引（2026-12-19）**：本文第 1–5 节保留早期文献调研与初版推演过程（含早期指数衰减草稿）；**最终定稿算法、代码实现与论文方法口径请直接以第 6 节为准**，正式多组消融与稳态验证结果见 [`HETERO_RANK_BURST.md`](../../benchmarks/workload_v2/HETERO_RANK_BURST.md) 第 5 节，全仓文档索引见 [`docs/README.md`](../README.md)。

记录日期：2026-12-04。承接 [`RANKFLOW_IMPROVEMENT_PLAN.md`](../../RANKFLOW_IMPROVEMENT_PLAN.md) 中第一部分（同构 3×L40 上的 RankFlow 路由）的扩充讨论，归档 MoE 副本配置文献调研、路由反事实冲突驱动的副本联动方案，以及与既有 LoRA 服务工作的创新点边界。

---

## 1. 问题动机：为什么单靠路由存在天花板

RankFlow 当前评分函数（`slora/server/router/adapter_aware_router.py`）为：

$$S_i(r) = w_1 \cdot \mathbb{I}(a \in \mathcal{C}_i) - w_2 \cdot L_i, \qquad L_i = \frac{\text{RWPT}^{\text{act}}_i}{C}$$

在多副本 DP + S-LoRA 统一内存池下，被动按需加载与传统按热度复制存在三类结构性问题：

1. **亲和性锁死区间（Affinity Trap）**：设最优命中卡负载 $L_{h^*}$、最优未命中卡负载 $L_{j^*}$。当 $0 < L_{h^*} - L_{j^*} < w_1/w_2$ 时，路由器持续将请求锁在更拥塞的命中卡 $h^*$ 上排队，不会向空闲卡 $j^*$ 溢出；而一旦越过阈值才被动溢出，溢出请求又在关键路径上同步承担冷加载等待。
2. **热度 $\neq$ 路由冲突**：高 QPS 但命中卡空闲的 adapter 复制边际收益为 0；中等 QPS 但命中卡被其他高 rank / 长 prompt 拖慢的 adapter 才最需要副本分流。
3. **统一内存池中的 Rank 异构权衡**：复制 rank 为 $r_a$ 的 adapter 消耗固定显存 $m_a = 4 r_a$ cells 与加载耗时 $\tau_{\text{load}}(r_a)$，与 KV Cache 共享统一内存池；盲目复制会挤占 KV 并发并反噬尾延迟。

---

## 2. MoE 副本配置文献调研（2022–2026）

| 论文 / 系统 | 年份 / 出处 | 副本数量决策依据 | 副本放置依据 | 更新粒度 | 是否显式权衡 KV 显存 | 是否与路由联合 |
|---|---|---|---|---|---|---|
| **FasterMoE** | PPoPP '22 | Roofline 比较 token 通信 vs 权重拉取（Dynamic Expert Shadowing） | 拉取到需求本地卡 | 动态按步 | 否 | 弱（本地截流） |
| **Lina** | USENIX ATC '23 | 推理侧利用专家热度偏斜动态调配资源与通信优先级 | 动态资源调度 | 运行时 | 否 | 否 |
| **ExFlow** | 2024 | 层间条件路由相关性（inter-layer expert affinity） | 整数规划共置相关专家 | 离线/周期 | 否 | 弱（利用路由相关性） |
| **DeepSeek-V3 / EPLB** | arXiv:2412.19437（vLLM/SGLang 内置） | 历史窗口 token 负载比例分配固定冗余槽 | 分层装箱均衡各 GPU | 周期重排 | 否（固定冗余槽） | 否 |
| **MoETuner** | arXiv:2502.06643 | ILP 联合优化均衡放置与通信偏斜 | ILP 联合求解 | 周期/离线 | 否 | **是** |
| **OmniPlacement (OmniInfer)** | arXiv:2511.22481 | 异构层级冗余（不再每层均匀配槽） | 负载感知重排 | 动态周期 | 否 | 弱 |
| **SGLang LPLB** | 2025–26 生产 | 复用上层 EPLB 物理副本 | 已有冗余副本 | **每步实时 LP** | 否 | **是**（在线多副本分流） |
| **CRAFT** | MLSys '26（arXiv:2603.28768） | **逐层单位 VRAM 的负载均衡边际收益（背包式优化）** | 显存预算约束下最小化最大负载 | 离线/周期 | **是（核心卖点，avg 1.14× / up to 1.2×）** | 否 |
| **Predictive Prefetching & Replication** | arXiv:2605.11537 | 预测即将到来批次的热点与排队延迟 | 跨层动态复制预取 | 动态批次 | 否 | 弱 |
| **Director** | arXiv:2607.08782 | 级联/低比特预测器预测新请求激活 | 容量约束 $(1+\epsilon)$ 松弛优化 + 计算掩盖迁移 | **在线前瞻** | 有容量约束 | 弱（预测路由） |
| **Zepp** | arXiv:2610.11158 | 历史需求 + GPU 显存约束下最小化跨节点通信 | **松弛均衡约束** + NIC 流量整形 + 逐迭代权重交换 | 逐迭代 | 有容量约束 | **是（1.86× geomean）** |
| **ISER-MoE** | arXiv:2611.09008 | prefill 阶段 NVLink 组播热点专家，强调严格到达时间窗 | GPU 组内动态复制 | 层级动态 | 否 | 否 |

### 向 RankFlow 迁移的要点与本质差异
- **直接借鉴**：① CRAFT 的「单位显存边际收益」保护统一内存池 KV 预算；② Director / ISER-MoE 的「加载耗时 $\tau_{\text{load}}$ 必须在突发结束前收回」的时间门槛（且 LoRA 请求到达时 `adapter_id` 明文已知，无需训练激活预测器）；③ Zepp / LPLB 的「松弛均衡 + 路由耦合」避免盲目追求绝对均等引发缓存抖动。
- **本质差异（论文切入点）**：① LoRA rank 异构导致计算（RWPT）、显存（$4 r_a$）与加载耗时三维耦合，而 MoE 同层专家尺寸同构；② 多副本 LoRA DP 是请求级异步路由（核心矛盾是 Affinity Trap 与同步冷加载），而非 MoE 的层内硬同步 barrier；③ RankFlow 路由器本身可控，能用路由器自己的反事实评分差直接驱动副本，形成单模型闭环。

---

## 3. 方法设计：反事实路由冲突驱动的副本联动

### 3.1 在线反事实路由冲突增益（零额外预测模型）
每次 `AdapterAwareRouter.select_worker()` 完成选卡 $i^* = \arg\max_i S_i(r)$ 时，对每个未缓存 $a$ 的健康目标卡 $j \notin \mathcal{H}(a)$，计算假设 $j$ 已缓存 $a$ 的反事实评分 $\tilde{S}_j(r) = w_1 - w_2 L_j$，定义单次冲突增益：

$$g(r, a, j) = \max\Big(0,\; \tilde{S}_j(r) - S_{i^*}(r)\Big)$$

- 在 Affinity Trap 区间（$i^* \in \mathcal{H}(a)$ 且 $0 < L_{i^*} - L_j < w_1/w_2$）：$g(r,a,j) = w_2 (L_{i^*} - L_j)$，在溢出发生前即累积预警；
- 在溢出区间（$i^* \notin \mathcal{H}(a)$）：对 $j=i^*$ 有 $g = w_1$，量化避开同步冷加载的收益；
- 当命中卡更空闲（$L_{i^*} \le L_j$）：$g = 0$，热门但不拥塞的 adapter 不触发噪声。

对每对 $(a, j)$ 用时间常数 $\tau_w$（如 2–5 s）的指数衰减窗统计 $G_{a,j}(t)$、有效冲突计数 $N_{a,j}(t)$ 及冲突到达率 $\lambda^{\text{conf}}_{a,j}$、平均增益 $\bar{g}_{a,j} = G_{a,j} / N_{a,j}$。

### 3.2 时间-收益准入门槛
结合单卡实测的按 rank 加载耗时 $\tau_{\text{load}}(r_a)$ 与最小冲突次数 $N_{\min}$，过滤短毛刺突发：

$$B(a, j) = \lambda^{\text{conf}}_{a,j} \cdot \bar{g}_{a,j} \cdot \max\big(0,\; H - \tau_{\text{load}}(r_a)\big) \cdot \max\Big(0,\; 1 - \frac{L_j}{L_{\text{safe}}}\Big) - c_{\text{load}} \cdot \tau_{\text{load}}(r_a)$$

仅当 $N_{a,j} \ge N_{\min}$ 且 $B(a, j) > B_{\min}$ 时进入候选。

### 3.3 统一内存池预算与单位显存收益密度
直接复用第 2 层（`resource_shadow`）的精确统一池快照：
- **KV 安全护栏**：若目标卡 $j$ 的统一池占用率 $\rho^{\text{pool}}_j > \rho_{\text{safe}}$，或预留 $m_a = 4 r_a$ cells 后会触及 KV 警戒线，禁止主动预加载。
- **边际收益密度排序（CRAFT 启发）**：

$$\text{Priority}(a, j) = \frac{B(a, j)}{m_a \cdot \big(1 + \gamma \cdot \rho^{\text{pool}}_j\big)}$$

- **配套轻量优化（可选）**：利用 Router 端 CHECK-02 精确 `replica_map`，在 Worker 触发阈值淘汰时优先淘汰「全集群已有其他备份（replica_count $\ge 2$）」的非活跃冗余副本、保护集群孤本。

### 3.4 现有 `ReplicaManager` 的关键待修项
1. 解除 `slora/server/router/replica_manager.py:80` 中 `n_max = num_workers - 1` 的硬编码限制（双卡下会阻止 1→2 复制）；
2. 将负载口径从 waiting-only `pending_prefill_tokens` 统一升级为 Router 合成后的 `rwpt_active`；
3. 增加 `inflight_preloads` 去重追踪并与 Worker 侧 `preserve_adapters` 保护期对齐。

---

## 4. 创新点边界：与既有 LoRA 服务工作的对比

| 系统 | 核心机制 | 触发副本/迁移信号 | 与路由关系 | Rank 异构建模 | 工程侵入 |
|---|---|---|---|---|---|
| **dLoRA**（OSDI '24） | 动态合并/卸载 + **在途请求在线迁移** | 队列等待 vs 加载时间触发迁移 | 集中式迁移重排 | 偏重 merge/unmerge 开销 | 高（需迁移运行中 KV） |
| **LoRAServe**（arXiv '25） | **SLO 容量规划** + 周期放置 + RDMA 池 | 历史需求矩阵周期求解 | 慢放置与快路由解耦 | 按 rank 标定 SLO 吞吐 | 高（求解器 + RDMA 池） |
| **Chameleon**（MICRO '25） | **单卡内**缓存淘汰与预取 | 单卡 cache miss 与空间阈值 | 无多卡路由 | 淘汰分计入 adapter 大小 | 中（单机缓存） |
| **RankFlow 联动（本文）** | **DP 路由器端反事实冲突驱动异步预加载** | 在线反事实评分差 $g(r,a,j)$ | **共享 RWPT + 统一池代价模型闭环** | 计算（RWPT）+ 显存（$4 r_a$）+ 加载（$\tau_{\text{load}}$）耦合 | 低（零请求迁移、复用 preload） |

---

## 5. 进入实现前需验证的关键前提与对照

1. **单卡 L40 实测 $\tau_{\text{load}}(r_a)$**：测 rank 16/64/128 在空载与并发 decode 下的实际 `preload_adapter` 端到端耗时。
2. **必做对照基线**：① 纯按需加载（当前 $w_2$）；② **调大 $w_2$ 的纯按需加载**（回应“为何不直接减弱亲和性”的审稿质疑）；③ 原按热度/队列 top-K 预加载（`ReplicaManager` 修正版）；④ 路由反事实冲突 + 收益密度联动。
3. **关键区分场景**：构造「等热度、非对称拥塞」与「混合 rank 显存受限突发」trace，验证联动策略能选对目标 adapter、压低突发 P95 TTFT 且不劣化其他请求延迟。

---

## 6. 第 3 层多副本策略设计定稿记录（2026-12-09，已全量定稿）

### 6.1 预取执行底座（已实现并提交 `0ea99d6`）
- `InferAdapter.preload_adapter` + `GPUWorker.handle_preload_adapter` + `DPManager.send_preload_to_worker` 已独立加固并通过 125 项 CPU 回归测试：
  - **幂等续期**：目标 adapter 已常驻时仅延长保护期，零拷贝、零淘汰；
  - **统一池峰值 KV 硬护栏**：Worker 端按与 `ReqQueue` 同口径的活跃/预填充批次未来峰值 KV + 安全余量兜底拦截，防止预取偷走已准入批次的 Decode KV；
  - **LoRA 配额与可选副本子配额守卫**：严格遵守 `max_lora_ratio`（修补原 `preload_adapter` 漏传缺陷）与可选的 `max_protected_replica_cells`；
  - **跨卡冗余优先的按需精确淘汰**：保护活跃批次、等待队列及未过期受保护副本，优先淘汰全集群已有其他备份的冗余旧副本，精确腾出 `4 * r` 所需空间即止；可淘汰空间不足时原子放弃，绝不破坏现场；
  - **非阻塞后台调度**：Worker 侧异步调度预取并做同 adapter 并发去重，不阻塞 ZMQ 请求接收与 `ack_dispatch_seq`。

### 6.2 触发条件（已定稿：4 秒滑动窗统一冲突账本，无指数衰减）
- **事件驱动、按 `(adapter a, 未缓存目标卡 j)` 记账**：在每次 `select_worker` 完成选卡（第 1 层 `RWPT-Active` + 第 2 层 `Guard`）后顺手记账，零轮询延迟；不以纯 QPS 热度触发（命中卡不拥塞则冲突分为 0）。
- **单次请求冲突分 $g \in [0, 1.0]$（直接复用第 1 层路由打分单位，封顶 `1.0` = 1 次缓存命中价值 $w_1$）**：

$$g(r, a, j) = \min\Big(1.0,\; \max\Big(w_2 (L_{i^*} - L_j) \cdot \mathbb{I}(L_{i^*} - L_j > \delta_L),\; 1.0 \cdot \mathbb{I}_{\text{mem\_conflict}}(r, i^*, j)\Big)\Big)$$

  - **算力吃亏项（前瞻预警）**：当命中卡比未缓存卡 $j$ 明显更忙（总活跃负载差 $\Delta L = L_{i^*} - L_j > \delta_L$，默认 $\delta_L = 0.4$）时，计为反事实分差 $w_2(L_{i^*} - L_j)$（典型 `0.2–0.9` 分）；差距在死区内直接记 `0` 分；
  - **显存吃亏项（强信号）**：当第 2 层 `Guard` 因保缓存拦下 `1 → 0` 改派（`blocked_cache_breaks`）或触发 `emergency_cache_break` 时，直接记满分 `1.0` 分；
  - 同一请求同时命中两项时取较大值，单次封顶 `1.0` 分。
- **单一 `4.0 s` 滑动窗口触发（删去指数衰减，口径彻底统一）**：
  - 为每个 `(a, j)` 维护一个最近 `W = 4.0 s` 内 `g > 0` 的明细队列 `deque[(t, g)]`，自动丢弃超时记录（突发结束 4 秒后干净归零，无拖尾残余）；
  - 同时满足以下 3 条即进入触发候选：
    1. **窗口内有效冲突条数 $N_{a,j} \ge 2$**（滤除偶发 1 次毛刺）；
    2. **窗口内冲突总分 $G_{a,j} = \sum g \ge 1.5$**（连续 2 次显存拦截、1 次算力+1 次显存拦截、或 3 次明显算力堵车均可独立触发）；
    3. **不在冷却期内**（同一 `(a, j)` 距上次预取或跳过已超过 `3.0 s`）。
- **实验数据验证状态**：已在现有 `hetero_rank_burst_200s`（8 个突发周期中有 5 个主 `rank-128` 热点被单卡锁死，P90 TTFT `5.23–8.12 s` vs 双卡分流周期 `3.02 s`）与 `w02_8rps`（Top-2 热点 91%–98% 锁死单卡且有 40 次 `blocked_cache_breaks`）确认真实存在该场景，可直接复用做主消融。

### 6.3 候选排序与选谁复制（已定稿：亚线性显存惩罚折中）
- **优先级公式**（`size_penalty_alpha` 可配，默认 `0.5`）：

$$\text{Priority}(a, j) = \frac{G_{a,j} \cdot \bar{u}_a}{(r_a / r_{\min})^{\alpha}}, \qquad \alpha = 0.5$$

  - 分子 $G_{a,j} \cdot \bar{u}_a$ 衡量分流该热点可带来的预期总算力/拥塞减负（直接复用系统已有物理量：$\bar{u}_a = \overline{\text{RWPT}}_a / C$，其中 $C = 8,993.4$，$r_{\min}$ 自动取已注册最小 rank，零人工魔数）；
  - 分母 $(r_a / r_{\min})^{0.5}$ 兼顾 rank 异构显存成本（$4 r_a$）与 PCIe 加载开销（$\tau_{\text{load}}(r_a)$），在 `16/64/128` 跨越 `8×` 时将体积惩罚收敛到 `1 : 2 : 2.83`，既避免线性除以 `4r` 导致轻度 `rank-16` 饿死重度 `rank-128` 主热点，又能在同级冲突下优先选择省显存、加载快的小 rank；
- **在线限速与顺手填空**：每次只放行 1 个最高优先级预取（防抖与防抢锁）；若剩余副本子配额装不下最高优的大 rank，则顺次允许装得下的达标小 rank 热点上车，避免浪费零碎额度。

### 6.4 目标卡选择与淘汰边界（已定稿）
- **目标卡 4 道健康体检（双健康准入，全满足方可接收副本）**：
  1. **状态新鲜**：心跳未过期（`≤ 0.5 s`）、`cache_state_valid == True`、目标卡未缓存该 adapter 且未在预取中；
  2. **显存健康（与 Worker 腾笼换鸟 1:1 对齐 + 滞回缓冲 + 防长请求 KV 队头阻塞）**：目标卡不处于第 2 层 `higher` 显存告警档，且按 $\text{KV\_headroom}_j = \text{total\_cells} - \text{active\_peak\_kv}_j - \min(\text{max\_lora\_cells},\; \text{resident\_lora}_j + 4 r_a)$ 计算的预取后剩余峰值 KV 余量 `≥ 2,048 cells`（Worker 侧采用一半 `1,024 cells` 作为飞行期滞回安全垫）。之所以严守 `2,048` 门槛而禁止向 KV 吃紧卡强行原地置换，是因为重 rank 副本是长解码“KV 磁铁”（如 `specialist_r128` 均值输出 `181` tokens vs `extraction_r16` `14` tokens，驻留时长差 `13×`），向 KV 吃紧的短请求快车道复制会引发严重队头阻塞；
  3. **算力健康（与 6.2 软 OR 自洽）**：目标卡自身排队 + 预填充算力未超单卡标定容量 $C = 8,993.4$（即 $L_{\text{prefill}, j} = (\text{pending\_prefill\_tokens}_j + \text{prefilling\_rwpt\_tokens}_j) / C \le 1.0$，不误杀正在平滑 Decode 的健康卡）；**仅当本次触发为纯算力触发（窗口内无显存拦截）时**，额外要求总活跃负载差 $L_{i^*} - L_j > \delta_L$（若由显存拦截触发，命中卡 `higher` 对目标卡 `lower` 且目标卡 $L_{\text{prefill}, j} \le 1.0$ 即直接放行）；
  4. **副本额度未满**：目标卡未过期受保护副本占用 `+ 4 * r ≤` 副本子配额上限。
- **多卡最健康选卡（3 卡及以上自动生效，2 卡退化为过门槛即选）**：
  - 采用无人工权重的**短板木桶健康分**：

$$\text{Health}(j) = \min\Big(\max\big(0,\; 1 - L_{\text{prefill}, j}\big),\; \min\big(1,\; \frac{\text{KV\_headroom}_j}{\text{KV\_cap}_j}\big)\Big)$$

  - 健康分接近时，优先选择无需淘汰单副本（已有 LoRA 空位或有足够跨卡冗余可免费置换）的卡（如偏好乘子 `× 1.15`）。
- **空间共享与 4 级精确淘汰红线（日常 LoRA 与预取副本共享总 LoRA 配额，严禁突破配额侵占 KV）**：
  1. **红线绝不淘汰**：活跃/预填充批次使用的 LoRA、等待队列中的 LoRA、**仍在保护期内的已有预取副本（严禁抢占，靠短保护期自然退场防乒乓抖动）**、以及过去 `4.0 s` 内刚被访问过的温热单副本孤本（`singleton_min_idle_sec = 4.0 s` 护盾，将同步透传补齐至 `0ea99d6` 预取底座）；
  2. **第 1 顺位（零损失）**：已过保护期的非活跃跨卡重复副本（`replica_count ≥ 2`）；
  3. **第 2 顺位（冷孤本置换）**：冗余凑不够时，按低分精准淘汰已闲置 `≥ 4.0 s` 的冷门单副本，凑够所需 cells 即停；
  4. **原子放弃兜底**：第 1 + 第 2 顺位总计仍不够所需空间时，原子放弃本次预取，一个都不踢。

### 6.5 已有实测数据离线回放验算（2026-12-09）
基于已归档的 `formal-hetero-burst-seed2027/rankflow_guard` 与 `formal-8rps-w02-nt15000-gpu01/rankflow_guard` 日志对 6.2–6.4 规则逐项校验：
- **突发触发时机**：`hetero_rank_burst_200s` 全部 `8/8` 突发周期的主热点 `rank-128` 均在第 `6/19` 个请求触发（`t + 1.75 s ~ 3.25 s`），可覆盖后续 **68%（13/19）** 的重请求；触发瞬间 $\Delta L = 1.34C \sim 1.44C$，另一张目标卡 $L_{\text{prefill}, j} = 0.08C \sim 0.47C \le 1.0$；
- **恢复期与子配额匹配**：128 秒恢复期几乎零误触发；突发期每周期主+次 `rank-128` 共占 `1,024 ≤ 1,050` cells，恰好贴合 `35%` 子配额；
- **冷孤本可腾退空间**：突发 `t + 2.5 s` 时过去 `4 s` 内被访问过的权重每卡仅 `1,376 ~ 1,664` cells，单卡 `3,000` 配额中仍有 `1,336 ~ 1,624` cells（`2.6–3.2×` 于单个 `r128`）闲置 `≥ 4 s` 可安全腾退；
- **稳态热孤本护盾验证（`w02_8rps`）**：`singleton_min_idle_sec = 4.0 s` 覆盖了 Top-1 `ad=37` **`98.9%`**（中位间隔 `0.64 s`）与 Top-2 `ad=29` **`94.9%`**（中位间隔 `0.80 s`）的访问间隔，同时放行长尾 adapter（排名 16–100，中位间隔 `11.25 s`）中 **`79.1%`** 的冷闲置权重。

### 6.6 默认参数总表与开关设计（已定稿）

| 模块 | 参数 | 默认值 | 物理依据 |
|---|---|---|---|
| **触发账本** | `window_s` | `4.0 s` | 单一滑动窗口时长，突发退潮 4 秒后干净清零 |
| | `compute_deadband` ($\delta_L$) | `0.4` | 算力松弛死区（约 1.5–2 个重请求差），滤除稳态小抖动 |
| | `min_conflict_count` ($N_{\min}$) | `2` | 4 秒窗内至少 2 次吃亏，滤除单次毛刺 |
| | `trigger_score_threshold` ($G_{\text{trig}}$) | `1.5` | 2 次显存拦截 / 1 算力+1 显存 / 3 次算力堵车均可触发 |
| | `cooldown_s` | `3.0 s` | 同一 `(a, j)` 预取或跳过后的短冷却期 |
| **选谁 & 选卡** | `size_penalty_alpha` ($\alpha$) | `0.5` | 亚线性显存惩罚（`1 : 2 : 2.83`） |
| | `target_prefill_load_max` | `1.0` | 目标卡排队+预填充算力上限（按 $C = 8,993.4$） |
| | `kv_headroom_cells` | `2,048`（Worker 滞回 `1,024`） | Router 选卡保留 `≥ 2,048` 峰值 KV 余量（防长解码重 rank 磁铁效应阻塞短请求快车道）；Worker 侧保留 `1,024` 滞回垫防飞行期误拒 |
| | `singleton_min_idle_sec` | `4.0 s` | 冷孤本护盾，避免误踢常青树热孤本 |
| **规模与周期** | `max_replicas` | `min(num_workers, 2)` | 双卡支持 `1 → 2` 分流（修掉原 `num_workers - 1 = 1` Bug） |
| | `max_replica_lora_ratio` | `0.35` | 受保护副本最多借用单卡 LoRA 配额的 35%（`15,000` 池下约 `1,050` cells = 2 个 `r128`） |
| | `protection_sec` | `8.0 s` | 严禁保护期内抢占，匹配 8s 突发，到期自动退化为第一顺位可淘汰冗余 |

- **CLI 模式开关（默认关闭，零影响既有基线）**：`--replication-mode {off,legacy,conflict}`（默认 `off`），其中 `conflict` 为上述完整第 3 层方案，`legacy` 为修正 `n_max` Bug 的传统按热度复制对照基线。
