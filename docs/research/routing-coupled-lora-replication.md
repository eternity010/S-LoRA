# 路由与 LoRA 副本联动研究笔记（MoE 启发与方法设计）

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
