# RankFlow 实验数据集手册（论文实验设置参考）

> **更新日期**：2026-12-19  
> **适用范围**：`/home/hzheng/S-LoRA/benchmarks/workload_v2/outputs/` 下所有 `rankflow-workload-v2.1` 受控 LoRA 评测数据集。  
> **用途**：集中记录各核心数据集的来源溯源、构造规则、统计特征、随机种子、负载形态及论文披露要点，便于直接用于论文实验章节撰写与复现实验选型。

---

## 1. 数据集总览与论文选型定位

所有 `workload_v2` 数据集均基于同一套公开真实轨迹与受控 LoRA 目录构建，确保跨实验口径完全一致：

- **原始请求溯源**：微软公开数据集 `AzureLLMInferenceTrace_conv_1week.csv`（对应伴随论文 *DynamoLLM*, HPCA 2025），本地文件大小 `1,135,195,393` 字节，本地完整性校验 SHA-256：`a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941`。提取过程只读、零修改、零长度截断。
- **统一 LoRA 目录（100 个逻辑 Adapter）**：固定 `catalog_seed = 2027`，100 个逻辑 Adapter 按 ID 循环映射至 3 档异构 Rank：**Rank-16（34 个，单权重 64 cells）、Rank-64（33 个，单权重 256 cells）、Rank-128（33 个，单权重 512 cells）**；底层复用三份 LLaMA-2-7B 原生权重模板（`16 / 64 / 128`）。
- **精确长度 Prompt 配方**：统一采用 `rankflow_exact_a_v1`（所有实际出现的 `input_len` 均经本地 LLaMA-2 fast tokenizer 逐一核对，保证含 BOS 后的真实 token 数严格等于 `input_len`）；回放时关闭前缀缓存等内容相关优化。
- **全量审计状态**：下文两套核心套件及补充集均通过 [`audit.py`](audit.py) 全量校验（`status = passed`，`0 errors`，`0 warnings`）。

### 核心与归档数据集一览表

| 分类 | 数据集目录名（`benchmarks/workload_v2/outputs/...`） | 负载形态 | 轨迹数 | 窗口 / 种子 / 场景 / 速率 | 单条轨迹规模 | 论文角色与主要用途 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **核心主集 A** | `azure_llama2_v2_release1` | **稳态真实到达** | `81` | `w00/w01/w02` × `seed 2027/2028/2029` × `{production_reference, balanced, low_rank_hot}` × `{6, 8, 10} RPS` | `1440` 请求<br>`240 / 180 / 144 s` | **稳态主评测与零回退验证**：覆盖正常负载、临界负载、过载及 3 种异构 Rank 分布 |
| **核心主集 B** | `azure_llama2_v2_hetero_rank_burst_200s` | **周期突发 + 恢复**（反长度混淆） | `3` | `w00` × `seed 2027/2028/2029` × `hetero_rank_burst_200s` × `5 RPS`（峰值 `8 RPS`） | `1000` 请求<br>`200 s` | **三层协同主消融基准**：验证异构算力感知（L1）、显存护栏（L2）与冲突驱动动态副本（L3） |
| **稳态补充集** | `azure_llama2_v2_w00_9rps` | **稳态真实到达** | `3` | `w00` × `seed 2027` × `{production_reference, balanced, low_rank_hot}` × `9 RPS` | `1440` 请求<br>`160 s` | 填补 `8 RPS` 与 `10 RPS` 之间的高负载临界点扫描 |
| **历史探索集** | `rank_burst_paired_300s` 等 7 个目录（见第 4 节） | 早期突发 / 强相关压测 | `9` | 仅 `seed 2027` | `900 ~ 1800` 请求 | 开发期机理定位与过渡实验归档，**不作为论文主表** |

> **两套核心主集的互补关系**：`release1` 证明系统在真实 Azure 到达节奏与不同 Rank 分布的**日常稳态**下不仅不产生负优化/副本抖动，且能带来稳定收益；`hetero_rank_burst_200s` 消除“输入长度与 Rank 混淆”后，专门压测**高阶长解码热点瞬时突发与轻请求混部**场景，清晰拉开基线与三层协同机制的尾延迟差距。

---

## 2. 核心主集 A：稳态多场景正交矩阵（`azure_llama2_v2_release1`）

- **生成器 / 审计**：[`generate.py`](generate.py) / [`audit.py`](audit.py)（另见提取记录 [`RELEASE1.md`](RELEASE1.md)）
- **Manifest SHA-256**：`401ce1ac85cf18eb5ad0ab606b4d3e80bd1df63bfe0b11c9c26a2544db6140a6`
- **补充 9 RPS 集**：`azure_llama2_v2_w00_9rps`（Manifest SHA-256：`5fec175a814c0f69209fa7dd8dd2f0f681133c369424b93a06f1b413dd790198`），沿用同一套 `w00 / seed 2027` 基础窗口与三场景标签，将全局时间缩放至 `9 RPS`（`160 s`）。

### 2.1 真实时间窗口与长度统计（3 个独立无重叠源片段）

提取规则：相对 CSV 首条记录分别偏移 `0 s`、`3600 s`（+1 小时）、`86400 s`（+1 天），依次扫描并取前 **1440 条连续有效请求**（过滤条件：`input_len >= 1`、`output_len >= 1` 且 `input_len + output_len <= 2048`，不做截断、不按秒补齐采样），保留过滤后子序列的真实相对到达间隔。

| 窗口 | 相对偏移 | 原始 UTC 时间段（2024 年） | 扫描 / 接受 / 过滤率 | 到达间隔 `dt_cv` | `input_len`<br>(均值 / P50 / P90 / Max) | `output_len`<br>(均值 / P50 / P90 / Max) | 总长 `in+out`<br>(均值 / P90 / Max) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`w00`** | `0 s` | `05-12 00:00:00.001 ~ 00:01:24.788` | `2185 / 1440` (`34.10%`) | `1.1667` | `742.3 / 570 / 1645 / 2044` | `42.5 / 28 / 82 / 613` | `784.8 / 1708 / 2048` |
| **`w01`** | `3600 s` | `05-12 01:00:00.088 ~ 01:01:26.498` | `2271 / 1440` (`36.59%`) | `1.1292` | `732.9 / 570 / 1636 / 2037` | `43.7 / 26 / 91 / 531` | `776.6 / 1728 / 2045` |
| **`w02`** | `86400 s` | `05-13 00:00:00.033 ~ 00:00:56.268` | `2236 / 1440` (`35.60%`) | `1.2956` | `740.8 / 566 / 1671 / 2030` | `46.0 / 33 / 96 / 716` | `786.8 / 1705 / 2047` |

> **说明**：`dt_cv > 1.1` 体现真实到达的轻度自然簇发特征（其中 `w02` 的 `dt_cv = 1.2956` 且输出均值略高，天然比 `w00/w01` 更具挑战性）。同一窗口缩放为 `6 / 8 / 9 / 10 RPS` 时，`dt_cv` 与请求长度完全不变。

### 2.2 三种异构 Rank 分布场景与热度模型

在每个 Rank 组内，Adapter 热度服从 Zipf 分布（`within_rank_alpha = 1.0`，权重正比于 $1/k$），先以最大余数法确定各 Rank 及各 Adapter 的精确配额，再以随机种子（`2027 / 2028 / 2029`）全局打乱分配到 1440 条请求；**3 种场景均覆盖全部 100 个活跃 Adapter**，且同窗口同种子下仅改变 `(adapter_id, rank)`，不改变到达时间与输入/输出长度。

| 场景标识 | Rank 请求权重 (`16:64:128`) | 每 1440 请求配额 (`16 / 64 / 128`) | Top-1 热点占比 | Top-5 累计占比 | Top-10 累计占比 | 相邻同 Adapter 比例（跨窗口/种子） | 设计依据与论文定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`production_reference`** | `71 : 467 : 351` | `115 / 756 / 569` | `12.85%` (`185` 条) | `38.06%` | `51.60%` | `3.34% ~ 4.52%` | **主推稳态场景**：源自 *LoRAServe* Figure 15 发布的 `r=16/64/128` 生产请求占比（`7.1% / 46.7% / 35.1%` 归一化），中高 Rank 占主导 |
| **`balanced`** | `1 : 1 : 1` | `480 / 480 / 480` | `8.13%` (`117` 条) | `32.57%` | `46.74%` | `2.50% ~ 3.96%` | **均衡异构敏感性场景**：三档 Rank 严格等量，检验均衡混合比例下的算力与显存权衡 |
| **`low_rank_hot`** | `8 : 2 : 1` ($\propto 1/r$) | `1047 / 262 / 131` | `17.64%` (`254` 条) | `41.25%` | `54.65%` | `4.79% ~ 6.46%` | **轻量偏热对照场景**：低阶 Rank 占绝对多数，检验轻量负载下路由与副本模块是否引入额外开销 |

### 2.3 速率与随机种子矩阵（共 81 份 Trace）

- **时间窗口（3 个独立源实例）**：`w00`（建议用于开发调优或主趋势扫描）、`w01`、`w02`（独立评估窗口）。
- **标签种子（3 个独立随机排列）**：`seed 2027`、`seed 2028`、`seed 2029`（严禁根据路由表现筛选种子）。
- **投放速率（3 档 + 补充 9 RPS）**：
  - `6 RPS`（时长 `240 s`）：中低负载稳态区；
  - `8 RPS`（时长 `180 s`）：双 L40 + `num_token=15000` 下的**高负载稳态临界区**（当前主力稳态验证点）；
  - `9 RPS`（`azure_llama2_v2_w00_9rps`，时长 `160 s`）：逼近饱和区；
  - `10 RPS`（时长 `144 s`）：超载区（$\rho \approx 1.09 > 1$，队列持续累积，适合验证高负载抗压边界）。
- **文件名模板**：`traces/{w00|w01|w02}_seed{2027|2028|2029}_{production_reference|balanced|low_rank_hot}_{6|8|10}rps.jsonl`

---

## 3. 核心主集 B：反混淆异构突发恢复基准（`azure_llama2_v2_hetero_rank_burst_200s`）

- **生成器 / 审计**：[`prepare_hetero_rank_burst.py`](prepare_hetero_rank_burst.py) / [`audit.py`](audit.py)（完整消融结果见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md)）
- **版本类型**：`controlled_hetero_rank_burst_200s_v1`
- **Manifest SHA-256**：`04c1d5d6a45377890ff69cf9a01d5e4346cc9b556213648829b9696368f5361d`

### 3.1 构造动机与反长度混淆不变量（Anti-Confounder）

1. **为什么在稳态矩阵之外需要本基准**：在 `release1` 中，高/低 Rank 请求随时间均匀随机到达，很难持续形成“单卡被高阶长解码热点锁死、同时另一卡承载短作业或相对空闲”的典型冲突窗口。而真实多租户线上服务普遍存在阶段性热点租户突发（如某重型专业 Agent 突发调用）与轻量任务并发共存。
2. **为什么必须反长度混淆**：若将长输入绑定给高 Rank（如早期探索版），仅按原始 token 数路由的基线 `TC` 会因输入长而“误打误撞”识别出重请求，无法干净分离“异构 Rank 算力与显存感知”的真实贡献。
3. **本基准的强制不变量**（由 `audit.py` 硬校验）：所有请求均从 `AzureLLMInferenceTrace_conv_1week.csv` 前 `250,000` 行中无放回抽取完整 `(ContextTokens, GeneratedTokens)` 原始行（`input + output <= 4096`，1000 条请求无任何一行重复），并在突发期内强制构造**`specialist_r128` 原始输入均值严格短于 `extraction_r16`**。

### 3.2 时间轴与四类负载角色结构

- **全局参数**：时长 **`200 s`**，总请求 **`1000` 条**，全程平均速率 **`5.0 RPS`**（约占双 L40 持续容量的 `~75%`，确保每轮突发后系统具备排空恢复能力），覆盖全部 **100 个逻辑 Adapter**。
- **周期结构**：`8 s` 预热（`40` 条，`5.0 RPS`） + **`8` 轮循环**，每轮含：
  - **`8 s` 突发期（Burst）**：`64` 条请求（**`8.0 RPS`**，8 秒滚动峰值输入 `~11,124 ~ 11,231 tokens/s`，约合双卡瞬时预填充容量的 `~150%`）；
  - **`16 s` 恢复期（Recovery）**：`56` 条请求（**`3.5 RPS`**），检验高负载冲击后的队列排空速度与长尾恢复能力。

| 请求角色 | 总条数 / 轨迹 | 所属阶段与单轮配额 | LoRA Rank | 输入长度区间（`seed 2027` 均值） | 输出长度区间（均值） | 单条 RWPT 算力均值（$\beta=0.00954$） | LoRA 权重占槽 | 单轮突发内 Adapter 集中度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `warmup` | `40` | `0~8s` 预热 | `64` | `300 ~ 750` (`548.7`) | `8 ~ 48` (`22.5`) | `883.7` | `256` cells | 轮询预热 `r=64` |
| **`specialist_r128`** | **`208`** | 每轮突发 **`26` 条** × 8 轮 | **`128`** | **`900 ~ 1350` (`1128.8`)** | **`120 ~ 260` (`180.8`)** | **`2507.2`** | **`512` cells** | **极高集中**：每轮仅 2 个 `r128` Adapter（主热点 **`19` 条 = 73.1%**，次热点 `7` 条 = 26.9%），轮间切换 |
| **`extraction_r16`** | **`304`** | 每轮突发 **`38` 条** × 8 轮 | **`16`** | **`1250 ~ 1750` (`1543.7`)** | **`8 ~ 32` (`14.1`)** | **`1779.4`** | **`64` cells** | **高度分散**：每轮均匀分散到 20 个 `r16` Adapter（每个 1~2 条），模拟快车道短作业 |
| `background` | `448` | 每轮恢复 `56` 条 × 8 轮 | `16/64/128` | `300 ~ 750` (`550.5`) | `8 ~ 48` (`23.8`) | `892.5` | `64~512` cells | 前两轮覆盖全集冷尾，其余轮次以 `r=64` 背景流为主 |

- **反混淆量化对比（突发期内 `specialist_r128` 对比 `extraction_r16`）**：
  - 原始输入长度：**短 `26.9%`**（`1128.8` vs `1543.7` tokens）——故意误导仅看 token 数的 `TC` 基线；
  - 真实 Prefill 算力（RWPT）：**重 `40.9%`**（`2507.2` vs `1779.4`）；
  - LoRA 权重显存占用：**大 `8.0×`**（`512` vs `64` cells）；
  - Decode 持续步数与 KV 占用时长：**长 `12.8×`**（`180.8` vs `14.1` tokens）。
- **每轮突发主/次 `r128` 热点 ID（3 个种子共用相同热点序列，仅抽取不同 Azure 原始行与到达混洗）**：
  - B0 (`8~16s`): `adapter 2 (19) / 5 (7)`；B1 (`32~40s`): `14 / 17`；B2 (`56~64s`): `26 / 29`；B3 (`80~88s`): `38 / 41`；
  - B4 (`104~112s`): `50 / 53`；B5 (`128~136s`): `62 / 65`；B6 (`152~160s`): `74 / 77`；B7 (`176~184s`): `86 / 89`。

### 3.3 三随机种子独立变体核验（`seed 2027 / 2028 / 2029`）

三套种子使用各自独立的无放回 Azure 行抽样与突发内请求混洗，宏观负载强度高度一致，适合论文直接报告三随机种子均值与稳定性：

| Trace 文件名（`traces/...`） | 全量 `in/out` 均值 | 全程均值 `in tok/s` | 1s / 8s 滚动峰值 `in tok/s` | `specialist_r128` `in/out` 均值 | `extraction_r16` `in/out` 均值 | Rank 计数 (`16 / 64 / 128`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `w00_seed2027_hetero_rank_burst_200s_5rps.jsonl` | `972.7 / 53.5` | `4863.3` | `12831 / 11231` | `1128.8 / 180.8` | `1543.7 / 14.1` | `338 / 421 / 241` |
| `w00_seed2028_hetero_rank_burst_200s_5rps.jsonl` | `970.2 / 52.7` | `4851.2` | `13246 / 11199` | `1129.9 / 177.9` | `1548.7 / 13.9` | `338 / 421 / 241` |
| `w00_seed2029_hetero_rank_burst_200s_5rps.jsonl` | `974.2 / 53.0` | `4870.8` | `13186 / 11124` | `1127.5 / 180.2` | `1552.9 / 13.7` | `338 / 421 / 241` |

---

## 4. 历史与探索性数据集归档（非论文主表）

以下 7 个目录均为 2026-11-22 ~ 11-29 算法演进与瓶颈排查期间生成的早期压测集，均通过了当期 `audit.py` 校验，但在实验设计上已被上述两套核心主集取代，仅保留作历史溯源：

| 目录名（`outputs/...`） | 生成器 | 规模与速率 | 构造特点 | 归档原因（为何不入论文主表） |
| :--- | :--- | :---: | :--- | :--- |
| `azure_llama2_v2_rank_burst_paired_300s` | [`prepare_paired_bursts.py`](prepare_paired_bursts.py) | `1800` req / `300 s`<br>`6 RPS`（`fixed` & `irregular`） | 12 轮突发，重请求输入 `2048~3500`、中请求 `1256~1768` | **存在长度混淆**：长输入正相关绑定 `rank-128`，使 `TC` 仅靠输入长度即能间接区分重请求；且均速 `6 RPS` 恢复期偏短 |
| `azure_llama2_v2_rank_burst_recovery_300s` | [`prepare_burst_recovery.py`](prepare_burst_recovery.py) | `1368` req / `300 s`<br>`4.56 RPS`（`fixed`） | 9 轮（8s 突发 + 24s 恢复），拉长恢复窗口 | 沿用了上套的长度采样配比，仍存在长度混淆，已被 `hetero_rank_burst_200s` 替代 |
| `azure_llama2_v2_rank_burst_v1` | [`prepare_rank_burst.py`](prepare_rank_burst.py) | `900` req / `150 s`<br>`6 RPS` | 12 轮（4s 10RPS 突发 + 8s 4RPS 安静期） | 早期初版原型，4s 突发窗口过短，无法完整观测显存堆积与副本生命周期 |
| `azure_llama2_v2_rank_burst_8s` | [`prepare_rank_burst.py`](prepare_rank_burst.py) | `900` req / `150 s`<br>`6 RPS` | 6 轮（8s 10RPS 突发 + 16s 4RPS 安静期） | 早期过渡原型，仅含单一种子 `seed 2027` |
| `azure_llama2_v2_rank_burst_8s_extended_short` | [`prepare_rank_burst.py`](prepare_rank_burst.py) | `900` req / `150 s`<br>`6 RPS` | 替换短输入至 `1256~1768` 以初探反混淆思路 | `hetero_rank_burst_200s` 的前身验证版，仅 6 轮且仅单一种子 |
| `azure_llama2_v2_rank_length_stress` / `_v2` | [`prepare_rank_length_stress.py`](prepare_rank_length_stress.py) | `1440` req / `160 s`<br>`9 RPS` | 沿用 `w00`，强行将长输入映射到高 Rank、短输入映射到低 Rank | 极端正相关压力探针，用于验证 L1 算力模型极限边界，不代表生产 Rank 分布 |

---

## 5. 论文写作披露清单与当前实验覆盖进度

### 5.1 论文"实验设置（Experimental Setup）"必备披露要点

撰写论文时建议逐条写明以下事实，保证审稿严谨性：
1. **公开数据源与引用归因**：真实到达时间戳与 `(ContextTokens, GeneratedTokens)` 源自 Azure 2024 对话轨迹（引用 *DynamoLLM*, HPCA 2025）；稳态 `production_reference` 的 Rank 比例参考 *LoRAServe*（Figure 15）公布的 `r=16/64/128` 生产占比归一化结果。
2. **受控合成边界**：本评测集属于公开真实长度/到达驱动的受控多租户 LoRA 负载（`rankflow-workload-v2.1`），不宣称直接包含真实生产用户 prompt 或真实租户-Rank 联合分布。
3. **长度过滤透明度**：`release1` 过滤 `input + output <= 2048`（各窗口过滤率 `34.1% ~ 36.6%`），`hetero_rank_burst_200s` 过滤 `<= 4096` 并按角色区间无放回抽取完整原始行；均不做请求截断。
4. **独立实例口径**：不同窗口（`w00/w01/w02`）或不同标签种子（`2027/2028/2029`）构成**不同负载实例**，用于验证跨实例泛化性；与同一轨迹上的重复运行严格区分。
5. **模型与缓存口径**：LLaMA-2-7B + 100 个逻辑 Adapter（底层复用 3 档原生权重模板，开启 `--cpu-adapter-cache` 仅加速冷启动，回放前执行冷 GPU 缓存复位；关闭前缀缓存）。

### 5.2 正式实验覆盖进度表（截至 2026-12-27，共 65 组正式归档通过实验）

| 数据集与核心切片 | 硬件 / 显存池 | 已完成正式实验（`performance_result=true`） | 证据目录（`/home/hzheng/rankflow-results/runs/...`） | 论文定稿建议 |
| :--- | :---: | :--- | :--- | :--- |
| **`hetero_rank_burst_200s` (`seed 2027`)** | 2×L40, `num_token=15000` | ✅ 完整七方对比（`RR / TC / dLoRA-Style / RF / RF+Guard / Popularity / RF+Guard+Conflict`）+ 收口同卡对照（GPU `0,2`）+ KV 磁铁反证消融 | `formal-hetero-burst-seed2027/`<br>`formal-hetero-burst-seed2027-final-gpu02/`<br>`formal-popularity-ablation-gpu01/`<br>`formal-dlora-baseline-gpu01/` | **主消融与外部基线对照表已完备**，详见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 5.1 / 5.5 节 |
| **`hetero_rank_burst_200s` (`seed 2028`)** | 2×L40 (GPU `0,1`), `15000` | ✅ 已完成四组同卡公平对照（`TC / dLoRA-Style / RF+Guard / RF+Guard+Conflict`，提交 `0827968` / `4afc26e`，全部 `1000/1000`） | `formal-hetero-burst-seed2028-gpu01/`<br>`formal-dlora-baseline-gpu01/` | 已与 `seed 2027/2029` 合并入四策略三种子汇总表，见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 5.4 节 |
| **`hetero_rank_burst_200s` (`seed 2029`)** | 2×L40 (GPU `0,1`), `15000` | ✅ 已完成四组同卡公平对照（`TC / dLoRA-Style / RF+Guard / RF+Guard+Conflict`，提交 `ed267db` / `4afc26e`，全部 `1000/1000`） | `formal-hetero-burst-seed2029-gpu01/`<br>`formal-dlora-baseline-gpu01/` | 四策略 × 三随机种子 `Mean ± Std` 主表已完备（6 项长尾指标四阶严格单调），详见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 5.4 节 |
| **`2×L40` 空间敏感性（`nt=30000`）与 $w_2/C$ 耦合对照（`seed 2027`）** | 2×L40 (GPU `0,1`), `30000 / 15000` | ✅ 已完成 4 组正式实验（`num_token=30,000` 完整三组消融 `TC / RF+Guard / RF+Guard+Conflict` + `C=21050, w2=0.4` 耦合实证，提交 `ed267db`，全部 `1000/1000`） | `formal-sensitivity-l40-gpu01/` | 驳斥“人为显存饥饿”质疑（30k 下 P99 降 `-83.6%` / Max 降 `-78.1%`）并实证 $w_2/C$ 耦合（衔接第二部分绝对时间路由），详见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 5.6 节 |
| **`release1` (`w02 / seed2027 / production_reference / 8rps`)** | 2×L40 (GPU `0,2`), `15000` | ✅ 严格同卡四组公平对照（`dLoRA-Style / TC / RF+Guard / RF+Guard+Conflict`，提交 `c947fbf` / `4afc26e`） | `formal-8rps-w02-nt15000-gpu02/`<br>`formal-dlora-baseline-gpu02/` | **稳态主对照表（含外部基线）已完备**，详见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 5.3 节 |
| **`release1` (`w00 / seed2027 / production_reference / 10rps`)** | 2×L40, `num_token=22000` | ✅ 早期超载区对照（`TC / RF+Guard` 等） | `formal-10rps-nt22000/` | 如需画 `6 / 8 / 10 RPS` 负载曲线，建议在终版 `c947fbf` 统一 `num_token=15000` 重跑 |
| **`release1` (`balanced` & `low_rank_hot`, `8rps`)** | 2×L40, `15000` | ⬜ 已排入下一步计划（见第 5.4 节） | — | 论文“Rank 分布敏感性”小节首选补跑项 |
| **`release1` (`w01` 独立窗口)** | 2×L40, `15000` | ⬜ 尚未运行 | — | 可选独立泛化窗口验证 |
| **`RTX 3090` 跨架构与多卡泛化全套（Burst 3.75 六方 / Steady 3×3 含 dLoRA / 曲线 6–7–7.5–8 RPS / 2×3090 弱扩展）** | `2×/3×RTX 3090`, `15000` | ✅ **28/28 组全部通过**（Burst 六方含 `S-LoRA (RR)`、`dLoRA-Style`、`Popularity` 消融 + Steady `6.0 RPS` 3×3 Rank 矩阵与 `dLoRA-Style` + 四点负载-延迟曲线 `6.0/7.0/7.5/8.0 RPS` 四级拐点分离 + `2×3090 @ 4.0 RPS` 弱扩展性对照） | `formal-3x3090-burst-seed2027-3p75rps-gpu123/`<br>`formal-3x3090-steady-w02-{6,balanced-6,lowrank-6,7,7p5,8}rps-gpu123/`<br>`formal-2x3090-steady-w02-4rps-gpu01/` | **跨硬件架构泛化、全外部基线与拐点曲线已完备**，详见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 6 节 |

### 5.3 常用复现路径速查

```bash
# 核心主集 A（稳态 81 条矩阵）
DATASET_STEADY=benchmarks/workload_v2/outputs/azure_llama2_v2_release1
# 示例：w02 / seed2027 / production_reference / 8rps
TRACE_STEADY=traces/w02_seed2027_production_reference_8rps.jsonl
# 示例：balanced / low_rank_hot 敏感性切片
# TRACE_STEADY=traces/w02_seed2027_balanced_8rps.jsonl
# TRACE_STEADY=traces/w02_seed2027_low_rank_hot_8rps.jsonl

# 核心主集 B（反混淆异构突发 200s）
DATASET_BURST=benchmarks/workload_v2/outputs/azure_llama2_v2_hetero_rank_burst_200s
# 三个独立种子：seed2027 / seed2028 / seed2029
TRACE_BURST=traces/w00_seed2027_hetero_rank_burst_200s_5rps.jsonl

# 3×RTX 3090 算力等比派生突发集（位于 3090 节点 /home/hzheng/rankflow-results/datasets_3090/）
# 由主集 B 按 4/3 等比拉伸到达时间（5.0 RPS/200s → 3.75 RPS/266.67s，1000 条请求内容/Rank/波次 100% 不变，SHA-256 审计通过）
# TRACE_BURST_3090=traces/w00_seed2027_hetero_rank_burst_3p75rps.jsonl

# RTX 3090 稳态弱扩展性与负载-延迟曲线派生集（位于 3090 节点 /home/hzheng/rankflow-results/datasets_3090/）
# 1) azure_llama2_v2_w02_curve_3090：由主集 A w02_seed2027_production_reference_6rps 精确等比缩放生成 4 RPS (360s) 与 7 RPS (205.71s)，manifest_sha256=8a277313...
# TRACE_CURVE_3090=traces/w02_seed2027_production_reference_{4,7}rps.jsonl
# 2) azure_llama2_v2_w02_7p5rps_3090：独立派生 7.5 RPS (192.0s, 0.8× 精确缩放，与 8rps 误差 2.84e-14)，manifest_sha256=9b65d5ae..., trace_sha256=bd2f4bf6...
# TRACE_7P5_3090=traces/w02_seed2027_production_reference_7p5rps.jsonl
```

### 5.4 稳态 Rank 分布敏感性实验进度与说明

- **论文定位**：支撑实验章节独立小节《不同 LoRA Rank 分布下的鲁棒性与稳健性分析》，回答“当线上 Rank 占比从高 Rank 偏多切换为三档均衡或轻量主导时，三层协同机制是否依然有效且在轻量场景下零负优化”。
- **✅ `3×RTX 3090`（`w02 / seed 2027 / 6.0 RPS`，GPUs `1,2,3`）3×3 = 9 组完整矩阵已全部跑齐并归档**：
  - `production_reference`（`115 / 756 / 569`）、`balanced`（`480 / 480 / 480`）、`low_rank_hot`（`1047 / 262 / 131`）三套同到达同长度轨迹均已跑完 `TC / RF+Guard / RF+Guard+Conflict` 全部 9/9 `1440/1440 passed`，完整结果见 [`HETERO_RANK_BURST.md`](HETERO_RANK_BURST.md) 第 6.3 节。
- **⬜ 可选补充：`2×L40`（`w02 / seed 2027 / 8.0 RPS`）同口径补跑计划**：
  1. `production_reference`（`115 / 756 / 569`，中高 Rank 主导）— ✅ 已在 `formal-8rps-w02-nt15000-gpu02` 跑齐 `TC / RF+Guard / RF+Guard+Conflict`；
  2. `balanced`（`480 / 480 / 480`，三档均衡）— ⬜ 待 L40 宿主机空闲（`load < 4`）后可选补跑 3 组；
  3. `low_rank_hot`（`1047 / 262 / 131`，轻量 `r16` 主导）— ⬜ 待 L40 宿主机空闲后可选补跑 3 组。
- **开跑前与跑后环境体检要求**：
  - 开跑前确认 `uptime` 1 分钟 `load average < 4` 且选定双卡完全空闲（避免宿主机多进程 CPU 争抢导致控制面降频与 `stale_report`）；
  - 跑完核对 `tracked_worktree_dirty=false`、各组 `[Profiler]` 基速一致且 `stale_report ≤ 1`。
- **一键串跑命令（6 组约 27 分钟；若希望全部 3 分布同日同卡跑齐，把循环改成 `balanced low_rank_hot production_reference` 即可）**：

```bash
conda activate slora
cd /home/hzheng/S-LoRA

DATASET=benchmarks/workload_v2/outputs/azure_llama2_v2_release1
OUT_ROOT=/home/hzheng/rankflow-results/runs/formal-rank-sensitivity-w02-8rps-gpu01

for SCENARIO in balanced low_rank_hot; do
  TRACE="traces/w02_seed2027_${SCENARIO}_8rps.jsonl"

  env -u CUDA_VISIBLE_DEVICES \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -m benchmarks.workload_v2.performance_replay \
      --run --gpu-ids 0,1 --cpu-adapter-cache \
      --dataset "$DATASET" --trace "$TRACE" \
      --routing-strategy adapter-aware --load-metric token_count \
      --w1 1.0 --w2 0.4 --num-token 15000 \
      --output-dir "$OUT_ROOT/${SCENARIO}_tc" && \
  env -u CUDA_VISIBLE_DEVICES \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -m benchmarks.workload_v2.performance_replay \
      --run --gpu-ids 0,1 --cpu-adapter-cache \
      --dataset "$DATASET" --trace "$TRACE" \
      --routing-strategy adapter-aware --load-metric rwpt_active \
      --w1 1.0 --w2 0.4 --routing-capacity 8993.4 \
      --resource-routing-mode guard --num-token 15000 \
      --output-dir "$OUT_ROOT/${SCENARIO}_rankflow_guard" && \
  env -u CUDA_VISIBLE_DEVICES \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -m benchmarks.workload_v2.performance_replay \
      --run --gpu-ids 0,1 --cpu-adapter-cache \
      --dataset "$DATASET" --trace "$TRACE" \
      --routing-strategy adapter-aware --load-metric rwpt_active \
      --w1 1.0 --w2 0.4 --routing-capacity 8993.4 \
      --resource-routing-mode guard --replication-mode conflict \
      --num-token 15000 \
      --output-dir "$OUT_ROOT/${SCENARIO}_rankflow_guard_conflict" || break
done
```
