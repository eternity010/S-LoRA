# LLaMA-2-7B 补充实验：资产核查与准备

日期：2026-11-10。最新状态：NousResearch LLaMA-2-7B 和三档 LoRA 已完整下载，
模型及 adapter 文件/结构复查通过，sentencepiece 已补齐、CPU tokenizer 验证通过；
混合 rank 内核 GPU 检查及原模型 CHECK-02 已通过；真实 LLaMA-2 单卡 run2 已运行，
原检查器空白误判的 `failed` 保留，修订协议与独立解码检查的离线复核通过（2 条质量警告）。
双卡共享 GPU 的 `run1_sharedgpu` 已实际运行，原始摘要 passed、24 请求逐卡覆盖通过，
保留 4 条换行质量警告；不是正式性能实验。
下文保留初筛与许可核查过程，实际完成状态见末尾下载记录。
不替换现有 LLaMA-7B，不修改旧实验默认 rank、beta 或路由参数。

单卡真实推理使用 `dp-llama2-inference-smoke` 套件，
命令与完整检查范围见 [运行说明](../LLAMA2_INFERENCE_SMOKE.md)。
三档冷加载/复用及实际混合批次共 12 个请求，run2 的协议、token 计数、文本独立
解码及批次覆盖已完成离线复核。它不是完整模型数值等价验证，也不评价语义质量。
正式性能实验仍待进行。首轮 L40 rank 代价校准已完成：360 条正式采样，
候选 beta=0.00953644、R²=0.996872，长度区间敏感性较明显，未替换默认系数。
方法与适用边界见 [LLAMA2_L40_CALIBRATION.md](LLAMA2_L40_CALIBRATION.md)。

多卡使用独立的 `dp-llama2-multiworker-smoke`，默认双卡 24 请求，三卡可扩展为
36 请求。具体命令和逐卡覆盖要求见 [多卡验证说明](../LLAMA2_MULTIWORKER_SMOKE.md)。
脚本及显式共享开关的相关 CPU 回归为 276 项通过；双卡 GPU 验收已完成，
三卡仅有 CPU 计划覆盖。首轮校准仅覆盖串行 TP=1，正式 DP 路径的适用性与
明确版本的性能实验基线仍待检查。

已准备 [DP beta 配对对照套件](../LLAMA2_BETA_COMPARISON.md)：先运行
`dp-llama2-beta-pilot-6rps` 判断负载，再决定 AB/BA 的正式负载点。
旧值 0.00845 与候选 0.00954 之外不搜索其他 beta，不改变默认值或旧论文图。
相关 CPU 回归 317 项通过，多卡真实性能试跑尚未开始。

## 已筛选的三个原生候选

固定修订、文件名、字节数、发布方 LFS SHA-256、远程头部 SHA-256 和许可证
标记保存在 [llama2_assets.json](llama2_assets.json)。不能用会变化的 main 代替修订。

| Rank | 候选仓库 | Safetensors 大小 | 投影层 |
|---|---|---:|---|
| 16 | [bagasbgs2516/llama2-agriculture-lora](https://huggingface.co/bagasbgs2516/llama2-agriculture-lora) | 64.03 MiB | Q/K/V/O |
| 64 | [dfurman/Llama-2-7B-Instruct-v0.1](https://huggingface.co/dfurman/Llama-2-7B-Instruct-v0.1) | 256.03 MiB | Q/K/V/O |
| 128 | [CCDS-Scaling/llama2-7b-mmlu-mid-ppl-p0.025-lora-seed3-linear-1epoch](https://huggingface.co/CCDS-Scaling/llama2-7b-mmlu-mid-ppl-p0.025-lora-seed3-linear-1epoch) | 512.03 MiB | Q/K/V/O |

三者均声明基于 `meta-llama/Llama-2-7b-hf`，不是 Chat、LLaMA-1、CodeLlama
或 LLaMA-3。配置中没有额外 MLP、保存的分类头、DoRA、rsLoRA 或层间变 rank。
作者模型卡/训练项目分别提供农业指令微调、QLoRA 指令微调和 CCDS 的训练来源。
这些不是本地随机、补零、拼接或截取构造的 rank-128。没有独立认证训练质量。

使用 HTTP Range 仅检查每个 Safetensors 的约 34--35 KB 头部：每个文件都包含
256 个 F32 张量，32 层 Q/K/V/O 的 A/B 名称、覆盖和 rank 维度全部通过现有
`check_shapes()`。三份固定修订的完整配置也均通过 `check_config()`，下载后
仍须统一再验。本轮没有下载完整矩阵、验证数值或运行推理。
发布方给出的整文件 SHA-256 也还不是本地计算的文件校验结果。

有意排除了带 MLP 的公开 LoRA，不能通过丢弃 MLP 矩阵或只修改 target_modules
将它们冒充完整支持；只有 Q/V 的权重也不能未经适配直接满足现有池化四投影布局。

## 基础模型与存储

优先使用 [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf)，
固定修订见 JSON。官方标记为 manual gated，需要用户自行确认访问授权与许可。
本轮不读取认证文件、不传递 token，也不替用户接受任何条款。

仅下载两份 Safetensors 分片，合计 **13,476,876,272 bytes，约 12.55 GiB**。
还需要相应 index、config、tokenizer 等小文件，不下载另一份 BIN 格式。
三份 adapter 合计约 **0.813 GiB**，最小权重集合约 **13.36 GiB**。

同时核对 NousResearch 镜像固定修订发布的两份 Safetensors，名称、大小和
LFS SHA-256 与官方一致；这只是仓库元数据一致，尚未本地重算完整分片。
没有证明镜像的 tokenizer、特殊 token、config 等其他文件逐项等同。镜像不是
绕过原模型许可/访问条件的依据，本轮没有把默认模型改为镜像。

复核时 `/home` 用户软配额 60 GiB，已用约 44.97 GiB，余量约 15.03 GiB。
完整下载上述集合后仅剩约 1.67 GiB，尚未计小文件、日志、临时下载和后续
profiling 变体。固定修订的基础模型 config、index、tokenizer、README 和许可等
10 个小文件另合计 2,405,346 bytes。避免缓存与模型目录各保存一份，不要把
全局文件系统剩余空间当作个人配额余量。

### 已找到独立的数据盘位置

| 目录 | 所有者/访问检查 | 当前用户块配额 | 文件系统剩余 |
|---|---|---|---:|
| `/disk14T_1/hzheng` | UID 1024，与当前用户一致，可写/可进入 | soft/hard 均为 0，未设置 | 约 7.24 TiB |
| `/disk14T_2/hzheng` | UID 1024，与当前用户一致，可写/可进入 | soft/hard 均为 0，未设置 | 约 13.02 TiB |

两处目录当前均为空，分属 `/dev/sda` 和 `/dev/sdb`，不是 `/home` 所在 NVMe。
证据是 `quota -v`、`df -hT`、目录所有者和 `os.access(W_OK | X_OK)`；未写入
测试文件，也不把当前未设置用户配额理解为永久保证或独占容量。

建议后续使用 `/disk14T_2/hzheng/models/llama2-7b` 和同一盘上的
`llama2-adapters/rank{16,64,128}`。这只是拟定路径，未创建或改写运行配置。
下载缓存、临时文件也放同一数据盘，避免仍写回 `/home`；旧模型继续保留原位。
多 Worker 的模型加载时间可能受数据盘 I/O 影响，应记录启动/预热条件，下载
不能与正式性能测量并行。本轮不删除迁移备份、缓存、环境或任何实验数据。

## 许可与用途标记

复核范围是公开发布方声明，不构成法律意见或对权利来源的认证。

- 基础模型：[官方许可](https://huggingface.co/meta-llama/Llama-2-7b-hf/blob/main/LICENSE.txt)
  授予附条件的使用、修改和分发权利，研究实验并非被一概禁止。须遵守适用法律及
  Acceptable Use Policy；分发模型/衍生物另有协议副本及归属 NOTICE 等义务。
  不将 LLaMA-3 的条款混入 LLaMA-2，也不推断“研究用途自动豁免全部条件”。
  官方库仍为 manual gated，匿名读取固定修订的 LICENSE/USE_POLICY 返回 401；
  条款从官方公开页面核实，未认证读取固定修订全文。没有检查用户账号是否
  已获访问许可，也没有读取认证文件或代替用户接受协议。
- rank-16：固定修订的模型卡明确声明 LLaMA-2 Community License；无独立
  LICENSE 文件，Hub cardData 无 license 字段。将其记录为发布方已有许可声明，
  而不是因 metadata 缺失就说完全无许可；仍遵守基础模型条款。
- rank-64：固定修订的 Hub license 为 unknown、无独立 LICENSE，模型卡明确
  限研究用途。本项目的学术性能实验与其声明用途相符，但该声明不能推导出
  不受限商用或再分发权利。后续公开复现材料暂只提供来源和下载说明，不打包权重。
- 原 rank-128 CCDS：固定修订没有 README、LICENSE/NOTICE 或 Hub 许可声明；
  研究使用权限也尚未明确。CCDS 代码 Apache-2.0 不自动覆盖另一 Hub 仓库的
  权重。暂不将它列为许可已核实可用的正式实验资产，可联系发布者或用下面候选。

### 许可更明确的 rank-128 优先候选

[EleutherAI/Llama-2-7b-hf-warmup](https://huggingface.co/EleutherAI/Llama-2-7b-hf-warmup)
的固定修订 `2f87fb3de5444a27557b30c2896c7a68609715ce` 在模型卡 YAML 明确
声明 `license: llama2`。取作者使用示例中的 **checkpoint-106**，而不是下载
四个 checkpoint 或 optimizer/training 状态。大小仍为 536,906,096 bytes，
与原 CCDS 候选相同，因此替换候选不增加上面的最小权重预算。

这是基于 `meta-llama/Llama-2-7b-hf` 的原生 rank-128、alpha=512、Q/K/V/O
训练 checkpoint。完整远程配置通过 `check_config()`；仅用 Range 读取
35,176-byte Safetensors 头部，256 个 F32 张量、32 层及 A/B 形状通过
`check_shapes()`。固定文件名、发布方 SHA-256、配置与头部 SHA-256 另存 JSON。
并未下载完整张量、重算整文件哈希或运行 GPU，模型卡许可声明也不是完整法律认证。

模型卡说明它是 LESS 数据选择流程中在 5% `princeton-nlp/less_data` 上训练一轮的
warmup checkpoint，不把它包装为真实生产租户权重分布或已认证的高质量指令模型。
本项目主要测服务行为，仍须在完整下载后验证正常推理、无 NaN 等数值问题。

注意相似名称的 `EleutherAI/less-replication-7b-warmup` 不是同一仓库：后者仍是
license 占位文本；另一备用 `DATA-ADAPT/adapt` 也未找到许可声明，均未因此解锁。
原始三候选记录保留，优先替代候选独立保存，运行时尚未选择或切换。

### 下载前剩余确认

1. 用户在官方基础模型页面确认条款与账号访问批准，不需要把 token 发到对话里。
2. 对 rank-64 按研究限定处理；若需要发布权重包或商用，另向发布者澄清。
3. 推荐数据盘路线已通过配额/访问检查；实际下载前复查容量与目标权限，指定
   单份存储及临时缓存位置。当前不需要为了新模型清理 `/home`。
4. rank-128 优先采用上述声明 llama2 的候选，CCDS 未明确前不作为默认下载源。

## 先只下载 LoRA

脚本 `download_llama2_adapters.py` 默认只取 rank-16/64 与许可声明更明确的
EleutherAI rank-128 `checkpoint-106`。每份只下载 `adapter_config.json`、
`adapter_model.safetensors`、仓库根目录 `README.md`；三份共 **872,536,040 bytes，
832.12 MiB**。不会下载基础模型、tokenizer、其他 checkpoint 或训练状态。
小文件也已固定字节数及 SHA-256，见 JSON 的 `adapter_download_metadata`。

在学术研究用途并阅读前述许可条件的前提下执行：

```bash
conda activate slora
cd /home/hzheng/S-LoRA
python benchmarks/rank_profile/download_llama2_adapters.py \
  --research-only \
  --output-root /disk14T_2/hzheng/models/llama2-adapters
```

`--research-only` 只确认本次用途，不代替用户接受 Meta 或发布者的条款。
无需升级 PyTorch、Transformers 或 Hugging Face Hub，脚本仅用 Python 标准库
和本机 `curl`，不读取认证文件。curl 沿用终端代理环境，不修改全局代理设置。

- 每个 `rank16` / `rank64` / `rank128` 目录里直接保存三份文件及下载检查记录
  `download_receipt.json`，适配器文件不放进额外的 checkpoint 子目录。
- 下载用 `.part` 临时文件，curl Range 断点续传；网络中断后重跑同一命令。
  大小及 SHA-256 验证后才发布正式文件，不复制一份到 Hugging Face 缓存。
- 发现同名旧文件不匹配或损坏 `.part` 会报错并保留证据，不自动覆盖或删除。
  校验失败与普通网络中断不同，需要先排查对应文件，不应忽略错误强行使用。
- 下载后检查配置、全 32 层 Q/K/V/O 的 256 个 F32 张量形状与头部校验值，
  不需要本地基础模型，也不启动 GPU。记录仍标注基础模型身份/推理未验证。
- `--ranks 128` 可只取一档，`--dry-run` 只打印计划且不创建目录或联网。
- 完成后离线复查，不下载也不写文件：

  ```bash
  python benchmarks/rank_profile/download_llama2_adapters.py --verify-only
  ```

如果自定义了 `--output-root`，复查时同样传入该目录。
脚本实现阶段未执行完整下载；后续用户已执行，实况见末节及每档本地 receipt。

## 基础模型下载脚本（已准备，尚未执行完整下载）

新增 `download_llama2_model.py`，默认仅从官方
`meta-llama/Llama-2-7b-hf` 的既定修订下载；没有自动镜像回退，不混用 Chat 版。
官方库为 manual gated，先在
[模型页面](https://huggingface.co/meta-llama/Llama-2-7b-hf) 完成许可/访问申请并确认
获批，再准备该账号有仓库读取权限的 token。仅有 token 不等于已获得模型访问权。
认证方式见 [Hugging Face gated-model 文档](https://huggingface.co/docs/hub/models-gated)。

```bash
conda activate slora
cd /home/hzheng/S-LoRA

http_proxy=http://127.0.0.1:7890 \
https_proxy=http://127.0.0.1:7890 \
HTTP_PROXY=http://127.0.0.1:7890 \
HTTPS_PROXY=http://127.0.0.1:7890 \
python benchmarks/rank_profile/download_llama2_model.py \
  --license-confirmed --prompt-token \
  --output-dir /disk14T_2/hzheng/models/llama2-7b
```

运行时在交互式终端隐藏输入 token，不要将 token 发到对话里、写进命令参数或提交
到 Git。脚本不读取 Hugging Face/Codex 的认证文件；也支持用户私下设置的
`HF_TOKEN`（省略 `--prompt-token`）。token 通过子进程 stdin 传递 Authorization
头，不写临时认证文件或 receipt，不使用 `--location-trusted` 跨源转发认证。
`--license-confirmed` 表示用户已自行确认条件，不替用户接受条款或获得账号批准。

文件清单：两份 Safetensors 加 10 个 config/index/tokenizer/模型卡/许可文件，
共 **13,479,281,618 bytes，约 12.554 GiB**。固定的小文件元数据另存
`llama2_base_download.json`。先下载并验证小文件及模型结构/index，之后才取大分片。
两份权重及 LFS tokenizer.model 用完整载荷 SHA-256；非 LFS 小文件按固定版本
Git blob ID 校验（含 `blob <size>\0` 前缀），不能把 blob ID 当成原文件 SHA-256。
下载后检查 323 个 tensor 的索引/分片归属和形状，包括原文件的 32 个 FP32
rotary buffer，其余模型权重为 F16。不运行 Transformers 模型加载或 GPU。

可在同一下载命令末尾加 `--metadata-only`，先只下载约 2.3 MiB 验证官方访问和
小文件；完整下载时去掉该参数即可复用。此模式只写 `metadata_receipt.json`，
不会把权重标为完成。认证 401/403 应先检查批准状态及 token 权限，不能忽略。

大文件使用 `.part` 原位续传，重跑同一命令；校验后发布、不另复制 Hub 缓存，
不覆盖不匹配文件，不改旧模型目录。如果目标目录出现其他 `.bin`/Safetensors
权重，拒绝继续，防止现有 loader 扫描后混合加载。保留至少 256 MiB 文件系统
余量，仍需尊重管理员的存储政策；不把 `df` 当作 `/home` 用户配额检查。

只查看计划，不联网、不输入 token、不创建目录：

```bash
python benchmarks/rank_profile/download_llama2_model.py --dry-run
```

完整下载后离线复查（会读取两份大文件重算校验，但不联网、不需要 token）：

```bash
python benchmarks/rank_profile/download_llama2_model.py --verify-only
```

成功后保存 `download_receipt.json`，仍标 `gpu_validated: false`。本次只准备脚本、
核实公开元数据/远程头部及离线测试，没有下载完整基础权重、读取用户凭据、切换
运行配置或启动 GPU。镜像只用于公开元数据/头部对照，不作为脚本的下载回退源。

## NousResearch 显式下载路线（2026-11-09）

用户另选的公开来源是
[NousResearch/Llama-2-7b-hf 固定版本](https://huggingface.co/NousResearch/Llama-2-7b-hf/tree/8efe6c9b93655b934e27bd9981e3ec13e55aee9d)。
当前 Hub 元数据为 `gated: false`；本轮通过 7890 代理匿名读取所有小文件成功。
不需要 HF token，也不读取/发送环境里的 `HF_TOKEN`。仍须用户自行确认模型许可
及访问条件，不能把公开可下载理解为没有许可约束；脚本不替用户接受条款。

复核范围如下，不能扩写成全仓库相同：

- 两份 Safetensors 的名称、大小和发布方 LFS SHA-256 与官方固定修订一致。
  `tokenizer.model` 的 LFS SHA-256 也一致。只有完整下载后才能重算本地权重哈希。
- index、LICENSE 和 USE_POLICY 的 Git blob ID 相同；本轮另重算了镜像小文件
  SHA-256。`config.json`、tokenizer JSON/config、special_tokens_map 和 README
  并非官方逐字节副本，按镜像自己的固定校验清单处理，不混入官方小文件。
- 镜像 `generation_config.json` 的 `pad_token_id=32000` 超出模型词表索引上界
  31999；该文件不作为本路线的必需资产下载，且拒绝目标目录已有该文件的情况。
  不静默改写镜像文件来冒充原件。当前 `slora` 目录未引用 generation_config，
  请求使用 `SamplingParams`；未来外部系统也应显式统一采样参数，而不是加载该
  镜像自带 do_sample/temperature/top_p 默认值。
- 新清单 `llama2_nousresearch_download.json` 固定 9 个小文件的 SHA-256 和两份
  权重的发布方 SHA-256，共 **13,479,269,207 bytes，约 12.554 GiB**。
  不取另一套 BIN、Chat/量化版本或其他训练产物。

`--source` 默认仍为 `official`，仅显式 `--source nousresearch` 才切换来源。
默认输出分开为 `/disk14T_2/hzheng/models/llama2-7b-nousresearch`，防止与官方
配置混用；同名旧文件若不匹配仍拒绝覆盖。下载 receipt 同时记录实际来源、修订
和 canonical 模型 `meta-llama/Llama-2-7b-hf`，只在完整校验后标权重哈希匹配。
metadata-only 不宣称权重通过；两个来源失败时均不自动回退。

阅读并确认模型条款后，用户执行完整下载：

```bash
conda activate slora
cd /home/hzheng/S-LoRA

http_proxy=http://127.0.0.1:7890 \
https_proxy=http://127.0.0.1:7890 \
HTTP_PROXY=http://127.0.0.1:7890 \
HTTPS_PROXY=http://127.0.0.1:7890 \
python benchmarks/rank_profile/download_llama2_model.py \
  --source nousresearch --license-confirmed \
  --output-dir /disk14T_2/hzheng/models/llama2-7b-nousresearch
```

不加 `--prompt-token`。可加 `--metadata-only` 先检查约 2.3 MiB 的小文件，或
加 `--dry-run` 只打印计划。离线复查需继续指定同一来源：

```bash
python benchmarks/rank_profile/download_llama2_model.py \
  --source nousresearch --verify-only
```

补做的 tokenizer 环境检查：在临时目录取固定配置/tokenizer 后，通过现有
`get_tokenizer(..., local_files_only=True)` 尝试 CPU 加载。当前 slora 环境
Transformers 4.30.2、tokenizers 0.13.3、protobuf 6.33.2，**缺少 sentencepiece**，
auto 模式因 ImportError 失败，未继续 slow 模式或样例编码。临时文件已清理，
没有因此升级/安装包，也没有修改 tokenizer 配置、启动 GPU 或下载完整模型。
下载脚本只用标准库/curl，不受该缺包影响；推理前须补齐依赖并重做 CPU tokenizer
及真实 GPU 验证，不能把本轮元数据核查写成 tokenizer 已能正常运行。

本轮另增 12 个镜像路径回归用例，同组共 **87 passed**（1 个既有弃用提示）。
包含来源分离、官方权重校验不变、镜像不读/发送 token、明确许可确认、默认独立
目录、拒绝混合元数据及 generation defaults、失败不回退、两源离线验证模式。
这是下载逻辑离线测试，不抵消上述真实环境 tokenizer 加载失败或推理待测状态。

## 实验安排

1. 保留 LLaMA-7B 旧设置，新模型使用单独路径、配置标签和输出目录。
2. 完整下载后核对文件大小及 SHA-256，再对每个 adapter 做 CPU 检查。例如：

   ```bash
   CUDA_VISIBLE_DEVICES='' python benchmarks/rank_profile/check_adapter.py \
     --adapter-dir /disk14T_2/hzheng/models/llama2-adapters/rank128 \
     --model-dir /disk14T_2/hzheng/models/llama2-7b \
     --expected-base-model meta-llama/Llama-2-7b-hf \
     --expected-rank 128
   ```

   adapter 与镜像基础模型目录现已有文件；若使用镜像，将示例的 model-dir 改为
   `/disk14T_2/hzheng/models/llama2-7b-nousresearch`。三档已按该实际目录复查通过。
   下载脚本已能独立检查 adapter，CPU 检查不能替代 GPU 验证。
3. GPU 空闲后先验证 BGMV/Triton 内核，再运行单请求、16/64/128 混合批次和
   加载/复用/淘汰等正确性检查。现有 CHECK-02 的验收仍需独立完成。
4. 第一阶段只做 LLaMA-2 的 16/64，保持与 LLaMA-7B 相同的逻辑 adapter 数、
   ID 到 rank 映射、trace、长度限制、Worker 数和资源预算；比较 RR、TC Active、
   RWPT。两种基础模型都必须使用同一修复版本和 L40，不直接拼接旧 3090 数据。
5. 第二阶段在同一个 LLaMA-2 上增加 128，分离换模型和变 rank 分布的效果。
   三种 rank 的 100 个 ID 需要明确数量分配及固定映射；不能假装三类正好等分，
   也不能把 ID 交替当成请求流量均衡。
6. 如继续扩成 8/16/32/64/128，另查原生 8/32；若用 128 截取，必须标注派生，
   不能把它们写成分别训练的原生权重。这里不擅自选择截取路线。
7. 原生 rank-128 可用于同源 rank 代价 profiling；低 rank 若从它截取，只用于
   对照测量且注明来源。L40 上重新估计 beta，再校准 w2，不沿用旧最优结论。
   识别每个模型的饱和区间，不能直接认定 9 RPS 在新模型上仍是同一压力水平。

Q/K/V/O 的 rank 与 GPU 缓冲区尺寸由现有代码读取；模型入口已有 LLaMA-2 分支。
本轮完成的是资产准备，不保证旧依赖和模型后端已在 L40 实测通过。

## 本轮检查结果

最初 5 项资产清单离线检查加上既有 rank-128 专项，共 **31 passed**。检查了修订及
校验值格式、统一基础模型、rank/alpha 配置、文件大小与张量/头部字节数关系，
以及清单没有把未下载或未运行 GPU 误标成成功。不依赖在线访问，不验证完整权重。
远程配置/头部检查属于另外的只读元数据核查，不混入 GPU 通过统计。

许可/空间复核新增 3 项离线检查，当前相同两份测试文件共 **34 passed**，
另有 1 个既有 TypedStorage 弃用提示。新增检查只约束许可状态、替代候选的
固定元数据和存储预算一致性，不认证模型法律权利或实际磁盘写入能力。

下载脚本新增 17 项离线检查，与上述测试同跑共 **51 passed**（1 个既有弃用提示）。
覆盖只选 LoRA/优先候选、固定 URL、续传、已有文件复用、校验失败/传输中断保留、
符号链接拒绝、只读复查及 dry-run 无写入、用途确认和无基础模型的结构检查。
网络下载在测试中替身模拟，不将 CPU 通过写成真实完整下载或 GPU 通过。

基础模型脚本新增 24 项离线检查，与原三份测试文件同跑共 **75 passed**
（1 个既有弃用提示）。覆盖固定官方清单、Git blob 校验、认证头仅经 stdin、
拒绝 token 空白/头注入、无写入 dry-run/离线复查、完整 323-tensor 形状及混合
F16/F32、metadata-only 不下载权重、异常配置在大文件前停止、拒绝混合模型目录。
没有将网络替身测试或未认证头部读取视为官方账号访问通过。

## 实际 LoRA 下载与本地复查（2026-11-09）

用户通过单次命令的 `http[s]_proxy` / `HTTP[S]_PROXY` 指向
`http://127.0.0.1:7890` 完成下载。此前直连配置文件超时；相同文件代理访问
返回 HTTP 200。没有修改全局代理，若依赖 SSH 反向转发，下载期间需保持连接。

本地根目录：`/disk14T_2/hzheng/models/llama2-adapters`。

| 目录 | 实际来源 | 完整文件大小及 SHA-256 | 配置/全层 Q/K/V/O 结构 |
|---|---|---|---|
| `rank16` | bagasbgs2516 农业 LoRA | 通过 | 通过 |
| `rank64` | dfurman Instruct v0.1 | 通过 | 通过 |
| `rank128` | EleutherAI warmup `checkpoint-106` | 通过 | 通过 |

用户完成后再次执行 `download_llama2_adapters.py --verify-only`，退出码 0，
三档的权重、配置和 README 均通过既定大小及完整 SHA-256 检查，256 个 F32
张量的头部与形状也通过。此次复查不联网、不写文件，不依赖基础模型或 GPU。
每档来源和结果保存在其 `download_receipt.json`。

`llama2_assets.json` 保留初筛候选/元数据核查快照，尤其未下载的 CCDS 候选；
其历史 `weight_payload_downloaded: false` 不代表后来选定的 EleutherAI 仍未下载。
本地实际下载状态以本节和 receipt 为准，不将原始三候选一并标成已取得。

这只确认 adapter 文件完整性、声明的基础模型及结构，不证明输出质量、完整数值
正确性、许可已获法律认证或端到端推理通过。此阶段基础模型留待后续下载，
旧默认模型/实验参数未切换，未启动 GPU、未提交 Git。

## 实际基础模型下载与离线复查（2026-11-09）

用户从固定 NousResearch 修订完成基础模型下载，实际目录为
`/disk14T_2/hzheng/models/llama2-7b-nousresearch`。第二分片曾出现 curl 18
传输不完整错误；保留 `.part` 后重跑原命令，复用已校验第一分片并续传第二分片，
最终脚本输出 PASS。九份小文件及两份 Safetensors 合计 13,479,269,207 bytes。

随后独立执行以下命令，退出码 0，未联网、未写入模型目录或运行 GPU：

```bash
python benchmarks/rank_profile/download_llama2_model.py \
  --source nousresearch --verify-only \
  --output-dir /disk14T_2/hzheng/models/llama2-7b-nousresearch
```

两份大分片的本地完整 SHA-256 与已固定的官方发布方哈希一致，九份小文件按
镜像各自清单校验通过；323 个 tensor 的索引、分片归属、形状及 F16/F32 检查
通过。没有据此声称镜像全部辅助文件与官方逐字节相同，也没有执行数值推理。
来源及完成状态保存在模型目录 `download_receipt.json`。

另外用实际本地模型 config 对三个 adapter 执行 `inspect_adapter()`：声明基础
模型 `meta-llama/Llama-2-7b-hf`、rank 16/64/128、各 256 个 Q/K/V/O 张量结构
及权重哈希均复查通过；预期池化 adapter cells 分别为 64/256/512，非 GPU
实测占用。原始资产 JSON 保留初筛快照，本节和本地 receipt 记录后续实际状态。

再次检查 slora 环境：sentencepiece 仍未安装，Transformers 4.30.2、protobuf
6.33.2 未改动。下一步补齐最小 tokenizer 依赖并重做 CPU 编解码验证，再等
空闲 GPU 做内核/混合 rank 推理与 CHECK-02；暂不开始参数校准或性能实验。
本轮仅检查并更新记录，未安装包、切换模型默认、运行 GPU 或提交 Git。

## SentencePiece 补齐与 CPU 编解码验证（2026-11-09）

按用户要求，在 `/home/hzheng/miniconda3/envs/slora` 中仅补装
`sentencepiece==0.2.1` 的 CPython 3.9 Linux 二进制 wheel。实际安装使用
`pip install --only-binary=:all: --no-deps --no-cache-dir sentencepiece==0.2.1`，
索引为 PyPI，下载代理仅对安装命令生效。没有源码编译或联动升级其他依赖。

| 包 | 验证后版本 | 本次变化 |
|---|---|---|
| sentencepiece | 0.2.1 | 新安装 |
| torch | 2.0.1+cu118 | 未改变 |
| transformers | 4.30.2 | 未改变 |
| tokenizers | 0.13.3 | 未改变 |
| protobuf | 6.33.2 | 未改变 |

真实 CPU 验证调用现有 `slora.server.tokenizer.get_tokenizer()`，使用本地
NousResearch 模型目录、`local_files_only=True`，并设置 `CUDA_VISIBLE_DEVICES=''`、
`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；不加载模型矩阵或运行 GPU。

- auto 正常返回 `LlamaTokenizerFast`，slow 正常返回 `LlamaTokenizer`。
- 两种模式各 8 个样例（英文、数字、中英混合、换行、首尾/连续空格、空字符串、
  显式特殊 token）均通过编码后原样解码；未用 strip 或空格归一化掩盖差异。
- 词表/总长度 32000，BOS=1、EOS=2、UNK=0、PAD=0，输出 ID 范围有效。
- 各样例编码可重复，BOS 策略符合 `[1] + 无新增特殊 token 的编码`；批量编码
  与逐条一致，padding 后按 attention mask 还原出的 ID 与原编码一致。
- 7 个常规样例的 auto/slow token ID 完全一致；显式 `<s>[INST]...` 样例
  两者 ID 序列有差异，但各自均原样解码。这是观察到的特殊 token/空格处理
  差异，不把它写成“所有输入两种模式均一致”。已带 `<s>` 的输入再开启自动
  BOS 会产生额外 BOS，不应据此向预训练模型请求擅自追加 Chat 模板。
- 原 `/home/hzheng/models/llama-7b` 的 auto tokenizer 也通过 7 个常规样例
  往返检查，未改写两个模型的 tokenizer 文件或改用另一套公共 tokenizer。
- 最后确认 `torch.cuda.is_initialized()` 为 false，核心库版本与安装前相同。

安装后同组下载/资产/rank 支持 CPU 回归重新运行：87 passed（1 个既有
TypedStorage 弃用提示）。这些检查只覆盖 CPU/tokenizer 和现有回归，不代表
LLaMA-2/rank-128 的 GPU 正确性或性能已经通过。未提交 Git；下一步是空闲 GPU
上的内核、三档 LoRA 推理与独立 CHECK-02 验证，之后再校准参数和做性能实验。

## 提交前测试整理（2026-11-09）

移除未提交的 `test_llama2_asset_manifest.py`：其中历史下载标记、许可复核文字和
本机配额/路径快照不属于运行行为，不应因后续记录更新而导致测试失败。
必要的固定修订、校验值格式、文件预算及 rank/结构一致性检查并入现有下载测试，
仅针对实际选中的三档 adapter，不再重复测试未选中的历史 CCDS 候选。
保留校验失败、续传、认证、镜像隔离、结构拒绝和 rank-128 内核检查。

精简后此目录相关专项为 82 passed、16 个 GPU 检查 skipped；此前的 87 是
精简前结果，不作累加或覆盖。扩大到缓存、路由、状态上报、准入及 token 交付
的相关 CPU 回归为 612 passed、16 skipped、8 deselected。8 项为既有历史失败，
未增加排除；独立副本管理性质测试另为 60 passed。没有运行 GPU 或正式压测。

## GPU 前置检查后续完成（2026-11-09）

原模型的 CHECK-02 单 Worker 真实淘汰验证已通过，20 个快照一致、2/2 请求
各完整生成 16 tokens；具体范围见主计划及专用缓存验证文档。
rank-128 首轮 GPU 测试发现 B 的 CPU 参照漏转置，修正测试并新增 10 项 CPU
参照检查后，用户在 L40 GPU 0 重跑，完整日志为 **26 passed in 6.71s**。
其中 16 项 GPU 检查覆盖 BGMV/Triton、Q/K/V/O、A/B 及五种混合 rank，未跳过。
没有修改生产内核或放宽容差；初始失败及修复过程见 RANK128_SUPPORT.md。

上述仅为前置正确性检查，不代表本地 LLaMA-2 + 三档真实 LoRA 已完成推理。
下一步执行新模型的单卡冒烟，不直接开始性能曲线或 beta/w2 搜索。本轮根据
用户日志更新记录，没有重复启动 GPU、改模型默认或提交 Git。
