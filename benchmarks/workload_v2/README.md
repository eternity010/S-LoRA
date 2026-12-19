# RankFlow 新版受控 Trace 数据集

本目录独立实现新负载方案，不覆盖 `real_workload/outputs` 或旧实验结果。
版本为 `rankflow-workload-v2.1`；它是公开 trace 驱动的受控 LoRA 负载，
不是原始生产 LoRA trace，不包含真实用户 prompt，也不证明实际租户/rank 联合分布。

## 文件

- `generate.py`：只读提取原始 CSV，分配 rank/adapter 标签并缩放时间。
- `audit.py`：核对原始文件及所选行、文件哈希、实际分词长度和跨版本不变量。
- `common.py`：冻结的 prompt 配方、adapter 目录、配额和统计定义。
- `tests/test_dataset.py`：CPU 回归。
- `outputs/azure_llama2_v2_release1/`：已生成数据，仅存本机，Git 忽略大文件。
- `RELEASE1.md`：Release 1 实际提取与审计结果。
- `DATASETS_CATALOG.md`：论文实验设置用数据集总手册（涵盖稳态矩阵、反混淆突发基准与历史归档）。
- `HETERO_RANK_BURST.md`：反混淆异构突发基准及三层协同（L1/L2/L3）完整正式消融结果。
- 全仓文档总入口见 [docs/README.md](../../docs/README.md)。

## 冻结规则

每个基础片段取偏移后前 **1440 条连续有效请求**，不按秒抽样或补齐。
过滤条件为输入/输出均正且 `input_len + output_len <= 2048`，不截断原始长度。
起点相对 CSV 第一条记录；默认偏移 0、3600、86400 秒。有效请求须在起点后
900 秒内取得，片段不得重叠，达不到数量就失败，不默默扩大窗口。
片段右边界按最后选中的 CSV 行号确定，时间尺度使用其时间戳加 1 微秒的排他边界，
因此相同时间戳的多条记录也可准确审计。

100 个逻辑 adapter 的 rank 按 ID 循环映射 16/64/128，共 34/33/33 个；
各 rank 内热度名次通过固定 catalog seed=2027 随机映射到具体 ID，所有场景共用。
同 rank 内热度为 `1/k`，k 是热度名次。先按最大余数法分配 rank 配额，
再分配 rank 内 adapter 配额，最后对全部标签做固定种子的随机排列。
默认标签 seed 为 2027/2028/2029，不根据任何路由性能选择种子。

| 场景 | Rank 请求权重 | 每 1440 请求的 16/64/128 数量 |
|---|---|---|
| `low_rank_hot` | 8:2:1，即 P(r) 正比 1/r | 1047 / 262 / 131 |
| `balanced` | 1:1:1 | 480 / 480 / 480 |
| `production_reference` | 71:467:351 | 115 / 756 / 569 |

第三项来自 [LoRAServe Figure 15](https://arxiv.org/html/2511.22880v1#S5.SS5)
已发表的 rank-16/64/128 请求百分比 7.1/46.7/35.1，再归一化；不是完整五档生产
trace 的复现。所有场景的组内热度相同，不延续旧 Azure Functions 的全局热度。
逻辑 adapter 独立，但底层只引用三份原生权重，未新增 100 份独立训练权重。

对每份已冻结的基础序列和标签，用整体时间缩放生成 6/8/10 RPS；投放窗口分别
为 240/180/144 秒。不同速率只改变 `req_time`，不重采样或重新分配标签。
同窗口/种子的不同场景只改变 adapter/rank，不改变时间和输入/输出长度。
保留的是**长度筛选后子序列**的相对时间结构，不宣称保留原始完整总体。

## Prompt 与回放

JSONL 保留原框架字段 `req_id/req_time/adapter_id/input_len/output_len`，并新增
`rank/prompt_recipe/source_timestamp/source_elapsed_us/source_csv_line/source_context_tokens`。
`rankflow_exact_a_v1` 配方：1 token 用空字符串（BOS），2 token 用 `a`，
其余用 ` a` 重复 `input_len-2` 次。所有实际出现长度都经本地 LLaMA-2 fast
tokenizer 逐一核对，要求编码后的总输入 token 数（含 BOS）恰好等于 `input_len`。
不在每行重复存储长字符串，配方和 tokenizer 文件哈希足以重建。

共享 `benchmarks/trace.py` 已支持该配方；缺少配方的旧 JSONL 仍使用旧的
`Hello ` 重复逻辑，未知配方会报错。旧 beta 套件和外部系统的独立客户端没有自动
迁移到新数据，不要只换文件路径便假定它们按新 prompt 语义回放。
后续新套件还须读取 manifest 的实际时长、catalog 映射并显式核对 rank；
原生权重模板的顺序必须为 16/64/128。各系统应关闭前缀缓存等内容相关优化。

## 重新生成

从仓库根目录以模块方式运行；程序不启动服务器、不使用 GPU、不复制原始 CSV
或权重。输出目录必须不存在，避免覆盖冻结数据。

```bash
conda activate slora
cd /home/hzheng/S-LoRA

CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.generate \
  --source-csv /home/hzheng/rankflow-import-20261104-oZYHYn/payload/datasets/azure_public/llm2024/AzureLLMInferenceTrace_conv_1week.csv \
  --tokenizer /disk14T_2/hzheng/models/llama2-7b-nousresearch \
  --adapter-root /disk14T_2/hzheng/models/llama2-adapters \
  --output benchmarks/workload_v2/outputs/azure_llama2_v2_release2
```

默认生成 3 片段 × 3 seed × 3 场景 × 3 RPS = **81 份 trace**。这不是 81 次
GPU 实验，也不意味着所有组合都必须跑；实验选择须提前声明。
建议先用 w00/seed2027 做开发试跑，将 w01/w02 留作独立评估实例。
改变窗口/种子是不同负载实例，不与同一 trace 的重复运行混为一谈。

## 审计

```bash
CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m benchmarks.workload_v2.audit \
  benchmarks/workload_v2/outputs/azure_llama2_v2_release1

CUDA_VISIBLE_DEVICES='' python -m pytest -q benchmarks/workload_v2/tests
```

审计默认保存 `audit_report.json`，失败时非零退出；此报告可更新，冻结数据本身
不改写。它核对全量原始 CSV SHA-256，重新对照所选行，确认没有跳过片段内本应
接受的请求；核对所有数据/统计文件哈希、精确 prompt 长度、模板权重/配置哈希、
标签种子和配额、所有速率的时间缩放，以及所有场景保持原请求长度。
若原始 CSV 搬到其他位置，可加 `--source-csv 新路径`，其哈希仍须一致。
不要在迁移目录清理时直接删除唯一的原始 CSV。

## 查看结果

完整 trace 的功能回放入口与检查范围见 [FUNCTIONAL_REPLAY.md](FUNCTIONAL_REPLAY.md)。
该入口使用严格 SSE 客户端，明确不是性能实验，也不自动关联实验数据库。

新版性能入口、CPU 验收及指标口径见
[PERFORMANCE_REPLAY.md](PERFORMANCE_REPLAY.md)。`--dry-run` 仅做 CPU 预检，
`--run` 管理独占 GPU 的 fresh-server 实验、配置回执、排空和结果保存。
完整运行器已完成 CPU 验收及多轮双 L40 真实 GPU 正式回放（详见
[HETERO_RANK_BURST.md](HETERO_RANK_BURST.md)）；不自动关联数据库。

```text
outputs/azure_llama2_v2_release1/
  dataset_manifest.json       来源、规则、哈希、tokenizer、权重、所有文件索引
  adapter_catalog.json        固定 ID/rank/模板/热度名次
  dataset_index.csv           81 份 trace 的一览表
  base_windows/              3 个不可变源片段
  traces/                    81 份可回放 JSONL
  statistics/                各 trace 的分布、间隔、复用距离统计
  audit_report.json          审计结论
```

`w00_seed2027_production_reference_6rps.jsonl` 是命名示例，不是按性能挑选的
最优实例。数据只有受控 rank/热度假设，没有真实租户相关性；长度过滤、重复构造
文本和三模板扩展的局限需随实验披露。研究归因须引用 Azure 数据的伴随论文
DynamoLLM（HPCA 2025），及 rank 场景所参考的 LoRAServe；原始权重许可不变。
