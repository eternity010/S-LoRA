# FIX-04 / FIX-05：输出 Token 完整性修复

记录日期：2026-11-04。修复前代码基线：`6c84a5e`。

L40 单卡迁移验证发现：请求设置 `ignore_eos=True`、`max_new_tokens=16`，
但 `/generate` 返回 `count_output_tokens=15`。排查确认存在两处独立缺陷。
未通过降低生成长度或放宽客户端断言规避问题，未改变路由公式及参数。

## FIX-04：HTTP 单槽响应缓存覆盖未消费 Token

位置：`slora/server/httpserver/manager.py`。

旧实现为每个请求保存一个 `(text, metadata, finished, event)` 元组。
接收循环可能在 HTTP 消费协程恢复前收到多个 token，后来的元组覆盖前一个，
而 `asyncio.Event` 的多次唤醒不会累计。因而文本、metadata 和响应块数均可丢失，
不只是 `count_output_tokens` 的显示问题。

CPU 确定性复现：同一请求连续到达 16 个 token，旧实现只交付最后 1 个；
流式和非流式 API 均能复现。此问题独立存在，但不是本次固定少 1 的全部原因。

修复：

- 每个请求使用独立 FIFO `asyncio.Queue`，逐项保留文本、metadata 和完成标记。
- 在发送请求前登记队列；每次交付时复制 metadata，再补充 prompt token 数。
- 本地及后端 abort 移除登记并唤醒等待者；完成、取消及同步发送失败均清理队列。
- 忽略已清理请求的迟到响应，不影响其他请求的输出。
- 不改变实际生成长度，不通过重新分词文本补造 token 数。

新增 `test/test_http_token_delivery.py`，共 12 项 CPU 测试，覆盖同批及跨批突发、
多请求交错、空文本 token、abort、取消、发送失败、迟到响应及两种 API。

## FIX-05：普通请求未回传 Prefill 产生的首 Token

位置：`slora/server/router/gpu_worker.py` 的 `_process_requests()`。

修复 FIX-04 后，用户重启服务，结果仍为 15。已核对服务启动时间晚于 HTTP
修复时间，排除未重启的解释。此前将 HTTP 覆盖问题作为完整原因的判断不充分。

Worker 在 prefill 后将首 token 加入 `Req.output_ids`，但仅在请求此时已经完成时
将其加入响应列表。未完成请求从第一次 decode 的第二个 token 才开始回传；
ResponseMerger 又只转发每条响应的最后一个 token，无法补回被跳过的首 token。

CPU 模拟真实 Worker 调度和 ResponseMerger 转换，精确复现生成 16 个、交付
15 个，第一条响应的 `completion_tokens` 已为 2；单 token 请求原本不受此缺陷影响。

修复为所有 prefill 输出均加入响应列表，不再要求 `is_finished=True`。
保持完成标记、批次准入、prefill/decode 调度及路由行为不变。

新增 `test/test_prefill_token_delivery.py`，共 5 项 CPU 测试，覆盖输出长度
1、2、16、混合完成长度批次，以及第一条响应确为 prefill token。
核对完整 token 序列、累计计数和唯一终止标记，且转换到 detokenization 后
无遗漏或重复。既有混合 rank 测试同步检查每个请求的 prefill 和 decode 响应。

## 验证与适用范围

两项修复联合相关 CPU 回归：**402 passed、6 deselected**。
6 项仍为先前已确认的 ReqQueue 历史失败：4 项缺少有效推理模型却期望正常响应，
2 项使用未配置 rank 的 `base` adapter。本次没有增加排除项。
另有 14 条 Matplotlib/Pyparsing 弃用警告，不是测试失败。

用户在 L40 上重启完整单卡服务后，提供终端复验结果：

| 项目 | 设置或结果 |
|---|---|
| 环境 | Python 3.9、PyTorch 2.0.1+cu118、Triton 2.1.0 |
| GPU / Worker | 物理 GPU 2，单 Worker |
| 服务 | `127.0.0.1:38010`，4096-cell 内存池 |
| 路由 | adapter-aware、rwpt_active、w1=1.0、w2=0.4 |
| 请求 | rank-16 Alpaca、rank-64 Bactrian，各两次，顺序发送 |
| 生成参数 | `ignore_eos=True`、`max_new_tokens=16` |
| 结果 | 四次均返回 16 个 token，严格断言通过 |

GPU 复验依据用户提供的终端输出记录，未生成正式双卡套件的诊断 manifest。
它验证当前两种 rank 的单卡完整推理和重复请求路径，不验证回答质量，也不是
吞吐、TTFT 或性能收益实验。CHECK-01 双 Worker GPU 验证和 CHECK-02 缓存
目录同步修复仍未完成。

历史实验日志和 summary 保持不变。后续性能实验应注明是否包含 FIX-04/FIX-05，
不能把输出链路修复后的差异全部归因于路由策略，也不据此直接改写历史结果。
