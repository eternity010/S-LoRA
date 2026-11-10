# CHECK-02：缓存目录与驻留快照同步

记录日期：2026-11-09。实现基于 `e5f1439`，代码验收范围与 GPU 待验收项分列如下。

## 问题与修正

默认 DP 内存池已经通过 FIX-02 查询 `adapter_cells_by_dir`，但缓存上报另读
`adapter_cache`。加载只添加条目，内部淘汰、预加载和部分失败可能使两份目录
不一致。此前 5 项 CPU 审计见证记录了错误行为，本轮将它们转为正确性回归。

- 有效驻留查询返回后，在同一个同步代码段内发布 `resident_adapter_cells` 和
  派生的 `adapter_cache`。普通加载和显式淘汰不再另行修改默认路径的目录。
- 状态 getter 直接读取有效驻留快照的键，不能回退到过期的本地目录。
- 变更开始及查询失败时，快照为 `None`，上报空目录并设置
  `cache_state_valid=False`；这表示未知，不表示已确认 GPU 缓存为空。
- 部分加载失败、取消、预加载、显式淘汰和清空均沿用既有内存操作锁及
  `finally` 查询，成功取得的操作后快照决定最终目录。预加载追加立即上报。
- 无 LoRA 模式报告有效空集合；BMM、无内存池模式保留原目录维护路径，
  不声称这些后端获得了同等驻留快照保证。

复用现有内存查询，没有新增逐 token 或逐次状态上报的 RPC。
未修改路由公式、w1/w2、beta、准入预算、严格容量边界或底层淘汰选择策略。

## 未知状态的消费

`cache_state_valid` 已贯通 WorkerState、reporter、状态缓存、DP Manager 和
CHECK-01 的原始/合成快照。未知缓存不改变 `is_healthy`，也不阻止合法确认
水位推进或抹除未确认请求的负载贡献。

- 未知集合不参与缓存奖励和 Adapter-to-Worker 倒排索引。
- RR 与 Adapter-Aware 分别记录未知缓存观察，不计为命中或未命中。
- `cache_hit_rate = hits / (hits + misses)`；新增 `cache_unknowns` 和
  `cache_observations` 公开分母。实验间增量计算和统计重置同步处理这些字段。
- 只有相关健康 Worker 的目录均已知时，才能据全局缺失记录 cold start。
- DP 的副本管理初始化使用未上报状态；任何缓存目录未知时暂停主动复制，
  避免把未知当成不存在的副本或可用的空目标。没有启用复制或调整复制参数。
- 缺少新字段的旧消息保持原格式兼容，不能据此声称混用旧 Worker 也能修复
  其缓存误报。新验证须部署配套代码。

本项保证的是有效快照及其上报的内部一致性，不新增分布式缓存租约，不能
消除网络传输期间的正常观测滞后；缓存命中统计仍是 Router 观察，不是执行端
实际 cache hit 的独立计量。

## CPU 验证

专项共 35 项：

- `benchmarks/tests/test_routing_experiment/test_cache_residency_audit.py`：
  将旧风险见证转为驻留一致性断言，并覆盖无效/缺失快照、查询失败和恢复、
  加载中未知、取消、清空失败、预加载失败、显式淘汰、其他后端兼容及无额外 RPC。
- `test/test_cache_state_validity.py`：序列化/旧格式兼容、未知评分与索引、
  分母和统计重置、RR 观察、CHECK-01 待确认负载保留及未知缓存期间的合法确认、
  状态恢复和启动时的副本决策保护。

相关主回归为 **492 passed、8 deselected**。排除先前已确认的 6 项 ReqQueue
历史失败及 2 项仍期望旧热点阈值的 RoutingConfig 测试；没有新增历史失败排除。
新增语义所涉及的旧冷启动测试改为显式提供已知空快照，未通过排除来规避。

副本管理性质测试另有 **60 passed**；其中旧同步测试依赖当前事件循环，
单独在显式创建的 CPU 事件循环下执行，不修改生产逻辑或丢弃这些测试。
先前合并执行曾因该测试工具没有当前事件循环报错，不算作通过结果。

测试隐藏所有 GPU，并 mock Worker GPU 初始化和 CUDA 可用性；不加载模型。

## GPU 验证准备

Worker 生命周期诊断已记录缓存有效性、目录和驻留映射；Router 诊断记录
收到及合成后的有效性/目录，便于比较上报链路。旧诊断文件和 summary 不修改。

本轮未启动 GPU 实验。现有 `dp-gpu-fix-validation` 的通过仍不能替代 CHECK-02
专门验收：它不要求真实触发内部淘汰或逐项验证缓存集合。

现已实现独立的 `dp-cache-residency-validation`，具体命令及协议见
`benchmarks/CACHE_RESIDENCY_VALIDATION.md`。专用私有控制文件依次执行清空、
无保护预加载、普通加载及只读观察；等待 Router 应用匹配水位，再比较后端
驻留与 Worker/Router 集合。构造真实内部淘汰后，请求实际被淘汰对象，验证
未命中、重新加载、命中复用和最终清空。不修改淘汰策略，不重放超时命令，
探针不通过刷新元数据修补现场。普通服务默认不处理这些命令。

新增 42 项 CPU 协议测试；主回归现为 **534 passed、8 deselected**，旧排除
不变。模型配置只读检查和单 Worker dry-run 通过；仍没有 GPU 实验结果。
缺少真实淘汰/复用是 `incomplete`，不是通过；查询失败和取消等边界仍由
CPU 故障注入验证。

没有测量真实 trace 中旧误报的频率，也不预先承诺性能收益。缓存命中率减少
可能来自去除假命中；新旧性能对照需要相同硬件、版本与缓存初始协议。

## L40 单 Worker GPU 验收（2026-11-09）

用户已执行专门套件的 `l40_check02_cache_validation/run2`，GPU 0、原
LLaMA-7B、rank-16/64、4096-cell 池。诊断目录标识
`server_20261109_214712_361106`，16 份关键源码哈希与 `b1d6c77` 一致。

summary 与独立离线重分析均 passed，20 个排空快照的后端、Worker 目录及
Router 已应用目录比较通过，errors 和 missing_coverage 均为空。普通加载
确实淘汰 3 个 rank-64 并装入 rank-16，容量由 3840 降为 3136 cells，释放/
分配差额为 704 cells。请求实际被淘汰对象的第一次观察为 miss/bonus 0，重载后
第二次为 hit/bonus 1，2/2 请求各返回 16 tokens，最后三方均确认空缓存。

因此 CHECK-02 在此单 Worker 默认池化验证范围内完成验收。没有修改原始
证据或再次启动 GPU 服务器，仍不能推广为多 Worker 性能收益或所有后端正确。
performance_result=false，诊断吞吐/延迟不用于论文性能图。
