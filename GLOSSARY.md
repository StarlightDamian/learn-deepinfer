[Course](README.md) · [课程](README.zh.md)

# Glossary · 术语表

| English | 简体中文 | Meaning · 含义 |
| --- | --- | --- |
| Token | 词元（token） | An encoded fragment or model symbol. Its integer ID is what the runtime reads or produces. 文本片段或模型符号，运行时读写的是它的整数 ID。 |
| Logit | 未归一化分数（logit） | A score for a candidate token before normalization into a probability. 候选 token 转成概率之前的分数。 |
| Sequence | 序列 | A request's ordered token history and generation state. 一个请求有序的 token 历史和生成状态。 |
| Engine step | 引擎步 | One trip through the scheduler and worker path, which may also process an earlier result. 调度器与 worker 推进一步，途中也可能处理较早的结果。 |
| Prefill | 预填充（Prefill） | Compute model state for the input prompt. 处理输入提示词，建立模型状态。 |
| Decode | 解码（Decode） | Advance generation using cached state and newly committed tokens. 利用缓存状态和刚提交的 token 继续生成。 |
| KV cache | KV 缓存 | Stored attention state used to reuse past work. In this course the specific layout comes from each source path. 用于复用历史计算的注意力状态，具体布局以相应源码路径为准。 |
| Block table | 块表 | Maps a request's logical blocks to physical storage. 将请求的逻辑块映射到物理存储。 |
| Attention | 注意力 | Combines information from selected positions using weights derived from the query and keys. 用查询与键算出的权重汇集所选位置的信息。 |
| MLA | 多头潜在注意力 | Multi-head Latent Attention uses a compressed latent state. The course introduces it in the earlier DeepSeek model lineage. 用压缩的潜在状态存储历史，课程在 DeepSeek 早期模型演进中介绍。 |
| CED | 因果编码器–解码器 | Causal Encoder–Decoder divides work across encoder and decoder layers. 在编码层和解码层之间分配因果模型的工作。 |
| SWA | 滑动窗口注意力 | Sliding Window Attention reads a bounded set of recent positions. 读取最近的一段有界历史。 |
| MoE | 混合专家 | Mixture-of-Experts routes each token through a selected subset of expert networks. 把每个 token 路由给选中的一小部分专家网络。 |
| Rank | 进程编号（rank） | The index of a process in a distributed job or group. 分布式作业或通信组内的进程编号。 |
| DP / CP / EP | 数据并行 / 上下文并行 / 专家并行 | Divide work over inputs, sequence positions, or expert ownership, respectively. 分别按输入、序列位置或专家归属分工。 |
| EPLB | 专家并行负载均衡 | Assigns and replicates logical experts across physical ranks in response to load. 根据负载安排逻辑专家的物理位置与副本。 |
| ZOS | 零开销调度 | The upstream name for overlapping CPU scheduling and device execution across steps. 上游对跨步重叠 CPU 调度与设备执行的称呼。 |
| DSpark | DSpark | The speculative decoding path that drafts candidate tokens and supplies confidence for verification scheduling. 生成草稿候选并提供置信度供验证调度使用的推测解码路径。 |
| Accepted prefix | 接受前缀 | Consecutive verified draft tokens before the first rejected candidate. 首个被拒绝候选之前连续通过验证的草稿 token。 |
| Batch invariance | 批次不变性 | Holds a request's relevant model results stable across changes in batch composition under the documented conditions. 在文档条件下改变同批请求组成时，目标请求的相关模型结果保持一致。 |
| TTFT / TPOT | 首 token 延迟 / 每输出 token 用时 | Time to first token and time per output token after generation starts. 从请求开始到首 token 的时间，以及开始生成后的每输出 token 用时。 |
| Goodput | 达标吞吐 | Completed work per unit time that meets the specified quality and latency criteria. 单位时间内完成、且满足给定质量与延迟门槛的工作量。 |
