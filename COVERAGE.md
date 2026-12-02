[Course](README.md) · [课程](README.zh.md)

# Source coverage and progress · 源码覆盖与进度

This matrix tracks the 13 Ticks against the [pinned public source](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351). Each Tick links its diagram steps to file and line ranges. A verified row has a checked hand trace, matching English and Simplified Chinese editions, and a rendered diagram.

本表按固定的公开源码版本记录 13 个 Tick。每章把图中的步骤定位到文件和行号。手算结果、英中内容和图均核对后，该行标为已验证。

| Tick | Public source entry · 源码入口 | Evidence to read · 验证依据 | Status · 状态 |
| --- | --- | --- | --- |
| [T01](t01-generation-loop/README.md#follow-the-source) · [中文](t01-generation-loop/README.zh.md#沿源码走一遍) | `LLM.generate`, `LLMEngine.step`, `Worker.execute_model_step` | Token IDs, EOS and offline-example output assertions · 词元 ID、EOS 与离线示例的输出断言 | Verified · 已验证 |
| [T02](t02-prefill-decode/README.md#follow-the-source) · [中文](t02-prefill-decode/README.zh.md#沿源码走一遍) | `Scheduler::schedule`, `_schedule_prefill`, `_schedule_decode` | NORMAL phase vote, chunk admission and final prompt chunk · NORMAL 阶段投票、分块准入与最后一个提示词分块 | Verified · 已验证 |
| [T03](t03-cache-pages/README.md#follow-the-source) · [中文](t03-cache-pages/README.zh.md#沿源码走一遍) | `BlockAllocator`, `CacheEngine`, `store_kv_cache_ref` | Logical slot mapping, allocation and whole-buffer reference comparison · 槽位映射、块分配与整段缓冲区的差分检查 | Verified · 已验证 |
| [T04](t04-attention/README.md#follow-the-source) · [中文](t04-attention/README.zh.md#沿源码走一遍) | `MQA._topk_prefill`, `_topk_decode`, V4 attention | Causal positions, sparse candidates and attention inputs · 因果可见位置、稀疏候选与注意力输入 | Verified · 已验证 |
| [T05](t05-cross-layer-cache/README.md#follow-the-source) · [中文](t05-cross-layer-cache/README.zh.md#沿源码走一遍) | `SharedLayerTopology`, YoCo compact path, SWA state | Shared source layers and mask/compact at the same retained suffix · 共享源层与同一后缀下的 mask/compact 对照 | Verified · 已验证 |
| [T06](t06-moe/README.md#follow-the-source) · [中文](t06-moe/README.zh.md#沿源码走一遍) | V4 MoE gate and forward path, expert dispatch and combine | Weighted expert outputs and logical-to-physical routing · 加权专家输出与逻辑专家到物理专家的路由 | Verified · 已验证 |
| [T07](t07-parallelism/README.md#follow-the-source) · [中文](t07-parallelism/README.zh.md#沿源码走一遍) | `parallel_state`, MoE router, runtime EPLB policy | Group membership, rank traffic and expert replica assignments · 通信组成员、rank 间流量与专家副本 | Verified · 已验证 |
| [T08](t08-async-scheduling/README.md#follow-the-source) · [中文](t08-async-scheduling/README.zh.md#沿源码走一遍) | `Worker.execute_model_step`, `DeferredRelease` | Forward, post-processing and sampling order, including the final drain · 前向、后处理、采样顺序与最后一次收取 | Verified · 已验证 |
| [T09](t09-speculative-decoding/README.md#follow-the-source) · [中文](t09-speculative-decoding/README.zh.md#沿源码走一遍) | `DFlash`, `TargetSampling`, output commit | Accepted prefix, correction token and sequence update · 接受前缀、回退 token 与序列推进 | Verified · 已验证 |
| [T10](t10-verification-budget/README.md#follow-the-source) · [中文](t10-verification-budget/README.zh.md#沿源码走一遍) | `MTPVarlen`, device length allocator | Prefix survival probabilities, cost and per-request verification length · 前缀存活概率、成本与请求级验证长度 | Verified · 已验证 |
| [T11](t11-kernel-layout/README.md#follow-the-source) · [中文](t11-kernel-layout/README.zh.md#沿源码走一遍) | `store_kv_cache_ref`, optimized write kernel, `cache_common` | Reference comparison and scoped FP4/FP8 storage accounting · 参考算子对照与 FP4/FP8 缓存用量 | Verified · 已验证 |
| [T12](t12-determinism/README.md#follow-the-source) · [中文](t12-determinism/README.zh.md#沿源码走一遍) | Batch-invariance regression, per-sequence sampler | Forced-trajectory comparison and seed plus position reproducibility · 固定轨迹对照与按种子、位置的可复现采样 | Verified · 已验证 |
| [T13](t13-hardware-boundary/README.md#follow-the-source) · [中文](t13-hardware-boundary/README.zh.md#沿源码走一遍) | `platform.py`, backend ops, PD-split hooks | Device dispatch and the boundary of the public offline runtime · 设备派发与公开离线运行时的范围 | Verified · 已验证 |

## Release review · 发布审查

- [x] Audit the research inputs and freeze the upstream source. 核对已有研究及演示，确定上游源码基线。
- [x] Walk the curriculum in order and check source ranges, hand traces and diagrams. 沿课程顺序核对源码锚点、手算与图。
- [x] Check language navigation, terminology and technical parity. 检查语言切换、术语和技术结论的一致性。
- [x] Review the local publication files for attribution and sensitive information. 审查本地拟公开文件的署名、许可与敏感信息。
