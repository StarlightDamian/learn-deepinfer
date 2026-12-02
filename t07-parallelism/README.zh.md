[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T07 · 在 rank 之间分配注意力与专家

DeepInfer 为不同工作划分不同设备组。数据并行把请求分给注意力副本，上下文并行让多台设备共同处理长输入的 prefill，专家并行把 token 送到持有所选专家的设备。专家并行负载均衡通过调整专家的物理放置来分担热点。

## 核心机制

*rank* 是分布式运行时中的进程编号。进程组规定哪些 rank 可以共同调用一个集合通信操作。

- **注意力 DP** 给每个副本单独的请求数据。启用 CP 后，一个注意力副本对应一个 CP 组，该副本使用自己的请求元数据和缓存。
- **均衡 CP** 在一个副本内切分输入的 prefill 工作。DeepInfer 的 V4 完整上下文元数据给每个 CP rank 两段镜像区间，并使区间边界对齐完整的压缩组。因果输入中越靠后的位置要读取越长的历史，配对前后两段可以把这部分工作分散开。注意力层在 prefill 路径打开 CP 会话，可以在组内交换 KV 数据。
- **MoE EP** 把专家放到组内不同 rank。每个参与的 rank 都可以把路由后的 token 行发给持有目标专家的同组 rank，并在合并时收回贡献。
- **EPLB** 可以给频繁命中的逻辑专家设置多个物理副本。放置策略依据历史 token 行数、副本数量和每个 rank 的容量决定专家权重放在哪里。

## 沿源码走一遍

进程组构造函数的出边标出创建的通信组。前向计算时，注意力和 MoE 分别使用相应的组。

```mermaid
flowchart TD
    A["create_process_groups"] --> D["DP group"]
    A --> C["CP group"]
    A --> E["EP group"]
    D --> F["Attention replicas"]
    C --> G["Prefill CP session"]
    G --> F
    E --> H["MoE dispatch and combine"]
    I["schedule_experts"] --> J["Expert placement maps"]
    J --> K["gate_forward"]
    K --> H
```

| 图中步骤 | 运行时行为 | 官方源码 |
| --- | --- | --- |
| `create_process_groups` | 将不同副本中 CP 位置相同的 rank 组成 DP 组，将同一注意力副本内的 rank 组成 CP 组，再按连续编号创建 EP 组。EP 覆盖所有 rank 时复用 `world`。 | [`deepinfer/model_executor/parallel_utils/parallel_state.py:133–186`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/parallel_state.py#L133-L186) |
| Prefill CP | 计算每个 rank 的镜像输入长度，再在 prefill 注意力路径准备 CP 数据交换。 | [`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:493–535`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L493-L535)<br>[`deepinfer/model_executor/models/v4_modules/attn.py:813–853`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L813-L853) |
| `schedule_experts` | 分配物理副本，按需要在 rank 之间重新放置，返回双向映射和每个逻辑专家的副本数。 | [`deepinfer/model_executor/eplb/policy.py:55–94`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py#L55-L94) |
| `gate_forward` → 分发与合并 | 通过反向映射路由到物理专家。分发与合并通过 EP 缓冲区交换激活和结果。 | [`deepinfer/model_executor/models/v4_modules/mlp.py:365–403`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L365-L403)<br>[`deepinfer/model_executor/models/v4_modules/mlp.py:463–512`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L463-L512) |

## 手算一遍

取四个 rank，设置 `DP = 2`、`CP = 2`、`EP = 4`。将它们排成两个注意力副本，每个副本有两个 CP 位置。

| 注意力副本 | CP 位置 0 | CP 位置 1 |
| --- | ---: | ---: |
| 0 | 0 | 1 |
| 1 | 2 | 3 |

构造函数得到 DP 组 `{0, 2}` 和 `{1, 3}`，CP 组 `{0, 1}` 和 `{2, 3}`，以及一个 EP 组 `{0, 1, 2, 3}`。一个副本可以用 rank `0` 和 `1` 切分同一输入。rank `1` 上的 token 行仍可经 EP 发给 rank `3` 的专家，因为两者属于同一个 EP 组。

另取两个 rank 来手算放置问题。逻辑专家 `E0`、`E1`、`E2` 分别收到 `12`、`4`、`4` 行。如果 rank `0` 持有 `E0` 和 `E1`，rank `1` 持有两个 `E2` 副本，则两者的负载是 `16` 和 `4`。重新分配冗余副本，让每个 rank 持有一份 `E0` 和一份其他专家。若 `E0` 的流量平均分摊，负载变为 **`10` 和 `10`**，前后都占用四个槽位。示例展示了均匀路由时负载感知放置能带来的效果。

## 收益与代价

扩大 EP 可以减少单设备持有的专家权重，并汇聚组内更多 token 行。分发流量、最慢 rank 的同步等待和互连条件都会影响收益。冗余专家副本占用内存，迁移权重占用带宽。CP 可以缩短长输入的 prefill，但会增加组内通信和填充，重新放置 token 也会改变 MoE 负载。DeepSeek 的部署问答记录了一种线上配置，在超节点内使用注意力 DP 和宽 decode EP。公开引擎也支持适合其他负载的均衡 CP。 [部署权衡](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L45-L69)

## 对照官方验证

`test_schedule_experts_structure` 输入按 step、MoE 层和逻辑专家索引的 token 计数张量。测试检查每个物理槽位都出现在所属专家的反向映射里、副本数与有效槽位数相符、所有副本数之和等于物理容量。这些断言核对布局的一致性。上面手算的负载依赖明确给定的流量分摊。 [EPLB 结构测试](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_eplb_policy.py#L13-L50)

[← T06 · 把 token 路由到专家](../t06-moe/README.zh.md) · [T08 · 让相邻两轮推理重叠执行 →](../t08-async-scheduling/README.zh.md)
