[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T06 · 把 token 路由到专家

混合专家（MoE）层让每个 token 只使用大型前馈网络中的一小部分。DeepInfer 将这个过程拆成四步。选择专家，分发 token 行，执行选中的专家，再按 token 原有顺序合并专家的贡献。

## 核心机制

普通前馈层用同一套权重处理所有 token 行。MoE 层有一组称为*专家*的前馈网络。学习得到的路由器会为每个 token 和每个路由专家打分。Top-k 选择为每个 token 选出固定数量的专家，选中的权重决定各个专家贡献多少。如果模型配置了共享专家，它也会处理这个 token，并贡献单独的一项。

路由器先得到逻辑专家编号，用它标识训练得到的权重。分发需要知道哪个物理专家实例能执行这些权重。DeepInfer 把物理放置映射传给门控，因此同一个逻辑专家可以有多个物理副本，各副本执行相同的函数。T07 会继续追踪这张表。

## 沿源码走一遍

图中实线对应 `DeepseekMoE.forward` 显式分发、计算与合并的分支，虚线对应融合分支。

```mermaid
flowchart TD
    A["DeepseekMoE.forward"] --> B["gate_forward"]
    A --> E["shared_forward"]
    B --> C["dispatch"]
    C --> D["routed_experts_forward"]
    D --> F["combine"]
    E --> F
    A -.-> G["mega_moe_forward"]
    F --> H["MoE output"]
    G --> H
```

| 图中步骤 | 运行时行为 | 官方源码 |
| --- | --- | --- |
| `gate_forward` | 接收 BF16 隐藏状态，调用 `bf16_mega_gate`，传入 top-k 配置、分数修正、有效 token 掩码和逻辑到物理映射。 | [`deepinfer/model_executor/models/v4_modules/mlp.py:365–403`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L365-L403) |
| `dispatch` | 将 token 行和选中的权重发给对应的物理专家。返回的句柄记录布局，包括每位专家收到的行数的前缀和。 | [`deepinfer/model_executor/models/v4_modules/mlp.py:463–491`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L463-L491) |
| `routed_experts_forward` | 分组执行门控和上投影，把路由权重传给 SwiGLU 与类型转换算子，再分组执行下投影。 | [`deepinfer/model_executor/models/v4_modules/mlp.py:408–461`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L408-L461) |
| `shared_forward` → `combine` | 计算可选的共享专家输出，把它作为加项传给合并操作，由后者将路由专家输出还原到 token 顺序。 | [`deepinfer/model_executor/models/v4_modules/mlp.py:494–526`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L494-L526) |
| `DeepseekMoE.forward` | 配置启用后走 `mega_moe_forward` 融合分支。显式分支在需要结果的位置等待分发和合并完成。 | [`deepinfer/model_executor/models/v4_modules/mlp.py:571–623`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L571-L623) |

## 手算一遍

取一个 token 和三个路由专家 `E0`、`E1`、`E2`，设 `k = 2`。门控已选出 `E0` 和 `E2`，权重分别为 `3/4` 和 `1/4`。在这个标量示例里，两位专家未经加权的输出分别为 `4` 和 `8`，共享专家输出 `1`。

这个 token 在路由路径上产生两行，贡献分别为 `(3/4) × 4 = 3` 和 `(1/4) × 8 = 2`。合并时将它们放回原 token 位置，再加入共享专家的贡献，得到 **`3 + 2 + 1 = 6`**。`E1` 未收到该 token 的数据。标量代替向量来展示求和过程，源码在专家内部的下投影之前应用路由权重。

## 收益与代价

稀疏激活减少每个 token 所需的专家计算。引擎仍需把全量专家权重分布在设备上。收益取决于批量、路由是否均衡和专家放置。只收到少量行的专家可能无法充分利用矩阵计算单元，热门专家所在的设备可能拖慢整个通信组。分发和合并还需要搬运数据并协调设备。融合路径实现同一计算流程，但有自己的通信和硬件要求。

## 对照官方验证

沿表格打开 `routed_experts_forward` 和 `combine`。核对路由权重进入 SwiGLU 转换，向下投影读取转换后的行，合并调用则把共享专家结果作为偏置传入。这三处解释了手算中的加权和与共享项。

阅读 `test_profile_scope_does_not_change_another_model` 和 `test_profile_scope_resets_after_failure`。测试构建轻量模型实例，注入 `1.8` 的模拟不均衡比率，检查不同实例之间互不影响，并断言即使出现异常，当前实例的比率也会恢复到 `0.0`。门控把这个调优输入放在单独分支，沿上面的常规分支即可追踪学习得到的路由。 [调优作用域测试](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/unit/test_moe_profile_scope.py#L12-L37)

[← T05 · 跨层缓存](../t05-cross-layer-cache/README.zh.md) · [T07 · 在 rank 之间分配注意力与专家 →](../t07-parallelism/README.zh.md)
