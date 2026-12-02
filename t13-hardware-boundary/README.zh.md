[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T13 · 硬件后端与服务边界

DeepInfer 使用同一个离线请求循环，在底层按加速器切换算子和集合通信。线上服务还需要上一层系统决定请求交给哪些工作进程，以及可复用状态存放在哪里。

## 核心机制

回到 [T01](../t01-generation-loop/README.zh.md) 的循环。调度器把请求转为 prefill 与 decode 任务，工作进程执行模型和采样并返回 token。两个硬件后端共用这套执行约定，底层的注意力、缓存写入和集合通信使用各自的设备实现。 [离线入口](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L32-L54) · [引擎分发](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L981-L994)

这一版的两条路径都要求 Linux、GCC `13.0` 或更高版本，以及 Python `3.12`。加速器与工具链要求以本课程固定的官方版本为准。 [支持设备](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L36) · [构建前提](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L54-L73)

| 加速器 | 工具链 | TileLang 算子包 | 分布式后端 |
| --- | --- | --- | --- |
| NVIDIA SM100 GPU | CUDA ≥ 13.2 | `cuda` | NCCL |
| aarch64 主机上的华为 Ascend 950 NPU | CANN 9.3 | `asc` | HCCL |

公开版本包含设备内缓存分配和部分阶段分离所需的引擎能力。完整的线上服务还需要外部 KV 缓存系统、视觉编码器／prefill／decode 三阶段协调，以及 prefill 和 decode 的数据并行副本间负载均衡。服务层负载均衡器分派整个请求，[T07](../t07-parallelism/README.zh.md) 的专家并行负载均衡则在模型执行拓扑内分配专家工作。 [发布边界](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L44) · [部署架构](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L19-L43)

## 沿源码走一遍

沿实线从离线示例读到输出。两条硬件分支给工作进程提供各自的算子和集合通信实现，虚线指向供服务集成使用的引擎钩子。 [平台选择](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L278-L283) · [引擎扩展点](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L829-L868)

```mermaid
flowchart TD
    X["examples/offline_inference.py"] --> G["LLM.generate"]
    G --> E["LLMEngine.step"]
    E --> W["execute_model_step"]
    W --> O["RequestOutput"]
    P["get_platform"] --> C["PlatformGPU"]
    P --> N["PlatformNPU"]
    C --> CK["TileLang cuda and NCCL"]
    N --> NK["TileLang asc and HCCL"]
    CK --> W
    NK --> W
    E -.-> H["PD and KV save hooks"]
```

| 图中步骤 | DeepInfer 的实际行为 | 官方源码 |
| --- | --- | --- |
| `examples/offline_inference.py` → `LLM.generate` | 按指定的并行拓扑创建引擎，将提示、采样参数和多模态数据传入离线接口。 | [`examples/offline_inference.py:22–54`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L22-L54)<br>[`examples/offline_inference.py:92–106`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L92-L106) |
| `LLMEngine.step` → `execute_model_step` → `RequestOutput` | 获得调度结果，把选中的元数据传给工作进程并返回各请求的输出。离线循环还可以收集仍在执行的请求。 | [`deepinfer/engine/llm_engine.py:889–932`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L889-L932)<br>[`deepinfer/engine/llm_engine.py:981–1001`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L981-L1001) |
| `get_platform` → `PlatformGPU` / `PlatformNPU` | 在配置好可见设备后延迟解析 `PLATFORM`。工厂函数探测到 Ascend 时选择 Ascend 实现，其他情况选择 GPU 实现。两个平台类指定各自的算子包和分布式后端。 | [`deepinfer/__init__.py:57–68`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/__init__.py#L57-L68)<br>[`deepinfer/platform.py:278–283`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L278-L283)<br>[`deepinfer/platform.py:59–104`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L59-L104) |
| TileLang 算子与集合通信 | 载入所选平台的 `_tl` 算子工厂，建立进程组时使用该平台的通信后端。 | [`deepinfer/model_executor/layers/tilelang_ops/ops.py:13–25`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/ops.py#L13-L25)<br>[`deepinfer/model_executor/parallel_utils/parallel_state.py:133–156`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/parallel_state.py#L133-L156) |
| PD 与 KV 保存钩子 | 初始化非 NORMAL 引擎时调用 `init_pd_split`。基类在同步和后处理阶段调用 KV 保存钩子，其基类定义提供服务实现的扩展点。 | [`deepinfer/engine/llm_engine.py:476–481`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L476-L481)<br>[`deepinfer/engine/llm_engine.py:829–868`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L829-L868)<br>[`deepinfer/engine/llm_engine.py:1003–1011`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L1003-L1011) |

## 手算一遍

从官方短离线回归使用的两组并行设置开始。启动器在省略 DP 时计算 `DP = max(EP // CP, 1)`，随后计算 `world_size = DP × CP`，并检查 `world_size % EP == 0`。`world_size` 表示参与执行的 rank 数。 [回归拓扑](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_offline_inference.py#L19-L24) · [启动器计算](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L22-L27)

| 平台 | EP | CP | 预期 DP | 预期 world size | 余数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 4 | 2 | 2 | 4 | `4 % 4 = 0` |
| Ascend | 16 | 8 | 2 | 16 | `16 % 16 = 0` |

两组都满足启动器的整除要求。它们各有两份注意力数据并行副本。每份处理各自的请求，由本副本的 CP rank 分担上下文。这些数字来自官方回归拓扑。线上如果采用独立的资源池，还要在这些 rank 之上选择 prefill 目的地、协调状态交接并选择 decode 目的地。 [阶段与存储架构](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L23-L43)

## 收益与代价

统一的请求循环使设备优化可以沿用同一套调度约定。工程成本体现在不同的算子实现、内存布局、通信库和回归基线上。例如，GPU 后端通过 CUDA 注册主机缓冲区，Ascend 后端则通过 ACL 注册页锁定主机内存，并在平台初始化前配置设备可见性。 [CUDA 主机内存注册](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L59-L85) · [Ascend 平台设置](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L88-L115) · [ACL 主机内存注册](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L240-L252)

Prefill 和 decode 使用独立资源池时，可以根据各阶段的负载分配设备。池间传递缓存状态会增加通信，请求路由和缓存位置也会影响延迟。解读性能数字时，核对请求长度、批量、通信域和可用的缓存复用条件。 [部署目标和范围](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L7-L21) · [阶段设计](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L23-L55)

## 对照官方验证

`test_offline_inference` 使用短文本和视觉语言输入启动离线示例，选择本平台的并行拓扑，并固定批次不变性、推测长度和调度等运行参数。测试也启用结构化输出检查。示例要求生成出 token 且各 token 的对数概率为有限值，再报告 `decode_ppl = exp(-mean(token_logprobs))`。测试核对本地 DP rank 集合，预期 rank `0` 有 `5` 个样本，rank `1` 有 `10` 个样本，并把每个报告值与对应平台和负载的基线逐项精确比较。 [测试设置](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_offline_inference.py#L108-L138) · [输出检查](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L68-L83) · [Rank 与基线断言](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_offline_inference.py#L146-L180)

回到 [T01](../t01-generation-loop/README.zh.md)，把一个请求从头追到尾。Prefill 和分页状态让注意力能够读取历史。专家和并行组分担计算。调度器重叠执行步并分配验证预算。设备算子负责读写数据，采样把最终分数变成返回给调用方的 token。

[← T12 · 确定性推理](../t12-determinism/README.zh.md) · [课程总览 →](../README.zh.md)
