[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T13 · Hardware backends and the service boundary

DeepInfer keeps one offline request loop and changes the kernels and collectives beneath it for different accelerators. An online service adds another layer that decides which workers run a request and where its reusable state lives.

## The mechanism

Return to the loop from [T01](../t01-generation-loop/README.md). The scheduler converts requests into prefill and decode work. Workers run the model and sampler and return token outputs. This contract spans both hardware backends. Attention, cache writes and collectives use device-specific implementations underneath it. [Offline entry](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L32-L54) · [Engine dispatch](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L981-L994)

This release lists Linux, GCC `13.0` or later, and Python `3.12` for both paths. Its accelerator and toolkit requirements are specific to the pinned release. [Supported devices](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L36) · [Build prerequisites](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L54-L73)

| Accelerator | Toolkit | TileLang operator package | Distributed backend |
| --- | --- | --- | --- |
| NVIDIA SM100 GPU | CUDA ≥ 13.2 | `cuda` | NCCL |
| Huawei Ascend 950 NPU on an aarch64 host | CANN 9.3 | `asc` | HCCL |

The release provides device-local cache allocation and some engine functionality for stage separation. The complete service architecture calls for an external KV cache system, coordination across vision encoder, prefill and decode stages, and load balancing across prefill and decode data-parallel replicas. The service balancers place whole requests, while expert-parallel load balancing from [T07](../t07-parallelism/README.md) places expert work within the model execution topology. [Release boundary](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L44) · [Deployment architecture](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L19-L43)

## Follow the source

Read the solid arrows from the offline example to output. The two hardware branches supply the matching kernels and collectives to the worker. The dotted branch marks engine hooks for integrating a service. [Platform selection](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L278-L283) · [Engine extension points](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L829-L868)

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

| Diagram step | What DeepInfer does | Official source |
| --- | --- | --- |
| `examples/offline_inference.py` → `LLM.generate` | Create the engine with the requested parallel topology. Pass prompts, sample parameters and multimodal data to the offline interface. | [`examples/offline_inference.py:22–54`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L22-L54)<br>[`examples/offline_inference.py:92–106`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L92-L106) |
| `LLMEngine.step` → `execute_model_step` → `RequestOutput` | Take a scheduler decision, pass the selected metadata to the workers, and return per-request outputs. The offline loop can also collect work still in flight. | [`deepinfer/engine/llm_engine.py:889–932`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L889-L932)<br>[`deepinfer/engine/llm_engine.py:981–1001`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L981-L1001) |
| `get_platform` → `PlatformGPU` / `PlatformNPU` | Resolve `PLATFORM` lazily after device visibility is set. The platform factory selects Ascend when discovered and otherwise selects the GPU implementation. These classes specify operator packages and distributed backends. | [`deepinfer/__init__.py:57–68`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/__init__.py#L57-L68)<br>[`deepinfer/platform.py:278–283`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L278-L283)<br>[`deepinfer/platform.py:59–104`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L59-L104) |
| TileLang operators and collectives | Import the selected platform's `_tl` kernel factories and use the selected communication backend when creating process groups. | [`deepinfer/model_executor/layers/tilelang_ops/ops.py:13–25`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/ops.py#L13-L25)<br>[`deepinfer/model_executor/parallel_utils/parallel_state.py:133–156`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/parallel_state.py#L133-L156) |
| PD and KV save hooks | Engine initialization calls `init_pd_split` for non-NORMAL engines. The base engine calls KV save hooks at synchronization and postprocessing points. Their base definitions are extension points for a service implementation. | [`deepinfer/engine/llm_engine.py:476–481`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L476-L481)<br>[`deepinfer/engine/llm_engine.py:829–868`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L829-L868)<br>[`deepinfer/engine/llm_engine.py:1003–1011`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L1003-L1011) |

## Trace it by hand

Start with the two parallel configurations used by the upstream short offline regression. Its launcher derives `DP = max(EP // CP, 1)` when DP is omitted, computes `world_size = DP × CP`, and checks `world_size % EP == 0`. The world size counts execution ranks. [Regression topology](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_offline_inference.py#L19-L24) · [Launcher arithmetic](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L22-L27)

| Platform | EP | CP | Expected DP | Expected world size | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA | 4 | 2 | 2 | 4 | `4 % 4 = 0` |
| Ascend | 16 | 8 | 2 | 16 | `16 % 16 = 0` |

Both configurations pass the launcher's group divisibility check. Each has two attention replicas, with each replica processing its own requests and sharing context work across its CP ranks. These counts describe the official regression topology. In a deployment with separate pools, a layer above these ranks must select a prefill destination, coordinate the state handoff and select a decode destination. [Stage and storage architecture](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L23-L43)

## Costs and trade-offs

A shared request loop lets hardware-specific optimizations preserve the same scheduling contract. The engineering cost appears in separate kernel implementations, memory layout choices, communication libraries and regression baselines. For instance, the GPU backend registers host buffers through CUDA, while the Ascend backend registers pinned host memory through ACL and configures device visibility before the platform initializes. [CUDA host registration](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L59-L85) · [Ascend platform setup](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L88-L115) · [ACL host registration](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L240-L252)

Separate prefill and decode pools let an operator size each stage for its own workload. Transporting cache state between pools adds traffic and makes request routing and cache locality part of the latency budget. When assessing a reported gain, track request length and batching, the communication domain, and whether cache reuse was available. [Deployment goals and scope](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L7-L21) · [Stage design](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L23-L55)

## Read the upstream check

`test_offline_inference` launches the offline example with the short text and vision-language inputs, the platform's topology, and fixed runtime settings for batch invariance, speculative length and scheduling. It also enables structured-output checks. The example requires generated tokens and finite token log probabilities. It reports `decode_ppl = exp(-mean(token_logprobs))`. The test checks the local DP-rank set, expects `5` samples on rank `0` and `10` on rank `1`, and compares each reported value exactly against the baseline for that platform and workload. [Test setup](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_offline_inference.py#L108-L138) · [Output checks](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L68-L83) · [Rank and baseline assertions](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_offline_inference.py#L146-L180)

Read [T01](../t01-generation-loop/README.md) again and follow one request all the way through. Prefill and paged state make history available to attention. Experts and parallel groups distribute the work. The scheduler overlaps steps and budgets verification. Device kernels write and read the data, and sampling turns the final scores into returned tokens.

[← T12 · Deterministic inference](../t12-determinism/README.md) · [Course overview →](../README.md)
