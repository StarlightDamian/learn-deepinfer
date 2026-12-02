[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T08 · Overlap consecutive inference steps

DeepInfer can launch the next forward pass while the CPU is still processing the previous result. It does so by keeping each launched step's metadata and sampling result alive and passing the tensors that the next step needs directly on the device.

## The mechanism

A synchronous step schedules a batch on the CPU, runs the model and sampler on the device, and then waits so the CPU can process the result. The device can sit idle while the CPU commits output and prepares the next batch.

With zero-overhead scheduling (ZOS), the CPU starts forward for step `N` before processing the sampled output of step `N−1`. The post-processor waits on the older step's completion event. When adjacent decode batches share requests, device-resident values such as the previous sampled and draft tokens let the newer forward proceed while the host is finishing the older step. The host and device still respect the dependencies between the two rounds.

## Follow the source

The sequence diagram shows submission order on the CPU. Forward and sampling work execute on the device.

```mermaid
sequenceDiagram
    participant C as CPU
    participant D as Device stream
    C->>C: scheduler.schedule(N)
    C->>D: launch execute_main_model(N)
    C->>C: _post_process_step(N-1)
    Note over C,D: Wait for sample_end_evt(N-1) while forward(N) can run
    C->>D: launch execute_sample(N)
    C->>C: pre_sampler_sync and retain WorkerStepState(N)
```

| Diagram step | Runtime behavior | Official source |
| --- | --- | --- |
| `LLMEngine.step` → `Worker.execute_model_step` | The engine schedules requests and hands off one step. The worker launches this step's forward pass, then starts post-processing the previous step. | [`deepinfer/engine/llm_engine.py:889–928`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L889-L928)<br>[`deepinfer/worker/worker.py:90–146`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L90-L146) |
| `_correct_seqlens_qk` | For overlapping requests in decode, remaps the batch and passes the previous device sampled IDs, draft IDs, and accepted-token counts into the current step. | [`deepinfer/worker/worker.py:199–264`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L199-L264) |
| `_post_process_step` and `execute_sample` | Reads the earlier result after its sampling event completes, then submits this round's sampling. With ZOS, the worker holds a `WorkerStepState` for the next round. With synchronous handling, it waits and post-processes this round in place. | [`deepinfer/worker/worker.py:267–293`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L267-L293)<br>[`deepinfer/worker/worker.py:148–197`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L148-L197) |
| `DeferredRelease.release` and `LLM._run_engine` | The engine releases pooled results at a subsequent `pre_sampler_sync` boundary. The offline caller clones returned outputs before that storage can be reused and flushes the final in-flight work after the queue empties. | [`deepinfer/engine/llm_engine.py:68–117`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L68-L117)<br>[`deepinfer/engine/llm_engine.py:853–861`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L853-L861)<br>[`deepinfer/entrypoints/llm.py:170–188`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/entrypoints/llm.py#L170-L188) |

## Trace it by hand

Let step `1` finish sampling at time `0`. Assume post-processing takes `3` units on the CPU, scheduling step `2` takes `2` units on the CPU, and the new forward takes `5` units on the device. Start CPU work at time `0` in both cases to isolate the overlap. Leave sampling step `2` outside the clock.

| Path | CPU intervals | Device interval for forward 2 | Forward 2 finishes |
| --- | --- | --- | ---: |
| Synchronous | Post 1 at `0–3`, schedule 2 at `3–5` | `5–10` | `10` |
| Overlap | Schedule 2 at `0–2`, post 1 at `2–5` | `2–7` | `7` |

The hand trace hides `3` units of CPU work under forward `2`. The result from step `1` is still handed back before the result from step `2`. If the scheduler has no work for step `3`, the offline loop drains step `2` explicitly. The timings are inputs to the illustration.

## Costs and trade-offs

Overlap helps when scheduling or post-processing would otherwise leave a gap on the device. The gain depends on the lengths of those CPU operations and the new forward. One more step's state can remain in flight, so the scheduler must account for outstanding writes, reserve space for overlapping work, and drain it when closing or cancelling a request. In-flight prefill counts toward scheduling length and buffer reservation before the host has committed it. [Upstream scheduling description](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L326-L336)

## Read the upstream check

`test_consecutive_chunks_and_first_decode` compares immediate and delayed prefill post-processing for a `40`-token prompt. It expects prefill `(q,k)` pairs `(16,16)`, `(16,32)` and `(8,40)`, then first decode `(3,43)` and a committed cache length of `40`. `test_last_prefill_output_is_collected_before_drain` uses an `8`-token prompt with a `1`-token output cap. It expects the generated token to be recorded and the next scheduler drain to report the request finished. [Scheduler overlap and drain checks](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/engine/test_prefill_zos.py#L54-L118)

[← T07 · Place attention and experts across ranks](../t07-parallelism/README.md) · [T09 · Draft and verify tokens →](../t09-speculative-decoding/README.md)
