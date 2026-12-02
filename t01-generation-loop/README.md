[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T01 · The generation loop

A language model generates one token by assigning scores to possible next tokens. A sampler chooses a token, and that choice becomes part of the history used for the next decision. DeepInfer turns this dependency into an engine loop that accepts requests, runs the model in steps, and collects their outputs.

## The mechanism

A **prompt** is the input text or its token IDs. A **logit** is a score for a possible next token. A **sequence** tracks the tokens and the request's generation state. For a single prompt, the model can score the first output token after it processes the prompt. It needs the chosen token as input to the next ordinary decode step.

The entry point and the engine loop have separate jobs. `LLM.generate` accepts a batch of prompts and sampling settings. `LLMEngine.step` asks the scheduler what work fits now and dispatches that work to the workers. Sampling and output collection complete the path from scores to tokens.

## Follow the source

```mermaid
flowchart TD
  Example["offline_inference.main"] --> Generate["LLM.generate"]
  Generate --> Add["LLM._add_request"]
  Add --> Queue["LLMEngine.add_request"]
  Queue --> Loop["LLM._run_engine"]
  Loop -->|work remains| Step["LLMEngine.step"]
  Step --> Schedule["Scheduler.schedule"]
  Schedule --> Worker["Worker.execute_model_step"]
  Worker --> Model["ModelRunner forward and sampling"]
  Model -->|available results| Loop
  Loop -->|no unfinished requests| Flush["flush_inflight_reqs"]
  Flush --> Output["Collect outputs by request ID"]
```

The diagram shows one request's control path. A worker can return output from an earlier step. Once the scheduler has no unfinished requests, the wrapper makes a final call to collect work still in flight.

| Diagram step | Runtime behavior | Official source |
| --- | --- | --- |
| Example | `offline_inference.main` builds an `LLM`, prepares examples and calls `generate`. | [`examples/offline_inference.py:32–100`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L32-L100) |
| Generate and add | `LLM.generate` calls `_add_request` for each prompt. `_add_request` assigns an ID, tokenizes text when needed, and passes the request to `LLMEngine.add_request`. | [`deepinfer/entrypoints/llm.py:90–168`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/entrypoints/llm.py#L90-L168) |
| Loop and flush | `LLM._run_engine` chooses `step` or `flush_inflight_reqs`, clones pooled outputs, groups them by ID, and returns them in request order. | [`deepinfer/entrypoints/llm.py:170–197`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/entrypoints/llm.py#L170-L197)<br>[`deepinfer/engine/llm_engine.py:996–1001`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L996-L1001) |
| Step and schedule | `LLMEngine.step` calls `scheduler.schedule`, then hands sequence metadata and a scheduling decision to `_execute_model_async_step`. | [`deepinfer/engine/llm_engine.py:889–932`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L889-L932)<br>[`deepinfer/engine/llm_engine.py:966–994`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L966-L994) |
| Worker and model | `Worker.execute_model_step` coordinates the forward pass, completed results, and sampling. `ModelRunner.execute_main_model` prepares device inputs and invokes the model. `execute_sample` runs sampling. | [`deepinfer/worker/worker.py:90–168`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L90-L168)<br>[`deepinfer/worker/model_runner.py:318–378`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L318-L378) |

## Trace it by hand

Take one prompt with token IDs `[0, 1]`, a vocabulary of IDs `[0, 1, 2, 3]`, and EOS set to `3`. Assume one prompt chunk and greedy sampling, which selects the highest logit. The following scores are teaching inputs.

| Step | Logits in token-ID order | Expected decision |
| --- | --- | --- |
| Prefill | `[-1, 1, 4, 0]` | Choose `2`. The sequence becomes `[0, 1, 2]`. |
| Decode | `[2, 1, -3, 5]` | Choose `3`. The sequence becomes `[0, 1, 2, 3]` and reaches EOS. |

The decisions are `2` followed by EOS. The next decode position uses the token `2` chosen after prefill. The runtime's output collection can group these results under the same request ID.

## Costs and trade-offs

Keeping model execution and request bookkeeping separate lets the scheduler change the batch while the caller still uses `generate`. It also gives the runtime responsibility for sequence state, queued work, and the lifetime of pooled outputs. The wrapper clones each output it retains.

The first generated token waits for prompt processing. Subsequent token decisions depend on the sequence so far. Batching can improve device utilization, while the number of available sequences, their lengths, and work per step influence latency. Start counting first-token latency and per-token generation time separately.

## Read the upstream check

Open the official offline example at `print_output` and the subsequent `llm.generate` call. The example passes its prepared prompts and matching sampling settings, asserts one result per prompt, then checks for at least one output token and finite generated-token log probabilities. Its long-context branch also asserts the expected input and output lengths. These assertions give you the inputs and results to look for along the call chain. [Example output assertions](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L60-L100)

[Course](../README.md) · [T02 · Prefill and decode →](../t02-prefill-decode/README.md)
