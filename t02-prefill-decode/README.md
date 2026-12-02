English · [简体中文](README.zh.md) · [Course](../README.md)

# T02 · Prefill and decode

Prefill builds the state for a known prompt. Its last chunk supplies the first generated token. Decode then feeds generated tokens back into the model one step at a time.

## The mechanism

A prompt arrives as a complete list of token IDs. The model can evaluate many of those positions together because their inputs are already known. Causal attention still limits each query to its current position and earlier positions. With chunked prefill, each chunk adds rows to the same request's cache.

Decode starts from the token picked at the end of prefill. With speculation disabled, a decode step evaluates one fresh position for each scheduled sequence. `seqlen_q` counts this step's query rows. `seqlen_k` measures how far the key history extends, including the current rows and any previous rows already accounted for by scheduling. Individual attention layers can read a subset of that history.

## Follow the source

```mermaid
flowchart TD
    A["Scheduler::schedule"] --> B{"EngineType.NORMAL"}
    B -->|"prefill"| C["Scheduler::_schedule_prefill"]
    B -->|"decode"| D["Scheduler::_schedule_decode"]
    C --> E["SequenceMetadata: seqlen_q, seqlen_k"]
    D --> E
    E --> F["ModelRunner.execute_main_model"]
    F --> G["ModelRunner.execute_sample"]
    G --> H["Scheduler.process_outputs"]
```

In NORMAL mode, the DP group agrees on one phase per step. The prefill path applies the chunk budget and the decode path selects running requests. Both paths describe their work with the same metadata.

| Step | Symbol and behavior | Pinned source |
| --- | --- | --- |
| Choose a phase | `Scheduler::_schedule` polls the DP group at its prefill opportunities. If the group schedules no prompt work, the step falls back to decode. | [`csrc/engine/scheduler.hpp:320–385`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L320-L385) |
| Pick query rows | `Scheduler::_schedule_prefill` caps and aligns a prompt chunk. `Scheduler::_schedule_decode` admits running sequences and reserves slots. `Scheduler::schedule` builds `seqlen_q` and `seqlen_k`. | [`csrc/engine/scheduler.hpp:396–403`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L396-L403)<br>[`csrc/engine/scheduler.hpp:503–567`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L503-L567)<br>[`csrc/engine/scheduler.hpp:603–615`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L603-L615)<br>[`csrc/engine/scheduler.hpp:666–707`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L666-L707)<br>[`csrc/engine/scheduler.hpp:741–759`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L741-L759) |
| Run the batch | `ModelRunner.execute_main_model` sends the prepared inputs to the model. `execute_sample` passes the output to the sampler. | [`deepinfer/worker/model_runner.py:318–379`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L318-L379) |
| Move from prompt to generation | `prepare_sampler_inputs` selects the last output row of each prompt chunk. Intermediate chunk samples are discarded. The final chunk supplies the first generated token. | [`csrc/engine/prepare_sample.cpp:36–43`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L36-L43)<br>[`csrc/engine/prepare_sample.cpp:170–205`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L170-L205)<br>[`csrc/engine/scheduler.hpp:1020–1046`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L1020-L1046)<br>[`csrc/engine/scheduler.hpp:1098–1114`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L1098-L1114) |

## Trace it by hand

Use one request with prompt `[4, 1, 7, 3]`, a prompt chunk budget of two, an empty cache, and speculation disabled. Use fixed sampled IDs `9`, `8`, `6`, then EOS, one per step. Read each row as the work of one step.

| Step | Inputs evaluated | `(seqlen_q, seqlen_k)` | Generation result |
| --- | --- | --- | --- |
| Prefill 1 | `[4, 1]` | `(2, 2)` | Discard `9` and continue prefill |
| Prefill 2 | `[7, 3]` | `(2, 4)` | Emit `8` |
| Decode 1 | `[8]` | `(1, 5)` | Emit `6` |
| Decode 2 | `[6]` | `(1, 6)` | Reach EOS |

The trace ends with generated IDs `[8, 6]` before EOS. Add one tick mark for every evaluated row and you get six. All four prompt inputs contribute to the first prediction, and each later prediction adds one new input row.

## Costs and trade-offs

Dense causal prefill for `N` positions with an empty starting cache has `N(N + 1) / 2` query–key pairs. Chunking spreads that work across steps and gives running requests more scheduling opportunities. Smaller chunks add steps and can delay the first token of a long prompt. Decode adds fewer new queries per step, but attention still reads history for each query. Request lengths, cache residency, and batching determine which cost dominates.

## Read the upstream check

Read `test_consecutive_chunks_and_first_decode`. It uses a 40-token prompt, a 16-token batch budget, and two draft slots. It asserts prefill lengths `(16, 16)`, `(16, 32)`, and `(8, 40)`, then first-decode lengths `(3, 43)`. It runs with and without overlapping prefill post-processing and checks that 40 prompt tokens are cached, one token has been generated, and three token rows are in flight. [Scheduler test](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/engine/test_prefill_zos.py#L15-L86)

[← T01 · The generation loop](../t01-generation-loop/README.md) · [T03 · Cache pages →](../t03-cache-pages/README.md)
