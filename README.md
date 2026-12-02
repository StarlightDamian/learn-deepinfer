[English](README.md) · [简体中文](README.zh.md)

# Learn DeepInfer

Ever hit **Send** and watch the cursor sit there for a moment, then see the answer appear piece by piece? Those two parts of the wait come from different jobs. Send something simple, like “Why is the sky blue?” First the model reads that question. Then it keeps deciding what comes next. Once you see that difference, a lot of the engine's choices start to make sense.

Learn DeepInfer is an **independent walkthrough of DeepInfer's public source code**. DeepSeek publishes the engine. This project explains how it works, starting with the chat experience you already know. [Official DeepInfer repository](https://github.com/deepseek-ai/DeepInfer)

- **Try the interactive demo.** In a local copy of this project, open the [demo page](docs/index.html) in your browser. The same page will be available on [GitHub Pages](https://starlightdamian.github.io/learn-deepinfer/) after publication.
- [Download the PowerPoint (.pptx)](docs/slides/learn-deepinfer.en.pptx?raw=true) for a visual walkthrough from the first pause to the choice of a generation strategy.
- [Read the first lesson](t01-generation-loop/README.md) if you want to follow the same idea into the code.

## First it reads. Then it writes.

A **token** is a piece of text as the model sees it. A word can be one token or several. Reading the prompt and preparing its internal state is called **prefill**. After the first output token, **decode** uses what the model has so far to choose another. The new token changes the context for the following choice.

```mermaid
flowchart TD
    Message["Your message"] --> Read["Read the prompt"]
    Read --> First["Choose the first token"]
    First --> Next["Use the new token to choose the next"]
    Next -->|keep going| Next
    Next -->|stop| Reply["The answer is complete"]
```

Reading contributes to the wait before the first piece appears. A busy service can also make you wait in line. Once a piece arrives, the repeating work affects the pace of the rest of the answer. The engine has to do math, move data, and sometimes wait for another device in both stages. What takes the longest can change with the message, the number of people using the service, and the hardware.

## What can the engine do less often?

Imagine you need to keep referring to a long passage while you write. The engine can rebuild the earlier computation each time, or keep the useful intermediate results nearby. Those saved results from the current request are called a **KV cache**. The model can still need to read from it at every step.

A second idea is to have a cheaper process propose a few next tokens as a draft. The main model checks them together and keeps the accepted run from the start. That is **speculative decoding**. If the draft is A, B, C, D and B fails the check, the main model keeps A, supplies a replacement for B, and starts again from there.

| Approach | Where it helps | What it costs |
| --- | --- | --- |
| Rebuild the history each time | A teaching baseline that shows the work a cache saves | Earlier calculations repeat as the conversation gets longer |
| Keep the history in a KV cache | Reuses earlier computation during generation | Saved state takes device memory and reading it still takes time |
| Keep the cache and verify drafts | A good draft can deliver several tokens after one check | Drafting and verification take time even when few candidates survive |

Try a long prompt in the demo. Then leave the prompt alone and lower draft acceptance from 75% to 0%. You can see why the first wait and the rest of the answer react differently, and why extra work can slow generation down. The graph uses **simulated time units** and a fixed toy model to make those causes visible. [Read how DeepInfer budgets real verification](t10-verification-budget/README.md)

## It matters which part of “fast” you measure

For a chat, start with two questions. **When do I see the first piece?** And **how long do I wait between pieces?** If you are running the service, add a third. **How much does the system deliver per second across everyone?** Engineers call that last one *throughput*.

In a published H20-3e study of DeepSeek‑V4.1‑Flash served with SGLang, a bundle of changes increased total output from about **847 to 2,465 tokens per second**. The average wait for the first token fell from **12.04 to 1.89 seconds**, while the average time per output token after the first rose from **3.20 to 5.62 milliseconds**. The numbers come from one long, heavily cache-hit workload with 24 requests in flight. They show why a single “faster” number can hide a trade-off. [Published measurement and setup](https://www.lmsys.org/blog/2026-11-19-deepseek-v41-h20/#measurement-setup)

A good starting point for a decision is to find the wait you care about, then hold the workload and output requirements steady while you compare. That same question explains the progression in the code. Earlier DeepSeek models kept history in a smaller form. Later designs also selected fewer positions to read, shared some of that state across layers, and spent draft checks where they were more likely to pay off. [Attention and model history](t04-attention/README.md) · [Shared state](t05-cross-layer-cache/README.md) · [Verification budget](t10-verification-budget/README.md)

## Follow the code, one question at a time

Each lesson, or *Tick*, has a picture, permanent source links, and a small example you can work through by hand. The opening lessons just need the chat example above. Later ones show how to connect the picture to Python, C++, and device kernels.

| Lesson | A question to take into it |
| --- | --- |
| [T01](t01-generation-loop/README.md) | How does one answer begin? |
| [T02](t02-prefill-decode/README.md) | What changes after the prompt has been read? |
| [T03](t03-cache-pages/README.md) | Where does the engine keep the work it has done? |
| [T04](t04-attention/README.md) | How does the model decide which earlier pieces matter? |
| [T05](t05-cross-layer-cache/README.md) | Why keep separate copies when layers can share? |
| [T06](t06-moe/README.md) | Which parts of the model work on this token? |
| [T07](t07-parallelism/README.md) | How do several devices split the work? |
| [T08](t08-async-scheduling/README.md) | What can happen while the device is busy? |
| [T09](t09-speculative-decoding/README.md) | How can a draft get several tokens checked in one round? |
| [T10](t10-verification-budget/README.md) | Which requests should get more draft checks? |
| [T11](t11-kernel-layout/README.md) | How do data layout and precision change memory traffic? |
| [T12](t12-determinism/README.md) | When can the same request give the same answer? |
| [T13](t13-hardware-boundary/README.md) | What belongs to this engine, and what belongs to the service around it? |

The course traces the public **DeepSeek‑V4.1‑Flash offline engine** at the December 1, 2026 snapshot. The chapters link to source facts and show their calculations. The published SGLang measurements above and the browser simulation serve different purposes. The first reports one measured deployment, and the second lets you change one assumption at a time. [Pinned DeepInfer source](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351) · [Source coverage](COVERAGE.md)

<details>
<summary>Local preview and project notes</summary>

For GitHub Pages, choose **Deploy from a branch** and select `main` → `/docs`. [GitHub Pages publishing settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site#publishing-from-a-branch)

For the original engine's native runtime, upstream documents Linux with GCC 13 or newer and Python 3.12, plus NVIDIA SM100 with CUDA 13.2 or newer, or Ascend 950 on aarch64 with CANN 9.3. The official release covers the offline engine and its device caches. Service-wide cache and request routing belong to the larger serving system. [Official runtime and deployment scope](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L85)

[Glossary](GLOSSARY.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0 license](LICENSE)

</details>
