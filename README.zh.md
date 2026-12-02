[English](README.md) · [简体中文](README.zh.md)

# Learn DeepInfer

你有没有遇到过这种情况？点了**发送**，光标先闪一会儿，随后回答才一小段一小段地出来。前后两段等待，其实在做两件事。比如，你问「天空为什么是蓝色的？」模型先读这句话，再一次次决定接下来该说什么。看懂这个区别，引擎里的很多选择就好理解了。

Learn DeepInfer 是对 **DeepInfer 公开源码的独立技术解读**。DeepInfer 由 DeepSeek 发布。这门课从你熟悉的聊天体验讲起，顺着它读到代码。 [DeepInfer 官方仓库](https://github.com/deepseek-ai/DeepInfer)

- **试一试交互演示。** 下载项目后，用浏览器打开[本地演示](docs/index.html?lang=zh)。同一页面发布后也能在 [GitHub Pages](https://starlightdamian.github.io/learn-deepinfer/?lang=zh) 打开。
- [下载中文 PowerPoint（.pptx）](docs/slides/learn-deepinfer.zh.pptx?raw=true)，用一组图看清从发出消息到选定生成方案的过程。
- [读第一章](t01-generation-loop/README.zh.md)，看看同一件事在代码里是怎么发生的。

## 先读，再写

**Token** 是模型读写的一小段文字。一个词可能是一个 token，也可能拆成好几个。模型先读提示词，准备后面要用的内部状态。这一步叫**预填充**（prefill）。第一个输出 token 出来后，**解码**（decode）会接着已有内容选下一段。刚选出的 token 又会影响下一次的选择。

```mermaid
flowchart TD
    Message["你发出的消息"] --> Read["读提示词"]
    Read --> First["选出第一个 token"]
    First --> Next["用刚选出的 token 继续往下选"]
    Next -->|继续| Next
    Next -->|停止| Reply["回答完成"]
```

读提示词占了回答出现前的一部分时间。服务忙的时候，你还可能要排队。第一小段出来之后，后面答得多快，就跟反复做选择有关。两个阶段都要计算、搬数据，有时还要等其他设备。提示词有多长、同时来了多少请求、用什么硬件，都可能改变最费时间的那一步。

## 哪些活可以少做一点？

想象你写东西时需要反复查一段很长的前文。模型可以每次把前面算一遍，也可以把有用的中间结果先存起来。这次请求里存下来的中间结果叫 **KV 缓存**。用到前文时，模型仍然要读取缓存。

另一个办法是让一条更便宜的路径先猜几个 token。主模型一起检查，从头留下连续通过的那一段，这就是**推测解码**。比如草稿是 A、B、C、D。B 没通过，主模型就留下 A，给出一个替换 B 的 token，再从这儿接着生成。

| 方案 | 哪儿省事 | 要付什么代价 |
| --- | --- | --- |
| 每轮重算前文 | 作为教学基线，方便看出缓存省掉了什么 | 对话越长，重复做的计算越多 |
| 用 KV 缓存保存前文的中间结果 | 继续生成时可以复用前面算过的结果 | 缓存占设备内存，读取也要时间 |
| 保留缓存，再加草稿验证 | 草稿猜得准时，一轮检查能交付好几个 token | 即使很少猜中，起草和验证也有开销 |

去演示里把提示词拉长，再保持长度不变，将草稿通过率从 75% 调到 0%。你会看到开头等待和后面生成的变化，也会看到多做一步什么时候反而拖慢了回答。图里用的是**模拟时间单位**和固定教学模型，便于一次看清一个因素的影响。 [DeepInfer 怎样分配真实验证预算](t10-verification-budget/README.zh.md)

## 问「快不快」之前，先问「哪儿快」

用聊天工具时，先关心两件事。**第一小段多久出现？** **之后每一小段要等多久？** 如果你负责运行这项服务，还得问第三件事。**把大家的回答加起来，系统一秒能交付多少？** 工程上把这个叫作*吞吐量*。

一项公开研究在 H20-3e 上用 SGLang 运行 DeepSeek‑V4.1‑Flash。多项调整后，总输出从约 **847 增至 2,465 token/秒**，首 token 的平均等待从 **12.04 秒降至 1.89 秒**，首 token 之后平均每个 token 的用时却从 **3.20 毫秒增至 5.62 毫秒**。这组结果对应长输入、缓存命中率高、同时有 24 个在途请求的负载。它说明只看一个「更快」数字，很容易漏掉取舍。 [发布的测量结果与条件](https://www.lmsys.org/blog/2026-11-19-deepseek-v41-h20/#measurement-setup)

做选择时，可以先找出最在意哪段等待，再用相同的负载和输出要求比较。沿着这个问题也能看懂技术是怎么演进的。早期 DeepSeek 模型先把前文状态压小，后来的设计还会少读一些位置、让不同层共用部分状态，再把草稿验证留给更可能通过的候选。 [注意力与模型演进](t04-attention/README.zh.md) · [跨层共享](t05-cross-layer-cache/README.zh.md) · [验证预算](t10-verification-budget/README.zh.md)

## 带着一个问题去读源码

每章叫一个 *Tick*。打开任意一章，都能看到一张图、可以跳转到具体行号的源码链接，以及一个能手算出结果的小例子。从前面这个聊天例子就能开始，后面的章节会再把图里的步骤对应到 Python、C++ 和设备算子。

| 章节 | 带着什么问题去读 |
| --- | --- |
| [T01](t01-generation-loop/README.zh.md) | 一段回答是怎么开始的？ |
| [T02](t02-prefill-decode/README.zh.md) | 读完提示词之后，工作哪里变了？ |
| [T03](t03-cache-pages/README.zh.md) | 算过的东西存在了哪里？ |
| [T04](t04-attention/README.zh.md) | 前文那么长，模型会看哪里？ |
| [T05](t05-cross-layer-cache/README.zh.md) | 模型的不同层能共用以前算过的结果吗？ |
| [T06](t06-moe/README.zh.md) | 这一小段要交给模型的哪几个部分处理？ |
| [T07](t07-parallelism/README.zh.md) | 多台设备怎么分工？ |
| [T08](t08-async-scheduling/README.zh.md) | 设备忙着算时，还有什么能同时做？ |
| [T09](t09-speculative-decoding/README.zh.md) | 一轮怎么检查好几个草稿 token？ |
| [T10](t10-verification-budget/README.zh.md) | 验证名额有限，应该先分给谁？ |
| [T11](t11-kernel-layout/README.zh.md) | 换一种存法，能少搬多少数据？ |
| [T12](t12-determinism/README.zh.md) | 同样的请求，什么时候能得到同样的回答？ |
| [T13](t13-hardware-boundary/README.zh.md) | 离线引擎负责哪部分，线上服务还要做什么？ |

课程沿着 2026 年 12 月 1 日公开的 **DeepSeek‑V4.1‑Flash 离线引擎**讲解。章节把源码事实连到对应的代码，也会写出推导用到的条件和数字。上面的 SGLang 数据来自一次公开的部署测量，网页里的模拟则用来单独观察一个假设变化时会发生什么。 [DeepInfer 固定源码版本](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351) · [源码覆盖矩阵](COVERAGE.md)

<details>
<summary>本地预览与项目说明</summary>

在 GitHub Pages 设置中选择 **Deploy from a branch**，再选 `main` → `/docs`。 [GitHub Pages 发布设置](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site#publishing-from-a-branch)

原版引擎的官方运行环境是 Linux、GCC 13 或更新版本及 Python 3.12，设备为搭配 CUDA 13.2 或更新版本的 NVIDIA SM100，或搭配 CANN 9.3 的 aarch64 主机与 Ascend 950。公开版本提供离线引擎和设备缓存。跨请求共享缓存和线上请求路由由外围服务系统负责。 [官方运行环境与部署范围](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L85)

[术语表](GLOSSARY.md) · [贡献指南](CONTRIBUTING.zh.md) · [Apache-2.0 许可证](LICENSE)

</details>
