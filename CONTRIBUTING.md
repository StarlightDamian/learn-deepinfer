[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh.md) · [Course](README.md)

# Contributing

Change the reader's path from question to evidence in one patch. Start from the mechanism and follow the public call chain to the line that establishes the claim.

1. Update both language files in the Tick directory. Keep the input values, expected answers, diagrams, symbol names, and source links aligned. Use the [glossary](GLOSSARY.md) for shared terms.
2. Point to the course's [fixed DeepInfer snapshot](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351). Use permanent file links with line ranges and give the actual class or function. For a snapshot update, recheck the affected calls, test assertions, and numerical claims together.
3. State the claim early. Attribute upstream findings to their test, documentation, or published measurement. For measurements, preserve the hardware, workload, and counting method. Give a hand trace's starting state and expected result.
4. Open the English and Chinese pages, render their Mermaid diagrams, and follow the navigation and source links. Update the Tick's [coverage row](COVERAGE.md) with the evidence you checked.

Use original explanations, link to source, and credit borrowed ideas. The original course material uses [Apache-2.0](LICENSE). Include the applicable licenses and notices with any copied material. Keep draft notes, paths specific to your machine, and private data in your local workspace.
