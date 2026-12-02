"use strict";

const outputTokens = 24;
const draftsPerRound = 4;

// Each verification emits the accepted prefix and one target token.
function simulateInference(prompt, requests, acceptance) {
  const remainingTokens = outputTokens - 1;
  const scale = 1 + 0.24 * (requests - 1);
  const history = prompt + 12;
  const first = 2 + (prompt / 48) * scale;
  const cachedRound = 4 + (history / 148) * scale;
  const rebuildRound = cachedRound + (history / 42) * scale;
  const draftRound = cachedRound + 2 + 0.22 * draftsPerRound * requests;

  const prefix = Array.from({ length: draftsPerRound }, (_, index) => acceptance ** (index + 1));
  const probabilities = [1, ...prefix].map((survival, index) =>
    index === draftsPerRound ? survival : survival * (1 - acceptance)
  );
  const rounds = [0];
  for (let left = 1; left <= remainingTokens; left += 1) {
    rounds[left] = 1 + probabilities.reduce((expected, probability, index) => {
      const emitted = index + 1;
      return expected + probability * rounds[Math.max(0, left - emitted)];
    }, 0);
  }

  return {
    first,
    remaining: {
      rebuild: remainingTokens * rebuildRound,
      retain: remainingTokens * cachedRound,
      draft: rounds[remainingTokens] * draftRound
    },
    prefix,
    expectedRounds: rounds[remainingTokens],
    peakRows: requests * (prompt + remainingTokens)
  };
}

const chinese = {
  skip: "跳到正文",
  navSource: "源码导航",
  navSlides: "演示文稿",
  title: "大模型推理仿真",
  intro: "在聊天框里问“天空为什么是蓝色的？”，回答会分成叫做 token 的小片段逐步出现。模型先读问题，再生成回答，这就是推理。KV 缓存保存前面算过的部分结果，供模型复用。",
  scenario: "场景设置",
  reset: "重置",
  prompt: "输入 token 数",
  batch: "并发请求数",
  acceptance: "草稿 token 通过率",
  scenarioNote: "所有请求同时开始，每个请求生成 24 个 token。",
  acceptanceNote: "在前面的草稿 token 都通过的前提下，当前草稿 token 通过的概率。",
  timeTitle: "生成 24 个 token 的耗时",
  timeScope: "仿真 · 单请求",
  first: "首个 token",
  remaining: "后续 token",
  units: "归一化时间单位",
  rebuild: "重建历史",
  retain: "保留 KV",
  draft: "保留 KV 并起草",
  total: "合计",
  firstShort: "等首个",
  remainingShort: "等后续",
  prefixTitle: "哪些草稿会通过？",
  calculated: "仿真",
  prefixIntro: "目标模型保留连续通过的草稿。如果回答还没到长度上限，模型会替换首个未通过的草稿，或在四个草稿全通过时补一个 token。",
  position1: "草稿 1",
  position2: "草稿 2",
  position3: "草稿 3",
  position4: "草稿 4",
  roundPrefix: "首个 token 之后预计再验证",
  roundCount: "轮",
  memoryTitle: "内存里留下什么？",
  memoryIntro: "一行 KV 保存一个 token 已算好的数据。这里把每个请求最多保留的行数相加。重建策略在轮次之间保留 0 行。",
  sourceTitle: "读真实引擎",
  upstream: "DeepInfer 官方源码",
  sourceIntro: "课程沿 DeepInfer 公开的离线推理路径展开。通过下面的入口，看看每种设计在源码里怎样实现、要付出什么代价。",
  decision: "要解决的问题",
  choice: "备选办法与选择",
  impact: "影响与适用范围",
  reading: "阅读入口",
  decisionPhase: "先读输入，再生成",
  choicePhase: "预填充（prefill）读取输入并得到首个 token。解码（decode）走另一条路径，继续生成。",
  impactPhase: "输入长度影响等首个 token 的时间。三种仿真策略共用相同的首个 token 耗时。",
  tick02: "T02 · 预填充与解码",
  decisionCache: "保留历史",
  choiceCache: "比较每轮重建历史和保留注意力键值（KV）两种办法。DeepInfer 用分页存放 KV。",
  impactCache: "复用省下重复计算，同时需要把行留在内存里。实际字节量取决于布局、精度和临时状态。",
  tick03: "T03 · 缓存页",
  decisionDraft: "一次验证多个候选",
  choiceDraft: "比较目标模型每轮选一个 token，和先生成一组草稿再由目标模型验证。",
  impactDraft: "通过的草稿前缀可以省掉后续轮次。起草与多验证几个候选都要花时间。",
  tick09: "T09 · 推测解码",
  decisionBudget: "分配验证预算",
  choiceBudget: "仿真每轮验证四个草稿。DeepInfer 可以选择验证预算，再分给多个请求。",
  impactBudget: "DSpark 调度器考虑前缀通过概率和实测设备耗时。图表使用固定的教学成本。",
  tick10: "T10 · 验证预算",
  scheduler: "官方预算代码",
  model: "这些仿真数字怎么算",
  modelScope: "仿真只考虑一批请求。各请求输入等长，分别生成 24 个 token。批量带来的耗时在整个过程固定。每个请求从全新输入开始，省略排队、外部缓存命中和模型质量。图表展示单个请求的耗时，整批何时完成取决于最慢的请求。",
  modelInputs: "P 是输入 token 数，B 是并发请求数，a 是前面草稿均通过时下一个草稿通过的概率。同一个请求从开始到结束都使用这组设置。",
  modelScale: "批量成本系数和平均历史长度为",
  modelFirst: "首个 token 的耗时为",
  modelRound: "后续单轮耗时依次对应保留 KV、重建历史、验证四个草稿",
  modelOrdinary: "两种普通策略都需要 23 轮后续计算。使用草稿时，一轮产出 k 个 token 的概率为",
  modelProbability: "（k = 1–4）；产出五个的概率为",
  modelExpected: "还需生成 n 个 token 时，预期轮数满足",
  modelRemaining: "将 R(23) 乘以单轮验证耗时。",
  modelMemory: "两种保留策略的行数之和均为",
  modelMemoryEnd: "行，按每个请求最多保留的历史计算。只数目标模型中已确认的历史行。最终输出 token、草稿缓冲区和其他临时状态不计入。",
  slidesTitle: "下载演示文稿",
  slidesEn: "英文 PowerPoint",
  slidesZh: "简体中文 PowerPoint"
};

const translations = [...document.querySelectorAll("[data-copy]")].map(element => ({
  element,
  english: element.textContent,
  chinese: chinese[element.dataset.copy]
}));
const ariaLabels = [
  [document.querySelector('[data-label="nav"]'), "课程资源"],
  [document.querySelector('[data-label="language"]'), "语言"],
  [document.querySelector('[data-label="comparison"]'), "推理策略对比"],
  [document.querySelector('[data-label="prefix"]'), "各个位置草稿通过的概率"]
].map(([element, chinese]) => ({ element, english: element.getAttribute("aria-label"), chinese }));
const localizedLinks = [...document.querySelectorAll("[data-href-zh]")].map(element => ({
  element,
  en: element.getAttribute("href"),
  zh: element.dataset.hrefZh
}));
const languageLinks = [...document.querySelectorAll("[data-language]")];
const form = document.querySelector("#controls");
const promptInput = document.querySelector("#prompt-length");
const batchInput = document.querySelector("#batch-size");
const acceptanceInput = document.querySelector("#draft-acceptance");
const timeLanes = [...document.querySelectorAll("[data-strategy]")].map(element => ({
  strategy: element.dataset.strategy,
  total: element.querySelector('[data-metric="total"]'),
  first: element.querySelector('[data-metric="first"]'),
  remaining: element.querySelector('[data-metric="remaining"]'),
  track: element.querySelector(".bar-track")
}));
const firstReadout = document.querySelector("#prompt-value");
const requestsReadout = document.querySelector("#batch-value");
const acceptanceReadout = document.querySelector("#acceptance-value");
const axisLabels = [...document.querySelectorAll(".time-axis span")];
const survivalLabels = [...document.querySelectorAll("[data-survival]")];
const finding = document.querySelector("#finding");
const expectedRounds = document.querySelector("#draft-rounds");
const cacheReadouts = ["#rebuild-rows", "#retain-rows", "#draft-rows"].map(id => document.querySelector(id));
let lang;
let decimal;
let whole;
let percent;

function setLanguage(next) {
  lang = next;
  const locale = lang === "zh" ? "zh-CN" : "en";
  document.documentElement.lang = locale;
  document.title = lang === "zh" ? "大模型推理仿真 · Learn DeepInfer" : "Inference simulator · Learn DeepInfer";
  decimal = new Intl.NumberFormat(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  whole = new Intl.NumberFormat(locale);
  percent = new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 1 });

  for (const item of translations) {
    item.element.textContent = lang === "zh" ? item.chinese : item.english;
  }
  for (const item of ariaLabels) {
    item.element.setAttribute("aria-label", lang === "zh" ? item.chinese : item.english);
  }
  for (const item of localizedLinks) {
    item.element.setAttribute("href", item[lang]);
  }
  for (const link of languageLinks) {
    if (link.dataset.language === lang) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
  document.querySelector('[data-local-link="home"]').setAttribute("href", lang === "zh" ? "./index.html?lang=zh" : "./index.html");
  render();
}

function explainDifference(delta) {
  const amount = decimal.format(Math.abs(delta) / 10);
  if (lang === "zh") {
    if (delta < 0) return "与仅保留 KV 相比，起草预计节省 " + amount + " 个时间单位。通过的草稿省下的轮次足以抵消验证成本。";
    if (delta > 0) return "与仅保留 KV 相比，起草预计多花 " + amount + " 个时间单位。通过的草稿太少，抵消不了额外的验证工作。";
    return "两种保留 KV 的策略在图上耗时相同。通过的草稿省下的轮次与额外验证成本接近。";
  }
  if (delta < 0) return "Drafting saves " + amount + " units compared with KV alone. Enough drafts pass to offset the extra verification work.";
  if (delta > 0) return "Drafting adds " + amount + " units compared with KV alone. Too few drafts pass to pay for the extra verification work.";
  return "Both KV paths show the same time here. The rounds saved by passing drafts are close in cost to the extra verification work.";
}

function render() {
  const prompt = promptInput.valueAsNumber;
  const requests = batchInput.valueAsNumber;
  const acceptance = acceptanceInput.valueAsNumber / 100;
  const scenario = simulateInference(prompt, requests, acceptance);
  firstReadout.value = whole.format(prompt);
  requestsReadout.value = whole.format(requests);
  acceptanceReadout.value = percent.format(acceptance);
  promptInput.setAttribute("aria-valuetext", firstReadout.value + (lang === "zh" ? " 个输入 token" : " prompt tokens"));
  const requestUnit = requests === 1 ? " concurrent request" : " concurrent requests";
  batchInput.setAttribute("aria-valuetext", requestsReadout.value + (lang === "zh" ? " 个并发请求" : requestUnit));
  acceptanceInput.setAttribute("aria-valuetext", acceptanceReadout.value);

  // Use displayed tenths for the labels and bars so each total adds up on screen.
  const first = Math.round(scenario.first * 10);
  const remaining = Object.fromEntries(Object.entries(scenario.remaining).map(([key, value]) => [key, Math.round(value * 10)]));
  const longest = (first + Math.max(...Object.values(remaining))) / 10;
  const tick = (Math.floor(longest / 30) + 1) * 10;
  const axisLimit = tick * 3;
  axisLabels.forEach((label, index) => {
    label.textContent = whole.format(tick * index);
  });
  for (const lane of timeLanes) {
    const rest = remaining[lane.strategy];
    lane.first.textContent = decimal.format(first / 10);
    lane.remaining.textContent = decimal.format(rest / 10);
    lane.total.textContent = decimal.format((first + rest) / 10);
    lane.track.style.setProperty("--first-width", (first * 10 / axisLimit) + "%");
    lane.track.style.setProperty("--remaining-width", (rest * 10 / axisLimit) + "%");
  }

  finding.textContent = explainDifference(remaining.draft - remaining.retain);
  survivalLabels.forEach((label, index) => {
    const probability = scenario.prefix[index];
    label.textContent = percent.format(probability);
    label.closest("li").style.setProperty("--survival-width", (probability * 100) + "%");
  });
  expectedRounds.textContent = decimal.format(scenario.expectedRounds);
  for (const [index, readout] of cacheReadouts.entries()) {
    readout.textContent = whole.format(index === 0 ? 0 : scenario.peakRows);
  }
}

form.addEventListener("input", render);
form.addEventListener("reset", event => {
  event.preventDefault();
  for (const input of [promptInput, batchInput, acceptanceInput]) input.value = input.defaultValue;
  render();
});
for (const link of languageLinks) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    const next = link.dataset.language;
    if (next === lang) return;
    const url = new URL(window.location.href);
    if (next === "zh") url.searchParams.set("lang", "zh");
    else url.searchParams.delete("lang");
    if (url.protocol !== "file:") history.replaceState(null, "", url);
    setLanguage(next);
  });
}
setLanguage(new URLSearchParams(window.location.search).get("lang") === "zh" ? "zh" : "en");
document.querySelector("#simulator").hidden = false;
document.querySelector("#effects").hidden = false;
