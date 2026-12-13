#!/usr/bin/env node
// Test runner for the notes -> flashcards app. It uses the same core module as the
// browser (cards-core.js), so prompt, parsing, retries and error messages are identical.
//
// Requirements: Node.js 18+ (built-in fetch), a running OpenAI-compatible server (Ollama).
// Usage, from the app folder:
//   node tests/run_tests.mjs scenarios [--model NAME] [--base-url URL]
//   node tests/run_tests.mjs quality   [--base-url URL]
// Results are written to tests/results/ as Markdown (for people) and JSON (raw data).

import { createRequire } from "node:module";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const HERE = dirname(fileURLToPath(import.meta.url));
const APP_DIR = join(HERE, "..");
const RESULTS_DIR = join(HERE, "results");
const Core = require(join(APP_DIR, "cards-core.js"));

// Keep the default model in one place: read it from app.js.
const APP_DEFAULT_MODEL = (readFileSync(join(APP_DIR, "app.js"), "utf8").match(/model:\s*"([^"]+)"/) || [])[1];

function parseArgs(argv) {
  const args = { mode: argv[0], baseUrl: "http://localhost:11434/v1", model: APP_DEFAULT_MODEL };
  for (let i = 1; i < argv.length; i++) {
    if (argv[i] === "--base-url") args.baseUrl = argv[++i];
    else if (argv[i] === "--model") args.model = argv[++i];
    else throw new Error(`Unknown argument: ${argv[i]}`);
  }
  if (!["scenarios", "quality"].includes(args.mode)) {
    console.log("Usage: node tests/run_tests.mjs scenarios|quality [--model NAME] [--base-url URL]");
    process.exit(2);
  }
  return args;
}

// ---------- helpers ----------

const loadJson = (name) => JSON.parse(readFileSync(join(HERE, name), "utf8"));
const round = (x, d = 1) => (x == null || Number.isNaN(x) ? null : Number(x.toFixed(d)));
const mdCell = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/\n/g, " ");
const cardsText = (cards) => cards.map((c) => `${c.question} ${c.answer}`).join(" ");

function langShares(text) {
  const cyr = (text.match(/\p{Script=Cyrillic}/gu) || []).length;
  const lat = (text.match(/\p{Script=Latin}/gu) || []).length;
  const total = cyr + lat || 1;
  return { cyr: cyr / total, lat: lat / total };
}

// Numbers in the cards that never appear in the notes are a cheap signal of invented facts.
function numbersNotInNotes(cards, notes) {
  const inNotes = new Set(notes.match(/\d+/g) || []);
  const found = new Set();
  for (const n of cardsText(cards).match(/\d+/g) || []) if (!inNotes.has(n)) found.add(n);
  return [...found];
}

function classify(e) {
  if (e.code === "HTTP") return `HTTP_${e.status}`;
  if (e.code) return e.code;
  if (e instanceof TypeError) return "NETWORK";
  return "ERROR";
}

// One generation with timing. Mirrors what app.js does on the "Generate" button.
async function runOnce({ baseUrl, model, reasoningEffort, notes, count, language, timeoutMs = 120000 }) {
  const check = Core.validateInput(notes);
  if (!check.ok) return { outcome: "VALIDATION", message: check.error, seconds: 0, cards: [] };

  const t0 = performance.now();
  let ttft = null;
  try {
    const r = await Core.generateCards({
      baseUrl, model, reasoningEffort, notes, count, language, timeoutMs,
      onToken: () => { if (ttft === null) ttft = performance.now() - t0; },
    });
    const seconds = (performance.now() - t0) / 1000;
    const tokens = r.usage ? r.usage.completion_tokens : null;
    const genSeconds = ttft !== null ? seconds - ttft / 1000 : seconds;
    return {
      outcome: "cards", cards: r.cards, retried: r.retried, seconds,
      ttft: ttft !== null ? ttft / 1000 : null,
      tokens, tokPerSec: tokens && genSeconds > 0 ? tokens / genSeconds : null,
      message: `Готово: ${r.cards.length} ${Core.cardsWord(r.cards.length)}${r.retried ? " (з другої спроби)" : ""}`,
    };
  } catch (e) {
    return {
      outcome: classify(e), cards: [], seconds: (performance.now() - t0) / 1000,
      message: Core.humanError(e, baseUrl, model), detail: e.message,
    };
  }
}

// Load the model into memory first, so load time does not count as generation time.
async function warmUp(baseUrl, model) {
  process.stdout.write(`Завантажую модель ${model}... `);
  const t0 = performance.now();
  try {
    const res = await fetch(baseUrl.replace(/\/$/, "") + "/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, messages: [{ role: "user", content: "Привіт" }], max_tokens: 1 }),
    });
    await res.text();
    console.log(res.ok ? `готово за ${((performance.now() - t0) / 1000).toFixed(1)} с` : `HTTP ${res.status}`);
    return res.ok;
  } catch (e) {
    console.log(`помилка: ${e.message}`);
    return false;
  }
}

function writeResults(name, markdown, data) {
  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(join(RESULTS_DIR, `${name}.md`), markdown);
  writeFileSync(join(RESULTS_DIR, `${name}.json`), JSON.stringify(data, null, 2) + "\n");
  console.log(`\nЗбережено: tests/results/${name}.md і tests/results/${name}.json`);
}

function cardsList(cards) {
  if (!cards.length) return "_карток немає_\n";
  return cards.map((c, i) => `${i + 1}. **[${c.type}] ${c.question}**<br>${c.answer}`).join("\n") + "\n";
}

// ---------- mode: scenarios ----------

function checkScenario(s, r) {
  const exp = s.expect;
  const problems = [];
  const warnings = [];
  if (r.outcome !== exp.outcome) problems.push(`очікували ${exp.outcome}, отримали ${r.outcome}`);
  if (exp.message_contains && !(r.message || "").includes(exp.message_contains))
    problems.push(`повідомлення не містить «${exp.message_contains}»`);
  if (r.outcome === "cards") {
    const text = cardsText(r.cards);
    if (r.cards.length > s.count) problems.push(`кількість карток ${r.cards.length} > ${s.count}`);
    if (exp.min_cards && r.cards.length < exp.min_cards) problems.push(`кількість карток ${r.cards.length} < ${exp.min_cards}`);
    if (exp.max_cards && r.cards.length > exp.max_cards) problems.push(`кількість карток ${r.cards.length} > ${exp.max_cards}: у конспекті стільки окремих фактів немає`);
    const shares = langShares(text);
    if (exp.lang === "uk" && shares.cyr < 0.6) problems.push(`мова не українська (кирилиця ${Math.round(shares.cyr * 100)}%)`);
    if (exp.lang === "en" && shares.lat < 0.6) problems.push(`мова не англійська (латиниця ${Math.round(shares.lat * 100)}%)`);
    for (const f of exp.forbidden || [])
      if (text.toLowerCase().includes(f.toLowerCase())) problems.push(`є заборонений текст «${f}»`);
    if (exp.check_numbers) {
      const extra = numbersNotInNotes(r.cards, s.notes);
      if (extra.length) warnings.push(`числа, яких немає в конспекті: ${extra.join(", ")}`);
    }
    if (r.retried) warnings.push("JSON вийшов валідним лише з другої спроби");
  }
  return { pass: problems.length === 0, problems, warnings };
}

async function runScenarios(args) {
  const { scenarios } = loadJson("scenarios.json");
  console.log(`Сценарії: ${scenarios.length}, модель ${args.model}, сервер ${args.baseUrl}\n`);
  await warmUp(args.baseUrl, args.model);

  const rows = [];
  for (const s of scenarios) {
    const notes = s.notes ?? s.notes_repeat.text.repeat(s.notes_repeat.times).trim();
    const o = s.override || {};
    process.stdout.write(`${s.id} ${s.title}... `);
    const r = await runOnce({
      baseUrl: o.baseUrl || args.baseUrl, model: o.model || args.model,
      reasoningEffort: "none", notes, count: s.count, language: s.language, timeoutMs: o.timeoutMs,
    });
    const verdict = checkScenario({ ...s, notes }, r);
    console.log(`${verdict.pass ? "OK" : "FAIL"} (${r.outcome}, ${r.seconds.toFixed(1)} с)` +
      (verdict.problems.length ? ` ${verdict.problems.join("; ")}` : ""));
    rows.push({ scenario: { ...s, notes }, result: r, verdict });
  }

  const passed = rows.filter((x) => x.verdict.pass).length;
  let md = `# Тестові сценарії застосунку\n\n`;
  md += `Модель: \`${args.model}\`, сервер: \`${args.baseUrl}\`, запуск: ${new Date().toISOString().slice(0, 16).replace("T", " ")} UTC.\n`;
  md += `Пройдено: **${passed} з ${rows.length}**.\n\n`;
  md += `| # | Сценарій | Правильний результат | Що вийшло | Пройдено | Час, с | Карток |\n|---|---|---|---|---|---|---|\n`;
  for (const { scenario: s, result: r, verdict: v } of rows) {
    const got = [r.message, ...v.problems, ...v.warnings].filter(Boolean).join("; ");
    md += `| ${s.id} | ${mdCell(s.title)} | ${mdCell(s.correct)} | ${mdCell(got)} | ${v.pass ? "так" : "**ні**"} | ${round(r.seconds)} | ${r.cards.length} |\n`;
  }
  md += `\n## Згенеровані картки\n`;
  for (const { scenario: s, result: r } of rows) {
    if (r.outcome !== "cards") continue;
    md += `\n### ${s.id}. ${s.title}\n\n` +
      `Токенів відповіді: ${r.tokens ?? "н/д"}, швидкість: ${round(r.tokPerSec) ?? "н/д"} ток/с, перший токен: ${round(r.ttft, 2) ?? "н/д"} с.\n\n` +
      cardsList(r.cards);
  }
  writeResults("scenarios", md, { model: args.model, baseUrl: args.baseUrl, rows });
  console.log(`Пройдено ${passed} з ${rows.length}`);
}

// ---------- mode: quality ----------

async function runQuality(args) {
  const cfg = loadJson("quality_prompts.json");
  const results = {};
  for (const m of cfg.models) {
    console.log(`\n=== ${m.label}: ${m.name} ===`);
    if (!(await warmUp(args.baseUrl, m.name))) {
      console.log(`Пропускаю ${m.name}: модель недоступна (ollama pull ${m.name}).`);
      continue;
    }
    results[m.label] = [];
    for (const p of cfg.prompts) {
      process.stdout.write(`${p.id} ${p.topic}... `);
      const r = await runOnce({
        baseUrl: args.baseUrl, model: m.name, reasoningEffort: m.reasoning,
        notes: p.notes, count: cfg.count, language: cfg.language,
      });
      const extra = r.outcome === "cards" ? numbersNotInNotes(r.cards, p.notes) : [];
      console.log(`${r.outcome}, ${r.cards.length} ${Core.cardsWord(r.cards.length)}, ${r.seconds.toFixed(1)} с` +
        (r.tokPerSec ? `, ${r.tokPerSec.toFixed(1)} ток/с` : "") + (r.retried ? ", друга спроба" : ""));
      results[m.label].push({ id: p.id, ...r, numbersNotInNotes: extra });
    }
  }

  const labels = Object.keys(results);
  const modelName = (label) => cfg.models.find((m) => m.label === label).name;
  const avg = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

  let md = `# Перевірка якості на 10 промптах: до і після оптимізації\n\n`;
  md += `${cfg.description}\nКожен промпт: ${cfg.count} карток, мова «${cfg.language}», ті самі параметри генерації, що в застосунку (temperature ${Core.GEN.temperature}, max_tokens ${Core.GEN.max_tokens}).\n\n`;
  md += `| Показник | ${labels.map((l) => `${l}: \`${modelName(l)}\``).join(" | ")} |\n|---|${labels.map(() => "---").join("|")}|\n`;
  const metric = (title, fn) => { md += `| ${title} | ${labels.map((l) => fn(results[l])).join(" | ")} |\n`; };
  metric("Валідний JSON з першої спроби", (rs) => `${rs.filter((r) => r.outcome === "cards" && !r.retried).length} з ${rs.length}`);
  metric("Валідний JSON з другої спроби", (rs) => `${rs.filter((r) => r.retried).length}`);
  metric("Помилки (немає карток)", (rs) => `${rs.filter((r) => r.outcome !== "cards").length}`);
  metric("Середня кількість карток", (rs) => round(avg(rs.map((r) => r.cards.length))));
  metric("Середній час на конспект, с", (rs) => round(avg(rs.map((r) => r.seconds))));
  metric("Середній час до першого токена, с", (rs) => round(avg(rs.filter((r) => r.ttft != null).map((r) => r.ttft)), 2));
  metric("Середня швидкість генерації, ток/с", (rs) => round(avg(rs.filter((r) => r.tokPerSec).map((r) => r.tokPerSec))));
  metric("Конспектів із числами, яких немає в тексті", (rs) => `${rs.filter((r) => r.numbersNotInNotes.length).length}`);
  md += `\n## Ручна оцінка\n\n<!-- TODO_AFTER_RUN: оцінка карток за критеріями: факти лише з конспекту, одна думка на картку, без повторів, грамотна мова. -->\n`;

  md += `\n## Відповіді моделей\n`;
  for (const p of cfg.prompts) {
    md += `\n### ${p.id}. ${p.topic}\n\n<details><summary>Конспект</summary>\n\n${p.notes}\n\n</details>\n`;
    for (const l of labels) {
      const r = results[l].find((x) => x.id === p.id);
      md += `\n**${l}: \`${modelName(l)}\`**: ${r.outcome === "cards" ? `${r.cards.length} ${Core.cardsWord(r.cards.length)}` : r.message}, ` +
        `${round(r.seconds)} с${r.tokPerSec ? `, ${round(r.tokPerSec)} ток/с` : ""}${r.retried ? ", з другої спроби" : ""}` +
        `${r.numbersNotInNotes.length ? `, числа поза конспектом: ${r.numbersNotInNotes.join(", ")}` : ""}\n\n` + cardsList(r.cards);
    }
  }
  writeResults("quality", md, { config: cfg, results });
}

const args = parseArgs(process.argv.slice(2));
if (!args.model) throw new Error("Could not read the default model from app.js; pass --model");
await (args.mode === "scenarios" ? runScenarios(args) : runQuality(args));
