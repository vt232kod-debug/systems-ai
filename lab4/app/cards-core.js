// Core logic shared by the browser app (index.html) and the CLI test runner (tests/run_tests.mjs).
// Works as a browser global (window.CardsCore) and as a CommonJS module.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.CardsCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  // Generation parameters (justified in README.md, section "Параметри генерації")
  const GEN = {
    temperature: 0.3,   // low: facts must come from the notes, but phrasing may vary a bit
    max_tokens: 3072,   // hard cap: measured up to ~109 tokens per card, so 20 cards need up to ~2.2k; the cap stops a model from looping forever
  };
  const MIN_NOTES_CHARS = 80;
  const MAX_NOTES_CHARS = 6000;   // ~2-2.5k tokens of Ukrainian text: notes + system prompt + answer stay under ~6k of the 8192-token context
  const CARD_TYPES = ["визначення", "факт", "чому/як", "приклад"];

  function validateInput(notes) {
    if (notes.length < MIN_NOTES_CHARS)
      return { ok: false, error: `Конспект закороткий (${notes.length} символів). Потрібно щонайменше ${MIN_NOTES_CHARS}.` };
    if (notes.length > MAX_NOTES_CHARS)
      return { ok: false, error: `Конспект задовгий (${notes.length} символів, максимум ${MAX_NOTES_CHARS}): модель не вміститься в контекст. Розбийте його на частини.` };
    return { ok: true };
  }

  function buildMessages(notes, count, language) {
    const system = [
      "Ти помічник студента. Ти перетворюєш конспект лекції на картки для інтервального повторення.",
      "Правила:",
      "1. Використовуй ЛИШЕ факти з конспекту. Нічого не вигадуй і не додавай знань ззовні.",
      "2. Одна картка = одне питання про одну думку. Питання конкретне, відповідь коротка (1-2 речення).",
      "3. Не повторюй однакові питання. Не став питань про саму лекцію чи викладача.",
      `4. Тип картки: один з ${CARD_TYPES.map((t) => `"${t}"`).join(", ")}.`,
      `5. Мова карток: ${language}.`,
      "6. Якщо в тексті немає навчального змісту (це не конспект, а, наприклад, список покупок чи випадкові символи), поверни {\"cards\": [], \"reason\": \"коротке пояснення\"}.",
      // Added after scenario S08: asked for 20 cards from 3 sentences, the model padded the
      // deck with repeats and facts from outside the notes. Card count is an upper bound only.
      "7. Кількість карток у запиті є лише верхньою межею. Кожна картка перевіряє окремий факт, прямо записаний у конспекті. Якщо таких фактів менше, поверни менше карток: краще 4 точні картки, ніж 20 з повторами. Не перефразовуй ту саму думку кількома картками й не додавай висновків чи пояснень, яких немає в тексті.",
      "Відповідай ЛИШЕ валідним JSON без markdown за схемою:",
      '{"cards": [{"type": "визначення", "question": "...", "answer": "..."}]}',
    ].join("\n");
    const user = `Зроби до ${count} карток за цим конспектом (менше, якщо в ньому менше окремих фактів).\n\nКОНСПЕКТ:\n"""\n${notes}\n"""`;
    return [{ role: "system", content: system }, { role: "user", content: user }];
  }

  // Parse and validate the model output. Throws Error with .code = "BAD_JSON" on failure.
  function parseCards(text, count) {
    let s = text.trim().replace(/^```(?:json)?\s*/i, "").replace(/```\s*$/, "");
    const start = s.indexOf("{"), end = s.lastIndexOf("}");
    if (start === -1 || end <= start) throw badJson("у відповіді немає JSON-об'єкта");
    let obj;
    try { obj = JSON.parse(s.slice(start, end + 1)); }
    catch { throw badJson("JSON не парситься, ймовірно, відповідь обрізана лімітом токенів"); }
    if (!Array.isArray(obj.cards)) throw badJson("немає масиву cards");

    if (obj.cards.length === 0) {
      const err = new Error(obj.reason ? `Модель не знайшла навчального змісту: ${obj.reason}` : "Модель не знайшла навчального змісту в тексті.");
      err.code = "NO_CONTENT";
      throw err;
    }
    const seen = new Set();
    const cards = [];
    for (const c of obj.cards) {
      if (!c || typeof c.question !== "string" || typeof c.answer !== "string") continue;
      const q = c.question.trim(), a = c.answer.trim();
      if (!q || !a || seen.has(q.toLowerCase())) continue;
      seen.add(q.toLowerCase());
      cards.push({ type: CARD_TYPES.includes(c.type) ? c.type : "факт", question: q, answer: a });
    }
    if (cards.length === 0) throw badJson("жодна картка не має полів question/answer");
    return cards.slice(0, count);
  }

  function badJson(reason) {
    const e = new Error(reason);
    e.code = "BAD_JSON";
    return e;
  }

  // One streaming chat completion. Returns {text, usage}.
  async function streamChat({ baseUrl, model, messages, reasoningEffort, signal, onToken }) {
    const body = {
      model, messages, stream: true,
      stream_options: { include_usage: true },
      response_format: { type: "json_object" },
      ...GEN,
    };
    if (reasoningEffort) body.reasoning_effort = reasoningEffort;

    const res = await fetch(baseUrl.replace(/\/$/, "") + "/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      const e = new Error(`HTTP ${res.status}: ${detail.slice(0, 300)}`);
      e.code = "HTTP"; e.status = res.status; e.detail = detail;
      throw e;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", text = "", usage = null, finish = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let chunk;
        try { chunk = JSON.parse(data); } catch { continue; }
        if (chunk.usage) usage = chunk.usage;
        const choice = chunk.choices && chunk.choices[0];
        if (!choice) continue;
        if (choice.finish_reason) finish = choice.finish_reason;
        const delta = choice.delta && choice.delta.content;
        if (delta) { text += delta; onToken && onToken(delta, text); }
      }
    }
    return { text, usage, finish };
  }

  // Models without a reasoning mode (e.g. Qwen3 Instruct-2507) may reject the
  // reasoning_effort field with HTTP 400. In that case repeat the request without it.
  async function streamChatCompat(opts) {
    try {
      return await streamChat(opts);
    } catch (e) {
      if (opts.reasoningEffort && e.code === "HTTP" && e.status === 400 && /think|reason/i.test(e.detail || ""))
        return await streamChat({ ...opts, reasoningEffort: undefined });
      throw e;
    }
  }

  // Full pipeline: stream, parse, and retry once with a repair hint on invalid JSON.
  async function generateCards(opts) {
    const { notes, count, language, timeoutMs = 120000, signal, onRetry } = opts;
    const timeoutCtl = new AbortController();
    const timer = setTimeout(() => timeoutCtl.abort("timeout"), timeoutMs);
    const onAbort = () => timeoutCtl.abort("user");
    if (signal) signal.addEventListener("abort", onAbort);
    try {
      let messages = buildMessages(notes, count, language);
      const first = await streamChatCompat({ ...opts, messages, signal: timeoutCtl.signal });
      try {
        return { cards: parseCards(first.text, count), usage: first.usage, retried: false, raw: first.text };
      } catch (e) {
        if (e.code !== "BAD_JSON") throw e;
        onRetry && onRetry(e.message);
        messages = [
          ...messages,
          { role: "assistant", content: first.text },
          { role: "user", content: `Твоя відповідь некоректна (${e.message}). Поверни ЛИШЕ валідний JSON за схемою, коротші відповіді, не більше ${count} карток.` },
        ];
        const second = await streamChatCompat({ ...opts, messages, signal: timeoutCtl.signal });
        return { cards: parseCards(second.text, count), usage: second.usage, retried: true, raw: second.text };
      }
    } catch (e) {
      if (e.name === "AbortError" || timeoutCtl.signal.aborted) {
        const reason = timeoutCtl.signal.reason;
        const err = new Error(reason === "user" ? "USER_ABORT" : "TIMEOUT");
        err.code = reason === "user" ? "USER_ABORT" : "TIMEOUT";
        throw err;
      }
      throw e;
    } finally {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onAbort);
    }
  }

  // Map technical errors to messages a user understands.
  function humanError(e, baseUrl, model) {
    switch (e.code) {
      case "USER_ABORT": return "Генерацію зупинено.";
      case "TIMEOUT": return "Модель не відповіла вчасно (таймаут). Спробуйте коротший конспект, менше карток або збільште таймаут у налаштуваннях.";
      case "NO_CONTENT": return e.message;
      case "BAD_JSON": return `Модель двічі повернула некоректну відповідь (${e.message}). Спробуйте ще раз або зменшіть кількість карток.`;
      case "HTTP":
        if (e.status === 404) return `Модель «${model}» не знайдена на сервері. Завантажте її: ollama pull ${model}`;
        return `Сервер повернув помилку ${e.message}`;
    }
    if (e instanceof TypeError) // fetch() network failure
      return `Не вдалося з'єднатися з ${baseUrl}. Перевірте, що рантайм запущено (ollama serve) і адреса правильна.`;
    return "Неочікувана помилка: " + e.message;
  }

  // Ukrainian plural: 1 картка, 2-4 картки, 5+ карток (11-14 карток).
  function cardsWord(n) {
    const m10 = n % 10, m100 = n % 100;
    if (m10 === 1 && m100 !== 11) return "картка";
    if (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) return "картки";
    return "карток";
  }

  function toAnkiCsv(cards) {
    const q = (s) => `"${s.replace(/"/g, '""')}"`;
    return "﻿" + cards.map((c) => [q(c.question), q(c.answer), q(c.type.replace(/[^\p{L}\p{N}]+/gu, "_"))].join(",")).join("\n") + "\n";
  }

  return { GEN, MIN_NOTES_CHARS, MAX_NOTES_CHARS, validateInput, buildMessages, parseCards, streamChat, generateCards, humanError, cardsWord, toAnkiCsv };
});
