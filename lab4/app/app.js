// Notes -> flashcards, powered by a local model behind an OpenAI-compatible API.
// Shared logic (prompt, parsing, validation) lives in cards-core.js so the
// browser app and the CLI test runner behave identically.

const DEFAULTS = {
  baseUrl: "http://localhost:11434/v1",
  model: "qwen3:30b-a3b-instruct-2507-q4_K_M",
};

const $ = (id) => document.getElementById(id);
const els = {
  notes: $("notes"), count: $("count"), lang: $("lang"), go: $("go"), stop: $("stop"),
  exportBtn: $("export"), baseUrl: $("baseUrl"), model: $("model"), reasoning: $("reasoning"),
  timeout: $("timeout"), status: $("status"), stream: $("stream"), cards: $("cards"),
};

// Remember server settings between page reloads (per browser, best effort)
for (const key of ["baseUrl", "model"]) {
  let saved = null;
  try { saved = localStorage.getItem("cards." + key); } catch { /* storage blocked */ }
  els[key].value = saved || DEFAULTS[key];
  els[key].addEventListener("change", () => {
    try { localStorage.setItem("cards." + key, els[key].value.trim()); } catch { /* ignore */ }
  });
}

let controller = null;
let lastCards = [];

function setStatus(text, kind = "", busy = false) {
  els.status.className = kind;
  els.status.innerHTML = (busy ? '<span class="spinner"></span>' : "") + escapeHtml(text);
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderCards(cards) {
  els.cards.innerHTML = "";
  for (const card of cards) {
    const div = document.createElement("div");
    div.className = "fc";
    div.innerHTML = `<div class="tag">${escapeHtml(card.type)}</div>
      <div class="q">${escapeHtml(card.question)}</div>
      <div class="a">${escapeHtml(card.answer)}</div>`;
    div.title = "Клікніть, щоб показати відповідь";
    div.addEventListener("click", () => div.classList.toggle("open"));
    els.cards.appendChild(div);
  }
}

async function generate() {
  const notes = els.notes.value.trim();
  const check = CardsCore.validateInput(notes);
  if (!check.ok) { setStatus(check.error, "err"); return; }

  const count = Math.min(20, Math.max(3, parseInt(els.count.value, 10) || 8));
  controller = new AbortController();
  els.go.disabled = true; els.stop.disabled = false; els.exportBtn.disabled = true;
  els.stream.textContent = ""; els.cards.innerHTML = "";
  const started = performance.now();

  try {
    const result = await CardsCore.generateCards({
      baseUrl: els.baseUrl.value.trim(),
      model: els.model.value.trim(),
      reasoningEffort: els.reasoning.value || undefined,
      notes, count, language: els.lang.value,
      timeoutMs: (parseInt(els.timeout.value, 10) || 120) * 1000,
      signal: controller.signal,
      onToken: (_delta, full) => {
        els.stream.textContent = full;
        els.stream.scrollTop = els.stream.scrollHeight;
        setStatus(`Модель пише відповідь… ${full.length} символів`, "", true);
      },
      onRetry: (reason) => setStatus(`Модель повернула некоректний JSON (${reason}). Повторюю запит з підказкою…`, "", true),
    });
    lastCards = result.cards;
    renderCards(lastCards);
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    const usage = result.usage ? `, токенів відповіді: ${result.usage.completion_tokens}` : "";
    setStatus(`Готово: ${lastCards.length} ${CardsCore.cardsWord(lastCards.length)} за ${secs} с${usage}${result.retried ? " (з другої спроби)" : ""}.`, "ok");
    els.exportBtn.disabled = lastCards.length === 0;
  } catch (e) {
    setStatus(CardsCore.humanError(e, els.baseUrl.value.trim(), els.model.value.trim()), "err");
  } finally {
    els.go.disabled = false; els.stop.disabled = true; controller = null;
  }
}

els.go.addEventListener("click", generate);
els.stop.addEventListener("click", () => controller && controller.abort("user"));
els.exportBtn.addEventListener("click", () => {
  const blob = new Blob([CardsCore.toAnkiCsv(lastCards)], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "flashcards.csv";
  a.click();
  URL.revokeObjectURL(a.href);
});
