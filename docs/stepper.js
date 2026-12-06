// DOM for step-through mode: the step card, the token position input and the whole-model totals.
// Elements that must keep keyboard focus across a re-render carry data-focus; app.js restores it.
import { fmtBytes, fmtFlops, fmtInt } from "./arch.js";
import { DEFAULT_POSITION } from "./steps.js";
import { h } from "./panel.js";

const POSITION_CAP = 10_000_000; // used when config.json has no max_position_embeddings

export const maxPosition = (arch) => arch.dims.context ?? POSITION_CAP;

/** Text from the input -> { value } or { error }. */
export function parsePosition(text, max) {
  const trimmed = String(text ?? "").trim();
  if (!/^\d+$/.test(trimmed)) return { error: "Enter a whole number of at least 1." };
  const value = Number(trimmed);
  if (value < 1 || value > max) return { error: `Enter a position between 1 and ${fmtInt(max)}.` };
  return { value };
}

/** URL or input text -> a usable position, falling back to the default. */
export const clampPosition = (text, max) => parsePosition(text, max).value ?? Math.min(DEFAULT_POSITION, max);

const metric = (label, value, approx) =>
  [h("dt", {}, label), h("dd", { title: approx ? "Estimate" : null }, approx ? `≈ ${value}` : value)];

function opLine({ label, from, to }) {
  return h("div", { class: "op" }, h("span", { class: "op-label" }, label),
    h("code", {}, from, h("span", { class: "arrow" }, " → "), h("span", { class: "to" }, to)));
}

const tile = (label, value, approx) => h("div", {}, metric(label, value, approx));

/** One segment per step, so the card shows how far through the journey the token is. */
const progress = (steps, idx) => h("div", { class: "progress", "aria-hidden": "true" },
  steps.map((_, i) => h("i", { "data-state": i < idx ? "done" : i === idx ? "active" : "pending" })));

function stepCard({ steps, idx, onStep }) {
  const s = steps[idx];
  const nav = (delta, text, focus) => h("button", {
    type: "button", "data-focus": focus, disabled: idx + delta < 0 || idx + delta >= steps.length,
    onclick: () => onStep(idx + delta),
  }, text);
  return h("section", { class: "step-card", tabindex: "0", "data-focus": "card", "aria-label": `Step ${idx + 1} of ${steps.length}: ${s.title}` },
    progress(steps, idx),
    h("div", { class: "step-head" }, h("span", { class: "counter" }, String(idx + 1).padStart(2, "0"), h("small", {}, `/ ${steps.length}`)), h("h2", {}, s.title)),
    h("div", { class: "ops" }, s.ops.map(opLine)),
    h("dl", { class: "metrics tiles" },
      tile("FLOPs", fmtFlops(s.flops), s.approx),
      tile("Bytes read", fmtBytes(s.bytesRead), s.approx),
      tile("KV write", s.kvBytes ? fmtBytes(s.kvBytes) : "none", false)),
    s.approx ? h("p", { class: "sub" }, "≈ marks an estimate from a model of this attention kind, not exact tensor sizes.") : null,
    h("p", { class: "explain" }, s.note),
    h("div", { class: "step-nav" }, nav(-1, "← Previous", "prev"), nav(1, "Next →", "next")),
    h("p", { class: "hint" }, h("kbd", {}, "←"), " ", h("kbd", {}, "→"), " step while this panel has focus"));
}

function positionField({ pos, max, onPos }) {
  const error = h("p", { class: "field-error", role: "alert" });
  const input = h("input", {
    type: "number", id: "pos-input", min: "1", max: String(max), step: "1", value: String(pos), "data-focus": "pos",
    inputmode: "numeric", "aria-describedby": "pos-error",
    onchange: (e) => {
      const parsed = parsePosition(e.target.value, max);
      error.textContent = parsed.error ?? "";
      e.target.toggleAttribute("aria-invalid", Boolean(parsed.error));
      if (!parsed.error) onPos(parsed.value);
    },
  });
  error.id = "pos-error";
  return h("div", { class: "pos-field" },
    h("label", { for: "pos-input" }, "Token position"), input,
    h("span", { class: "sub" }, `of ${fmtInt(max)} max context`), error);
}

function totalsCard({ totals, pos, arch }) {
  // QSA's indexer is stepped through, its keys included; another indexer is not.
  const qsa = arch.mechanisms.some((m) => m.id === "sparse_attention" && m.short === "QSA");
  const hasIndexer = !qsa && arch.layers.some((l) => l.tensors.attn.some((g) => /indexer/.test(g.pattern)));
  const notes = [
    arch.loops > 1 ? `Layers run ${arch.loops} times (looped model), so each layer counts ${arch.loops} times here.` : null,
    hasIndexer ? "KV figures leave out the sparse-attention indexer's own keys, which this tool does not model." : null,
    totals.kvApprox ? "KV includes the indexer's block keys, one per block of tokens, as an average per token." : null,
    totals.approx ? "≈ includes estimated blocks." : null,
  ];
  const mark = totals.approx;
  return h("section", { class: "totals-card", "aria-label": "Whole model totals" },
    h("h3", {}, "Whole model, one token"),
    h("dl", { class: "metrics" },
      metric("FLOPs", fmtFlops(totals.flopsPerToken), mark),
      metric("Bytes read", fmtBytes(totals.bytesPerToken), mark),
      metric("KV per token", fmtBytes(totals.kvPerToken), totals.kvApprox),
      metric(`KV at position ${fmtInt(pos)}`, fmtBytes(totals.kvAtPosition), totals.kvApprox)),
    ...notes.map((n) => (n ? h("p", { class: "sub" }, n) : null)));
}

/** `steps` and `totals` come from steps.js; the caller owns state and passes callbacks. */
export function stepperNodes({ arch, steps, totals, idx, pos, onStep, onPos }) {
  return [
    stepCard({ steps, idx, onStep }),
    positionField({ pos, max: maxPosition(arch), onPos }),
    totalsCard({ totals, pos, arch }),
  ];
}
