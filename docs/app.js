// UI shell. State {model, layer, part, title, mode, step, pos} is mirrored to the query string so every view is a link.
import { HfError, fetchModel, parseRepoInput } from "./hf.js";
import { PARTS, buildArch } from "./arch.js";
import { renderSvg } from "./diagram.js";
import { kindLegend } from "./effects.js";
import { renderStepSvg } from "./stage.js";
import { h, panelNodes } from "./panel.js";
import { DEFAULT_POSITION, modelTotals, stepsFor } from "./steps.js";
import { clampPosition, maxPosition, stepperNodes } from "./stepper.js";
import { copyLink, downloadPng, downloadSvg } from "./export.js";

const EXAMPLES = [
  "poolside/Laguna-S-2.1", "Nanbeige/Nanbeige4.2-3B", "Qwen/Qwen4-35B-A3B",
  "upstage/Solar-Open2-250B", "Motif-Technologies/Motif-3",
];
// Fixed per attention type so "full attention" reads the same color on every model.
const KIND_COLORS = {
  full_attention: "#2f6fb0", sliding_attention: "#d9822b", linear_attention: "#3f9a6c", chunked_attention: "#8a5cb8",
};
const OTHER_KIND_COLOR = "#6b7280";
const FIRST_LAYER_STEP = 1; // step 0 is the embedding lookup, before the layer

const $ = (id) => document.getElementById(id);
const el = {
  form: $("form"), input: $("model-input"), chips: $("chips"), progress: $("progress"), error: $("error"),
  notes: $("notes"), main: $("main"), title: $("title-input"), strip: $("strip"), legend: $("legend"),
  diagram: $("diagram"), panel: $("panel"), share: $("share-url"), modes: document.querySelectorAll("[data-mode]"),
};

let state = { model: null, layer: 0, part: null, title: "", mode: "explore", step: 0, pos: DEFAULT_POSITION };
let session = null; // { source, arch } for state.model
let journey = null; // step-mode steps, totals and clamped step index for the current render
let loadId = 0;
const narrow = matchMedia("(max-width: 900px)"); // the same breakpoint the stylesheet stacks the page at

// ---------- state <-> URL ----------

function readUrl() {
  const q = new URLSearchParams(location.search);
  const layer = Number.parseInt(q.get("layer") ?? "", 10);
  const part = q.get("part");
  const step = Number.parseInt(q.get("step") ?? "", 10);
  return {
    mode: q.get("mode") === "step" ? "step" : "explore",
    step: Number.isInteger(step) && step >= 0 ? step : 0,
    pos: q.get("pos"),
    model: q.get("model"),
    layer: Number.isInteger(layer) && layer >= 0 ? layer : 0,
    part: part && Object.hasOwn(PARTS, part) ? part : null,
    title: q.get("title") ?? "",
  };
}

function writeUrl() {
  const q = new URLSearchParams();
  if (state.model) q.set("model", state.model);
  if (state.model && (state.layer || state.part)) q.set("layer", String(state.layer));
  if (state.part) q.set("part", state.part);
  if (state.model && state.mode === "step") {
    q.set("mode", "step");
    q.set("step", String(state.step));
    q.set("pos", String(state.pos));
  }
  if (state.title) q.set("title", state.title);
  const query = q.toString().replace(/%2F/g, "/"); // slashes are legal in a query and keep org/name readable
  history.replaceState(null, "", query ? `?${query}` : location.pathname);
}

function setState(patch, { refocus = null } = {}) {
  state = { ...state, ...patch };
  writeUrl();
  if (session) render(refocus);
}

// ---------- messages ----------

function showMessage(target, text) {
  target.textContent = text;
}

function clearMessages() {
  ["progress", "error", "notes"].forEach((k) => showMessage(el[k], ""));
}

function notesFor({ source, arch }) {
  const notes = [];
  if (source.baseOf) {
    const rank = source.baseOf.rank ? ` rank ${source.baseOf.rank}` : "";
    notes.push(`${source.baseOf.adapterRepo} is a LoRA adapter${rank} on base ${source.repo}. The diagram shows the base architecture.`);
  }
  if (source.tensors.size === 0) {
    notes.push("No safetensors files were found, so this diagram uses config.json only. Tensor tables and parameter counts are unavailable.");
  }
  return notes.join(" ");
}

// ---------- rendering ----------

const effectiveTitle = () => state.title || session.arch.title;
/** The download: the static diagram on white paper, with no selection and no step state. */
const exportSvg = () => renderSvg(session.arch, { layer: state.layer, title: effectiveTitle() });

/** What the page shows: the static diagram in the night theme, or the step-through picture while stepping. */
function pageSvg() {
  const view = { layer: state.layer, title: effectiveTitle() };
  if (!journey?.steps) return renderSvg(session.arch, { ...view, part: state.part, theme: "night", strip: true });
  return renderStepSvg(session.arch, { ...view, steps: journey.steps, idx: journey.idx, pos: state.pos, compact: narrow.matches });
}

function renderStrip() {
  const { layers } = session.arch;
  const color = (type) => KIND_COLORS[type] ?? OTHER_KIND_COLOR;
  el.strip.replaceChildren(...layers.map((layer) => h("button", {
    type: "button", "data-layer": layer.index, "data-moe": String(layer.mlpType === "moe"),
    "aria-pressed": String(layer.index === state.layer), tabindex: layer.index === state.layer ? "0" : "-1",
    "aria-label": `Layer ${layer.index}, ${layer.attnType.replace(/_/g, " ")}, ${layer.mlpType === "moe" ? "MoE" : "dense"} feed-forward`,
    title: `Layer ${layer.index}: ${layer.attnType.replace(/_/g, " ")}, ${layer.mlpType}`,
    style: `--k:${color(layer.attnType)}`,
  }, String(layer.index))));
  const { pattern } = session.arch;
  const swatches = kindLegend(session.arch).map((k) => h("span", {}, h("i", { style: `--k:${color(k.type)}` }), `${k.name} ×${k.count}`));
  const cycle = pattern?.repeat > 1 ? h("span", {}, `repeats every ${pattern.cycle.length} layers`) : "";
  const hasMoe = layers.some((l) => l.mlpType === "moe");
  el.legend.replaceChildren(...swatches, cycle, hasMoe ? h("span", {}, h("i", { class: "stripe" }), "white bar = MoE feed-forward") : "");
}

function buildJourney() {
  const { arch, source } = session;
  try {
    const steps = stepsFor(arch, source.config, state.layer, { position: state.pos });
    const totals = modelTotals(arch, source.config, { position: state.pos });
    return { steps, totals, idx: Math.min(state.step, steps.length - 1) };
  } catch (error) {
    console.error(error);
    return { error: `Could not build the step-through for this model: ${error.message}` };
  }
}

function stepPanel() {
  if (journey.error) return [h("p", { class: "msg error", role: "alert" }, journey.error)];
  return stepperNodes({
    arch: session.arch, ...journey, pos: state.pos,
    onStep: (step) => setState({ step }), onPos: (pos) => setState({ pos }),
  });
}

/** Elements marked data-focus are rebuilt on every render, so put focus back on the matching one. */
function restoreFocus(key) {
  const target = el.panel.querySelector(`[data-focus="${key}"]:not(:disabled)`) ?? el.panel.querySelector('[data-focus="card"]');
  target?.focus();
}

function render(refocus = null) {
  const stepping = state.mode === "step";
  const focusKey = el.panel.contains(document.activeElement) ? document.activeElement.dataset.focus : null;
  journey = stepping ? buildJourney() : null;
  el.main.hidden = false;
  el.main.dataset.mode = state.mode;
  renderStrip();
  el.modes.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode)));
  el.diagram.innerHTML = pageSvg();
  el.panel.replaceChildren(...(stepping ? stepPanel() : panelNodes({
    ...session, layerIndex: state.layer, part: state.part,
    onPart: (next) => setState({ part: next }),
  })));
  if (refocus) el.diagram.querySelector(`[data-part="${refocus}"]`)?.focus();
  else if (focusKey) restoreFocus(focusKey);
}

// ---------- loading ----------

function friendly(error) {
  if (error instanceof HfError) return error.message;
  console.error(error);
  return `Something went wrong while reading this model: ${error.message}`;
}

async function load(input, view) {
  const id = ++loadId;
  document.body.dataset.ready = "0";
  clearMessages();
  el.input.value = input;
  try {
    const repo = parseRepoInput(input);
    showMessage(el.progress, `Looking up ${repo}...`);
    const source = await fetchModel(repo, (text) => id === loadId && showMessage(el.progress, text));
    if (id !== loadId) return;
    const arch = buildArch(source);
    session = { source, arch };
    el.input.value = repo;
    el.title.value = view.title || arch.title;
    state = {
      model: repo, layer: Math.min(view.layer, arch.layers.length - 1), part: view.part, title: view.title,
      mode: view.mode ?? state.mode, step: view.step ?? 0, pos: clampPosition(view.pos ?? state.pos, maxPosition(arch)),
    };
    writeUrl();
    showMessage(el.progress, "");
    showMessage(el.notes, notesFor(session));
    render();
  } catch (error) {
    if (id !== loadId) return;
    session = null;
    el.main.hidden = true;
    showMessage(el.progress, "");
    showMessage(el.error, friendly(error));
  } finally {
    if (id === loadId) document.body.dataset.ready = "1";
  }
}

// ---------- events ----------

/** In step mode a block click jumps to the first step that runs that block. */
function selectPart(part, options) {
  if (state.mode !== "step") return setState({ part }, options);
  const first = journey?.steps?.findIndex((s) => s.part === part) ?? -1;
  if (first >= 0) setState({ step: first }, options);
}

function moveStep(delta) {
  if (!journey?.steps) return;
  setState({ step: Math.max(0, Math.min(journey.steps.length - 1, journey.idx + delta)) });
}

function moveLayer(delta, buttons) {
  const next = Math.max(0, Math.min(buttons.length - 1, state.layer + delta));
  setState({ layer: next, step: FIRST_LAYER_STEP });
  el.strip.querySelector(`[data-layer="${next}"]`)?.focus();
}

function wireEvents() {
  el.form.addEventListener("submit", (e) => {
    e.preventDefault();
    load(el.input.value, { layer: 0, part: null, title: "" });
  });
  el.diagram.addEventListener("click", (e) => {
    const part = e.target.closest("[data-part]")?.dataset.part;
    if (part) selectPart(part);
  });
  el.diagram.addEventListener("keydown", (e) => {
    const part = e.target.closest?.("[data-part]")?.dataset.part;
    if (part && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      selectPart(part, { refocus: part });
    }
  });
  el.strip.addEventListener("click", (e) => {
    const index = e.target.closest("[data-layer]")?.dataset.layer;
    if (index !== undefined) setState({ layer: Number(index), step: FIRST_LAYER_STEP });
  });
  el.modes.forEach((b) => b.addEventListener("click", () => setState({ mode: b.dataset.mode })));
  el.panel.addEventListener("keydown", (e) => {
    const deltas = { ArrowLeft: -1, ArrowRight: 1 };
    if (state.mode !== "step" || !(e.key in deltas) || e.target.matches("input")) return;
    e.preventDefault();
    moveStep(deltas[e.key]);
  });
  el.strip.addEventListener("keydown", (e) => {
    const deltas = { ArrowLeft: -1, ArrowRight: 1, Home: -Infinity, End: Infinity };
    if (!(e.key in deltas)) return;
    e.preventDefault();
    moveLayer(deltas[e.key], el.strip.children);
  });
  narrow.addEventListener("change", () => session && render());
  el.title.addEventListener("input", () => {
    const text = el.title.value.trim();
    setState({ title: text === session?.arch.title ? "" : text });
  });
  $("dl-svg").addEventListener("click", () => downloadSvg(exportSvg(), effectiveTitle()));
  $("dl-png").addEventListener("click", () => downloadPng(exportSvg(), effectiveTitle()).catch((e) => showMessage(el.error, friendly(e))));
  $("copy-link").addEventListener("click", async (e) => {
    const copied = await copyLink(location.href, el.share);
    e.target.textContent = copied ? "Link copied" : "Press Ctrl/Cmd+C";
    setTimeout(() => { e.target.textContent = "Copy link"; }, 2500);
  });
}

function init() {
  el.chips.append(...EXAMPLES.map((repo) => h("button", {
    type: "button", class: "chip", onclick: () => load(repo, { layer: 0, part: null, title: "" }),
  }, repo)));
  wireEvents();
  const initial = readUrl();
  if (initial.model) load(initial.model, initial);
  else document.body.dataset.ready = "1";
}

init();
