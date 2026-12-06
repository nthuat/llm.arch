// UI shell. State {model, layer, part, title, mode, step, pos} is mirrored to the query string so every view is a link.
import { announcement, barFraction, countLabel, stepStates } from "./loading.js";
import { HfError, fetchConfigOnly, fetchModel, fetchTrending, parseRepoInput } from "./hf.js";
import { PARTS, buildArch } from "./arch.js";
import { renderSvg, thumbnailSvg } from "./diagram.js";
import { changes, designOf, designsOf, layerList } from "./designs.js";
import { kindLegend, kindName } from "./names.js";
import { renderStepSvg } from "./stage.js";
import { h, panelNodes } from "./panel.js";
import { DEFAULT_POSITION, modelTotals, stepsFor } from "./steps.js";
import { clampPosition, maxPosition, stepperNodes } from "./stepper.js";
import { copyLink, downloadPng, downloadSvg } from "./export.js";
import { candidatesOf, cardOf, compactParams, dedupeByType, specialOf, summaryOf } from "./trending.js";

const EXAMPLES = [
  // Well-known open models, one per architecture idea: dense, sliding+full MoE (1:1, 5:1), MLA + MoE, hybrid linear attention.
  "Qwen/Qwen3-8B", "openai/gpt-oss-20b", "google/gemma-4-26B-A4B-it", "deepseek-ai/DeepSeek-V3", "Qwen/Qwen4-35B-A3B",
];
/** @typedef {"dark" | "light"} PageTheme */
const DIAGRAM_THEME = { dark: "night", light: "day" };
const THEME_COLOR = { dark: "#07080d", light: "#f6f7fb" }; // the browser chrome beside the page: keep equal to each theme's --bg
const THEME_LABEL = { dark: "Switch to light theme", light: "Switch to dark theme" };
// Fixed per attention type so "full attention" reads the same color on every model. The colors live in index.html as --kind-* per page theme.
const COLORED_KINDS = new Set(["full_attention", "sliding_attention", "linear_attention", "chunked_attention"]);
const FIRST_LAYER_STEP = 1; // step 0 is the embedding lookup, before the layer
const GALLERY_SIZE = 8;
const GALLERY_BATCH = 4; // config.json requests in flight at once
const TRENDING_CACHE = { key: "trending-candidates", maxAgeMs: 60 * 60 * 1000 };

const $ = (id) => document.getElementById(id);
const el = {
  form: $("form"), input: $("model-input"), draw: $("draw"), chips: $("chips"), progress: $("progress"), error: $("error"),
  notes: $("notes"), main: $("main"), title: $("title-input"), strip: $("strip"), legend: $("legend"),
  gallery: $("gallery"), galleryTitle: $("gallery-title"), galleryNote: $("gallery-note"), galleryGrid: $("gallery-grid"),
  loading: $("loading"), loadCancel: $("load-cancel"), loadRepo: $("load-repo"), loadAdapter: $("load-adapter"), loadCount: $("load-count"), loadFill: $("load-fill"),
  designs: $("designs"), ruler: $("ruler"), preview: $("preview"),
  diagram: $("diagram"), panel: $("panel"), share: $("share-url"), modes: document.querySelectorAll("[data-mode]"),
};

let state = { model: null, layer: 0, part: null, title: "", mode: "explore", step: 0, pos: DEFAULT_POSITION };
let session = null; // { source, arch } for state.model
let journey = null; // step-mode steps, totals and clamped step index for the current render
let loadId = 0;
let loadTimer = 0;
const narrow = matchMedia("(max-width: 900px)"); // the same breakpoint the stylesheet stacks the page at
const canHover = matchMedia("(hover: hover)");
const thumbs = new WeakMap(); // arch -> Map(page theme + design key -> thumbnail svg)
/** The gallery's cards, with the arch each was built from so a theme switch redraws without fetching. */
let gallery = { started: false, loading: true, trending: true, cards: [], archs: new Map() };
/** @type {PageTheme} */
let pageTheme = document.documentElement.dataset.theme === "dark" ? "dark" : "light"; // resolved before first paint by the script in index.html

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

/** What the page shows: the static diagram in the page's theme, or the step-through picture while stepping. */
function pageSvg() {
  const view = { layer: state.layer, title: effectiveTitle(), theme: DIAGRAM_THEME[pageTheme] };
  if (!journey?.steps) return renderSvg(session.arch, { ...view, part: state.part });
  return renderStepSvg(session.arch, { ...view, steps: journey.steps, idx: journey.idx, pos: state.pos, compact: narrow.matches });
}

const kindColor = (type) => `var(--kind-${COLORED_KINDS.has(type) ? type : "other"})`;

/** A design's decoder block as a small picture, drawn once per design. */
function thumbNode(arch, design) {
  if (!thumbs.has(arch)) thumbs.set(arch, new Map());
  const cache = thumbs.get(arch);
  const key = `${pageTheme}/${design.key}`;
  if (!cache.has(key)) cache.set(key, thumbnailSvg(arch, design.layers[0], DIAGRAM_THEME[pageTheme]));
  const node = h("span", { class: "thumb", "aria-hidden": "true" });
  node.innerHTML = cache.get(key);
  return node;
}

const thumbOf = (design) => thumbNode(session.arch, design);

// ---------- gallery ----------

const NOTE_TRENDING = "Open models with safetensors weights. Fine-tunes and quantized copies are left out.";
const NOTE_FALLBACK = "The trending list could not be reached, so these are example models.";

/** One bar per layer, layer 0 on the left, coloured like the ruler; dense layers fade when the model also has MoE layers. */
function layerBars(arch) {
  const mixed = new Set(arch.layers.map((l) => l.mlpType)).size > 1;
  return h("span", { class: "glayers", title: "Layer pattern, layer 0 on the left" },
    h("span", { class: "gbars", "aria-hidden": "true" }, ...arch.layers.map((l) =>
      h("i", { style: `--k: ${kindColor(l.attnType)}`, ...(mixed && l.mlpType !== "moe" ? { "data-dense": "" } : {}) }))),
    h("span", { class: "gcount" }, `${arch.layers.length} layers`));
}

function galleryCard(card) {
  const arch = gallery.archs.get(card.repo);
  const facts = [card.params ? compactParams(card.params) : null, card.moe ? `MoE · ${card.moe.experts} experts` : null].filter(Boolean);
  const special = specialOf(card);
  // The swatch sticks to the first word of its part, so a line never ends on a lone swatch.
  const summary = summaryOf(card).flatMap((part, i) => {
    const [first, ...rest] = part.text.split(" ");
    return [i ? " · " : "", h("span", { class: "gpart" }, h("i", { class: "gswatch", style: `--k: ${kindColor(part.kind)}` }), first), rest.length ? ` ${rest.join(" ")}` : ""];
  });
  return h("a", { class: "gcard", href: `?model=${card.repo}`, "data-repo": card.repo },
    h("span", { class: "gthumb" }, thumbNode(arch, card.main)),
    h("span", { class: "gbody" },
      h("span", { class: "gtop" }, h("span", { class: "gorg" }, card.org), gallery.trending ? h("span", { class: "grank" }, `#${card.rank}`) : null),
      h("strong", { class: "gname", title: card.repo }, card.name),
      h("span", { class: "gfacts" }, facts.join(" · ")),
      h("span", { class: "gdesign" }, ...summary),
      h("span", { class: "gtraits", "data-plain": String(special.plain) }, special.text)),
    layerBars(arch));
}

/** The same boxes as a card with blank text, so the page does not jump when the cards fill in. */
const gallerySkeleton = () => h("span", { class: "gcard skeleton", "aria-hidden": "true" },
  h("span", { class: "gthumb" }),
  h("span", { class: "gbody" }, h("span", { class: "gtop" }, h("span", { class: "gorg" }, "\u00a0")), h("span", { class: "gname" }, "\u00a0"),
    h("span", { class: "gfacts" }, "\u00a0"), h("span", { class: "gdesign" }, "\u00a0"), h("span", { class: "gtraits" }, "\u00a0")),
  h("span", { class: "glayers" }, h("span", { class: "gbars" }), h("span", { class: "gcount" }, "\u00a0")));

function renderGallery() {
  const { cards, loading } = gallery;
  el.galleryTitle.textContent = gallery.trending ? "Trending on Hugging Face" : "Try these models";
  el.galleryNote.textContent = gallery.trending ? NOTE_TRENDING : NOTE_FALLBACK;
  const pending = loading ? Array.from({ length: GALLERY_SIZE - cards.length }, gallerySkeleton) : [];
  el.galleryGrid.setAttribute("aria-busy", String(loading));
  el.galleryGrid.replaceChildren(...cards.map(galleryCard), ...pending);
  el.gallery.hidden = Boolean(session) || (!loading && cards.length === 0);
}

/** The trending candidates, from the last hour's copy when there is one; the examples when the API cannot be reached. */
async function trendingCandidates() {
  try {
    const saved = JSON.parse(localStorage.getItem(TRENDING_CACHE.key) ?? "null");
    if (saved && Date.now() - saved.at < TRENDING_CACHE.maxAgeMs && saved.candidates.length) return saved.candidates;
  } catch { /* no storage, or a damaged copy: ask again */ }
  const candidates = candidatesOf(await fetchTrending());
  try { localStorage.setItem(TRENDING_CACHE.key, JSON.stringify({ at: Date.now(), candidates })); } catch { /* private mode: ask again next time */ }
  return candidates;
}

async function cardFor(candidate, rank) {
  const source = await fetchConfigOnly(candidate.repo);
  const arch = buildArch(source);
  gallery.archs.set(candidate.repo, arch);
  return cardOf(candidate, arch, rank, String(source.rawConfig.model_type ?? candidate.repo));
}

/** Reads candidates a few at a time until the gallery is full. A repo that fails is skipped, so one bad config never blanks it. */
async function fillGallery(candidates) {
  for (let i = 0; i < candidates.length && gallery.cards.length < GALLERY_SIZE; i += GALLERY_BATCH) {
    const batch = candidates.slice(i, i + GALLERY_BATCH);
    const settled = await Promise.allSettled(batch.map((c, j) => cardFor(c, i + j + 1)));
    const found = settled.filter((r) => r.status === "fulfilled").map((r) => r.value);
    gallery.cards = dedupeByType([...gallery.cards, ...found]).slice(0, GALLERY_SIZE).map((c, n) => ({ ...c, rank: n + 1 }));
    renderGallery();
  }
}

async function startGallery() {
  if (gallery.started) return renderGallery();
  gallery.started = true;
  renderGallery();
  let candidates;
  try {
    candidates = await trendingCandidates();
  } catch (error) {
    console.error(error);
    gallery.trending = false;
    candidates = EXAMPLES.map((repo) => ({ repo, params: 0, trendingScore: 0, likes: 0, pipeline: "text-generation" }));
  }
  await fillGallery(candidates);
  gallery.loading = false;
  renderGallery();
}

/** Pick a layer of `design`: the layer on screen if it already draws that design, else the design's first layer. */
function selectDesign(design) {
  setState({ layer: design.layers.includes(state.layer) ? state.layer : design.layers[0], step: FIRST_LAYER_STEP });
}

function designCards(designs) {
  const total = session.arch.layers.length;
  if (designs.length === 1) {
    const [only] = designs;
    const heading = total === 1 ? "This model has one layer" : `All ${total} layers share one design`;
    return [h("div", { class: "design single" }, thumbOf(only), h("span", { class: "design-body" },
      h("strong", {}, heading), h("span", { class: "design-label" }, only.label),
      h("span", { class: "design-note" }, total === 1 ? "One decoder block." : "Every layer draws the same diagram, so picking another layer changes nothing here.")))];
  }
  const current = designOf(session.arch, state.layer);
  return designs.map((d) => h("button", {
    type: "button", class: "design", "data-design": d.key, "aria-pressed": String(d === current), onclick: () => selectDesign(d),
  }, thumbOf(d), h("span", { class: "design-body" },
    h("strong", {}, d.label),
    h("span", { class: "design-count" }, `${d.layers.length} layer${d.layers.length === 1 ? "" : "s"} · ${layerList(d.layers)}`),
    d.traits.length ? h("span", { class: "design-traits" }, d.traits.join(" · ")) : null)));
}

/** Layer numbers appear at the start of each pattern cycle, or every 5th or 10th layer when there is none. */
function rulerStep({ layers, pattern }) {
  if (pattern?.repeat > 1) return pattern.cycle.length;
  return layers.length <= 40 ? 5 : 10;
}

/** The ruler names a layer's attention as its legend does: by the mechanism that covers that kind, else by the kind. */
const layerName = (layer) => `Layer ${layer.index}, ${kindName(session.arch, layer.attnType) ?? layer.attnType.replace(/_/g, " ")}, ${layer.mlpType === "moe" ? "MoE" : "dense"} feed-forward`;

function layerButton(layer, current, extra = {}, ...kids) {
  return h("button", {
    type: "button", "data-layer": layer.index, "data-moe": String(layer.mlpType === "moe"),
    "data-sib": String(designOf(session.arch, layer.index) === current),
    "aria-pressed": String(layer.index === state.layer), tabindex: layer.index === state.layer ? "0" : "-1",
    "aria-label": layerName(layer), style: `--k:${kindColor(layer.attnType)}`, ...extra,
  }, ...kids);
}

function renderLayers() {
  const { arch } = session;
  const { layers } = arch;
  const designs = designsOf(arch);
  const current = designOf(arch, state.layer);
  el.designs.replaceChildren(...designCards(designs));
  // Say what the numbers are and that they can be clicked: bare numbers read like page numbers.
  const head = () => h("div", { class: "head" }, `Layers 0–${layers.length - 1}`, h("small", {}, "click to view"));
  el.strip.replaceChildren(head(), ...layers.map((layer) => layerButton(layer, current, {}, String(layer.index))));

  const step = rulerStep(arch);
  const period = arch.pattern?.repeat > 1 ? arch.pattern.cycle.length : 0;
  const bars = layers.map((layer) => {
    const selected = layer.index === state.layer;
    // A tick number right next to the selected layer's number would collide with it.
    const numbered = selected || (layer.index % step === 0 && Math.abs(layer.index - state.layer) > 1);
    const cycleStart = period && layer.index > 0 && layer.index % period === 0;
    return layerButton(layer, current, cycleStart ? { "data-cycle-start": "" } : {}, h("i", { class: "bar" }),
      numbered ? h("span", { class: "num" }, String(layer.index)) : null);
  }).reverse();
  // Hollow marks dense feed-forward layers, only in models that mix dense and MoE layers.
  const mixed = new Set(layers.map((l) => l.mlpType)).size > 1;
  el.ruler.toggleAttribute("data-mixed", mixed);
  el.strip.toggleAttribute("data-mixed", mixed);
  el.ruler.style.setProperty("--n", String(layers.length));
  el.ruler.style.setProperty("--groups", String(period ? layers.length / period : 1));
  el.ruler.replaceChildren(head(),
    h("span", { class: "end" }, "output"),
    h("div", { class: "bars", role: "group", "aria-label": "Decoder layers, bottom to top. Use up and down arrow keys to move." }, ...bars),
    h("span", { class: "end" }, "input"));

  const swatches = kindLegend(arch).map((k) => h("span", {}, h("i", { style: `--k:${kindColor(k.type)}` }), `${k.name} ×${k.count}`));
  const cycle = arch.pattern?.repeat > 1 ? h("span", {}, `repeats every ${arch.pattern.cycle.length} layers`) : "";
  el.legend.replaceChildren(...swatches, cycle, mixed ? h("span", {}, h("i", { class: "hollow" }), "hollow = dense feed-forward") : "");
}

// ---------- hover preview ----------

function hidePreview() {
  el.preview.hidden = true;
}

/** A floating card beside the ruler: the layer's block, its design, and what would change from the layer on screen. */
function showPreview(index, anchor) {
  const { arch } = session;
  const design = designOf(arch, index);
  const onScreen = index === state.layer;
  const diff = onScreen ? [] : changes(arch, state.layer, index);
  let note = `Same design as layer ${state.layer}`;
  if (onScreen) note = "On screen now";
  else if (diff.length) note = `vs layer ${state.layer}: ${diff.join(", ")}`;
  el.preview.replaceChildren(thumbOf(design), h("span", { class: "design-body" },
    h("strong", {}, `Layer ${index} · ${design.label}`), h("span", { class: "design-note" }, note)));
  el.preview.hidden = false;
  const box = anchor.getBoundingClientRect();
  const left = Math.min(el.ruler.getBoundingClientRect().right + 10, innerWidth - el.preview.offsetWidth - 8);
  const top = Math.max(8, Math.min(innerHeight - el.preview.offsetHeight - 8, box.top + box.height / 2 - el.preview.offsetHeight / 2));
  el.preview.style.left = `${Math.max(8, left)}px`;
  el.preview.style.top = `${top}px`;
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
  renderLayers();
  hidePreview();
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

/** The draw button is the call to action until its model is on screen; then it steps back until the input names another. */
function syncDraw() {
  el.draw.classList.toggle("quiet", Boolean(session) && el.input.value.trim() === state.model);
}

/** Show where the load has got to on the card: the step states, the shard bar, and which repo is being read. */
function drawLoading(progress) {
  for (const { id, state } of stepStates(progress)) el.loading.querySelector(`[data-step="${id}"]`).dataset.state = state;
  if (progress.phase !== "draw") {
    el.loadRepo.textContent = progress.repo;
    el.loadAdapter.textContent = progress.adapter ? `${progress.adapter} is a LoRA adapter, so this reads its base model.` : "";
  }
  el.loadCount.textContent = countLabel(progress);
  el.loadFill.style.width = `${barFraction(progress) * 100}%`;
}

/** The card opens as a modal over the page, so nothing behind it, an old diagram included, is read as the new model. A load that ends within 200 ms never opens it. */
function showLoading() {
  clearTimeout(loadTimer);
  if (!el.loading.open) loadTimer = setTimeout(() => el.loading.showModal(), 200);
}

function hideLoading() {
  clearTimeout(loadTimer);
  el.loading.close();
}

/** Drop the load on screen and leave the page as it was before it began: the old diagram, or the gallery. */
function cancelLoad() {
  loadId++;
  hideLoading();
  showMessage(el.progress, "");
  writeUrl();
  if (!session) startGallery();
  document.body.dataset.ready = "1";
  el.draw.disabled = false;
  syncDraw();
}

async function load(input, view) {
  const id = ++loadId;
  document.body.dataset.ready = "0";
  el.draw.disabled = true;
  clearMessages();
  el.input.value = input;
  showLoading();
  try {
    const repo = parseRepoInput(input);
    let last = null;
    const report = (progress) => {
      if (id !== loadId) return;
      drawLoading(progress);
      const said = announcement(last, progress);
      last = progress;
      if (said) showMessage(el.progress, said);
    };
    const source = await fetchModel(repo, report);
    if (id !== loadId) return;
    report({ phase: "draw" });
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
    el.gallery.hidden = true;
  } catch (error) {
    if (id !== loadId) return;
    session = null;
    el.main.hidden = true;
    showMessage(el.progress, "");
    showMessage(el.error, friendly(error));
    startGallery();
  } finally {
    if (id === loadId) {
      hideLoading();
      document.body.dataset.ready = "1";
      el.draw.disabled = false;
      syncDraw();
    }
  }
}

// ---------- theme ----------

/** Show `theme` everywhere: the page tokens, the browser chrome, the toggle, and, with a model on screen, the diagram and cards. */
function applyTheme(theme) {
  pageTheme = theme;
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = THEME_COLOR[theme];
  const toggle = $("theme-toggle");
  toggle.setAttribute("aria-label", THEME_LABEL[theme]);
  toggle.title = THEME_LABEL[theme];
  if (session) render();
  else if (gallery.started) renderGallery();
}

function wireTheme() {
  applyTheme(pageTheme);
  $("theme-toggle").addEventListener("click", () => {
    const next = pageTheme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", next); } catch { /* private mode: the choice lasts until reload */ }
    applyTheme(next);
  });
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

/** Select the layer `delta` away, then put focus on its button in `container`, which is rebuilt by the render. */
function moveLayer(delta, container) {
  const next = Math.max(0, Math.min(session.arch.layers.length - 1, state.layer + delta));
  setState({ layer: next, step: FIRST_LAYER_STEP });
  container.querySelector(`[data-layer="${next}"]`)?.focus();
}

function wireEvents() {
  el.input.addEventListener("input", syncDraw);
  el.loadCancel.addEventListener("click", cancelLoad);
  el.loading.addEventListener("cancel", cancelLoad); // Escape
  el.galleryGrid.addEventListener("click", async (e) => {
    const link = e.target.closest("a[data-repo]");
    // Modified clicks keep the link's own job: open it in a new tab.
    if (!link || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    await load(link.dataset.repo, { layer: 0, part: null, title: "" });
    if (session) scrollTo(0, 0);
  });
  el.form.addEventListener("submit", (e) => {
    e.preventDefault();
    load(el.input.value, { layer: 0, part: null, title: "" });
  });
  // A part of the drawn block selects that part; a short block of another run draws that run's first layer.
  el.diagram.addEventListener("click", (e) => {
    const part = e.target.closest("[data-part]")?.dataset.part;
    if (part) return selectPart(part);
    const layer = e.target.closest("[data-layer]")?.dataset.layer;
    if (layer !== undefined) setState({ layer: Number(layer), step: FIRST_LAYER_STEP });
  });
  el.diagram.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const part = e.target.closest?.("[data-part]")?.dataset.part;
    const layer = e.target.closest?.("[data-layer]")?.dataset.layer;
    if (part) selectPart(part, { refocus: part });
    else if (layer !== undefined) setState({ layer: Number(layer), step: FIRST_LAYER_STEP }, { refocus: "attn" });
    else return;
    e.preventDefault();
  });
  for (const group of [el.strip, el.ruler]) {
    group.addEventListener("click", (e) => {
      const index = e.target.closest("[data-layer]")?.dataset.layer;
      if (index === undefined) return;
      setState({ layer: Number(index), step: FIRST_LAYER_STEP });
      // The render rebuilt the buttons; keep focus on the clicked layer so the arrow keys carry on from it.
      group.querySelector(`[data-layer="${index}"]`)?.focus();
    });
  }
  el.ruler.addEventListener("mouseover", (e) => {
    const button = e.target.closest("[data-layer]");
    if (!canHover.matches || !button) return hidePreview();
    showPreview(Number(button.dataset.layer), button);
  });
  el.ruler.addEventListener("mouseleave", hidePreview);
  addEventListener("scroll", hidePreview, { passive: true });
  el.modes.forEach((b) => b.addEventListener("click", () => setState({ mode: b.dataset.mode })));
  el.panel.addEventListener("keydown", (e) => {
    const deltas = { ArrowLeft: -1, ArrowRight: 1 };
    if (state.mode !== "step" || !(e.key in deltas) || e.target.matches("input")) return;
    e.preventDefault();
    moveStep(deltas[e.key]);
  });
  // The chips run left to right with the layer number; the ruler runs bottom to top.
  const arrows = [[el.strip, { ArrowLeft: -1, ArrowRight: 1 }], [el.ruler, { ArrowDown: -1, ArrowUp: 1 }]];
  for (const [group, keys] of arrows) {
    group.addEventListener("keydown", (e) => {
      const deltas = { ...keys, Home: -Infinity, End: Infinity };
      if (!(e.key in deltas)) return;
      e.preventDefault();
      moveLayer(deltas[e.key], group);
    });
  }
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
  wireTheme();
  const initial = readUrl();
  if (initial.model) load(initial.model, initial);
  else {
    document.body.dataset.ready = "1";
    startGallery();
  }
}

init();
