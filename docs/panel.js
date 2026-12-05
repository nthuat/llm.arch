// DOM for the detail panel. All text goes through textContent, so HF-supplied strings cannot inject markup.
import { PARTS, PART_IDS, configEntries, fmtInt, fmtParams, totalParams } from "./arch.js";
import { formatLayers } from "./mechanisms.js";

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...kids.flat().filter((k) => k != null && k !== false));
  return el;
}

const humanType = (t) => t.replace(/_/g, " ");
const shapeText = (shape) => `[${shape.join(", ")}]`;

/** Offer a line-break opportunity after each dot so long tensor names wrap between segments. */
const breakable = (pattern) => pattern.split(/(?<=\.)/).flatMap((seg, i) => (i ? [h("wbr"), seg] : [seg]));

function layerHeading(arch, layer) {
  const mlp = layer.mlpType === "moe" ? "MoE feed-forward" : "dense feed-forward";
  return `Layer ${layer.index} of ${arch.dims.layers} · ${humanType(layer.attnType)} · ${mlp}`;
}

function partButtons(arch, part, onPart) {
  const present = (id) => !["mtp", "vision", "other"].includes(id) || arch.globals[id].length > 0 || arch.layers.some((l) => l.tensors[id]?.length);
  return h("div", { class: "parts", role: "group", "aria-label": "Blocks" },
    PART_IDS.filter(present).map((id) =>
      h("button", { type: "button", "aria-pressed": String(id === part), onclick: () => onPart(id) }, PARTS[id].label)));
}

function configSection(source, part) {
  const entries = configEntries(source, part);
  if (!entries.length) return [h("h3", {}, "Config keys"), h("p", { class: "empty" }, "No config keys are tied to this block.")];
  return [
    h("h3", {}, "Config keys"),
    h("dl", { class: "cfg" }, entries.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
  ];
}

function tensorSection(arch, layer, part, hasTensors) {
  const isLayer = PARTS[part].scope === "layer";
  const groups = isLayer ? layer.tensors[part] : part === "other" ? [...layer.tensors.other, ...arch.globals.other] : arch.globals[part];
  const where = isLayer ? `layer ${layer.index}` : part === "other" ? `layer ${layer.index} and the globals` : "the checkpoint";
  if (!hasTensors) return [h("h3", {}, "Tensors"), h("p", { class: "empty" }, "No safetensors headers were found, so only the config is shown.")];
  if (!groups.length) return [h("h3", {}, "Tensors"), h("p", { class: "empty" }, `No tensors in ${where} match this block.`)];
  const rows = groups.map((g) => h("tr", {},
    h("td", {}, breakable(g.pattern)),
    h("td", {}, g.shapes.map((s) => h("div", {}, `${shapeText(s.shape)} ${s.dtype} × ${s.count}`))),
    h("td", { class: "num" }, fmtParams(g.params))));
  const sum = groups.reduce((a, g) => a + g.params, 0);
  return [
    h("h3", {}, "Tensors (N = layer, expert or shard index)"),
    h("table", { class: "tensors" }, h("thead", {}, h("tr", {}, h("th", {}, "pattern"), h("th", {}, "shape × count"), h("th", {}, "params"))), h("tbody", {}, rows)),
    h("p", { class: "totals" }, `${groups.length} tensor groups in ${where}, ${fmtParams(sum)} params.`),
  ];
}

function totalsLine(arch) {
  const total = totalParams(arch);
  if (!total) return "Parameter counts need safetensors headers, which this repo does not have.";
  const { byPart, activeCore } = arch.params;
  const detail = Object.entries(byPart).filter(([, n]) => n).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ${fmtParams(n)}`).join(" + ");
  const quant = arch.quant ? ` Weights are quantized (${arch.quant.method}, ${arch.quant.bits}-bit); packed tensors count their unpacked values.` : "";
  return `Model: ${fmtParams(total)} params = ${detail}. Active per token (core only): ${fmtParams(activeCore)}.${quant}`;
}

function attentionRow({ attn, dims: d }) {
  if (attn === "MLA") return `MLA, ${d.heads} heads, KV latent ${d.kvLatent}, q/k head dim ${d.headDim}, v head dim ${d.vHeadDim}`;
  return `${attn}, ${d.heads} Q / ${d.kvHeads} KV heads, head dim ${d.headDim}`;
}

const factLabel = (key) => key.replace(/[A-Z]/g, (c) => ` ${c.toLowerCase()}`);
const factText = (key, value) => (typeof value !== "number" ? String(value) : /params/i.test(key) ? fmtParams(value) : fmtInt(value));

function mechanismsSection(arch) {
  if (!arch.mechanisms.length) return [];
  const card = (m) => h("section", { class: "mech" },
    h("h4", {}, m.name),
    h("p", { class: "sub" }, formatLayers(m.layers, arch.dims.layers)),
    h("dl", { class: "cfg" }, Object.entries(m.facts).flatMap(([k, v]) => [h("dt", {}, factLabel(k)), h("dd", {}, factText(k, v))])),
    h("details", {},
      h("summary", {}, "Details"),
      h("p", { class: "explain" }, m.explain),
      h("p", { class: "sub" }, `Evidence: ${m.evidence.join("; ") || "none"}`),
      h("p", { class: "sub" }, `Source: ${m.ref}`)));
  return [h("h3", {}, "Mechanisms"), ...arch.mechanisms.map(card)];
}

function overview(arch) {
  const d = arch.dims;
  const rows = [
    ["hidden size", fmtInt(d.hidden)], ["layers", `${d.layers}${arch.loops > 1 ? ` (looped ×${arch.loops})` : ""}`],
    ["attention", attentionRow(arch)], ["positions", arch.pos],
    ["vocabulary", fmtInt(d.vocab)], ["context", d.context ? fmtInt(d.context) : "not in config"],
    ["feed-forward", arch.moe ? `MoE, ${arch.moe.topK} of ${arch.moe.experts} experts` : `dense, ${d.ffnDim ? fmtInt(d.ffnDim) : "?"}`],
  ];
  return [
    h("h2", {}, arch.title),
    h("p", { class: "sub" }, "Click a block in the diagram, or pick one below, to see what it does and which config keys and tensors back it."),
    h("dl", { class: "cfg" }, rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
    ...mechanismsSection(arch),
  ];
}

/** Build the panel contents for the current selection. */
export function panelNodes({ source, arch, layerIndex, part, onPart }) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const hasTensors = totalParams(arch) > 0;
  const head = part
    ? [
        h("h2", {}, PARTS[part].label),
        h("p", { class: "sub" }, PARTS[part].scope === "layer" ? layerHeading(arch, layer) : "Not part of the repeated layers"),
        h("p", { class: "explain" }, PARTS[part].explain(arch, layer)),
        ...configSection(source, part),
        ...tensorSection(arch, layer, part, hasTensors),
      ]
    : overview(arch);
  return [partButtons(arch, part, onPart), ...head, h("p", { class: "totals" }, totalsLine(arch))];
}
