// Pure: Arch -> SVG string (a Raschka-style architecture sketch). Port of arch_svg.py.
import { PARTS, fmtInt, fmtParams, normKind, short, totalParams } from "./arch.js";

const PALETTE = [
  ["#1b5e20", "#a5d6a7"], ["#0d47a1", "#90caf9"], ["#4a148c", "#ce93d8"],
  ["#006064", "#80deea"], ["#bf360c", "#ffcc80"],
];
const SANS = "Helvetica, Arial, sans-serif";
const MONO = "Menlo, Consolas, monospace";
// LIGHT is the exported paper. NIGHT is the on-page skin. Same geometry, different inks.
const THEMES = {
  light: {
    night: false, sans: SANS, mono: MONO, paper: "#fff", ink: "#111", sub: "#666", wire: "#333", rule: "#999",
    box: "#fff", boxStroke: "#555", soft: "#e8e8e8", shell: "#dedede", shellStroke: "#999", dash: "#777",
    attn: { fill: "#555", stroke: "#333", color: "#fff" }, panel: "#efefef", moePanel: "#fff", badge: "#222", accent: "#e11d48",
  },
  night: {
    night: true, sans: `'Space Grotesk', ${SANS}`, mono: `'JetBrains Mono', ${MONO}`, paper: "#0b0d15", ink: "#e9ebf5", sub: "#8d93aa", wire: "#8990aa", rule: "#39405a",
    box: "#161a28", boxStroke: "#5b6382", soft: "#222840", shell: "#10131e", shellStroke: "#2a3048", dash: "#5b6382",
    attn: { fill: "#2a3050", stroke: "#8990aa", color: "#fff" }, panel: "#10131e", moePanel: "#10131e", badge: "#3a4160", accent: "#ffc53d",
    hot: "#ffc53d", trail: "#9fb0ff", dim: "#333a54", faint: "#5d6480",
  },
};
// The theme of the render in progress. Set once at the top of each exported render, read by the primitives.
let T = THEMES.light;
const W = 1180;
const H = 920;
const CX = 270;
const RES_X = CX + 90;
const PANEL_X = 650;
const MAX_ROWS = 8;
// Vertical centre of each block, top to bottom.
const Y = {
  out: 95, linear: 150, final: 200, block_top: 240, add2: 275, ffn: 345,
  norm2: 410, add1: 470, attn: 545, norm1: 630, res1: 670, block_bot: 700,
  embed: 740, outer_bot: 780, tok: 830, sample: 885,
};
const ATTN_LONG = {
  GQA: "Grouped-query\nattention", MHA: "Multi-head\nattention",
  MQA: "Multi-query\nattention", MLA: "Multi-head latent\nattention",
};
const ATTN_TYPE = { sliding_attention: "Sliding window", linear_attention: "Linear attention", chunked_attention: "Chunked attention" };

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
export const f1 = (n) => +n.toFixed(1);

function crc32(text) {
  let crc = -1;
  for (const byte of new TextEncoder().encode(text)) {
    crc ^= byte;
    for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  return (crc ^ -1) >>> 0;
}

/** The model's two hue stops, and the one to write emphasis in on the current paper. */
function hueOf(arch) {
  const [deep, pale] = PALETTE[crc32(arch.title) % PALETTE.length];
  return { deep, pale, em: T.night ? pale : deep };
}

const typeLabel = (type, attn) => (type === "full_attention" ? attn : ATTN_TYPE[type] ?? type);
const attnLabel = (type, attn) =>
  type === "full_attention" ? ATTN_LONG[attn] : `${ATTN_TYPE[type]?.replace(/ attention$/, "") ?? type.replace(/_attention$/, "").replace(/_/g, " ")}\nattention`;

// ---------- primitives ----------

export function txt(x, y, s, size = 11, anchor = "middle", color = T.ink, weight = "normal", family = T.sans) {
  return `<text x="${x}" y="${f1(y)}" font-family="${family}" font-size="${size}" fill="${color}" font-weight="${weight}" text-anchor="${anchor}">${esc(s)}</text>`;
}

const linesTxt = (x, y, rows, size = 11, lead = 1.25, ...rest) =>
  rows.map((s, i) => txt(x, y + i * size * lead, s, size, ...rest)).join("");

/** Text with [..] spans in the accent colour. */
function rich(x, y, s, accent, size = 12) {
  const spans = s.split(/\[([^\]]*)\]/).map((p, i) => (i % 2 ? `<tspan fill="${accent}">${esc(p)}</tspan>` : esc(p))).join("");
  return `<text x="${x}" y="${f1(y)}" font-family="${T.sans}" font-size="${size}" fill="${T.ink}" font-weight="bold">${spans}</text>`;
}

const richLines = (x, y, rows, accent, size = 12, lead = 1.3) =>
  rows.map((s, i) => rich(x, y + i * size * lead, s, accent, size)).join("");

function box(cx, cy, w, h, label, { fill = T.box, stroke = T.boxStroke, color = T.ink, size = 10.5, rx = 5, dash = "" } = {}) {
  const rows = label.split("\n");
  const first = cy - (rows.length - 1) * size * 0.6 + size * 0.35;
  const rect = `<rect x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
  return rect + linesTxt(cx, first, rows, size, 1.2, "middle", color);
}

function path(d, { dotted = false, arrow = true, color = T.wire, width = 1.2 } = {}) {
  const dash = dotted ? ' stroke-dasharray="2,3"' : "";
  return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}"${dash}${arrow ? ' marker-end="url(#arrow)"' : ""}/>`;
}

const up = (x, from, to) => path(`M${x},${from} V${to}`);
const dotted = (x1, y1, x2, y2) => path(`M${x1},${y1} L${x2},${y2}`, { dotted: true, arrow: false });

function node(cx, cy, times = false, r = 8) {
  const k = r * 0.7;
  const cross = times
    ? `M${cx - k},${cy - k} L${cx + k},${cy + k} M${cx - k},${cy + k} L${cx + k},${cy - k}`
    : `M${cx - r},${cy} H${cx + r} M${cx},${cy - r} V${cy + r}`;
  return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${T.box}" stroke="${T.wire}"/>${path(cross, { arrow: false })}`;
}

function badge(x, y, label, fill) {
  const w = 8 + 7 * label.length;
  return `<rect x="${x - w / 2}" y="${y - 8}" width="${w}" height="16" rx="3" fill="${fill}"/>${txt(x, y + 4, label, 10, "middle", "#fff", "bold")}`;
}

/** A clickable block: `data-part` group with an accent ring when selected. */
function clickable(id, selected, [cx, cy, w, h], inner) {
  const label = esc(PARTS[id].label);
  const ring = selected === id
    ? `<rect x="${cx - w / 2 - 5}" y="${cy - h / 2 - 5}" width="${w + 10}" height="${h + 10}" rx="9" fill="${T.accent}" fill-opacity="0.1" stroke="${T.accent}" stroke-width="2.5"/>`
    : "";
  return `<g data-part="${id}" role="button" tabindex="0" aria-label="${label}" style="cursor:pointer"><title>${label}</title>${ring}${inner}</g>`;
}

const block = (id, selected, cx, cy, w, h, label, opts) =>
  clickable(id, selected, [cx, cy, w, h], box(cx, cy, w, h, label, opts));

// ---------- diagram parts ----------

/** Where the step overlay finds the column: block rectangles [cx, cy, w, h] by waypoint, the hop into each, and the two skips. */
export const COLUMN = {
  cx: CX, resX: RES_X, width: W, height: H,
  blocks: {
    tok: [CX, Y.tok, 110, 22], embed: [CX, Y.embed, 150, 22], norm1: [CX, Y.norm1, 110, 22], attn: [CX, Y.attn, 160, 58],
    add1: [CX, Y.add1, 16, 16], norm2: [CX, Y.norm2, 110, 22], ffn: [CX, Y.ffn, 120, 26], add2: [CX, Y.add2, 16, 16],
    final_norm: [CX, Y.final, 130, 22], head: [CX, Y.linear, 130, 22], out: [CX, Y.out - 8, 0, 0],
  },
  hops: {
    tok: [Y.sample - 12, Y.tok + 11], embed: [Y.tok - 11, Y.embed + 11], norm1: [Y.embed - 11, Y.norm1 + 11],
    attn: [Y.norm1 - 11, Y.attn + 29], add1: [Y.attn - 29, Y.add1 + 8], norm2: [Y.add1 - 8, Y.norm2 + 11],
    ffn: [Y.norm2 - 11, Y.ffn + 13], add2: [Y.ffn - 13, Y.add2 + 8], final_norm: [Y.add2 - 8, Y.final + 11],
    head: [Y.final - 11, Y.linear + 11], out: [Y.linear - 11, Y.out],
  },
  skips: { add1: `M${CX},${Y.res1} H${RES_X} V${Y.add1} H${CX + 9}`, add2: `M${CX},${Y.add1 - 30} H${RES_X} V${Y.add2} H${CX + 9}` },
};

function modelColumn(arch, layer, dark, sel) {
  const c = CX;
  const y = Y;
  const hops = Object.values(COLUMN.hops);
  const blockH = y.block_bot - y.block_top;
  const norm = normKind(arch);
  return [
    `<rect x="${c - 140}" y="110" width="280" height="${y.outer_bot - 110}" rx="16" fill="${T.shell}" stroke="${T.shellStroke}"/>`,
    `<rect x="${c - 100}" y="${y.block_top}" width="200" height="${blockH}" rx="14" fill="url(#block)" stroke="${dark}"/>`,
    block("head", sel, c, y.linear, 130, 22, "Linear output layer"),
    block("final_norm", sel, c, y.final, 130, 22, `Final ${norm}`),
    node(c, y.add2),
    block("ffn", sel, c, y.ffn, 120, 26, layer.mlpType === "moe" ? "MoE" : "Feed forward", { fill: T.soft }),
    block("norm2", sel, c, y.norm2, 110, 22, `${norm} 2`),
    node(c, y.add1),
    block("attn", sel, c, y.attn, 160, 58, attnLabel(layer.attnType, arch.attn), T.attn),
    block("norm1", sel, c, y.norm1, 110, 22, `${norm} 1`),
    block("embed", sel, c, y.embed, 150, 22, "Token embedding layer"),
    box(c, y.tok, 110, 22, "Tokenized text"),
    txt(c, y.sample, "Sample input text", 12, "middle", T.ink, "normal", T.mono),
    box(c - 185, y.attn, 76, 22, arch.pos),
    path(`M${c - 147},${y.attn} H${c - 81}`),
    txt(c - 120, y.block_top + blockH / 2, `${arch.dims.layers}×`, 15, "middle", dark, "bold"),
    path(COLUMN.skips.add1),
    path(COLUMN.skips.add2),
    ...hops.map(([from, to]) => up(c, from, to)),
  ].join("");
}

/** MTP and vision tower are not on the main path; draw them at the left only when the checkpoint has them. */
function sideModules(arch, sel) {
  const has = (id) => arch.globals[id].length > 0;
  return [
    has("mtp") ? block("mtp", sel, 70, Y.linear, 96, 34, "MTP head\n(speculative)", { stroke: T.dash, dash: "4,3" }) + dotted(118, Y.linear, CX - 65, Y.linear) : "",
    has("vision") ? block("vision", sel, 70, Y.final + 30, 96, 34, "Vision tower\n(images)", { stroke: T.dash, dash: "4,3" }) : "",
  ].join("");
}

function callouts(arch, layer, dark) {
  const { dims } = arch;
  const c = CX;
  const x = CX + 160;
  const heads = arch.attn === "MLA"
    ? [`[${dims.heads}] heads, KV latent [${dims.kvLatent}]`, `q/k head dim [${dims.headDim}], v [${dims.vHeadDim}]`]
    : [`[${dims.heads}] Q heads, [${dims.kvHeads}] KV heads`, `head dim [${dims.headDim}]`];
  const kinds = new Set(arch.layers.map((l) => l.attnType));
  if (arch.slidingWindow && (kinds.has("sliding_attention") || kinds.size === 1)) heads.push(`sliding window [${arch.slidingWindow}]`);
  const parts = [
    dotted(c + 65, Y.linear, x - 5, Y.linear - 20),
    rich(x, Y.linear - 16, `Vocabulary size of [${short(dims.vocab)}]`, dark),
    dotted(c + 80, Y.attn, x - 5, Y.attn),
    richLines(x, Y.attn - 4, heads, dark),
    dotted(c + 75, Y.embed, x - 5, Y.embed + 20),
    richLines(x, Y.embed + 24, ["Embedding dimension", `of [${fmtInt(dims.hidden)}]`], dark),
  ];
  if (dims.context) {
    parts.push(richLines(20, 640, ["Supported", "context length", `of [${short(dims.context)}] tokens`], dark), dotted(60, 627, c - 185, Y.attn + 11));
  }
  const notes = [];
  if (arch.loops > 1) notes.push([`[${dims.layers}]× distinct layers;`, `[${dims.layers * arch.loops}]× total layers`]);
  const dense = arch.layers.filter((l) => l.mlpType === "dense").length;
  if (arch.moe && dense) {
    const leading = arch.layers.slice(0, dense).every((l) => l.mlpType === "dense");
    notes.push([`${leading ? "First " : ""}[${dense}] layer(s)`, "use dense FFN" + (dims.ffnDim ? "," : ""), ...(dims.ffnDim ? [`hidden [${fmtInt(dims.ffnDim)}]`] : [])]);
  }
  let top = 715;
  for (const rows of notes) {
    parts.push(richLines(20, top, rows, dark, 11));
    top += rows.length * 15 + 12;
  }
  return parts.join("");
}

function swigluPanel(arch, dark) {
  const x = PANEL_X;
  const t = 110;
  const { act, ffnDim } = arch.dims;
  const actName = act === "silu" ? "SiLU" : act;
  const module = act === "silu" ? "SwiGLU" : `gated ${act}`;
  // ponytail: assumes a gated FFN (SwiGLU-like); an ungated GELU MLP needs a manual edit.
  return [
    txt(x, t - 10, `FeedForward (${module}) module`, 12, "start", T.ink, "bold"),
    `<rect x="${x}" y="${t}" width="300" height="230" rx="10" fill="${T.panel}" stroke="${T.wire}" stroke-dasharray="3,3"/>`,
    box(x + 150, t + 40, 110, 22, "Linear layer"),
    node(x + 150, t + 85, true),
    box(x + 90, t + 130, 110, 22, `${actName} activation`),
    box(x + 210, t + 130, 100, 22, "Linear layer"),
    box(x + 90, t + 180, 100, 22, "Linear layer"),
    path(`M${x + 150},${t + 225} V${t + 205} M${x + 90},${t + 205} H${x + 210}`, { arrow: false }),
    up(x + 90, t + 205, t + 191), up(x + 210, t + 205, t + 141), up(x + 90, t + 169, t + 141),
    path(`M${x + 90},${t + 119} V${t + 85} H${x + 142}`),
    path(`M${x + 210},${t + 119} V${t + 85} H${x + 158}`),
    up(x + 150, t + 77, t + 51), up(x + 150, t + 29, t + 8),
    ffnDim ? rich(x, t + 260, `Intermediate projection size of [${fmtInt(ffnDim)}]`, dark) : "",
    dotted(CX + 60, Y.ffn, x, t + 115),
  ].join("");
}

function resourceText(arch, dark, x, y) {
  const m = arch.moe;
  const rows = [`• [${m.experts}] experts, [${m.topK}] routed`, `  + [${m.shared}] shared active per token`];
  if (m.expertDim) rows.push(`• expert hidden size [${fmtInt(m.expertDim)}]`);
  const total = totalParams(arch);
  if (total) rows.push(`• model size [${fmtParams(total)}]`, `• only [${fmtParams(arch.params.activeCore)}] active per token`, "  (excl. embeddings)");
  return txt(x, y, "Resource savings:", 12, "start", dark, "bold") + richLines(x, y + 18, rows, dark, 11);
}

function moePanel(arch, dark) {
  const x = PANEL_X;
  const t = 110;
  const mid = x + 150;
  return [
    `<rect x="${x}" y="${t}" width="300" height="260" rx="12" fill="${T.moePanel}" stroke="${dark}" stroke-width="1.5" stroke-dasharray="3,3"/>`,
    txt(x + 285, t + 28, "MoE layer", 14, "end", T.ink, "bold"),
    node(mid, t + 60), up(mid, t + 52, t + 12),
    box(x + 70, t + 140, 105, 24, "Feed forward", { fill: T.soft }),
    txt(mid, t + 144, "• • •", 14),
    box(x + 230, t + 140, 105, 24, "Feed forward", { fill: T.soft }),
    badge(x + 112, t + 156, "1", T.badge),
    badge(x + 272, t + 156, String(arch.moe.experts), T.night ? T.badge : dark),
    path(`M${x + 70},${t + 128} L${mid - 6},${t + 66}`),
    path(`M${x + 230},${t + 128} L${mid + 6},${t + 66}`),
    box(mid, t + 215, 80, 24, "Router", { stroke: dark }),
    path(`M${mid},${t + 203} L${x + 70},${t + 152}`),
    path(`M${mid},${t + 203} L${x + 230},${t + 152}`),
    up(mid, t + 255, t + 227),
    dotted(CX + 60, Y.ffn, x, t + 140),
    resourceText(arch, dark, x + 315, t + 20),
  ].join("");
}

function patternPanel(arch, layer, dark) {
  const { pattern, layers, attn } = arch;
  if (!pattern) return "";
  const p = pattern.cycle.length;
  const kinds = [...new Set(layers.map((l) => l.attnType))];
  const steady = layers.length - p;
  const rows = pattern.cycle.slice(0, MAX_ROWS).map((type, i) => {
    const mlpType = i === layer.index % p ? layer.mlpType : layers[steady + i].mlpType;
    const mlp = mlpType === "moe" ? "MoE" : "FFN";
    return `Layer ${i + 1}: ${typeLabel(type, attn)} → ${mlp}`;
  });
  if (p > MAX_ROWS) rows.push("…");
  rows.push(`Repeat ×${pattern.repeat}`);
  const hot = Math.min(layer.index % p, MAX_ROWS);
  const total = kinds.map((k) => `${layers.filter((l) => l.attnType === k).length}× ${typeLabel(k, attn)}`).join("   ");
  const top = 468;
  return [
    `<rect x="${PANEL_X - 8}" y="${top + hot * 15 - 12}" width="300" height="17" rx="4" fill="${T.accent}" fill-opacity="0.14" stroke="${T.accent}"/>`,
    txt(PANEL_X, 440, `${pattern.ratio} ratio`, 13, "start", T.ink, "bold", T.mono),
    path(`M${PANEL_X},448 H${PANEL_X + 280}`, { arrow: false, color: T.rule }),
    linesTxt(PANEL_X, top, rows, 12, 1.25, "start", T.ink, "normal", T.mono),
    txt(PANEL_X, top + (rows.length + 1) * 15, total, 12, "start", dark, "bold"),
  ].join("");
}

function defs(hue) {
  const stops = T.night
    ? `<stop offset="0" stop-color="${hue.pale}" stop-opacity="0.42"/><stop offset="1" stop-color="${hue.deep}" stop-opacity="0.2"/>`
    : `<stop offset="0" stop-color="${hue.deep}"/><stop offset="1" stop-color="${hue.pale}"/>`;
  return `<marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${T.wire}"/></marker>`
    + `<linearGradient id="block" x1="0" y1="0" x2="0" y2="1">${stops}</linearGradient>`;
}

function heading(arch, title, hue) {
  const total = totalParams(arch);
  const subtitle = total ? `${fmtParams(total)} params total · ${fmtParams(arch.params.activeCore)} active per token (excl. embeddings)` : "";
  return txt(40, 52, title || arch.title, 30, "start", hue.em, "bold") + txt(40, 78, subtitle, 13, "start", T.sub);
}

/**
 * The static architecture diagram, and the only thing the downloads use.
 * `layer` is a decoder layer index, `part` a PARTS id to outline (or null), `theme` "light" (the export) or "night" (the page).
 */
export function renderSvg(arch, { layer = 0, part = null, title, theme = "light" } = {}) {
  T = THEMES[theme];
  const hue = hueOf(arch);
  const current = arch.layers[layer] ?? arch.layers[0];
  const sidePanel = current.mlpType === "moe" && arch.moe ? moePanel(arch, hue.em) : swigluPanel(arch, hue.em);
  const body = [
    heading(arch, title, hue),
    modelColumn(arch, current, hue.em, part),
    sideModules(arch, part),
    callouts(arch, current, hue.em),
    sidePanel,
    patternPanel(arch, current, hue.em),
  ].join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`
    + `<defs>${defs(hue)}</defs>`
    + `<rect width="${W}" height="${H}" fill="${T.paper}"/>${body}</svg>`;
}

/** The pieces the step-through view composes around its stage: the night theme, the model hue, and the column without callouts. */
export function columnParts(arch, { layer = 0, title } = {}) {
  T = THEMES.night;
  const hue = hueOf(arch);
  const current = arch.layers[layer] ?? arch.layers[0];
  return { theme: T, hue, defs: defs(hue), heading: heading(arch, title, hue), column: modelColumn(arch, current, hue.em, null) + sideModules(arch, null) };
}
