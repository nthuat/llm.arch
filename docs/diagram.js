// Pure: Arch -> SVG string (a Raschka-style architecture sketch). Port of arch_svg.py.
import { PARTS, fmtInt, fmtParams, short, totalParams } from "./arch.js";
import { kindName } from "./effects.js";
import { INSETS } from "./insets.js";
import { ATTN_TYPE, MAX_ROWS, layoutOf, place } from "./layout.js";

const PALETTE = [
  ["#1b5e20", "#a5d6a7"], ["#0d47a1", "#90caf9"], ["#4a148c", "#ce93d8"],
  ["#006064", "#80deea"], ["#bf360c", "#ffcc80"],
];
const SANS = "Helvetica, Arial, sans-serif";
const MONO = "Menlo, Consolas, monospace";
// LIGHT is the exported paper. NIGHT is the on-page skin. Same geometry, different inks.
const LIGHT = {
  night: false, sans: SANS, mono: MONO, paper: "#fff", ink: "#111", sub: "#666", wire: "#333", rule: "#999",
  box: "#fff", boxStroke: "#555", soft: "#e8e8e8", shell: "#dedede", shellStroke: "#999", dash: "#777",
  attn: { fill: "#555", stroke: "#333", color: "#fff" }, panel: "#efefef", moePanel: "#fff", badge: "#222", accent: "#e11d48",
};
// Tokens beyond the paper's: `hot`..`faint` and `mark` are read by the page skins only. `mark` is the page's "current" colour.
const THEMES = {
  light: LIGHT,
  night: {
    night: true, sans: `'Space Grotesk', ${SANS}`, mono: `'JetBrains Mono', ${MONO}`, paper: "#0b0d15", ink: "#e9ebf5", sub: "#8d93aa", wire: "#8990aa", rule: "#39405a",
    box: "#161a28", boxStroke: "#5b6382", soft: "#222840", shell: "#10131e", shellStroke: "#2a3048", dash: "#5b6382",
    attn: { fill: "#2a3050", stroke: "#8990aa", color: "#fff" }, panel: "#10131e", moePanel: "#10131e", badge: "#3a4160", accent: "#ffc53d",
    hot: "#ffc53d", trail: "#9fb0ff", dim: "#333a54", faint: "#5d6480",
    hotSoft: "rgba(255,197,61,0.16)", hotWash: "rgba(255,197,61,0.25)", onHot: "#fff", tokenRing: "#fff", mark: "#ffc53d",
  },
  // The light page: the paper's inks, the page's fonts, and the page's amber turned dark enough to read on white.
  day: {
    ...LIGHT, sans: `'Space Grotesk', ${SANS}`, mono: `'JetBrains Mono', ${MONO}`, shell: "#eef0f7", shellStroke: "#b7bdd0",
    accent: "#a24a08", hot: "#a24a08", trail: "#4352c8", dim: "#7d849c", faint: "#646a82",
    hotSoft: "rgba(217,119,6,0.12)", hotWash: "rgba(217,119,6,0.22)", onHot: "#111", tokenRing: "#fff", mark: "#a24a08",
  },
};
// The theme of the render in progress. Set once at the top of each exported render, read by the primitives.
let T = THEMES.light;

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

const typeLabel = (type, attn, arch) => kindName(arch, type) ?? (type === "full_attention" ? attn : ATTN_TYPE[type] ?? type);

// ---------- primitives ----------

export function txt(x, y, s, size = 11, anchor = "middle", color = T.ink, weight = "normal", family = T.sans) {
  return `<text x="${x}" y="${f1(y)}" font-family="${family}" font-size="${size}" fill="${color}" font-weight="${weight}" text-anchor="${anchor}">${esc(s)}</text>`;
}

const linesTxt = (x, y, rows, size = 11, lead = 1.25, ...rest) =>
  rows.map((s, i) => txt(x, y + i * size * lead, s, size, ...rest)).join("");

/** A paper-coloured outline so a dotted leader passing under a label does not strike through it. */
const HALO = () => ` stroke="${T.paper}" stroke-width="3" stroke-linejoin="round" paint-order="stroke"`;

/** Text with [..] spans in the accent colour. */
function rich(x, y, s, accent, size = 12, halo = false) {
  const spans = s.split(/\[([^\]]*)\]/).map((p, i) => (i % 2 ? `<tspan fill="${accent}">${esc(p)}</tspan>` : esc(p))).join("");
  return `<text x="${x}" y="${f1(y)}" font-family="${T.sans}" font-size="${size}" fill="${T.ink}" font-weight="bold"${halo ? HALO() : ""}>${spans}</text>`;
}

const richLines = (x, y, rows, accent, size = 12, lead = 1.3, halo = false) =>
  rows.map((s, i) => rich(x, y + i * size * lead, s, accent, size, halo)).join("");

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

const LOOKS = { plain: () => ({}), soft: () => ({ fill: T.soft }), attn: () => T.attn, gr: (em) => ({ color: em }) };

function drawRow(r, sel, em) {
  if (r.kind === "add") return node(r.x, r.y);
  if (r.kind === "text") return r.label ? txt(r.x, r.y, r.label, 12, "middle", T.ink, "normal", T.mono) : "";
  const opts = LOOKS[r.look](em);
  return r.part ? block(r.part, sel, r.x, r.y, r.w, r.h, r.label, opts) : box(r.x, r.y, r.w, r.h, r.label, opts);
}

function modelColumn(p, dark, sel) {
  const { shell, block: n } = p;
  return [
    `<rect x="${shell.x}" y="${shell.y}" width="${shell.w}" height="${shell.h}" rx="16" fill="${T.shell}" stroke="${T.shellStroke}"/>`,
    `<rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="14" fill="url(#block)" stroke="${dark}"/>`,
    ...[...p.rows].reverse().map((r) => drawRow(r, sel, dark)),
    ...p.sides.map((s) => box(s.x, s.y, s.w, s.h, s.label) + path(`M${s.arrow[0]},${s.y} H${s.arrow[1]}`)),
    txt(n.labelX, n.labelY, n.label, 15, "middle", dark, "bold"),
    ...p.skips.map((k) => path(k.d) + (k.read ? path(k.read) + `<circle cx="${k.dot[0]}" cy="${k.dot[1]}" r="2.6" fill="${T.wire}"/>` : "")),
    ...p.links.map(([from, to]) => up(p.cx, from, to)),
    ...p.tags.map((t) => `<text transform="translate(${t.x},${f1(t.y)}) rotate(-90)" font-family="${T.sans}" font-size="10.5" font-weight="bold" fill="${T.ink}" text-anchor="middle"${HALO()}>${esc(t.text)}</text>`),
  ].join("");
}

/** MTP and vision tower are not on the main path; draw them at the left only when the checkpoint has them. */
function sideModules(p, sel) {
  return p.modules.map((m) => block(m.part, sel, m.x, m.y, m.w, m.h, m.label, { stroke: T.dash, dash: "4,3" })
    + (m.link ? dotted(m.x + m.w / 2, m.y, m.linkTo, m.y) : "")).join("");
}

function callouts(p, dark, halo) {
  return p.callouts.map((c) => {
    const text = richLines(c.x, c.y, c.lines, dark, c.size, 1.3, halo && !c.note);
    if (c.note) return text;
    const lead = dotted(...c.leader);
    return c.side === "right" ? lead + text : text + lead;
  }).join("");
}

function swigluPanel({ x, y: t }, { arch, dark, anchor }) {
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
    dotted(anchor.x + anchor.w / 2, anchor.y, x, t + 115),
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

function moePanel({ x, y: t }, { arch, dark, anchor }) {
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
    dotted(anchor.x + anchor.w / 2, anchor.y, x, t + 140),
    resourceText(arch, dark, x + 315, t + 20),
  ].join("");
}

/** The layers at cycle position i, numbered from 0 like the layer strip. */
function cycleLayers(i, p, repeat) {
  const at = Array.from({ length: repeat }, (_, r) => i + r * p);
  if (at.length === 1) return `Layer ${at[0]}`;
  return `Layers ${at.length <= 3 ? at.join(", ") : `${at[0]}, ${at[1]}, …, ${at.at(-1)}`}`;
}

function patternPanel({ x, y: head }, { arch, layer, dark }) {
  const { pattern, layers, attn } = arch;
  const p = pattern.cycle.length;
  const kinds = [...new Set(layers.map((l) => l.attnType))];
  const steady = layers.length - p;
  const rows = pattern.cycle.slice(0, MAX_ROWS).map((type, i) => {
    const mlpType = i === layer.index % p ? layer.mlpType : layers[steady + i].mlpType;
    const mlp = mlpType === "moe" ? "MoE" : "FFN";
    return `${cycleLayers(i, p, pattern.repeat)}: ${typeLabel(type, attn, arch)} → ${mlp}`;
  });
  if (p > MAX_ROWS) rows.push("…");
  rows.push(`Repeat ×${pattern.repeat}`);
  const hot = Math.min(layer.index % p, MAX_ROWS);
  const total = kinds.map((k) => `${layers.filter((l) => l.attnType === k).length}× ${typeLabel(k, attn, arch)}`).join("   ");
  const top = head + 28;
  const width = Math.max(300, Math.ceil(Math.max(...rows.map((r) => r.length)) * 7.3) + 16);
  // The page skins mark the layer in the page's "current" colour. The light export uses the model's own hue, so the mark does not read as an error.
  const mark = T.mark ?? dark;
  return [
    `<rect x="${x - 8}" y="${top + hot * 15 - 12}" width="${width}" height="17" rx="4" fill="${mark}" fill-opacity="0.14" stroke="${mark}"/>`,
    txt(x + width, top + hot * 15, `← layer ${layer.index}`, 12, "start", mark, "bold"),
    txt(x, head, `${pattern.ratio} ratio`, 13, "start", T.ink, "bold", T.mono),
    path(`M${x},${head + 8} H${x + 280}`, { arrow: false, color: T.rule }),
    linesTxt(x, top, rows, 12, 1.25, "start", T.ink, "normal", T.mono),
    txt(x, top + (rows.length + 1) * 15, total, 12, "start", dark, "bold"),
  ].join("");
}

const KIT = { theme: () => T, esc, txt, box, path, dotted, node, up, rich, richLines, linesTxt };
const mechanismPainters = Object.fromEntries(Object.entries(INSETS).map(([id, inset]) => [id, (frame, ctx) => inset.draw(KIT, frame, ctx)]));
const PAINTERS = { swiglu: swigluPanel, moe: moePanel, pattern: patternPanel, ...mechanismPainters };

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
 * `layer` is a decoder layer index, `part` a PARTS id to outline (or null), `theme` "light" (the export), or "night" or "day" (the page).
 */
/** `strip`: the page shows a layer strip beside the diagram, so the layer-pattern panel is left out. */
export function renderSvg(arch, { layer = 0, part = null, title, theme = "light", strip = false } = {}) {
  T = THEMES[theme];
  const hue = hueOf(arch);
  const current = arch.layers[layer] ?? arch.layers[0];
  const layout = layoutOf(arch, layer, PAINTERS);
  const p = place(strip ? { ...layout, insets: layout.insets.filter((s) => s.id !== "pattern") } : layout);
  const insets = p.insets.map((s) => s.draw({ x: s.x, y: s.y, w: s.w, h: s.h }, { arch, layer: current, dark: hue.em, anchor: s.anchorRow }));
  const body = [
    heading(arch, title, hue),
    modelColumn(p, hue.em, part),
    sideModules(p, part),
    callouts(p, hue.em, arch.mechanisms.length > 0),
    ...insets,
  ].join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${p.width}" height="${p.height}" viewBox="0 0 ${p.width} ${p.height}">`
    + `<defs>${defs(hue)}</defs>`
    + `<rect width="${p.width}" height="${p.height}" fill="${T.paper}"/>${body}</svg>`;
}

/** The pieces the step-through view composes around its stage: the page theme, the model hue, and the column without callouts. */
export function columnParts(arch, { layer = 0, title, theme = "night" } = {}) {
  T = THEMES[theme];
  const hue = hueOf(arch);
  const p = place(layoutOf(arch, layer));
  return { theme: T, hue, defs: defs(hue), heading: heading(arch, title, hue), column: modelColumn(p, hue.em, null) + sideModules(p, null) };
}

/**
 * A picture of one layer's decoder block for a design card or a hover preview: the page diagram cropped
 * to the block and its side boxes, with the callouts, insets and heading left out.
 */
export function thumbnailSvg(arch, layer, theme = "night") {
  T = THEMES[theme];
  const hue = hueOf(arch);
  const layout = layoutOf(arch, layer, PAINTERS);
  const p = place({ ...layout, insets: [], callouts: [], modules: [] });
  const pad = 8;
  const left = Math.min(p.block.x, ...p.sides.map((s) => s.x - s.w / 2)) - pad;
  const right = p.block.x + p.block.w + pad;
  const top = p.block.y - pad;
  const bottom = p.block.y + p.block.h + pad;
  const [w, h] = [right - left, bottom - top];
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${f1(w)}" height="${f1(h)}" viewBox="${f1(left)} ${f1(top)} ${f1(w)} ${f1(h)}">`
    + `<defs>${defs(hue)}</defs>${modelColumn(p, hue.em, null)}${sideModules(p, null)}</svg>`;
}
