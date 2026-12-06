// Pure: Arch -> the figure, as an SVG string. The stack on the left, zoom panels on the right, joined by hairline brackets.
// Every part is measured first and placed here; nothing draws by reading state another part left behind.
import { fmtInt, fmtParams, totalParams } from "./arch.js";
import { iconOf } from "./icon.js";
import { attnNames, headsKey } from "./names.js";
import { PANEL_W, panelsOf } from "./panels.js";
import { STEP_AT, stackOf } from "./stack.js";
import { FONT, THEMES, kindColor, f1, line, monoW, rect, rich, sansW, text, tint, wash } from "./svg.js";

/** The canvas is as wide as the step-through view's, so the page shows both at the same scale: about 0.75 beside the layer ruler at 1440. */
export const W = 1180;
const MARGIN = 32;
const PANEL_X = W - MARGIN - PANEL_W;
const PANEL_GAP = 16;
const HEADER_H = 164;
const STACK_X = MARGIN;

// ---------- header and legend ----------

/** The title at 30 px, or smaller down to 18 px if it is long, or cut with an ellipsis if even that is too wide. */
function titleText(T, s) {
  const room = W - 2 * MARGIN;
  let size = Math.max(18, Math.min(30, (30 * room) / sansW(s, 30)));
  let shown = s;
  while (shown.length > 1 && sansW(shown, size) > room) shown = `${shown.slice(0, -2)}…`;
  return text(T, MARGIN, 54, shown, { size, weight: 700 });
}

function header(T, arch, title) {
  const d = arch.dims;
  const m = arch.moe;
  const out = [titleText(T, title || arch.title)];
  const { vision, mtp } = arch.params.byPart;
  const extra = [vision ? `vision tower [${fmtParams(vision)}] embeds the image tokens` : "", mtp ? `off the token path: MTP head [${fmtParams(mtp)}]` : ""];
  out.push(rich(T, MARGIN, 80, [paramsLine(arch), ...extra.filter(Boolean)].join(" · "), { size: 14 }));
  const cells = [
    ["LAYERS", fmtInt(d.layers)], ["HIDDEN", fmtInt(d.hidden)],
    [headsKey(arch), arch.attn === "MLA" ? `${d.heads} · latent ${d.kvLatent ?? "?"}` : `${d.heads} q · ${d.kvHeads} kv × ${d.headDim}`],
    ["EXPERTS", m ? `${m.experts} · top ${m.topK}${m.shared ? ` + ${m.shared}` : ""}` : "dense"],
    ["VOCAB", fmtInt(d.vocab)], ["CONTEXT", d.context ? fmtInt(d.context) : "?"], ["WEIGHTS", arch.quant ? arch.quant.method.toUpperCase() : "BF16"],
  ];
  const y = 98;
  out.push(line(MARGIN, y, W - MARGIN, y, T.hair2, 1), line(MARGIN, y + 58, W - MARGIN, y + 58, T.hair, 1));
  const widths = cells.map(([k, v]) => Math.max(monoW(k, FONT.label) + k.length, monoW(v, 17)) + 36);
  const spare = Math.max(0, (W - 2 * MARGIN - widths.reduce((a, b) => a + b, 0)) / cells.length);
  let x = MARGIN;
  cells.forEach(([k, v], i) => {
    if (i) out.push(line(x - 16, y + 12, x - 16, y + 48, T.hair, 1));
    out.push(text(T, x, y + 22, k, { size: FONT.label, mono: true, fill: T.quiet, ls: 1 }), text(T, x, y + 45, v, { size: 17, mono: true }));
    x += widths[i] + spare;
  });
  return { h: HEADER_H, svg: out.join("") };
}

/** "56.82B parameters · 2.81B active per token", with the numbers marked for the mono face. */
// The embedding bucket holds the output layer too (PARTS.head), so the active count leaves out both.
const paramsLine = (arch) => `[${fmtParams(totalParams(arch))}] parameters · {${fmtParams(arch.params.activeCore)}} active per token, excl. embeddings and LM head`;

function legendItems(T, arch) {
  const kinds = [...new Set(arch.layers.map((l) => l.attnType))];
  const kindItems = kinds.map((k) => {
    const name = attnNames(arch, k).short;
    return [kindColor(T, k), /attention|DeltaNet|window|Chunked/i.test(name) ? name : `${name} attention`];
  });
  return [...kindItems, [T.op.ffn, "feed-forward / experts"], [T.op.norm, "norm"], [T.op.embed, "embedding / head"], [T.op.resid, "residual stream"], [T.amber, "used by one token"]];
}

const swatch = (T, x, y, c) => rect(x, y - 9, 10, 10, { fill: c === T.amber ? c : wash(T, c, 0.18), stroke: c, rx: 2 });
const LEGEND_ROW = 18;

const LEGEND_SIZE = 12;
const entry = (T, x, y, [c, label]) => swatch(T, x, y, c) + text(T, x + 16, y, label, { size: LEGEND_SIZE, fill: T.muted });
const legendTitle = (T, x, y) => text(T, x, y, "COLOUR = OPERATION", { size: FONT.label, mono: true, fill: T.quiet, ls: 1 });
const COLUMN_W = 214;
/**
 * Where the legend goes, as a box the figure can check against its other parts, and how it draws itself.
 * "below": two columns under the stack, beside the panels. "row": one line under everything, when the panels leave no room.
 */
function legendBoxFor(items, { stackBottom, panelsBottom }) {
  const rows = 24 + (Math.ceil(items.length / 2) - 1) * LEGEND_ROW + 6;
  if (panelsBottom - stackBottom >= rows + 14) {
    const y = stackBottom + 24;
    const perColumn = Math.ceil(items.length / 2);
    return {
      place: "below", x: MARGIN, y: stackBottom + 10, w: 2 * COLUMN_W, h: rows,
      draw: (T, list) => legendTitle(T, MARGIN, y) + list.map((it, i) => entry(T, MARGIN + Math.floor(i / perColumn) * COLUMN_W, y + 24 + (i % perColumn) * LEGEND_ROW, it)).join(""),
    };
  }
  return {
    place: "row", x: MARGIN, w: W - 2 * MARGIN,
    draw(T, list) {
      let x = MARGIN;
      return list.map((it) => { const s = entry(T, x, this.y + 12, it); x += 16 + sansW(it[1], LEGEND_SIZE) + 22; return s; }).join("");
    },
  };
}

// ---------- connectors ----------

/**
 * Solid hairlines from each part's box to a bracket beside its panel. Elbows sit in the gutter, ordered so no two cross.
 * An anchor with a `lead` leaves its box downward and turns at that height, under a box that stands to its right.
 */
function connectors(T, items) {
  const bx = PANEL_X - 12;
  const elbows = [bx - 46, bx - 32, bx - 18];
  const placed = items.map((it) => {
    const ay = it.a.lead ?? it.a.y + it.a.h / 2;
    return { ...it, ay, ty: Math.min(Math.max(ay, it.p.y + 14), it.p.y + it.p.h - 14) };
  });
  const ups = placed.filter((c) => c.ty < c.ay - 0.5).sort((a, b) => a.ty - b.ty);
  const downs = placed.filter((c) => c.ty > c.ay + 0.5).sort((a, b) => b.ty - a.ty);
  ups.forEach((c, i) => { c.ex = elbows[i]; });
  downs.forEach((c, i) => { c.ex = elbows[i]; });
  return placed.map((c) => {
    const stroke = tint(c.color, 0.6);
    const start = c.a.lead === undefined ? `M${f1(c.a.x)} ${f1(c.ay)}` : `M${f1(c.a.x)} ${f1(c.a.y)} V${f1(c.ay)}`;
    const d = c.ex === undefined ? `${start} H${bx}` : `${start} H${c.ex} V${f1(c.ty)} H${bx}`;
    const y1 = c.p.y + 10;
    const y2 = c.p.y + c.p.h - 10;
    return `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="1"/><circle cx="${f1(c.a.x)}" cy="${f1(c.a.lead === undefined ? c.ay : c.a.y)}" r="2.6" fill="${tint(c.color, 0.9)}"/>`
      + `<path d="M${bx + 6} ${f1(y1)} H${bx} V${f1(y2)} H${bx + 6}" fill="none" stroke="${stroke}" stroke-width="1"/>`;
  }).join("");
}

// ---------- the figure ----------

/**
 * The whole figure, laid out. `rects` are the boxes the parts occupy in the canvas, for checking that none overlaps another.
 * @returns {{ w: number, h: number, svg: string, rects: { header: object, stack: object, panels: object[], legend: object } }}
 */
export function figureOf(arch, layerIndex, T, { part = null, title } = {}) {
  const head = header(T, arch, title);
  const panels = panelsOf(arch, layerIndex, T);
  let y = head.h;
  const placed = panels.map((p) => { const r = { p, x: PANEL_X, y, w: PANEL_W, h: p.h }; y += p.h + PANEL_GAP; return r; });
  const panelsBottom = y - PANEL_GAP;
  const stack = stackOf(arch, layerIndex, T, { glosses: true, selected: part });
  // The stack starts right under the header, so the first screen of the page shows the drawn block.
  const stackY = head.h;
  const items = legendItems(T, arch);
  const legend = legendBoxFor(items, { stackBottom: stackY + stack.h, panelsBottom });
  const h = Math.ceil(Math.max(panelsBottom, stackY + stack.h) + (legend.place === "row" ? 64 : 30));
  if (legend.place === "row") Object.assign(legend, { y: h - 38, h: 18 });
  const svg = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${h}" viewBox="0 0 ${W} ${h}">`,
    rect(0, 0, W, h, { fill: T.paper }),
    head.svg,
    `<g transform="translate(${STACK_X} ${f1(stackY)})">${stack.svg}</g>`,
    connectors(T, placed.map(({ p, y: py, h: ph }) => {
      const { x, y: ay, h: ah, lead } = stack.anchors[p.id];
      return { a: { x: STACK_X + x, y: stackY + ay, h: ah, lead: lead === undefined ? undefined : stackY + lead }, p: { y: py, h: ph }, color: p.color };
    })),
    placed.map(({ p, y: py }) => p.draw(PANEL_X, py, PANEL_W)).join(""),
    legend.draw(T, items),
    "</svg>",
  ].join("");
  return {
    w: W, h, svg,
    rects: {
      header: { x: 0, y: 0, w: W, h: head.h },
      stack: { x: STACK_X, y: stackY, w: stack.w, h: stack.h },
      panels: placed.map(({ p, x, y: py, w, h: ph }) => ({ id: p.id, x, y: py, w, h: ph, needs: p.needs })),
      legend: { place: legend.place, x: legend.x, y: legend.y, w: legend.w, h: legend.h },
    },
  };
}

/**
 * The static architecture figure, and the only thing the downloads use.
 * `layer` is a decoder layer index and `part` a PARTS id to ring (null for none). `theme` is "day" (the download and the light page) or "night".
 */
export function renderSvg(arch, { layer = 0, part = null, title, theme = "day" } = {}) {
  return figureOf(arch, layer, THEMES[theme], { part, title }).svg;
}

/** The pieces the step-through view composes around its stage: the page theme, its heading, and the column, drawn in the frame `columnGeometry` describes. */
export function columnParts(arch, { layer = 0, title, theme = "night" } = {}) {
  const T = THEMES[theme];
  const stack = stackOf(arch, layer, T, { glosses: false });
  const heading = text(T, STEP_AT.x, 54, title || arch.title, { size: 30, weight: 700 }) + rich(T, STEP_AT.x, 80, paramsLine(arch), { size: FONT.sentence });
  return { theme: T, defs: "", heading, column: `<g transform="translate(${STEP_AT.x} ${STEP_AT.y})">${stack.svg}</g>` };
}

/**
 * A picture of one layer's decoder block for a design card, a hover preview or a gallery card: the block drawn as an icon (see icon.js),
 * because the full block's text cannot be read at 70 px. It carries nothing clickable.
 */
export function thumbnailSvg(arch, layer, theme = "night") {
  const { w, h, svg } = iconOf(arch, layer, THEMES[theme]);
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${svg}</svg>`;
}
