// Pure: one layer's decoder block drawn as an icon, for a design card, the hover preview and a gallery card.
// Those show it 70 to 90 px wide, so the icon is a short, wide-boxed drawing with two big labels and nothing else:
// the residual line, the two adds and the two norms thin and neutral, the attention and feed-forward boxes filled in their own colours.
import { collect, looksAt } from "./looks.js";
import { attnTag } from "./names.js";
import { f1, kindColor, line, rect, text, tint, wash } from "./svg.js";

/** The icon's width in its own units. At 72 px on the page one unit is 0.58 px. */
export const ICON_W = 124;
const CX = ICON_W / 2;
const BOX = { x: 14, w: ICON_W - 28, h: 40 };
const NORM = { w: 58, h: 10 };
const ADD_R = 6;
const LABEL = 17;

const add = (T, y) => `<circle cx="${CX}" cy="${f1(y)}" r="${ADD_R}" fill="${T.paper}" stroke="${T.muted}" stroke-width="1.2"/>`
  + line(CX - 3.2, y, CX + 3.2, y, T.muted, 1.2) + line(CX, y - 3.2, CX, y + 3.2, T.muted, 1.2);

const norm = (T, y, x = CX - NORM.w / 2, w = NORM.w) => rect(x, y, w, NORM.h, { fill: T.paper, stroke: tint(T.muted, 0.7), rx: 5 })
  + rect(x, y, w, NORM.h, { fill: wash(T, T.op.norm, 0.14), rx: 5 });

/** A box in a part's colour with its label centred, in ink: the part's own colour on its own wash would fall short of 4.5:1. The label shrinks to fit a long name. */
function box(T, y, color, label, { x = BOX.x, w = BOX.w } = {}) {
  const size = Math.min(LABEL, (w - 12) / (label.length * 0.6));
  return rect(x, y, w, BOX.h, { fill: T.paper, rx: 9 })
    + rect(x, y, w, BOX.h, { fill: wash(T, color, 0.22), stroke: tint(color, 0.9), sw: 1.5, rx: 9 })
    + text(T, x + w / 2, y + BOX.h / 2 + size * 0.35, label, { size: f1(size), weight: 700, anchor: "middle" });
}

const BAND_H = 28;

/**
 * A side input at the start of the layer, below the skip's tap `y0`: an add on the stream and a small box beside it with a row of tokens in it.
 * It has no text, which a thumbnail could not carry at this size; the design card names it.
 */
function inputBand(T, y0) {
  const ay = y0 + 8 + ADD_R;
  const x = CX + ADD_R + 8;
  const cells = [0, 1, 2].map((i) => rect(x + 8 + i * 10, ay - 3.5, 7, 7, { fill: i === 2 ? T.amber : tint(T.op.embed, 0.75), rx: 1.5 })).join("");
  return line(CX + ADD_R, ay, x, ay, tint(T.muted, 0.75), 1.4)
    + rect(x, ay - 10, ICON_W - 6 - x, 20, { fill: T.paper, rx: 6 })
    + rect(x, ay - 10, ICON_W - 6 - x, 20, { fill: wash(T, T.op.embed, 0.22), stroke: tint(T.op.embed, 0.9), sw: 1.5, rx: 6 })
    + cells + add(T, ay);
}

/**
 * The icon for layer `layerIndex`, laid out the way the layer joins the residual stream (arch.js BLOCKS).
 * @returns {{ w: number, h: number, svg: string }}
 */
export function iconOf(arch, layerIndex, T) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  return ICON_DRAWERS[arch.block.kind](arch, layer, T);
}

/** One block after the other. A sandwich norm adds its two post-norms, and hyper-connections draw the residual as parallel lines. */
function sequentialIcon(arch, layer, T) {
  const streams = looksAt(arch, layer.index).map(({ m, look, ctx }) => look.streams?.(m, ctx)).find(Boolean);
  const lines = streams ? streams.n ?? 3 : 1;
  const sandwich = collect(arch, layer.index, "rows").length > 0;
  const post = sandwich ? NORM.h + 6 : 0;

  // From the top: the add that closes the feed-forward, its box, the norm before it, the add that closes attention, its box, the norm before it.
  const add2 = 4 + ADD_R;
  const ffnTop = add2 + ADD_R + 8 + post;
  const norm2 = ffnTop + BOX.h + 7;
  const add1 = norm2 + NORM.h + 8 + ADD_R;
  const attnTop = add1 + ADD_R + 8 + post;
  const norm1 = attnTop + BOX.h + 7;
  const input = collect(arch, layer.index, "input").length > 0;
  const h = Math.ceil(norm1 + NORM.h + 9) + (input ? BAND_H : 0);
  const tap1 = norm1 + NORM.h + 4;
  const tap2 = norm2 + NORM.h + 4;

  const stream = (d) => (lines === 1
    ? line(CX + d, 0, CX + d, h, tint(T.muted, 0.75), 1.4)
    : Array.from({ length: lines }, (_, i) => line(CX + d + (i - (lines - 1) / 2) * 2.6, 0, CX + d + (i - (lines - 1) / 2) * 2.6, h, tint(T.op.resid, 0.9), 0.9)).join(""));
  const skip = (tap, to) => `<path d="M${CX} ${f1(tap)} H8 V${f1(to)} H${CX - ADD_R}" fill="none" stroke="${tint(T.muted, 0.75)}" stroke-width="1.4"/>`;
  const postNorm = (top) => (sandwich ? norm(T, top - post) : "");

  const svg = [
    stream(0), skip(tap1, add1), skip(tap2, add2),
    norm(T, norm1), box(T, attnTop, kindColor(T, layer.attnType), attnTag(arch, layer.attnType)), postNorm(attnTop), add(T, add1),
    norm(T, norm2), box(T, ffnTop, T.op.ffn, layer.mlpType === "moe" ? "MoE" : "FFN"), postNorm(ffnTop), add(T, add2),
    input ? inputBand(T, tap1) : "",
  ].join("");
  return { w: ICON_W, h, svg };
}

const LANE = { w: (BOX.w - 6) / 2, gap: 6 };

/**
 * Attention and the feed-forward block side by side, both reading the norm below them (or each its own), their outputs merged into one add.
 * The skip runs up the left; the residual line stops at the norm and starts again at the add, so nothing reads as a path between the boxes.
 */
function parallelIcon(arch, layer, T) {
  const two = arch.block.stations.includes("norm2");
  const xa = BOX.x + LANE.w / 2;
  const xf = BOX.x + LANE.w + LANE.gap + LANE.w / 2;
  const normW = two ? LANE.w - 6 : NORM.w;
  const add2 = 4 + ADD_R;
  const merge = add2 + ADD_R + 6;
  const boxTop = merge + 6;
  const normTop = boxTop + BOX.h + (two ? 7 : 12);
  const split = two ? normTop + NORM.h + 6 : boxTop + BOX.h + 6;
  const input = collect(arch, layer.index, "input").length > 0;
  const base = Math.ceil((two ? split : normTop + NORM.h) + 9);
  const h = base + (input ? BAND_H : 0);
  const tap = base - 5;
  const ink = tint(T.muted, 0.75);
  const wire = (d) => `<path d="${d}" fill="none" stroke="${ink}" stroke-width="1.4"/>`;
  const norms = two ? [xa, xf].map((x) => norm(T, normTop, x - normW / 2, normW)) : [norm(T, normTop)];
  const svg = [
    line(CX, h, CX, two ? split : normTop + NORM.h, ink, 1.4), line(CX, add2 - ADD_R, CX, 0, ink, 1.4),
    wire(`M${CX} ${f1(tap)} H8 V${f1(add2)} H${CX - ADD_R}`),
    wire(two ? `M${f1(xa)} ${f1(normTop)} V${f1(boxTop + BOX.h)} M${f1(xf)} ${f1(normTop)} V${f1(boxTop + BOX.h)} M${f1(xa)} ${f1(normTop + NORM.h)} V${f1(split)} H${f1(xf)} V${f1(normTop + NORM.h)}`
      : `M${CX} ${f1(normTop)} V${f1(split)} M${f1(xa)} ${f1(boxTop + BOX.h)} V${f1(split)} H${f1(xf)} V${f1(boxTop + BOX.h)}`),
    wire(`M${f1(xa)} ${f1(boxTop)} V${f1(merge)} H${f1(xf)} V${f1(boxTop)} M${CX} ${f1(merge)} V${f1(add2 + ADD_R)}`),
    ...norms,
    box(T, boxTop, kindColor(T, layer.attnType), attnTag(arch, layer.attnType), { x: BOX.x, w: LANE.w }),
    box(T, boxTop, T.op.ffn, layer.mlpType === "moe" ? "MoE" : "FFN", { x: BOX.x + LANE.w + LANE.gap, w: LANE.w }),
    add(T, add2),
    input ? inputBand(T, tap) : "",
  ].join("");
  return { w: ICON_W, h, svg };
}

const ICON_DRAWERS = { sequential: sequentialIcon, parallel: parallelIcon };
