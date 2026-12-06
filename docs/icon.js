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

const norm = (T, y) => rect(CX - NORM.w / 2, y, NORM.w, NORM.h, { fill: T.paper, stroke: tint(T.muted, 0.7), rx: 5 })
  + rect(CX - NORM.w / 2, y, NORM.w, NORM.h, { fill: wash(T, T.op.norm, 0.14), rx: 5 });

/** A box in a part's colour with its label centred, in ink: the part's own colour on its own wash would fall short of 4.5:1. The label shrinks to fit a long name. */
function box(T, y, color, label) {
  const size = Math.min(LABEL, (BOX.w - 12) / (label.length * 0.6));
  return rect(BOX.x, y, BOX.w, BOX.h, { fill: T.paper, rx: 9 })
    + rect(BOX.x, y, BOX.w, BOX.h, { fill: wash(T, color, 0.22), stroke: tint(color, 0.9), sw: 1.5, rx: 9 })
    + text(T, CX, y + BOX.h / 2 + size * 0.35, label, { size: f1(size), weight: 700, anchor: "middle" });
}

/**
 * The icon for layer `layerIndex`. A sandwich norm adds its two post-norms, and hyper-connections draw the residual as parallel lines.
 * @returns {{ w: number, h: number, svg: string }}
 */
export function iconOf(arch, layerIndex, T) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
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
  const h = Math.ceil(norm1 + NORM.h + 9);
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
  ].join("");
  return { w: ICON_W, h, svg };
}
