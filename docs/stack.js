// Pure: the model column, bottom to top. Token ids, the embedding, the decoder blocks, the final norm and the LM head.
// The selected layer's run of blocks is drawn in full, every other run as one short block that a click draws in full.
// Measured first, then drawn: stackOf lays the column out in its own coordinates, with the top-left corner at (0, 0).
import { PARTS, ffnAct, fmtInt, normKind, visionPath } from "./arch.js";
import { collect, looksAt } from "./looks.js";
import { attnNames, glossOf } from "./names.js";
import { FONT, THEMES, arrowLeft, arrowUp, clickable, esc, f1, kindColor, line, monoW, pill, rect, text, tint, wash, wrapJoints, wrapRich } from "./svg.js";

/** The column's width, and where its centre line runs. */
export const COLUMN_W = 376;
const CX = COLUMN_W / 2;
const BLOCK_W = 340;
const BOX_W = 240;
const NORM_W = 176;
const FINAL_W = 172;
const SIDE = { x: CX + BOX_W / 2 + 6, w: 94, h: 42 }; // the MTP head, off to the right of the main path; the vision tower ends level with it
export const STACK_W = SIDE.x + SIDE.w;
const MAX_RUNS = 6;
const RUN_GAP = 22;
/** Where the step-through view puts the column, below its heading: the geometry stage.js reads is in that frame. */
export const STEP_AT = { x: 40, y: 95 };
const STEP_W = 1180;
/** How far below the token ids label the step view's first arrow starts, and the room the canvas leaves under that. */
const TOK_TAIL = 18;

// ---------- the runs of blocks ----------

/** @typedef {{ start: number, count: number, attnType: string, mlpType: string }} Run */

/** The layers as runs of the same block, and how many times that run list repeats. */
export function blockRuns(arch) {
  const sig = (l) => `${l.attnType}|${l.mlpType}`;
  const runsOf = (layers) => layers.reduce((runs, l) => {
    const last = runs.at(-1);
    if (last && last.attnType === l.attnType && last.mlpType === l.mlpType) last.count++;
    else runs.push({ start: l.index, count: 1, attnType: l.attnType, mlpType: l.mlpType });
    return runs;
  }, []);
  const period = arch.pattern?.cycle.length;
  if (period && arch.layers.every((l, i) => sig(l) === sig(arch.layers[i % period]))) {
    return { repeat: arch.pattern.repeat, period, runs: runsOf(arch.layers.slice(0, period)) };
  }
  return { repeat: 1, period: arch.layers.length, runs: runsOf(arch.layers) };
}

/** The runs to draw: all of them when there are few, else the selected run with its neighbours and a fold for each stretch left out. */
function segmentsOf(runs, selected) {
  if (runs.length <= MAX_RUNS) return runs.map((run) => ({ run }));
  const at = runs.indexOf(selected);
  const out = [];
  let hidden = 0;
  runs.forEach((run, i) => {
    if (Math.abs(i - at) > 1) { hidden++; return; }
    if (hidden) out.push({ fold: hidden });
    hidden = 0;
    out.push({ run });
  });
  if (hidden) out.push({ fold: hidden });
  return out;
}

const runLayers = (run) => (run.count === 1 ? `layer ${run.start}` : `layers ${run.start}–${run.start + run.count - 1}`);

// ---------- drawing pieces ----------

/** n parallel residual lines centred on x. */
function bundle(T, x, y1, y2, count) {
  if (count === 1) return line(x, y1, x, y2, T.op.resid, 1.2);
  return Array.from({ length: count }, (_, i) => {
    const dx = (i - (count - 1) / 2) * 2.8;
    return line(x + dx, y1, x + dx, y2, tint(T.op.resid, 0.85), 0.85);
  }).join("");
}

/** An orthogonal polyline moved sideways by d, for the parallel lines of a skip. */
function offsetPath(pts, d) {
  const normals = pts.slice(1).map((p, i) => {
    const dx = p[0] - pts[i][0];
    const dy = p[1] - pts[i][1];
    const len = Math.hypot(dx, dy) || 1;
    return [-dy / len, dx / len];
  });
  return pts.map((p, i) => {
    const a = normals[Math.max(0, i - 1)];
    const b = normals[Math.min(normals.length - 1, i)];
    const [nx, ny] = i === 0 ? b : i === pts.length - 1 ? a : [a[0] + b[0], a[1] + b[1]];
    return [p[0] + nx * d, p[1] + ny * d];
  });
}

function skip(T, pts, count) {
  const paths = count === 1 ? [pts] : Array.from({ length: count }, (_, i) => offsetPath(pts, (i - (count - 1) / 2) * 2.8));
  const stroke = count === 1 ? T.op.resid : tint(T.op.resid, 0.9);
  return paths.map((ps) => `<path d="M${ps.map((p) => `${f1(p[0])} ${f1(p[1])}`).join(" L")}" fill="none" stroke="${stroke}" stroke-width="${count === 1 ? 1.2 : 0.85}"/>`).join("");
}

const add = (T, x, y) => `<circle cx="${x}" cy="${f1(y)}" r="8" fill="${T.paper}" stroke="${T.muted}" stroke-width="1.1"/>${line(x - 4.5, y, x + 4.5, y, T.muted, 1.2)}${line(x, y - 4.5, x, y + 4.5, T.muted, 1.2)}`;

/** A small rounded label on an edge. `parts` are [text, fill, weight]. Its centre line is y. */
function tab(T, x, y, parts, stroke = T.hair2) {
  const w = parts.reduce((a, [s]) => a + monoW(s, FONT.label), 0) + 14;
  const spans = parts.map(([s, fill, weight]) => `<tspan fill="${fill}" font-weight="${weight ?? 400}">${esc(s)}</tspan>`).join("");
  return { w, svg: rect(x, y - 9, w, 18, { fill: T.paper, stroke, rx: 9 }) + `<text x="${f1(x + 7)}" y="${f1(y + 4)}" font-family="${T.mono}" font-size="${FONT.label}">${spans}</text>` };
}

/**
 * One box of the stack: a rounded rectangle in the part's colour with a title, and under it a mono sub-label and a plain gloss.
 * With no sub-label the title is centred in a one-line box.
 */
function box(T, { cx = CX, top, w, h, color, title, sub, gloss, strong = false, dash = "" }) {
  const out = [rect(cx - w / 2, top, w, h, { fill: wash(T, color, strong ? 0.1 : 0.07), stroke: tint(color, strong ? 0.85 : 0.6), sw: strong ? 1.2 : 1, rx: 8, dash })];
  if (!sub) {
    out.push(text(T, cx, top + h / 2 + 4.5, title, { size: 12, weight: 500, anchor: "middle", fill: color }));
  } else {
    out.push(text(T, cx, top + 19, title, { size: 13.5, weight: 700, anchor: "middle" }));
    out.push(text(T, cx, top + 35, sub, { size: FONT.label, mono: true, anchor: "middle", fill: T.muted }));
    if (gloss) out.push(text(T, cx, top + 53, gloss, { size: FONT.sentence, anchor: "middle", fill: T.quiet }));
  }
  return out.join("");
}

// ---------- the column ----------

/**
 * @typedef {Object} Stack
 * The model column, measured, in its own coordinates.
 * @property {number} w
 * @property {number} h
 * @property {string} svg
 * @property {{ cx: number, width: number, height: number, blocks: Record<string, number[]>, hops: Record<string, Array<number | string>>, skips: Record<string, string> }} geometry
 *   The step-through contract, for the waypoints of scene.js waypointsOf(arch.block): blocks[waypoint] = [cx, cy, w, h];
 *   hops[waypoint] = [fromY, toY] along x = cx, or [fromY, toY, pathD] when the hop leaves the centre line (a lane of a parallel block);
 *   skips = { [add]: pathD } for each add in arch.block.skips.
 *   A layer that begins with a side input adds that part's waypoint (blockAt in looks.js): its box in blocks, and its hop, which carries the
 *   route from the token-ids stub into the box and from the box into the add on the streams.
 *   A model with a vision tower adds its box as blocks.vision. No step crosses it, but the step view's leader passes around it.
 * @property {Record<"attn" | "ffn" | "norm1" | "ngram", { x: number, y: number, h: number, lead?: number }>} anchors  where a panel's connector leaves
 *   the part's right edge; with `lead`, it leaves the bottom edge at (x, y) and turns right at y = lead
 */

/**
 * The column for layer `layerIndex`. `glosses`: write a plain sentence inside each box. `selected`: the part to ring.
 * `interactive`: make the parts and the short blocks clickable.
 * @returns {Stack}
 */
export function stackOf(arch, layerIndex, T, { glosses = true, selected = null, interactive = true } = {}) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const first = drawStack(arch, layer, T, { glosses, selected, interactive }, 0);
  const drawn = drawStack(arch, layer, T, { glosses, selected, interactive }, -first.top);
  return { ...drawn, w: drawn.hasSides ? STACK_W : COLUMN_W, h: -first.top };
}

/** Draw the column with the bottom of the token-ids label at y = `bottom`. The top comes out negative on the first pass, which sets where the second one starts. */
function drawStack(arch, layer, T, { glosses, selected, interactive }, bottom) {
  const d = arch.dims;
  const norm = normKind(arch);
  const looks = looksAt(arch, layer.index);
  const streams = looks.map(({ m, look, ctx }) => look.streams?.(m, ctx)).find(Boolean) ?? null;
  const lines = streams ? streams.n ?? 3 : 1;
  const words = glosses ? glossOf(arch, layer.index) : {};
  const info = blockRuns(arch);
  const pos = info.repeat > 1 ? layer.index % info.period : layer.index;
  const selectedRun = info.runs.find((r) => pos >= r.start && pos < r.start + r.count);
  const geo = { blocks: {}, hops: {}, skips: {} };
  const anchors = {};
  const svg = [];
  const part = (id, r, inner) => (interactive ? clickable(T, id, PARTS[id].label(arch), selected, r, inner) : inner);
  const own = (id, top, w, hh, content) => part(id, { x: CX - w / 2, y: top, w, h: hh }, content);
  const waypoint = (id, cy, w, h) => { geo.blocks[id] = [CX, cy, w, h]; };
  const bun = (y1, y2) => bundle(T, CX, y1, y2, lines);
  const mute = (y1, y2) => line(CX, y1, CX, y2, T.muted, 1.1);
  const up = (y1, y2) => mute(y1, y2) + arrowUp(CX, y2, T.muted); // a main-path arrow from y1 up to a box whose bottom edge is y2
  const h = (base) => base + (glosses ? 18 : 0);
  let hasSides = false;

  // token ids, then the embedding
  const tokTop = bottom - 20;
  svg.push(rect(CX - 46, tokTop, 92, 20, { fill: T.paper, stroke: T.hair2, rx: 10 }) + text(T, CX, tokTop + 14, "token ids", { size: FONT.label, mono: true, fill: T.quiet, anchor: "middle" }));
  waypoint("tok", tokTop + 10, 92, 20);
  geo.hops.tok = [bottom + TOK_TAIL, bottom];
  const embH = h(46);
  const embTop = tokTop - 22 - embH;
  const embSub = `${fmtInt(d.vocab)} × ${fmtInt(d.hidden)}${collect(arch, layer.index, "embed").join("")}`;
  svg.push(up(tokTop, embTop + embH));
  svg.push(own("embed", embTop, BOX_W, embH, box(T, { top: embTop, w: BOX_W, h: embH, color: T.op.embed, title: "Token embedding", sub: embSub, gloss: words.embed, strong: true })));
  waypoint("embed", embTop + embH / 2, BOX_W, embH);
  geo.hops.embed = [tokTop, embTop + embH];
  if (arch.globals.vision.length > 0) {
    hasSides = true;
    const v = visionBox(T, arch.vision, embTop + embH / 2);
    svg.push(part("vision", v.box, v.svg));
    geo.blocks.vision = [v.box.x + v.box.w / 2, v.box.y + v.box.h / 2, v.box.w, v.box.h];
  }

  // the decoder blocks, in a container when they repeat or loop
  const container = info.repeat > 1 || arch.loops > 1;
  const under = [];
  let y = embTop;
  let cBottom = 0;
  if (container) { cBottom = y - 28; svg.push(bun(y, cBottom)); y = cBottom - 18; } else { svg.push(bun(y, y - 28)); y -= 28; }
  const c = { looks, streams, lines, norm, words, glosses, part, own, bun, up, mute, h, below: embTop, input: collect(arch, layer.index, "input")[0] ?? null };
  segmentsOf(info.runs, selectedRun).forEach((seg, i) => {
    if (i > 0) { svg.push(bun(y, y - RUN_GAP)); y -= RUN_GAP; }
    if (seg.fold) {
      const label = `+ ${seg.fold} more block${seg.fold === 1 ? "" : "s"} · see the layer ruler`;
      const w = monoW(label, FONT.label) + 16;
      svg.push(bun(y, y - 24), rect(CX - w / 2, y - 21, w, 18, { fill: T.paper, stroke: T.hair2, rx: 9 }) + text(T, CX, y - 8.5, label, { size: FONT.label, mono: true, fill: T.quiet, anchor: "middle" }));
      y -= 24;
    } else if (seg.run === selectedRun) {
      const block = BLOCK_DRAWERS[arch.block.kind](arch, layer, T, { ...c, run: seg.run, b: y });
      svg.push(block.svg);
      Object.assign(geo.blocks, block.blocks);
      Object.assign(geo.hops, block.hops);
      Object.assign(geo.skips, block.skips);
      Object.assign(anchors, block.anchors);
      y = block.top;
    } else {
      const block = shortBlock(arch, T, { run: seg.run, b: y, lines, interactive });
      svg.push(block.svg);
      y = block.top;
    }
  });
  if (container) {
    const cTop = y - 30;
    svg.push(bun(y, cTop));
    const looped = arch.loops > 1;
    const parts = looped
      ? [[`${d.layers} distinct layers`, T.ink, 700], [`  · run ${arch.loops}× = ${d.layers * arch.loops}`, T.quiet]]
      : [[`× ${info.repeat}`, T.ink, 700], [`  · ${info.repeat * info.period} layers`, T.quiet]];
    under.push(rect(CX - COLUMN_W / 2, cTop, COLUMN_W, cBottom - cTop, { fill: T.container, stroke: T.hair2, rx: 18 }));
    svg.push(tab(T, CX - COLUMN_W / 2 + 14, cTop, parts).svg);
    y = cTop;
  }

  // the final norm and the head, with the MTP head beside the head
  const streamsNote = streams ? `${streams.short} read-out · ${norm}` : `Final ${norm}`;
  const fnTop = y - 28 - 26;
  svg.push(bun(y, fnTop + 26));
  svg.push(own("final_norm", fnTop, FINAL_W, 26, box(T, { top: fnTop, w: FINAL_W, h: 26, color: T.op.norm, title: streamsNote })));
  waypoint("final_norm", fnTop + 13, FINAL_W, 26);
  geo.hops.final_norm = [y, fnTop + 26];
  const hdH = h(46);
  const hdTop = fnTop - 24 - hdH;
  svg.push(up(fnTop, hdTop + hdH));
  svg.push(own("head", hdTop, BOX_W, hdH, box(T, { top: hdTop, w: BOX_W, h: hdH, color: T.op.embed, title: "LM head", sub: `${fmtInt(d.hidden)} → ${fmtInt(d.vocab)}${arch.tiedEmbeddings ? " · tied" : ""}`, gloss: words.head, strong: true })));
  waypoint("head", hdTop + hdH / 2, BOX_W, hdH);
  geo.hops.head = [fnTop, hdTop + hdH];
  svg.push(up(hdTop, hdTop - 24));
  svg.push(text(T, CX, hdTop - 32, "logits", { size: FONT.label, mono: true, fill: T.quiet, anchor: "middle" }));
  waypoint("out", hdTop - 36, 0, 0);
  geo.hops.out = [hdTop, hdTop - 27];
  if (arch.globals.mtp.length > 0) {
    hasSides = true;
    const at = hdTop + hdH / 2;
    const top = at - SIDE.h / 2;
    const inner = line(CX + BOX_W / 2, at, SIDE.x, at, T.hair2, 1, ' stroke-dasharray="3 3"')
      + rect(SIDE.x, top, SIDE.w, SIDE.h, { fill: wash(T, T.op.embed, 0.05), stroke: tint(T.op.embed, 0.6), sw: 1, rx: 8, dash: "4 3" })
      + text(T, SIDE.x + SIDE.w / 2, top + 18, "MTP head", { size: 12, weight: 600, anchor: "middle" })
      + text(T, SIDE.x + SIDE.w / 2, top + 33, "speculative", { size: FONT.label, mono: true, anchor: "middle", fill: T.muted });
    svg.push(part("mtp", { x: SIDE.x, y: top, w: SIDE.w, h: SIDE.h }, inner));
  }

  const top = hdTop - 44;
  return { svg: under.join("") + svg.join(""), top, hasSides, anchors, geometry: { cx: CX, width: hasSides ? STACK_W : COLUMN_W, height: bottom - top, ...geo } };
}

// ---------- one run of blocks ----------

/** What the attention and feed-forward boxes of a layer say, whichever way the block is laid out. */
function partTexts(arch, layer, looks, T) {
  const d = arch.dims;
  const moe = layer.mlpType === "moe" && arch.moe;
  return {
    color: kindColor(T, layer.attnType),
    names: attnNames(arch, layer.attnType),
    tags: collect(arch, layer.index, "tag"),
    attnSub: attnSubOf(arch, layer, looks),
    ffnTitle: moe ? "Mixture of experts" : `Feed-forward · ${ffnAct(arch, layer)}`,
    ffnSub: moe ? `${arch.moe.experts} experts · top ${arch.moe.topK}${arch.moe.shared ? ` + ${arch.moe.shared} shared` : ""}` : `${fmtInt(d.hidden)} → ${fmtInt(d.ffnDim ?? 0)} → ${fmtInt(d.hidden)}`,
  };
}

// `poke`: how far the box rises above where the block's own layout starts. The first norm is 12 above it, and only the streams run beside it.
const INPUT = { w: 138, gap: 22, stubW: 92, stubH: 20, rise: 14, poke: 20 };

/**
 * The side input at the start of a layer: a box on the right of the streams, a "token ids" stub under it, and an add on the streams
 * that the box's output joins. It sits below the skip's tap, so the skip carries the sum. `room` is how much taller the block gets,
 * measured up from its bottom `b`; `svg` draws the input, and `geo` is its waypoint, hop and anchor in the column's coordinates.
 */
function inputLead(T, input, { part, glosses, streams, b }) {
  const color = T.op.embed;
  const inner = INPUT.w - 12;
  const titles = wrapRich(input.title, 13.5, inner);
  const subs = wrapJoints(input.sub, FONT.label, inner).flatMap((l) => wrapMono(l, FONT.label, inner));
  const gloss = glosses ? wrapRich(input.gloss, FONT.sentence, inner) : [];
  const only = input.only ? 14 : 0;
  const h = 20 + (titles.length - 1) * 16 + 17 + only + (subs.length - 1) * 14 + (gloss.length ? 19 + (gloss.length - 1) * 15 : 0) + 10;
  const x = CX + INPUT.gap;
  const bx = x + INPUT.w / 2;
  const stubTop = b - 8 - INPUT.stubH;
  const bottom = stubTop - INPUT.rise;
  const top = bottom - h;
  const ay = top + h / 2;
  let y = top + 20;
  const body = [rect(x, top, INPUT.w, h, { fill: wash(T, color, 0.1), stroke: tint(color, 0.85), sw: 1.2, rx: 8 })];
  titles.forEach((t, i) => body.push(text(T, bx, y + i * 16, t, { size: 13.5, weight: 700, anchor: "middle" })));
  y += (titles.length - 1) * 16 + 17;
  // The stack draws one layer for a run of them, so a box that only some layers of the run have says which.
  if (only) body.push(`<text x="${f1(bx)}" y="${f1(y)}" text-anchor="middle" font-family="${T.mono}" font-size="${FONT.label}"><tspan fill="${T.quiet}">only </tspan><tspan fill="${T.mark}" font-weight="700">${esc(input.only)}</tspan></text>`);
  y += only;
  subs.forEach((t, i) => body.push(text(T, bx, y + i * 14, t, { size: FONT.label, mono: true, anchor: "middle", fill: T.muted })));
  y += (subs.length - 1) * 14 + 19;
  gloss.forEach((t, i) => body.push(text(T, bx, y + i * 15, t, { size: FONT.sentence, anchor: "middle", fill: T.quiet })));
  const stub = rect(bx - INPUT.stubW / 2, stubTop, INPUT.stubW, INPUT.stubH, { fill: T.paper, stroke: T.hair2, rx: 10 })
    + text(T, bx, stubTop + 14, "token ids", { size: FONT.label, mono: true, fill: T.quiet, anchor: "middle" });
  const wires = line(bx, stubTop, bx, bottom + 6, T.muted, 1.1) + arrowUp(bx, bottom, T.muted)
    + line(x, ay, CX + 8 + 6, ay, T.muted, 1.1) + arrowLeft(CX + 8, ay, T.muted);
  const route = `M${f1(bx)} ${f1(stubTop)} V${f1(bottom)} M${f1(x)} ${f1(ay)} H${CX + 8}`;
  const note = streams ? text(T, CX - 14, ay + 4, `adds to ${streams.n ? `all ${streams.n}` : "the"} streams`, { size: FONT.label, mono: true, fill: T.op.resid, anchor: "end" }) : "";
  return {
    room: b - top - INPUT.poke,
    svg: stub + part(input.part, { x, y: top, w: INPUT.w, h }, body.join("")) + wires + add(T, CX, ay) + note,
    geo: { block: [bx, top + h / 2, INPUT.w, h], hop: [stubTop, bottom, route], anchor: { x: x + INPUT.w, y: top, h } },
  };
}

const VISION_GAP = 16; // the room left of the vision tower for the arrow into the embedding

/**
 * The vision tower, right of the token embedding and level with it, with a dashed arrow into the embedding: its output is written over
 * the image tokens' embeddings before layer 0. The box writes the tower's path, wrapped to its width. `box` is where it stands.
 */
function visionBox(T, vision, cy) {
  const x = CX + BOX_W / 2 + VISION_GAP;
  const w = STACK_W - x;
  const subs = wrapMono(visionPath(vision), FONT.label, w - 8);
  const h = 28 + subs.length * 14;
  const top = cy - h / 2;
  const svg = line(x, cy, CX + BOX_W / 2 + 6, cy, T.muted, 1.1, ' stroke-dasharray="3 3"') + arrowLeft(CX + BOX_W / 2, cy, T.muted)
    + rect(x, top, w, h, { fill: wash(T, T.op.embed, 0.05), stroke: tint(T.op.embed, 0.6), sw: 1, rx: 8, dash: "4 3" })
    + text(T, x + w / 2, top + 18, "Vision tower", { size: 12, weight: 600, anchor: "middle" })
    + subs.map((s, i) => text(T, x + w / 2, top + 33 + i * 14, s, { size: FONT.label, mono: true, anchor: "middle", fill: T.muted })).join("");
  return { box: { x, y: top, w, h }, svg };
}

/** The selected layer's block in full: norm, attention, add, norm, feed-forward, add, with the residual lines around them. */
function fullBlock(arch, layer, T, c) {
  const { looks, streams, lines, norm, words, glosses, own, bun, up, mute, h, run, b: bottom, input } = c;
  const lead = input && inputLead(T, input, { part: c.part, glosses, streams, b: bottom });
  const b = bottom - (lead?.room ?? 0); // where the block's own layout starts
  const { color, names, tags, attnSub, ffnTitle, ffnSub } = partTexts(arch, layer, looks, T);
  const rows = collect(arch, layer.index, "rows");
  const post = (after) => rows.find((r) => r.after === after);
  const readLabel = streams ? `${streams.short} ${streams.read} · ${norm}` : norm;
  const out = [];
  const geo = { blocks: {}, hops: {}, skips: {} };
  const waypoint = (id, cy, w, hh) => { geo.blocks[id] = [CX, cy, w, hh]; };

  const skipX = CX - 146;
  const tap1 = b - 16;
  const n1 = { top: b - 58, h: 26 };
  const at = { h: h(50) + (tags.length ? 24 : 0) };
  at.top = n1.top - 24 - at.h;
  const pa = post("attn") ? { top: at.top - 22 - 26, h: 26 } : null;
  const a1 = (pa ?? at).top - 22;
  const tap2 = a1 - 20;
  const n2 = { top: tap2 - 42, h: 26 };
  const ft = { h: h(50) };
  ft.top = n2.top - 24 - ft.h;
  const pf = post("ffn") ? { top: ft.top - 22 - 26, h: 26 } : null;
  const a2 = (pf ?? ft).top - 22;
  const top = a2 - 34;
  const H = bottom - top;

  out.push(rect(CX - BLOCK_W / 2, top, BLOCK_W, H, { fill: T.panel, stroke: T.hair2, rx: 14 }));
  // the residual path and the main path, bottom to top
  out.push(bun(bottom, n1.top + n1.h), up(n1.top, at.top + at.h));
  if (lead) out.push(lead.svg);
  const afterAttn = pa ? [up(at.top, pa.top + pa.h), mute(pa.top, a1 + 8)] : [mute(at.top, a1 + 8)];
  out.push(...afterAttn);
  const sx0 = lines === 1 ? CX : CX - 4;
  out.push(skip(T, [[sx0, tap1], [skipX, tap1], [skipX, a1], [CX - 8, a1]], lines));
  out.push(bun(a1 - 8, n2.top + n2.h), up(n2.top, ft.top + ft.h));
  out.push(...(pf ? [up(ft.top, pf.top + pf.h), mute(pf.top, a2 + 8)] : [mute(ft.top, a2 + 8)]));
  out.push(skip(T, [[sx0, tap2], [skipX, tap2], [skipX, a2], [CX - 8, a2]], lines));
  out.push(bun(a2 - 8, top));

  const normBox = (id, nTop) => own(id, nTop, NORM_W, 26, box(T, { top: nTop, w: NORM_W, h: 26, color: T.op.norm, title: readLabel }));
  out.push(normBox("norm1", n1.top));
  out.push(own("attn", at.top, BOX_W, at.h, box(T, { top: at.top, w: BOX_W, h: at.h, color, title: names.long, sub: attnSub, gloss: words.attn, strong: true })
    + tagRow(T, tags, color, at.top + (glosses ? 66 : 47))));
  if (pa) out.push(box(T, { top: pa.top, w: NORM_W, h: 26, color: T.op.norm, title: post("attn").label }));
  out.push(add(T, CX, a1));
  out.push(normBox("norm2", n2.top));
  out.push(own("ffn", ft.top, BOX_W, ft.h, box(T, { top: ft.top, w: BOX_W, h: ft.h, color: T.op.ffn, title: ffnTitle, sub: ffnSub, gloss: words.ffn, strong: true })));
  if (pf) out.push(box(T, { top: pf.top, w: NORM_W, h: 26, color: T.op.norm, title: post("ffn").label }));
  out.push(add(T, CX, a2));
  if (streams) {
    const label = pill(T, skipX - 18, (tap1 + n1.top) / 2 - 8, streams.n ? `${streams.n} streams` : "streams", T.op.resid);
    out.push(label.svg, text(T, CX + 14, a1 + 4, streams.write, { size: FONT.label, mono: true, fill: T.op.resid }), text(T, CX + 14, a2 + 4, streams.write, { size: FONT.label, mono: true, fill: T.op.resid }));
  }
  out.push(tab(T, CX - 156, top, [[`${run.count}×`, T.ink, 700], [`  ${runLayers(run)}`, T.quiet]]).svg);
  const drawn = [["drawn: ", T.quiet], [`layer ${layer.index}`, T.mark, 700]];
  const drawnW = monoW(`drawn: layer ${layer.index}`, FONT.label) + 14;
  out.push(tab(T, CX + 156 - drawnW, top, drawn, tint(T.mark, 0.5)).svg);

  waypoint("norm1", n1.top + 13, NORM_W, 26);
  waypoint("attn", at.top + at.h / 2, BOX_W, at.h);
  waypoint("add1", a1, 16, 16);
  waypoint("norm2", n2.top + 13, NORM_W, 26);
  waypoint("ffn", ft.top + ft.h / 2, BOX_W, ft.h);
  waypoint("add2", a2, 16, 16);
  geo.hops.norm1 = [c.below, n1.top + n1.h];
  geo.hops.attn = [n1.top, at.top + at.h];
  geo.hops.add1 = [at.top, a1 + 8];
  geo.hops.norm2 = [a1 - 8, n2.top + n2.h];
  geo.hops.ffn = [n2.top, ft.top + ft.h];
  geo.hops.add2 = [ft.top, a2 + 8];
  geo.skips.add1 = `M${CX} ${f1(tap1)} H${skipX} V${f1(a1)} H${CX - 8}`;
  geo.skips.add2 = `M${CX} ${f1(tap2)} H${skipX} V${f1(a2)} H${CX - 8}`;
  const anchors = {
    attn: { x: CX + BOX_W / 2, y: at.top, h: at.h },
    ffn: { x: CX + BOX_W / 2, y: ft.top, h: ft.h },
    norm1: { x: CX + NORM_W / 2, y: n1.top, h: n1.h },
  };
  if (lead) withInput(geo, anchors, input, lead.geo);
  return { svg: out.join(""), top, ...geo, anchors };
}

/** Add the side input's waypoint and anchor to a block's geometry. */
function withInput(geo, anchors, input, { block, hop, anchor }) {
  geo.blocks[input.part] = block;
  geo.hops[input.part] = hop;
  anchors[input.part] = anchor;
}

// ---------- a parallel block ----------

const LANE_W = 140;
const LANE_GAP = 12;
const LANE_PAD = 6;
/** The centre of lane -1, left of the centre line, or lane 1, right of it. */
const laneX = (lane) => CX + (lane * (LANE_W + LANE_GAP)) / 2;

/** Mono text in lines no wider than `width`, with a lone sign such as → or · kept on the line of the word after it. */
function wrapMono(s, size, width) {
  const words = [];
  for (const w of s.split(" ")) {
    if (words.length && /^[^\p{L}\p{N}]+$/u.test(words.at(-1))) words[words.length - 1] += ` ${w}`;
    else words.push(w);
  }
  const lines = [];
  for (const w of words) {
    const last = lines.at(-1);
    if (last && monoW(`${last} ${w}`, size) <= width) lines[lines.length - 1] = `${last} ${w}`;
    else lines.push(w);
  }
  return lines;
}

/**
 * A box of one lane of a parallel block. It says what a full box says, wrapped to the lane's width: the title, the mono sub-label,
 * the gloss and the mechanism pills, in rows. `h` is what the text needs; `draw` centres it in a box `hh` tall.
 */
function laneBox(T, { title, sub, gloss, tags = [], color }) {
  const inner = LANE_W - 2 * LANE_PAD;
  const titles = wrapRich(title, 13.5, inner);
  const subs = wrapMono(sub, FONT.label, inner);
  const glossLines = gloss ? wrapRich(gloss, FONT.sentence, inner) : [];
  const rows = [];
  for (const t of tags) {
    const w = pill(T, 0, 0, t, color).w;
    const last = rows.at(-1);
    if (last && last.w + 6 + w <= inner) Object.assign(last, { tags: [...last.tags, t], w: last.w + 6 + w });
    else rows.push({ tags: [t], w });
  }
  const textH = 19 + (titles.length - 1) * 16 + 16 + (subs.length - 1) * 14 + (glossLines.length ? 18 + (glossLines.length - 1) * 15 : 0);
  const h = rows.length ? textH + 13 + rows.length * 21 - 4 + 9 : textH + 15;
  const draw = (cx, top, hh) => {
    const out = [rect(cx - LANE_W / 2, top, LANE_W, hh, { fill: wash(T, color, 0.1), stroke: tint(color, 0.85), sw: 1.2, rx: 8 })];
    let y = top + (hh - h) / 2 + 19;
    titles.forEach((s, i) => out.push(text(T, cx, y + i * 16, s, { size: 13.5, weight: 700, anchor: "middle" })));
    y += (titles.length - 1) * 16 + 16;
    subs.forEach((s, i) => out.push(text(T, cx, y + i * 14, s, { size: FONT.label, mono: true, anchor: "middle", fill: T.muted })));
    y += (subs.length - 1) * 14;
    if (glossLines.length) {
      y += 18;
      glossLines.forEach((s, i) => out.push(text(T, cx, y + i * 15, s, { size: FONT.sentence, anchor: "middle", fill: T.quiet })));
      y += (glossLines.length - 1) * 15;
    }
    rows.forEach((row, r) => {
      let x = cx - row.w / 2;
      for (const t of row.tags) { const p = pill(T, x, y + 13 + r * 21, t, color); x += p.w + 6; out.push(p.svg); }
    });
    return out.join("");
  };
  return { h, draw };
}

/**
 * The selected layer's block when attention and the feed-forward block read the same input side by side and one add sums them:
 * the norm (one shared, or one per lane), the two boxes level, the add, and the skip around them.
 */
function parallelBlock(arch, layer, T, c) {
  const { looks, lines, streams, norm, words, glosses, part, own, bun, mute, run, b: bottom, input } = c;
  const lead = input && inputLead(T, input, { part, glosses, streams, b: bottom });
  const b = bottom - (lead?.room ?? 0);
  const two = arch.block.stations.includes("norm2");
  const { color, names, tags, attnSub, ffnTitle, ffnSub } = partTexts(arch, layer, looks, T);
  const boxes = {
    attn: laneBox(T, { title: names.long, sub: attnSub, gloss: words.attn, tags, color }),
    ffn: laneBox(T, { title: ffnTitle, sub: ffnSub, gloss: words.ffn, color: T.op.ffn }),
  };
  const H = Math.max(boxes.attn.h, boxes.ffn.h);
  const [xa, xf] = [laneX(-1), laneX(1)];
  const normW = two ? LANE_W - 16 : NORM_W;
  const skipX = CX - 158; // further out than a sequential block's skip, to leave the left lane its width
  const tap = b - 16;
  const n = { top: b - (two ? 66 : 58), h: 26 };
  const split = two ? b - 28 : n.top - 16; // where the stream (two norms) or the shared norm's output forks into the lanes
  const boxBottom = two ? n.top - 22 : split - 18;
  const boxTop = boxBottom - H;
  const merge = boxTop - 16;
  const a = merge - 22;
  const top = a - 34;
  const geo = { blocks: {}, hops: {}, skips: {} };
  const waypoint = (id, cx, cy, w, hh) => { geo.blocks[id] = [cx, cy, w, hh]; };
  const lane = (x, y1, y2) => line(x, y1, x, y2, T.muted, 1.1) + arrowUp(x, y2, T.muted); // up a lane into a box whose bottom edge is y2
  const across = (y) => line(xa, y, xf, y, T.muted, 1.1);

  const out = [rect(CX - BLOCK_W / 2, top, BLOCK_W, bottom - top, { fill: T.panel, stroke: T.hair2, rx: 14 })];
  if (two) out.push(bun(bottom, split), across(split), lane(xa, split, n.top + n.h), lane(xf, split, n.top + n.h), lane(xa, n.top, boxBottom), lane(xf, n.top, boxBottom));
  else out.push(bun(bottom, n.top + n.h), mute(n.top, split), across(split), lane(xa, split, boxBottom), lane(xf, split, boxBottom));
  if (lead) out.push(lead.svg);
  out.push(line(xa, boxTop, xa, merge, T.muted, 1.1), line(xf, boxTop, xf, merge, T.muted, 1.1), across(merge), mute(merge, a + 8));
  out.push(skip(T, [[lines === 1 ? CX : CX - 4, tap], [skipX, tap], [skipX, a], [CX - 8, a]], lines));
  out.push(bun(a - 8, top));

  const normAt = two ? [["norm1", xa], ["norm2", xf]] : [["norm1", CX]];
  for (const [id, x] of normAt) {
    out.push(part(id, { x: x - normW / 2, y: n.top, w: normW, h: n.h }, box(T, { cx: x, top: n.top, w: normW, h: n.h, color: T.op.norm, title: norm })));
    waypoint(id, x, n.top + n.h / 2, normW, n.h);
  }
  for (const [id, x] of [["attn", xa], ["ffn", xf]]) {
    out.push(part(id, { x: x - LANE_W / 2, y: boxTop, w: LANE_W, h: H }, boxes[id].draw(x, boxTop, H)));
    waypoint(id, x, boxTop + H / 2, LANE_W, H);
  }
  out.push(add(T, CX, a));
  waypoint("add2", CX, a, 16, 16);
  out.push(tab(T, CX - 156, top, [[`${run.count}×`, T.ink, 700], [`  ${runLayers(run)}`, T.quiet]]).svg);
  const drawnW = monoW(`drawn: layer ${layer.index}`, FONT.label) + 14;
  out.push(tab(T, CX + 156 - drawnW, top, [["drawn: ", T.quiet], [`layer ${layer.index}`, T.mark, 700]], tint(T.mark, 0.5)).svg);

  // The trail's hops: a hop that leaves the centre line or runs up a lane carries its route.
  const route = (...pts) => `M${f1(pts[0][0])} ${f1(pts[0][1])}${pts.slice(1).map(([x, y], i) => (x === pts[i][0] ? ` V${f1(y)}` : ` H${f1(x)}`)).join("")}`;
  if (two) {
    geo.hops.norm1 = [c.below, n.top + n.h, route([CX, c.below], [CX, split], [xa, split], [xa, n.top + n.h])];
    geo.hops.attn = [n.top, boxBottom, route([xa, n.top], [xa, boxBottom])];
    geo.hops.norm2 = [split, n.top + n.h, route([CX, split], [xf, split], [xf, n.top + n.h])];
    geo.hops.ffn = [n.top, boxBottom, route([xf, n.top], [xf, boxBottom])];
  } else {
    geo.hops.norm1 = [c.below, n.top + n.h];
    geo.hops.attn = [n.top, boxBottom, route([CX, n.top], [CX, split], [xa, split], [xa, boxBottom])];
    geo.hops.ffn = [n.top, boxBottom, route([CX, n.top], [CX, split], [xf, split], [xf, boxBottom])];
  }
  geo.hops.add2 = [boxTop, a + 8, `${route([xf, boxTop], [xf, merge], [CX, merge])} ${route([xa, boxTop], [xa, merge], [CX, merge], [CX, a + 8])}`];
  geo.skips.add2 = `M${CX} ${f1(tap)} H${skipX} V${f1(a)} H${CX - 8}`;
  const anchors = {
    // The attention box sits left of the feed-forward box, so its connector leaves through the bottom edge and turns right below the row.
    attn: { x: xa + LANE_W / 2 - 14, y: boxBottom, h: 0, lead: boxBottom + (two ? 11 : 9) },
    ffn: { x: xf + LANE_W / 2, y: boxTop, h: H },
    norm1: { x: normAt[0][1] + normW / 2, y: n.top, h: n.h },
  };
  if (lead) withInput(geo, anchors, input, lead.geo);
  return { svg: out.join(""), top, ...geo, anchors };
}

const BLOCK_DRAWERS = { sequential: fullBlock, parallel: parallelBlock };

/** What the attention box says under its title: the head counts, or the state size for a linear layer. */
function attnSubOf(arch, layer, looks) {
  const d = arch.dims;
  const mech = (id) => looks.find(({ m }) => m.id === id)?.m;
  const gdn = mech("gated_deltanet");
  const kda = mech("kimi_delta_attention");
  if (gdn?.facts.qkHeads && gdn.facts.vHeads) return `${gdn.facts.qkHeads} qk · ${gdn.facts.vHeads} v heads × ${gdn.facts.vHeadDim ?? "?"}`;
  if (kda?.facts.heads) return `${kda.facts.heads} heads × ${kda.facts.headDim ?? "?"}`;
  if (mech("mla")) return `${d.heads} heads · latent ${d.kvLatent ?? "?"}`;
  return `${d.heads} q · ${d.kvHeads} kv × ${d.headDim}`;
}

/** The mechanism pills, centred under the attention box's text. */
function tagRow(T, tags, color, y) {
  if (!tags.length) return "";
  const widths = tags.map((t) => pill(T, 0, 0, t, color).w);
  let x = CX - (widths.reduce((a, w) => a + w, 0) + (tags.length - 1) * 6) / 2;
  return tags.map((t, i) => { const p = pill(T, x, y, t, color); x += widths[i] + 6; return p.svg; }).join("");
}

/** A run that is not drawn in full: one block with the attention kind on the left and the feed-forward kind on the right. */
function shortBlock(arch, T, { run, b, lines, interactive }) {
  const H = 58;
  const top = b - H;
  const names = attnNames(arch, run.attnType);
  const color = kindColor(T, run.attnType);
  const ffn = run.mlpType === "moe" ? "MoE" : "Dense FFN";
  const bx = CX - BOX_W / 2;
  const by = top + 18;
  const bh = 28;
  const split = Math.round(BOX_W * 0.58);
  const out = [rect(CX - BLOCK_W / 2, top, BLOCK_W, H, { fill: T.panel, stroke: T.hair2, rx: 14 }), bundle(T, CX, b, top, lines)];
  out.push(rect(bx, by, BOX_W, bh, { fill: T.paper, rx: 8 }));
  out.push(`<path d="M${bx + 8} ${by} H${bx + split} V${by + bh} H${bx + 8} Q${bx} ${by + bh} ${bx} ${by + bh - 8} V${by + 8} Q${bx} ${by} ${bx + 8} ${by} Z" fill="${wash(T, color, 0.1)}"/>`);
  out.push(`<path d="M${bx + split} ${by} H${bx + BOX_W - 8} Q${bx + BOX_W} ${by} ${bx + BOX_W} ${by + 8} V${by + bh - 8} Q${bx + BOX_W} ${by + bh} ${bx + BOX_W - 8} ${by + bh} H${bx + split} Z" fill="${wash(T, T.op.ffn, 0.08)}"/>`);
  out.push(rect(bx, by, BOX_W, bh, { stroke: T.hair2, rx: 8 }), line(bx + split, by, bx + split, by + bh, T.hair2, 1));
  out.push(text(T, bx + split / 2, by + 18.5, names.short, { size: 12, weight: 600, fill: color, anchor: "middle" }));
  out.push(text(T, bx + split + (BOX_W - split) / 2, by + 18.5, ffn, { size: 12, weight: 600, fill: T.op.ffn, anchor: "middle" }));
  out.push(tab(T, CX - 156, top, [[`${run.count}×`, T.ink, 700], [`  ${runLayers(run)}`, T.quiet]]).svg);
  const label = `${runLayers(run)}: ${names.long}, ${run.mlpType === "moe" ? "mixture of experts" : "dense feed-forward"}. Draw layer ${run.start}.`;
  const svg = interactive
    ? `<g data-layer="${run.start}" role="button" tabindex="0" aria-label="${esc(label)}" style="cursor:pointer"><title>${esc(label)}</title>${out.join("")}</g>`
    : out.join("");
  return { svg, top };
}

// ---------- what the step-through view reads ----------

const shiftPath = (d, dx, dy) => d.replace(/([MHV])([^MHV]*)/g, (_, cmd, args) => {
  const nums = args.trim().split(/\s+/).map(Number);
  if (cmd === "H") return `H${f1(nums[0] + dx)}`;
  if (cmd === "V") return `V${f1(nums[0] + dy)}`;
  return `M${f1(nums[0] + dx)} ${f1(nums[1] + dy)}`;
});

/**
 * Where the step-through view finds the column: the stack's geometry in the frame where the view draws it (below its heading),
 * with the canvas size. Block rectangles are [cx, cy, w, h] by waypoint, and each hop is [fromY, toY] along x = cx.
 */
export function columnGeometry(arch, layerIndex = 0) {
  const stack = stackOf(arch, layerIndex, THEMES.day, { glosses: false });
  const { x, y } = STEP_AT;
  const g = stack.geometry;
  const shift = (map, f) => Object.fromEntries(Object.entries(map).map(([k, v]) => [k, f(v)]));
  return {
    cx: g.cx + x, width: STEP_W, height: y + stack.h + TOK_TAIL + 16,
    blocks: shift(g.blocks, ([bx, by, w, hh]) => [bx + x, by + y, w, hh]),
    hops: shift(g.hops, ([from, to, route]) => (route === undefined ? [from + y, to + y] : [from + y, to + y, shiftPath(route, x, y)])),
    skips: shift(g.skips, (p) => shiftPath(p, x, y)),
  };
}
