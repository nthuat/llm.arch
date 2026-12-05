// Pure: Arch -> a description of the diagram (layoutOf), and a description -> every coordinate (place).
// Nothing here draws. Adding a row, a side box or an inset means adding an item to the description; place moves the rest.
import { fmtInt, normKind, short } from "./arch.js";
import { applyEffects } from "./effects.js";

export const MAX_ROWS = 8;

/** @typedef {"tok"|"embed"|"norm1"|"attn"|"add1"|"norm2"|"ffn"|"add2"|"final_norm"|"head"|"out"} Waypoint */
/**
 * One element of the model column, listed bottom to top.
 * `gap` is the clear space between this row's bottom edge and the top edge of the row below it, before block and shell padding.
 * @typedef {Object} Row
 * @property {string} id
 * @property {"box"|"add"|"text"} kind
 * @property {string} label            may contain "\n"
 * @property {string|null} part        clickable PARTS id, null for decoration; the shell spans the first to the last row that has a part
 * @property {Waypoint|null} waypoint  the step-through trail stop it stands for
 * @property {number} w
 * @property {number} h
 * @property {"plain"|"soft"|"attn"|"mono"|"gr"} look
 * @property {boolean} repeated        inside the N× decoder block
 * @property {number} gap
 */
/** @typedef {{ id: string, anchor: string, label: string, w: number, h: number }} Side  box left of a row with an arrow into it */
/** @typedef {{ id: string, part: string, anchor: string, dy: number, label: string, w: number, h: number, link: boolean }} Module */
/**
 * Rich text beside the column ([..] = accent). side "right": dotted leader from the anchor row to the text.
 * side "left": text at the page edge, leader up to the anchor box. note: no leader, stacked under the block.
 * @typedef {Object} Callout
 * @property {string} anchor  row or side id (unused for notes)
 * @property {"right"|"left"} side
 * @property {string[]} lines
 * @property {number} size
 * @property {number} dy      text baseline relative to the anchor's centre
 * @property {number} [leaderDy]  where the leader meets the text, relative to the anchor's centre
 * @property {boolean} [note]
 */
/**
 * A right-hand panel, stacked top to bottom. `draw(frame, ctx)` returns SVG; frame = { x, y, w, h }, ctx = { arch, layer, dark, anchor }.
 * @typedef {{ id: string, anchor: string|null, w: number, h: number, draw: (frame: object, ctx: object) => string }} Inset
 */
/** @typedef {{ rows: Row[], sides: Side[], modules: Module[], callouts: Callout[], insets: Inset[], skips: Skip[], tags: Tag[], block: { label: string } }} Layout */
/**
 * A residual path from a tap below `from` to the add row `to`; `tap` is the distance under the `from` row.
 * `read`: the residual also feeds an arrow into the right edge of the `from` row (a gated read).
 * @typedef {{ from: string, to: string, tap: number, read?: boolean }} Skip
 */
/** Rotated text along the residual path, centred between the rows `from` and `to`; insets may anchor to it by id. @typedef {{ id: string, from: string, to: string, text: string }} Tag */

const ATTN_LONG = {
  GQA: "Grouped-query\nattention", MHA: "Multi-head\nattention",
  MQA: "Multi-query\nattention", MLA: "Multi-head latent\nattention",
};
export const ATTN_TYPE = { sliding_attention: "Sliding window", linear_attention: "Linear attention", chunked_attention: "Chunked attention" };

const attnLabel = (type, attn) =>
  type === "full_attention" ? ATTN_LONG[attn] : `${ATTN_TYPE[type]?.replace(/ attention$/, "") ?? type.replace(/_attention$/, "").replace(/_/g, " ")}\nattention`;

// Geometry that is not a row: the column's x, the shell and block padding, the panel stack.
const CX = 270;
const WIDTH = 1180;
const TOP = 95;
const BOTTOM_MARGIN = 23;
const SHELL_HALF = 140;
const SHELL_PAD = 29;
const BLOCK_HALF = 100;
const BLOCK_OUT = 29;
const BLOCK_IN_TOP = 27;
const BLOCK_IN_BOTTOM = 59;
const RES_INSET = 10;
const SIDE_GAP = 1;
const RIGHT_DX = 160;
const LEFT_X = 20;
const LEFT_LEAD_X = 60;
const NOTE_BELOW_BLOCK = 15;
const PANEL_X = 650;
const INSET_GAP = 70;
const INSET_BOTTOM_MARGIN = 35;
const MODULE_X = 70;
const SIDE_STACK_GAP = 6;
const SIDE_EDGE = CX - 185 + 38;
const TAG_DX = 32;
const TAG_CHAR = 5.8;
const INSET_COLUMN_GAP = 40;
const CALLOUT_GAP = 6;
const MIN_INSET_COLUMN = 760;
const INSET_STACK_SLACK = 1.6;
const CANVAS_MARGIN = 20;

const row = (id, kind, label, part, h, w, gap, extra = {}) => ({
  id, kind, label, part, waypoint: id === "sample" ? null : id, w, h, look: "plain", repeated: false, gap, ...extra,
});

const patternRows = (p) => Math.min(p, MAX_ROWS) + (p > MAX_ROWS ? 1 : 0) + 1;

/**
 * The diagram of `arch` for decoder layer `layerIndex` as data. `painters` supplies the draw function of each inset by id.
 * @returns {Layout}
 */
export function layoutOf(arch, layerIndex = 0, painters = {}) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const { dims } = arch;
  const norm = normKind(arch);
  const paint = (id) => painters[id] ?? (() => "");

  const rows = [
    row("sample", "text", "Sample input text", null, 24, 0, 0, { look: "mono" }),
    row("tok", "box", "Tokenized text", null, 22, 110, 32),
    row("embed", "box", "Token embedding layer", "embed", 22, 150, 39),
    row("norm1", "box", `${norm} 1`, "norm1", 22, 110, 0, { repeated: true }),
    row("attn", "box", attnLabel(layer.attnType, arch.attn), "attn", 58, 160, 45, { repeated: true, look: "attn" }),
    row("add1", "add", "", null, 16, 16, 38, { repeated: true }),
    row("norm2", "box", `${norm} 2`, "norm2", 22, 110, 41, { repeated: true }),
    row("ffn", "box", layer.mlpType === "moe" ? "MoE" : "Feed forward", "ffn", 26, 120, 41, { repeated: true, look: "soft" }),
    row("add2", "add", "", null, 16, 16, 49, { repeated: true }),
    row("final_norm", "box", `Final ${norm}`, "final_norm", 22, 130, 0),
    row("head", "box", "Linear output layer", "head", 22, 130, 28),
    row("out", "text", "", null, 0, 0, 15),
  ];

  const sides = [{ id: "rope", anchor: "attn", label: arch.pos, w: 76, h: 22 }];

  const has = (id) => arch.globals[id].length > 0;
  const modules = [];
  if (has("mtp")) modules.push({ id: "mtp", part: "mtp", anchor: "head", dy: 0, label: "MTP head\n(speculative)", w: 96, h: 34, link: true });
  if (has("vision")) modules.push({ id: "vision", part: "vision", anchor: "final_norm", dy: 30, label: "Vision tower\n(images)", w: 96, h: 34, link: false });

  const heads = arch.attn === "MLA"
    ? [`[${dims.heads}] heads, KV latent [${dims.kvLatent}]`, `q/k head dim [${dims.headDim}], v [${dims.vHeadDim}]`]
    : [`[${dims.heads}] Q heads, [${dims.kvHeads}] KV heads`, `head dim [${dims.headDim}]`];
  const kinds = new Set(arch.layers.map((l) => l.attnType));
  if (arch.slidingWindow && (kinds.has("sliding_attention") || kinds.size === 1)) heads.push(`sliding window [${arch.slidingWindow}]`);
  const callouts = [
    { anchor: "head", side: "right", lines: [`Vocabulary size of [${short(dims.vocab)}]`], size: 12, dy: -16, leaderDy: -20 },
    { anchor: "attn", side: "right", lines: heads, size: 12, dy: -4, leaderDy: 0 },
    { anchor: "embed", side: "right", lines: ["Embedding dimension", `of [${fmtInt(dims.hidden)}]`], size: 12, dy: 24, leaderDy: 20 },
  ];
  if (dims.context) {
    callouts.push({ anchor: "rope", side: "left", lines: ["Supported", "context length", `of [${short(dims.context)}] tokens`], size: 12, dy: 95, leaderDy: 82 });
  }
  if (arch.loops > 1) callouts.push({ note: true, side: "left", lines: [`[${dims.layers}]× distinct layers;`, `[${dims.layers * arch.loops}]× total layers`], size: 11 });
  const dense = arch.layers.filter((l) => l.mlpType === "dense").length;
  if (arch.moe && dense) {
    const leading = arch.layers.slice(0, dense).every((l) => l.mlpType === "dense");
    callouts.push({ note: true, side: "left", lines: [`${leading ? "First " : ""}[${dense}] layer(s)`, "use dense FFN" + (dims.ffnDim ? "," : ""), ...(dims.ffnDim ? [`hidden [${fmtInt(dims.ffnDim)}]`] : [])], size: 11 });
  }

  const moe = layer.mlpType === "moe" && arch.moe;
  const insets = [moe
    ? { id: "moe", anchor: "ffn", w: 530, h: 260, draw: paint("moe") }
    : { id: "swiglu", anchor: "ffn", w: 300, h: 260, draw: paint("swiglu") }];
  if (arch.pattern) insets.push({ id: "pattern", anchor: null, w: 400, h: 28 + (patternRows(arch.pattern.cycle.length) + 1) * 15, draw: paint("pattern") });

  return applyEffects({
    rows, sides, modules, callouts, insets, tags: [],
    skips: [{ from: "norm1", to: "add1", tap: 29 }, { from: "norm2", to: "add2", tap: 19 }],
    block: { label: `${dims.layers}×` },
  }, { arch, layer, paint });
}

/**
 * Every coordinate of a layout, and the canvas size.
 * Rows are placed top-down from their gaps; the shell and the N× block take their edges from the rows they enclose.
 */
export function place(layout) {
  const cx = CX;
  const resX = cx + BLOCK_HALF - RES_INSET;
  const ordered = [...layout.rows].reverse();
  const placed = new Map();
  // The shell encloses everything from the first to the last row that has a part; decoration between them (the add nodes) stays inside.
  const parts = ordered.flatMap((r, i) => (r.part ? [i] : []));
  const inShell = (r) => ordered.indexOf(r) >= parts[0] && ordered.indexOf(r) <= parts.at(-1);
  const shell = { top: 0, bottom: 0 };
  const block = { top: 0, bottom: 0 };

  let cursor = TOP;
  ordered.forEach((r, i) => {
    const above = ordered[i - 1];
    if (above) {
      if (above.repeated && !r.repeated) {
        cursor += above.gap + BLOCK_IN_BOTTOM;
        block.bottom = cursor;
        cursor += BLOCK_OUT;
      } else if (!above.repeated && r.repeated) {
        cursor += above.gap + BLOCK_OUT;
        block.top = cursor;
        cursor += BLOCK_IN_TOP;
      } else if (!inShell(above) && inShell(r)) {
        cursor += above.gap;
        shell.top = cursor;
        cursor += SHELL_PAD;
      } else if (inShell(above) && !inShell(r)) {
        cursor += SHELL_PAD;
        shell.bottom = cursor;
        cursor += above.gap;
      } else {
        cursor += above.gap;
      }
    }
    const top = cursor;
    const y = top + r.h / 2;
    placed.set(r.id, { ...r, x: cx, y, top, bottom: top + r.h });
    cursor = top + r.h;
  });
  const columnHeight = cursor + BOTTOM_MARGIN;

  const rows = layout.rows.map((r) => placed.get(r.id));
  const byId = (id) => placed.get(id);

  // Side boxes on one row stack top to bottom, centred on the row; their right edges line up.
  const sides = layout.sides.map((s) => {
    const a = byId(s.anchor);
    const group = layout.sides.filter((o) => o.anchor === s.anchor);
    const before = group.slice(0, group.indexOf(s)).reduce((sum, o) => sum + o.h + SIDE_STACK_GAP, 0);
    const total = group.reduce((sum, o) => sum + o.h, 0) + (group.length - 1) * SIDE_STACK_GAP;
    const y = group.length === 1 ? a.y : a.y - total / 2 + before + s.h / 2;
    return { ...s, x: SIDE_EDGE - s.w / 2, y, arrow: [SIDE_EDGE, a.x - a.w / 2 - SIDE_GAP] };
  });
  const boxes = new Map([...rows, ...sides].map((b) => [b.id, b]));

  const modules = layout.modules.map((m) => {
    const a = byId(m.anchor);
    return { ...m, x: MODULE_X, y: a.y + m.dy, linkTo: a.x - a.w / 2 };
  });

  const rightX = cx + RIGHT_DX;
  let noteTop = block.bottom + NOTE_BELOW_BLOCK;
  const callouts = layout.callouts.map((c) => {
    if (c.note) {
      const out = { ...c, x: LEFT_X, y: noteTop };
      noteTop += c.lines.length * 15 + 12;
      return out;
    }
    const a = boxes.get(c.anchor);
    if (c.side === "right") {
      return { ...c, x: rightX, y: a.y + c.dy, leader: [a.x + a.w / 2, a.y, rightX - 5, a.y + c.leaderDy] };
    }
    // A side box takes the leader at the middle of its bottom edge; a model row, at the bottom of its left edge.
    const end = a.kind ? [a.x - a.w / 2, a.y + a.h / 2] : [a.x, a.y + a.h / 2];
    return { ...c, x: LEFT_X, y: a.y + c.dy, leader: [LEFT_LEAD_X, a.y + c.leaderDy, ...end] };
  });
  spreadCallouts(callouts);
  const notesBottom = layout.callouts.some((c) => c.note) ? noteTop : 0;

  const tags = (layout.tags ?? []).map((t) => {
    const from = byId(t.from);
    const to = byId(t.to);
    // The label sits just above the lower row, clear of the leader that leaves the feed-forward row.
    return { ...t, x: resX + TAG_DX, y: Math.max(from.y, to.y) - 12 - (t.text.length * TAG_CHAR) / 2 };
  });
  const anchors = new Map([...boxes, ...tags.map((t) => [t.id, { x: t.x, y: t.y, w: 12, h: 0 }])]);

  // Insets stack in the order of their anchor rows, top to bottom, so their leaders cannot cross.
  // A stack that would run well past the model column continues in a second column to its right.
  // The limit is generous: a taller canvas keeps the page's scale steady as the selected layer changes; a wider one shrinks it.
  const anchorY = (s) => (s.anchor ? anchors.get(s.anchor).y : Infinity);
  const ranked = layout.insets.map((s, i) => [s, i]).sort(([a, i], [b, j]) => anchorY(a) - anchorY(b) || i - j).map(([s]) => s);
  const limit = Math.max(columnHeight, shell.top + MIN_INSET_COLUMN) * INSET_STACK_SLACK;
  const insets = [];
  let colX = PANEL_X;
  let colW = 0;
  let bottom = shell.top;
  let prev = null;
  let insetsBottom = 0;
  for (const s of ranked) {
    const gap = prev ? Math.min(prev.gap ?? INSET_GAP, s.gap ?? INSET_GAP) : 0;
    if (prev && bottom + gap + s.h > limit) {
      colX += colW + INSET_COLUMN_GAP;
      colW = 0;
      bottom = shell.top;
      prev = null;
    }
    const y = prev ? bottom + gap : bottom;
    insets.push({ ...s, x: colX, y, anchorRow: s.anchor ? anchors.get(s.anchor) : null });
    colW = Math.max(colW, s.w);
    bottom = y + s.h;
    insetsBottom = Math.max(insetsBottom, bottom + INSET_BOTTOM_MARGIN);
    prev = s;
  }
  const insetsRight = Math.max(0, ...insets.map((s) => s.x + s.w));

  const skips = layout.skips.map((s) => {
    const from = byId(s.from);
    const to = byId(s.to);
    const read = s.read ? { read: `M${resX},${from.y} H${cx + from.w / 2 + 1}`, dot: [resX, from.y] } : {};
    return { ...s, ...read, d: `M${cx},${from.bottom + s.tap} H${resX} V${to.y} H${cx + to.w / 2 + 1}` };
  });

  // The hop into each waypoint row runs from the top of the row below it to the bottom of the row.
  // `links` are the arrows between neighbouring rows. `hops` are the trail's legs: from the previous waypoint row, over any row between.
  const hops = {};
  const links = [];
  const blocks = {};
  let belowWaypoint = null;
  layout.rows.forEach((r, i) => {
    const p = byId(r.id);
    if (i) links.push([placed.get(layout.rows[i - 1].id).top, p.bottom]);
    else belowWaypoint = p;
    if (!r.waypoint) return;
    if (belowWaypoint) hops[r.waypoint] = [belowWaypoint.top, p.bottom];
    belowWaypoint = p;
    // A text row has no box: the trail stops 8px above its baseline.
    blocks[r.waypoint] = r.kind === "text" ? [cx, p.y - 8, 0, 0] : [cx, p.y, r.w, r.h];
  });

  const blockHeight = block.bottom - block.top;
  return {
    cx, resX,
    width: Math.max(WIDTH, insetsRight + (insetsRight > WIDTH ? CANVAS_MARGIN : 0)),
    height: Math.max(columnHeight, insetsBottom, notesBottom),
    columnHeight,
    rows, sides, modules, callouts, insets, skips, tags, links, hops, blocks,
    shell: { x: cx - SHELL_HALF, y: shell.top, w: SHELL_HALF * 2, h: shell.bottom - shell.top },
    block: { ...layout.block, x: cx - BLOCK_HALF, y: block.top, w: BLOCK_HALF * 2, h: blockHeight, labelX: cx - 120, labelY: block.top + blockHeight / 2 },
  };
}

/** Where the step overlay finds the column: block rectangles [cx, cy, w, h] by waypoint, the hop into each, and the two skips. */
export function columnGeometry(arch, layerIndex = 0) {
  const p = place(layoutOf(arch, layerIndex));
  return {
    cx: p.cx, resX: p.resX, width: WIDTH, height: p.columnHeight,
    blocks: p.blocks, hops: p.hops, skips: Object.fromEntries(p.skips.map((s) => [s.to, s.d])),
  };
}

/** Push callouts down, in place, where two on the same side would overlap. */
function spreadCallouts(callouts) {
  for (const side of ["right", "left"]) {
    const group = callouts.filter((c) => !c.note && c.side === side).sort((a, b) => a.y - b.y);
    group.forEach((c, i) => {
      const prev = group[i - 1];
      const floor = prev ? prev.y + (prev.lines.length - 1) * prev.size * 1.3 + prev.size + CALLOUT_GAP : -Infinity;
      if (c.y < floor) {
        const shift = floor - c.y;
        c.y += shift;
        if (c.leader && side === "right") c.leader[3] += shift;
        if (c.leader && side === "left") c.leader[1] += shift;
      }
    });
  }
}
