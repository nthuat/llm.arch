// Pure: the zoom panels to the right of the stack: attention, feed-forward and residual.
// A panel is a title, one plain sentence on what the part does and why, and a stack of rows: weight glyphs drawn to their real
// shapes, facts, and the illustration of a mechanism. Rows are measured first and drawn into the panel's width.
import { ffnAct, fmtInt, fmtParams, gatedFfn, isRouted, totalParams } from "./arch.js";
import { INSETS } from "./insets.js";
import { looksAt, mechanismAt } from "./looks.js";
import { attnNames } from "./names.js";
import { FONT, kindColor, line, monoW, rect, rich, richW, text, tint, wash, wrapJoints, wrapRich } from "./svg.js";
import { matricesOf, scaleOf } from "./weights.js";

/** @typedef {{ id: "ffn" | "attn" | "norm1" | "ngram", color: string, h: number, needs: number, draw: (x: number, y: number, w: number) => string }} Panel `needs` is the widest row's natural width, which must fit the panel. */

export const PANEL_W = 648;
const PAD = 20;
const INNER = PANEL_W - 2 * PAD;
const KEY_W = 78;
/** The distance between two lines of a sentence. */
const LINE = 18;

const n = fmtInt;
const sum = (groups, test = () => true) => groups.filter((g) => test(g.pattern)).reduce((a, g) => a + g.params, 0);
const HYPER = /hyper_connection|(^|\.)hc_|mhc/;
const NO_SHAPES = "weight shapes not available (config only)";

// ---------- rows ----------

const gap = (h) => ({ h, draw: () => "" });

/** One fact: a short coloured key, then a sentence that wraps inside `width`. */
function fact(T, { key, text: s }, color, width) {
  const rows = wrapRich(s, FONT.sentence, width - KEY_W);
  return {
    h: rows.length * LINE + 6,
    draw: (x, y) => text(T, x, y + 14, key, { size: FONT.label, mono: true, fill: color, weight: 700, ls: 0.8 })
      + rows.map((r, i) => rich(T, x + KEY_W, y + 14 + i * LINE, r)).join(""),
  };
}

/** A muted mono line, such as the note a panel with no weight shapes carries. */
const mono = (T, s) => ({ h: 24, draw: (x, y) => text(T, x, y + 14, s, { size: FONT.label, mono: true, fill: T.quiet }) });

/**
 * Bars on one linear scale: what this layer caches per token next to what plain multi-head attention would.
 * Each bar's sentence sits to its right, or under it when the room beside it is too short.
 */
function cacheBars(T, color, width, entries) {
  const BAR = 190;
  const k = BAR / Math.max(...entries.map((e) => e.n));
  const placed = entries.map((e) => {
    const bar = Math.max(2, e.n * k);
    const beside = KEY_W + bar + 10 + richW(e.text) <= width;
    const lines = beside ? [e.text] : wrapRich(e.text, FONT.sentence, width - KEY_W);
    return { ...e, bar, beside, lines, h: beside ? 26 : 22 + lines.length * LINE };
  });
  return {
    h: placed.reduce((a, e) => a + e.h, 0),
    draw: (x, y) => {
      const out = [text(T, x, y + 12, "KV CACHE", { size: FONT.label, mono: true, fill: color, weight: 700, ls: 0.8 })];
      let cy = y;
      for (const e of placed) {
        out.push(e.ghost
          ? rect(x + KEY_W, cy + 3, e.bar, 10, { fill: wash(T, color, 0.06), stroke: tint(color, 0.45), sw: 0.8 })
          : rect(x + KEY_W, cy + 3, e.bar, 10, { fill: tint(color, 0.85) }));
        e.lines.forEach((l, i) => out.push(e.beside ? rich(T, x + KEY_W + e.bar + 10, cy + 13, l) : rich(T, x + KEY_W, cy + 32 + i * LINE, l)));
        cy += e.h;
      }
      return out.join("");
    },
  };
}

/** Rows one under another, as a single row. */
const column = (rows) => ({
  h: rows.reduce((a, r) => a + r.h, 0),
  draw(x, y, w) {
    let cy = y;
    return rows.map((r) => { const drawn = r.draw(x, cy, w); cy += r.h; return drawn; }).join("");
  },
});

const INSET_GAP = 28;

/** A picture on the left and rows to its right, in the room it leaves. */
const beside = (picture, rows) => ({ h: Math.max(picture.h + 4, rows.h) + 14, draw: (x, y) => picture.draw(x, y + 4) + rows.draw(x + picture.w + 34, y) });

/** The illustration of the first look that names one of `ids`, or null. */
function insetOf(T, arch, looks, ids) {
  const hit = looks.find(({ look }) => ids.includes(look.inset));
  return hit ? INSETS[hit.look.inset](hit.m, arch, T) : null;
}

/** The width the rows left of a tall illustration get: all of the panel when there is none, or the picture goes under them. */
const roomLeftOf = (inset) => (inset && !inset.below ? INNER - inset.w - INSET_GAP : INNER);

/** `build(width)` makes the rows for the room they get. A tall illustration sits at their right, a wide one under them. */
function withInset(build, inset) {
  const rows = column(build(roomLeftOf(inset)));
  if (!inset) return rows;
  if (inset.below) {
    const gap = 8;
    return { h: rows.h + gap + inset.h, draw: (x, y, w) => rows.draw(x, y, w) + inset.draw(x, y + rows.h + gap) };
  }
  return { h: Math.max(rows.h, inset.h), draw: (x, y, w) => rows.draw(x, y, w - inset.w - INSET_GAP) + inset.draw(x + w - inset.w, y) };
}

// ---------- weight glyphs ----------

const GLYPH_LINE = 14;

/** The width a group title takes, with its letter spacing and a little air after it. */
const titleW = (s) => monoW(s, FONT.label) + s.length * 0.6 + 14;

/**
 * Glyph groups on one scale. Each glyph is `in` wide and `out` tall, so a GQA model's thin k and v show beside a wide q.
 * An item may carry `label`, `shape` (in place of "in → out"), `role` (a plain third line), `hot` (a stronger fill) and `split` (a line across the middle, for a fused matrix).
 * The glyphs sit on one line when they fit `maxW`, with the wide spacing if there is room and the tight if not; otherwise they flow onto more lines.
 */
function glyphRow(T, groups, { maxPx, color, scale = scaleOf(groups.flatMap((g) => g.items), maxPx), maxW = INNER }) {
  const { f, unit } = scale;
  const size = (v) => Math.max(1.5, f(v));
  const cells = groups.flatMap((g, gi) => g.items.map((m, i) => {
    const lines = [m.label ?? m.name, m.shape ?? `${n(m.in)} → ${n(m.out)}${m.packed ? " · packed" : ""}`, m.role].filter(Boolean);
    const w = size(m.in);
    return { m, w, h: size(m.out), lines, group: gi, title: i === 0 ? g.title : null, span: Math.max(w, ...lines.map((l) => monoW(l, FONT.label))) };
  }));

  /**
   * Place the cells left to right, starting a new line where the next one would pass `maxW`.
   * A group's title may run over its later cells, so the group is only as wide as its title if that is wider than its cells.
   */
  const flow = (GAP, groupGap) => {
    const rows = [[]];
    let x = 0;
    let reach = 0;
    cells.forEach((c, i) => {
      const gapBefore = i === 0 ? 0 : c.group === cells[i - 1].group ? GAP : groupGap;
      if (x > 0 && x + gapBefore + c.span > maxW) { rows.push([]); x = 0; reach = 0; } else x += gapBefore;
      rows.at(-1).push({ ...c, x });
      if (c.title) reach = x + titleW(c.title);
      x += c.span;
      if (i === cells.length - 1 || cells[i + 1].group !== c.group) x = Math.max(x, reach);
    });
    return rows;
  };
  const rows = [[18, 34], [12, 22]].map(([a, b]) => flow(a, b)).find((r) => r.length === 1) ?? flow(12, 22);
  const lineOf = (row) => {
    const title = row.some((c) => c.title) ? 22 : 0;
    const maxH = Math.max(...row.map((c) => c.h));
    return { row, title, maxH, h: title + maxH + 12 + Math.max(...row.map((c) => c.lines.length)) * GLYPH_LINE, w: Math.max(...row.map((c) => c.x + Math.max(c.span, c.title ? titleW(c.title) : 0))) };
  };
  const placed = rows.map(lineOf);
  const LINE_GAP = 16;
  const draw = (x0, y0) => {
    let top = y0;
    const out = [];
    for (const { row, title, maxH, h, w } of placed) {
      const base = top + title + maxH;
      for (const c of row) {
        if (c.title) out.push(text(T, x0 + c.x, top + 10, c.title, { size: FONT.label, mono: true, fill: T.quiet, ls: 0.6 }));
        const color_ = c.m.color ?? color;
        const gx = x0 + c.x;
        const gy = base - c.h;
        const thin = c.h < 3 || c.w < 3;
        out.push(rect(gx, gy, c.w, c.h, { fill: thin ? tint(color_, 0.85) : wash(T, color_, c.m.hot ? 0.3 : 0.13), stroke: thin ? "none" : tint(color_, 0.85) }));
        if (unit) {
          const step = f(unit);
          for (let v = step; v < c.w - 1; v += step) out.push(line(gx + v, gy, gx + v, base, tint(color_, 0.28), 0.6));
          for (let v = step; v < c.h - 1; v += step) out.push(line(gx, base - v, gx + c.w, base - v, tint(color_, 0.28), 0.6));
        }
        if (c.m.split) out.push(line(gx, gy + c.h / 2, gx + c.w, gy + c.h / 2, tint(color_, 0.95), 1.2));
        out.push(text(T, gx, base + 17, c.lines[0], { size: FONT.label, mono: true, weight: 700 }));
        c.lines.slice(1).forEach((l, i) => out.push(text(T, gx, base + 17 + (i + 1) * GLYPH_LINE, l, { size: FONT.label, mono: true, fill: i === 0 ? T.muted : T.quiet })));
      }
      out.push(line(x0 - 4, base + 0.5, x0 + w + 4, base + 0.5, T.hair2, 1));
      top += h + LINE_GAP;
    }
    return out.join("");
  };
  return { w: Math.max(...placed.map((l) => l.w)), h: placed.reduce((a, l) => a + l.h, 0) + LINE_GAP * (placed.length - 1), draw, note: scale.note };
}

// ---------- the frame ----------

const SUB = 12;

/** A panel: its title, a one-sentence lead, a sub-label of the real numbers, rows, and a note at the bottom right. */
function frame(T, id, { color, kicker, title, lead, right, sub, rows, note }) {
  const kickerW = kicker.length * (FONT.label * 0.6 + 1.2) + 12;
  const titleWidth = title.length * 17 * 0.55;
  // The params figure shares the title's line when both fit, and otherwise takes a line of its own.
  const rightOwnLine = right && kickerW + titleWidth + richW(right, FONT.sentence) + 24 > INNER;
  const leadLines = wrapRich(lead, FONT.sentence, INNER);
  const subLines = sub ? wrapJoints(sub, SUB, INNER) : [];
  const leadTop = rightOwnLine ? 50 : 32;
  const subTop = leadTop + leadLines.length * LINE + 4;
  const head = subTop + subLines.length * 17 + 8;
  const h = head + rows.reduce((a, r) => a + r.h, 0) + (note ? 28 : 14) + 4;
  return {
    id, color, h, needs: Math.max(0, ...rows.map((r) => r.w ?? 0)),
    draw(x, y, w) {
      const out = [rect(x, y, w, h, { fill: T.panel, stroke: T.hair2, rx: 12 })];
      out.push(text(T, x + PAD, y + 25, kicker, { size: FONT.label, mono: true, fill: color, weight: 700, ls: 1.2 }));
      out.push(text(T, x + PAD + kickerW, y + 26, title, { size: 17, weight: 700 }));
      if (right) out.push(rich(T, x + w - PAD, y + (rightOwnLine ? 46 : 26), right, { anchor: "end" }));
      leadLines.forEach((l, i) => out.push(rich(T, x + PAD, y + leadTop + 16 + i * LINE, l)));
      subLines.forEach((l, i) => out.push(text(T, x + PAD, y + subTop + 14 + i * 17, l, { size: SUB, mono: true, fill: T.muted })));
      let cy = y + head;
      for (const r of rows) { out.push(r.draw(x + PAD, cy, w - 2 * PAD)); cy += r.h; }
      if (note) out.push(text(T, x + w - PAD, y + h - 14, note, { size: FONT.label, mono: true, fill: T.quiet, anchor: "end" }));
      return out.join("");
    },
  };
}

// ---------- attention ----------

const ATTN_ORDER = ["q_a_proj", "wq_a", "q_b_proj", "wq_b", "wq_b_gate", "kv_a_proj_with_mqa", "wkv_a", "kv_b_proj", "wkv_b", "q_proj", "k_proj", "v_proj", "qkv_proj", "query_key_value", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "index_qk_proj", "o_proj", "out_proj", "wo", "dense"];
const ATTN_GROUP = [
  [/^(q_a_proj|wq_a|q_b_proj|wq_b|wq_b_gate)$/, "query"], [/^(kv_a_proj_with_mqa|wkv_a|kv_b_proj|wkv_b)$/, "kv"],
  [/^index_/, "indexer"], [/^(o_proj|out_proj|wo|dense)$/, "out"], [/./, "in"], // dense: Phi's and GPT-NeoX's output projection
];
const GROUP_TITLES = { in: "IN", query: "QUERY PATH", kv: "KEY / VALUE PATH", indexer: "INDEXER", out: "OUT" };

/** The attention matrices as glyph groups, in reading order, each with the plain role of its matrix. */
function attentionGroups(mats, roles) {
  const sorted = [...mats].sort((a, b) => (ATTN_ORDER.indexOf(a.name) + 1 || 99) - (ATTN_ORDER.indexOf(b.name) + 1 || 99));
  return Object.keys(GROUP_TITLES).map((group) => ({
    title: GROUP_TITLES[group],
    items: sorted.filter((m) => ATTN_GROUP.find(([re]) => re.test(m.name))[1] === group).map((m) => ({ ...m, ...roles(m) })),
  })).filter((g) => g.items.length);
}

/** What each attention kind is, in one sentence: the ratio of query heads to key-value heads, the latent, the state, the window. */
function attentionLead(arch, layer, ctx) {
  const d = arch.dims;
  const ratio = +(d.heads / d.kvHeads).toFixed(2);
  const lead = {
    linear: "This layer keeps a fixed-size running state in place of a cache, so its memory does not grow with the text.",
    sliding: "A short window keeps this layer cheap: its work and its cache stay the same size however long the text gets.",
    chunked: "Each token reads only its own fixed-size chunk, so this layer's cache stays bounded.",
    mla: ctx.mine ? `Keys and values squeeze into one small latent per token, so the cache holds [${n(ctx.mine)}] numbers, not [${n(ctx.ref)}].` : "Keys and values squeeze into one small latent per token, so the cache is much smaller.",
    mqa: `All [${d.heads}] query heads share one key/value head, so the cache is [${d.heads}×] smaller than multi-head attention.`,
    mha: "Every query head keeps its own keys and values, so this layer's cache is the largest of the common designs.",
    gqa: `Every [${ratio}] query heads share one key/value head, so the cache is [${ratio}×] smaller than plain multi-head attention.`,
  };
  const key = layer.attnType === "linear_attention" || ctx.state ? "linear" : layer.attnType === "sliding_attention" && arch.slidingWindow ? "sliding"
    : layer.attnType === "chunked_attention" ? "chunked" : ctx.mla ? "mla" : arch.attn.toLowerCase();
  return lead[key] ?? lead.gqa;
}

function attentionPanel(arch, layer, T) {
  const d = arch.dims;
  const color = kindColor(T, layer.attnType);
  const looks = looksAt(arch, layer.index);
  const mech = (id) => looks.find(({ m }) => m.id === id)?.m;
  const gate = mech("output_gate");
  const state = mech("gated_deltanet") ?? mech("kimi_delta_attention");
  const mla = mech("mla");
  const mats = matricesOf(layer.tensors.attn, arch.quant, { hidden: d.hidden });
  const params = sum(layer.tensors.attn);
  const f = (state ?? mla)?.facts ?? {};
  const mine = mla ? f.perTokenLatentWidth : 2 * d.kvHeads * d.headDim;
  const ref = mla ? d.heads * (d.headDim + d.vHeadDim) : 2 * d.heads * d.headDim;
  const sub = state ? [f.qkHeads && `${f.qkHeads} q/k heads`, f.vHeads && `${f.vHeads} v heads × ${f.vHeadDim}`, f.heads && `${f.heads} heads × ${f.headDim}`, f.convKernel && `conv kernel ${f.convKernel}`].filter(Boolean).join(" · ")
    : mla ? `${d.heads} heads · q/k ${f.qkNopeHeadDim} + ${f.qkRopeHeadDim} RoPE · v ${f.vHeadDim} · latent ${f.kvLoraRank}`
      : `${d.heads} q · ${d.kvHeads} kv heads × ${d.headDim}`;

  const qGate = /q_proj outputs$/.test(gate?.facts.gateSource ?? "");
  const sparse = mech("sparse_attention")?.facts ?? {};
  const u = (x) => x ?? "?";
  const query = `${d.heads} × ${Number.isInteger(f.qkNopeHeadDim + f.qkRopeHeadDim) ? f.qkNopeHeadDim + f.qkRopeHeadDim : "?"}`;
  const kvOut = `${d.heads} × (${u(f.qkNopeHeadDim)} k + ${u(f.vHeadDim)} v)`;
  const latent = `${u(f.kvLoraRank)} latent + ${u(f.qkRopeHeadDim)} RoPE k`;
  const back = { role: "back to the stream" };
  // A delta-rule layer has the same number of heads on q, k and v, which its own facts give; the config's kv count is for the softmax layers.
  const perHead = (count) => (state && f.heads ? `${f.heads} heads × ${f.headDim}` : `${count} heads × ${d.headDim}`);
  const roles = {
    // Each head's query and gate sit side by side in q_proj, so nothing splits the matrix in two.
    q_proj: { role: qGate ? `${d.heads} × ${2 * d.headDim}: q then gate` : perHead(d.heads) },
    k_proj: { role: perHead(d.kvHeads) }, v_proj: { role: perHead(d.kvHeads) },
    o_proj: back, out_proj: back, wo: back, dense: back, query_key_value: { role: "q, k, v for every head" },
    index_qk_proj: { label: "index_qk", role: sparse.indexerHeads ? `${sparse.indexerHeads} q + ${u(sparse.indexerKvHeads)} k × ${u(sparse.indexerHeadDim)}` : null },
    b_proj: { role: "write rate" }, f_a_proj: { role: "decay, down" }, f_b_proj: { role: "decay, up" }, g_a_proj: { role: "output gate, down" }, g_b_proj: { role: "output gate, up" },
    in_proj_qkv: { role: "q, k, v for every head" }, in_proj_z: { role: "output gate" }, in_proj_a: { role: "decay, 1 per v head" }, in_proj_b: { role: "write rate, 1 per v head" },
    q_a_proj: { role: "query latent" }, wq_a: { role: "query latent" }, q_b_proj: { role: query }, wq_b: { role: query },
    kv_a_proj_with_mqa: { label: "kv_a_proj", role: latent, hot: true }, wkv_a: { role: latent, hot: true },
    kv_b_proj: { role: kvOut }, wkv_b: { role: kvOut },
  };
  const glyphs = mats.length ? glyphRow(T, attentionGroups(mats, (m) => roles[m.name] ?? {}), { maxPx: mla ? 104 : state ? 96 : 92, color }) : null;
  const inset = insetOf(T, arch, looks, ["mask", "state"]);
  const facts = looks.flatMap(({ m, look, ctx }) => [].concat(look.fact?.(m, ctx) ?? [])).filter((x) => x.panel !== "resid");
  const body = (width) => {
    const left = facts.map((x) => fact(T, x, color, width));
    if (!state && mine) {
      const own = mla ? `[${n(mine)}] values per token: ${f.kvLoraRank} latent + ${f.qkRopeHeadDim} RoPE key` : `[${n(mine)}] values per token: k and v, ${d.kvHeads} heads × ${d.headDim}`;
      const full = mla ? `[${n(ref)}] with k and v per head (${Math.round(ref / mine)}×\u00a0more)` : `[${n(ref)}] with one per query head (${ref / mine}×\u00a0more)`;
      // QSA's indexer caches its own key, one per block of tokens (cache.update_compressed_states).
      const blockKeys = mech("sparse_attention")?.short === "QSA" && sparse.indexerHeadDim && sparse.blockSize ? sparse.indexerHeadDim / sparse.blockSize : null;
      const indexer = blockKeys ? [{ n: blockKeys, text: `+[${n(blockKeys)}] for the indexer: one ${n(sparse.indexerHeadDim)}-wide key per block of ${n(sparse.blockSize)}` }] : [];
      left.push(gap(8), cacheBars(T, color, width, [{ n: mine, text: own }, ...indexer, ...(ref > mine ? [{ n: ref, text: full, ghost: true }] : [])]));
    }
    return left;
  };
  const rows = glyphs ? [{ h: glyphs.h, w: glyphs.w, draw: (x, y) => glyphs.draw(x, y) }, gap(14)] : [mono(T, NO_SHAPES), gap(6)];
  rows.push(withInset(body, inset));
  return frame(T, "attn", {
    color, kicker: "ATTENTION", title: attnNames(arch, layer.attnType).long, lead: attentionLead(arch, layer, { mla, state, mine, ref }),
    right: params ? `[${fmtParams(params)}] params` : null, sub, rows, note: glyphs?.note,
  });
}

// ---------- feed-forward ----------

const FFN_ORDER = ["gate_up_proj", "gate_proj", "w1", "up_proj", "w3", "down_proj", "w2"];
/** Known names in FFN_ORDER; any other matrix up before the one that projects back to the hidden size (fc1 before fc2, dense_h_to_4h before dense_4h_to_h). */
const byFfn = (hidden) => {
  const rank = (m) => (FFN_ORDER.includes(m.name) ? FFN_ORDER.indexOf(m.name) : m.out === hidden ? FFN_ORDER.length + 1 : FFN_ORDER.length);
  return (a, b) => rank(a) - rank(b);
};

/** Deterministic example pick of k experts out of e, spread out. */
function examplePick(e, k, seed) {
  let s = seed * 9301 + 49297;
  const picked = new Set();
  while (picked.size < Math.min(k, e)) { s = (s * 9301 + 49297) % 233280; picked.add(Math.floor((s / 233280) * e)); }
  return picked;
}

/** One cell per expert, an example few lit in amber, and the shared expert boxed beside them. */
function expertGrid(T, moe, color, seed) {
  const cols = Math.min(32, Math.max(8, Math.ceil(Math.sqrt(moe.experts * 2.2))));
  const pitch = 9;
  const cell = pitch - 1.5;
  const lit = examplePick(moe.experts, moe.topK, seed);
  const gw = cols * pitch - 1.5;
  const gh = Math.ceil(moe.experts / cols) * pitch - 1.5;
  const shared = moe.shared ? Math.max(cell * 2, 18) : 0;
  return {
    w: gw + (shared ? 26 + shared + 8 : 0), h: gh + (shared ? 20 : 0),
    draw(x, y) {
      const out = Array.from({ length: moe.experts }, (_, i) => {
        const cx = x + (i % cols) * pitch;
        const cy = y + Math.floor(i / cols) * pitch;
        return lit.has(i) ? rect(cx, cy, cell, cell, { fill: T.amber, rx: 1.5 }) : rect(cx, cy, cell, cell, { fill: wash(T, color, 0.1), stroke: tint(color, 0.3), sw: 0.6, rx: 1.5 });
      });
      if (shared) {
        const sx = x + gw + 26;
        const sy = y + Math.min(gh / 2, 40) - shared / 2;
        out.push(text(T, x + gw + 13, sy + shared / 2 + 4, "+", { size: FONT.sentence, fill: T.muted, anchor: "middle" }));
        out.push(rect(sx - 3, sy - 3, shared + 6, shared + 6, { stroke: tint(color, 0.9), sw: 1.2, rx: 4 }), rect(sx, sy, shared, shared, { fill: T.amber, rx: 2 }));
        out.push(text(T, sx + shared / 2, sy + shared + 15, "shared", { size: FONT.label, mono: true, fill: T.muted, anchor: "middle" }));
        if (moe.sharedGate) out.push(text(T, sx + shared / 2, sy + shared + 29, "× σ(gate)", { size: FONT.label, mono: true, fill: T.muted, anchor: "middle" }));
      }
      return out.join("");
    },
  };
}

function ffnPanel(arch, layer, T) {
  const d = arch.dims;
  const color = T.op.ffn;
  const groups = layer.tensors.ffn.filter((g) => !HYPER.test(g.pattern));
  const mats = matricesOf(groups, arch.quant, { hidden: d.hidden });
  const params = sum(groups);
  const act = ffnAct(arch, layer);
  const right = params ? `[${fmtParams(params)}] params` : null;
  const moe = layer.mlpType === "moe" ? arch.moe : null;
  const glyph = (m) => ({ ...m, split: m.name === "gate_up_proj", role: m.packed ? "MXFP4 · logical shape" : null });

  if (!moe) {
    const dense = mats.filter((m) => /(gate|up|down)_proj$/.test(m.name));
    const items = (dense.length ? dense : mats).sort(byFfn(d.hidden)).map(glyph);
    const width = items.find((m) => m.name !== "down_proj")?.out ?? d.ffnDim;
    const row = items.length ? glyphRow(T, [{ title: gatedFfn(layer) ? "GATE · UP · DOWN" : "UP · DOWN", items }], { maxPx: 96, color }) : null;
    return frame(T, "ffn", {
      color, kicker: "FEED-FORWARD", title: `Feed-forward · ${act}`, right, note: row?.note,
      lead: params ? "Every token passes through the whole block, so all of its weights work on every token." : "Every token passes through the whole block.",
      sub: width ? `${act} ${n(d.hidden)} → ${n(width)} → ${n(d.hidden)}` : act,
      rows: [row ? { h: row.h, w: row.w, draw: (x, y) => row.draw(x, y) } : mono(T, NO_SHAPES), gap(14), ...(params ? [fact(T, { key: "DENSE", text: `Every token runs the whole block: all [${fmtParams(params)}] weights.` }, color, INNER)] : [])],
    });
  }

  const routed = mats.filter((x) => isRouted(x.pattern));
  const shared = mats.filter((x) => /shared_expert/.test(x.pattern) && !/shared_expert_gate/.test(x.pattern));
  const router = mats.find((x) => /\.(gate|router)$/.test(x.pattern.replace(/\.weight$/, "")) && !/experts/.test(x.pattern));
  const routedParams = sum(groups, isRouted);
  const active = params - routedParams + (routedParams / moe.experts) * moe.topK;
  const width = moe.expertDim ?? (routed.find((x) => x.name === "gate_up_proj")?.out ?? 0) / 2;
  const glyphGroups = routed.length ? [{ title: `ONE ROUTED EXPERT · ×${moe.experts}`, items: routed.sort(byFfn(d.hidden)).map(glyph) }] : [];
  if (shared.length) glyphGroups.push({ title: `SHARED EXPERT · ×${moe.shared}`, items: shared.sort(byFfn(d.hidden)).map(glyph) });
  const routerItem = router ? [{ ...router, name: "router", role: moe.router?.short }] : [];
  const scale = scaleOf([...glyphGroups.flatMap((g) => g.items), ...routerItem], 72);
  const row = glyphGroups.length ? glyphRow(T, glyphGroups, { color, scale }) : null;
  const routerRow = router ? glyphRow(T, [{ items: routerItem }], { color, scale }) : null;
  const grid = expertGrid(T, moe, color, layer.index + 3);
  const plural = (k, one, many) => (k === 1 ? one : many);
  const facts = (width) => [
    { key: "LIT", text: `{${moe.topK}} amber ${plural(moe.topK, "cell", "cells")}: the ${plural(moe.topK, "expert", "experts")} one example token picked. Every token picks its own ${moe.topK}.` },
    ...(moe.shared ? [{ key: "SHARED", text: `The boxed cell is the shared expert: every token runs it, on top of its ${moe.topK}${moe.sharedGate ? ", scaled by sigmoid(shared_expert_gate(x))" : ""}.` }] : []),
    ...(params ? [{ key: "PER TOKEN", text: `[${fmtParams(active)}] of the [${fmtParams(params)}] weights in this block run for one token.` }] : []),
  ].map((x) => fact(T, x, color, width));
  // The grid with the router glyph under it, the facts beside both, and the expert matrices in a row under them.
  const left = {
    w: Math.max(grid.w, routerRow?.w ?? 0),
    h: grid.h + (routerRow ? 16 + routerRow.h : 0),
    draw: (x, y) => grid.draw(x, y) + (routerRow ? routerRow.draw(x, y + grid.h + 16) : ""),
  };
  const rows = [beside(left, column(facts(INNER - left.w - 34))), ...(row ? [{ h: row.h, w: row.w, draw: (x, y) => row.draw(x, y) }] : [mono(T, NO_SHAPES)])];
  const packed = routed.some((x) => x.packed) ? " · experts MXFP4" : "";
  return frame(T, "ffn", {
    color, kicker: "FEED-FORWARD", title: "Mixture of experts", note: row?.note,
    lead: `Only [${moe.topK}] of [${n(moe.experts)}] experts ${moe.topK === 1 ? "runs" : "run"} for a token, so most weights sit idle for any one token.`,
    right: params ? `[${fmtParams(params)}] params · {${fmtParams(active)}} per token` : null,
    sub: `${n(moe.experts)} experts · top ${moe.topK}${moe.shared ? ` + ${moe.shared} shared` : ""}${width ? ` · each ${act} ${n(d.hidden)} → ${n(width)} → ${n(d.hidden)}` : ""}${packed}`,
    rows,
  });
}

// ---------- n-gram embedding ----------

/** The n-gram embedding: what it looks up, the matrices of the layer's module on one scale, and how it gates and smooths what it adds. */
function ngramPanel(arch, layer, T, hit) {
  const color = T.op.embed;
  const d = arch.dims;
  const f = hit.m.facts;
  const u = (x) => x ?? "?";
  const groups = layer.tensors.ngram;
  const mats = matricesOf(groups, arch.quant, { hidden: d.hidden });
  const conv = groups.find((g) => /(^|\.)conv1d\./.test(g.pattern) && g.shapes[0].shape.length === 3)?.shapes[0].shape;
  const key = mats.find((x) => x.name === "key_proj");
  const value = mats.find((x) => x.name === "value_proj");
  const streams = mechanismAt(arch, layer.index, "hyper_connections")?.facts.branches ?? (key && value ? key.out / value.out : null);
  const lookups = Number.isInteger(f.ngramSize) && Number.isInteger(f.hashHeadsPerOrder) ? (f.ngramSize - 1) * f.hashHeadsPerOrder : null;
  const total = totalParams(arch);
  const params = sum(groups) + (f.tableParams ?? 0);
  const kernel = conv?.[2] ?? f.convKernel;
  const items = [
    ...(key ? [{ ...key, role: streams ? `one key per stream: ${streams} × ${n(key.out / streams)}` : "one key per stream" }] : []),
    ...(value ? [{ ...value, role: "one value, shared by the streams" }] : []),
  ];
  const convItem = conv ? [{ name: "conv1d", in: conv[2], out: conv[0], shape: `${n(conv[0])} channels × ${conv[2]}`, role: "depthwise, per channel" }] : [];
  const glyphGroups = [{ title: "PROJECTIONS", items }, { title: "CONV", items: convItem }].filter((g) => g.items.length);
  const glyphs = glyphGroups.length ? glyphRow(T, glyphGroups, { maxPx: 72, color }) : null;
  const picture = INSETS.ngram(hit.m, arch, T);
  const share = total && f.tableParams ? Math.round((100 * f.tableParams) / total) : null;
  const facts = [
    // Qwen4MoeTextPLELayer.forward: g = <norm_key(k)_s, norm_query(x)_s> / √hidden, then sign(g)·√|g|, then sigmoid(·) × value;
    // out = gated + SiLU(conv(norm_conv(gated))).
    { key: "GATE", text: `Each of the [${u(streams)}] streams has its own key, made from the looked-up vector. The key and the stream are RMS-normed, and their dot product over √[${n(d.hidden)}], g, becomes sign(g)·√|g| and then a sigmoid, which scales the one shared value. The module reads the stream only here.` },
    { key: "CONV", text: `The gated value is RMS-normed (norm_conv) and goes through a causal depthwise conv${kernel ? `, kernel [${kernel}]` : ""}${Number.isInteger(f.ngramSize) ? ` with dilation [${f.ngramSize}]` : ""}, and SiLU; the result is added to the gated value as it was before the norm, so neighbouring tokens' lookups bleed in.` },
    ...(f.tableParams ? [{ key: "TABLES", text: `[${fmtParams(f.tableParams)}] values${f.tableShards ? ` in [${n(f.tableShards)}] shards` : ""}${share ? `, [${share}%] of the model` : ""}. They count under the token embedding, not under this layer.` }] : []),
  ].map((x) => fact(T, x, color, INNER));
  const rows = [...(picture ? [picture, gap(10)] : []), ...(glyphs ? [{ h: glyphs.h, w: glyphs.w, draw: (x, y) => glyphs.draw(x, y) }, gap(14)] : [mono(T, NO_SHAPES), gap(6)]), column(facts)];
  const grams = Number.isInteger(f.ngramSize) ? `2–${f.ngramSize}-grams` : "n-grams";
  return frame(T, "ngram", {
    color, kicker: "N-GRAM", title: `Embedding added in layer ${layer.index}`,
    lead: `Each token and the ${Number.isInteger(f.ngramSize) ? `[1–${f.ngramSize - 1}]` : "few"} before it are hashed and looked up; a projection of the vector, gated per stream, is added to every residual stream as this layer starts.`,
    right: params ? `[${fmtParams(params)}] params` : null,
    sub: `${grams} × ${u(f.hashHeadsPerOrder)} heads${lookups ? ` = ${lookups} lookups` : ""} · ${Number.isInteger(f.embedDim) ? n(f.embedDim) : "?"}-wide vector`,
    rows, note: glyphs?.note,
  });
}

// ---------- residual ----------

function residualPanel(arch, layer, T, hit) {
  const color = T.op.resid;
  const streams = hit.look.streams(hit.m);
  const { n: count } = streams;
  const picture = INSETS.streams(hit.m, arch, T);
  const facts = looksAt(arch, layer.index).flatMap(({ m, look, ctx }) => [].concat(look.fact?.(m, ctx) ?? [])).filter((x) => x.panel === "resid");
  const width = INNER - picture.w - 34;
  const left = facts.map((x) => fact(T, x, color, width));
  const body = { h: Math.max(picture.h, left.reduce((a, r) => a + r.h, 0)), draw: (x, y) => picture.draw(x, y) + left.reduce((s, r, i) => s + r.draw(x + picture.w + 34, y + left.slice(0, i).reduce((a, q) => a + q.h, 0), width), "") };
  const params = sum(Object.values(layer.tensors).flat(), (p) => HYPER.test(p));
  return frame(T, "norm1", {
    color, kicker: "RESIDUAL", title: count ? `${streams.title} · ${count} streams` : streams.title,
    // Qwen4MoeTextModel.forward copies the embedding into each stream (hidden_states.repeat); other layouts keep their own wording.
    lead: hit.m.short === "GR"
      ? `The token's embedding is copied into ${count ? `[${count}] ` : ""}parallel streams. Each sub-block reads a mix of them and writes back to all of them.`
      : `The residual path is split into ${count ? `[${count}] ` : ""}parallel streams. Each sub-block reads a mix of them and writes back to all of them.`,
    right: params ? `[${fmtParams(params)}] per layer` : null,
    sub: `${count ?? "several"} residual streams of ${n(arch.dims.hidden)}`, rows: [body],
  });
}

/**
 * The panels for layer `layerIndex`, top to bottom in the order their parts read from the top of the stack: feed-forward, attention, residual,
 * and last the side input a layer starts with.
 * @returns {Panel[]}
 */
export function panelsOf(arch, layerIndex, T) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const looks = looksAt(arch, layer.index);
  const streams = looks.find(({ look }) => look.streams);
  const input = looks.find(({ look }) => look.input);
  return [ffnPanel(arch, layer, T), attentionPanel(arch, layer, T), ...(streams ? [residualPanel(arch, layer, T, streams)] : []), ...(input ? [ngramPanel(arch, layer, T, input)] : [])];
}
