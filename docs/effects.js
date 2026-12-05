// Pure: how each detected mechanism changes the diagram. An effect takes a layout and returns a new one.
// Relabel a row, add a row, a side box, a callout or an inset: place() moves everything else.
// An effect that belongs to certain layers acts only when the selected layer is one of mechanism.layers.
import { fmtInt, fmtParams, normKind } from "./arch.js";
import { INSETS, branchSteps } from "./insets.js";
import { wrapLabel } from "./textfit.js";

/** @typedef {{ arch: object, layer: object, paint: (id: string) => Function }} EffectContext */
/** @typedef {(layout: object, mechanism: object, ctx: EffectContext) => object} Effect */

const INSET_GAP = 40;

const here = (m, layer) => m.layers === null || m.layers.includes(layer.index);
const hasHere = (ctx, id) => ctx.arch.mechanisms.some((m) => m.id === id && here(m, ctx.layer));

const patchRow = (l, id, patch) => ({ ...l, rows: l.rows.map((r) => (r.id === id ? { ...r, ...patch } : r)) });
/** Rows run bottom to top, so a row inserted "above" another follows it in the list. */
const rowAbove = (l, id, row) => {
  const i = l.rows.findIndex((r) => r.id === id);
  return { ...l, rows: [...l.rows.slice(0, i + 1), row, ...l.rows.slice(i + 1)] };
};
const attnLines = (l, change) => ({ ...l, callouts: l.callouts.map((c) => (c.anchor === "attn" && c.side === "right" ? { ...c, lines: change(c.lines) } : c)) });
const addInset = (l, id, anchor, m, ctx, spec = INSETS[id]) => ({
  ...l, insets: [...l.insets, { id: `${id}:${m.id}`, anchor, gap: INSET_GAP, ...spec.size(m, ctx), draw: (frame, c) => ctx.paint(id)(frame, { ...c, mech: m }) }],
});
const dropRope = (l) => ({
  ...l,
  sides: l.sides.filter((s) => s.id !== "rope"),
  callouts: l.callouts.map((c) => (c.anchor === "rope" ? { ...c, anchor: "attn" } : c)),
});

/** A linear-attention layer: no softmax, no RoPE, a recurrent state instead of a cache. */
const linearAttention = (l, label, lines) => attnLines(patchRow(dropRope(l), "attn", { label }), () => lines);

const hyperConnections = (l, m, ctx) => {
  const norm = normKind(ctx.arch);
  const [before, after] = branchSteps(m);
  const fit = (label) => ({ label, w: Math.max(96, Math.ceil(label.length * 6.2) + 22) });
  const read = { ...fit(`${m.short} ${before} (${norm})`), look: "gr" };
  const write = { kind: "box", ...fit(`${m.short} ${after}`), h: 22, look: "gr" };
  const out = ["norm1", "norm2"].reduce((acc, id) => patchRow(acc, id, read), l);
  const rows = patchRow(patchRow(patchRow(out, "final_norm", { ...fit(`Final ${m.short} ${before} (${norm})`), look: "gr" }), "add1", write), "add2", write);
  return addInset({
    ...rows,
    skips: l.skips.map((s) => ({ ...s, read: true })),
    tags: [...(l.tags ?? []), { id: "res", from: "add2", to: "add1", text: `${m.facts.branches} parallel residual streams` }],
  }, "gr", "add1", m, ctx);
};

const sandwich = (l, m, { arch }) => {
  const norm = normKind(arch);
  const post = (id, label) => ({ id, kind: "box", label, part: null, waypoint: null, w: 150, h: 22, look: "plain", repeated: true, gap: 22 });
  const out = rowAbove(rowAbove(l, "attn", post("post_attn", `Post-attention ${norm}`)), "ffn", post("post_ffn", `Post-feed-forward ${norm}`));
  return patchRow(patchRow(out, "add1", { gap: 22 }), "add2", { gap: 22 });
};

/** @type {Record<string, Effect>} Applied in this order; the first keys settle the attention label that later ones extend. */
export const EFFECTS = {
  gated_deltanet: (l, m, ctx) => {
    const f = m.facts;
    return linearAttention(addInset(l, "deltanet", "attn", m, ctx), wrapLabel(m.name), [`${m.name}:`, `[${f.qkHeads}] QK heads`, `[${f.vHeads}] V heads`]);
  },
  kimi_delta_attention: (l, m, ctx) =>
    linearAttention(addInset(l, "deltanet", "attn", m, ctx), wrapLabel(m.name), [`${m.name}:`, `[${m.facts.heads}] heads`, `head dim [${m.facts.headDim}]`]),
  mla: (l, m, ctx) => {
    const labelled = m.short === "MLA" ? l : patchRow(l, "attn", { label: wrapLabel(m.name) });
    return attnLines(addInset(labelled, "mla", "attn", m, ctx), (lines) => [...lines, `KV cache [${fmtInt(m.facts.perTokenLatentWidth)}] per token`]);
  },
  sparse_attention: (l, m, ctx) => {
    const current = l.rows.find((r) => r.id === "attn").label;
    const label = hasHere(ctx, "mla") ? `${current}\n+ ${m.short} indexer` : wrapLabel(m.name);
    const f = m.facts;
    const budget = f.blockSize > 1 ? `keeps [${fmtInt(f.tokenBudget)}] tokens` : `keeps top [${fmtInt(f.topK)}] tokens`;
    return attnLines(addInset(patchRow(l, "attn", { label }), "sparseMask", "attn", m, ctx), (lines) => [hasHere(ctx, "mla") ? `MLA + ${m.short}:` : `${m.short}:`, ...lines, budget]);
  },
  qk_norm: (l) => ({ ...l, sides: [{ id: "qknorm", anchor: "attn", label: "QK-Norm", w: 76, h: 22 }, ...l.sides] }),
  partial_rope: (l, m) => ({
    ...l,
    sides: l.sides.map((s) => (s.id === "rope" ? { ...s, label: `Partial RoPE\n(${m.facts.rotatedDims} of ${m.facts.headDim} dims)`, w: 100, h: 34 } : s)),
  }),
  hyper_connections: hyperConnections,
  sandwich_norm: sandwich,
  output_gate: (l, m) => attnLines(l, (lines) => [...lines, `output gate: [${m.facts.activation ?? "learned"}], [${m.facts.granularity ?? "per channel"}]`]),
  attention_sinks: (l, m) => attnLines(l, (lines) => [...lines, `[${m.facts.sinkLogitsPerLayer}] attention-sink logits`]),
};

/** Mechanisms that describe the whole checkpoint, so they draw whichever layer is selected. */
const GLOBAL = {
  ngram_embedding: (l, m) => ({
    ...l,
    callouts: [...l.callouts, {
      anchor: "embed", side: "left", size: 12, dy: 52, leaderDy: 40,
      lines: ["N-gram embedding", `of [${fmtParams(m.facts.tableParams)}] params,`, `orders [${m.facts.ngramOrders}]`, `at layer [${m.facts.configLayerIds}]`],
    }],
  }),
};

/** Apply every detected mechanism's effect to `layout`, for the layer in `ctx`. */
export function applyEffects(layout, ctx) {
  const order = Object.keys({ ...EFFECTS, ...GLOBAL });
  const mechanisms = [...ctx.arch.mechanisms].sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id));
  return mechanisms.reduce((l, m) => {
    if (GLOBAL[m.id]) return GLOBAL[m.id](l, m, ctx);
    return EFFECTS[m.id] && here(m, ctx.layer) ? EFFECTS[m.id](l, m, ctx) : l;
  }, layout);
}

/** What the layer-pattern panel calls an attention type: the mechanism that covers all of those layers, else null. */
export function kindName(arch, type) {
  const indexes = arch.layers.filter((l) => l.attnType === type).map((l) => l.index);
  const covers = (m) => m.layers && indexes.every((i) => m.layers.includes(i));
  const pick = ["gated_deltanet", "kimi_delta_attention", "sparse_attention"].map((id) => arch.mechanisms.find((m) => m.id === id)).find((m) => m && covers(m));
  return pick ? (pick.name.length <= 16 ? pick.name : pick.short) : null;
}

/** Each attention kind in layer order, named by its mechanism when one covers it, with how many layers use it. */
export function kindLegend(arch) {
  const types = [...new Set(arch.layers.map((l) => l.attnType))];
  return types.map((type) => ({
    type,
    name: kindName(arch, type) ?? type.replace(/_/g, " "),
    count: arch.layers.filter((l) => l.attnType === type).length,
  }));
}
