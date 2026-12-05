// Pure domain: (Arch, config, layer, position) -> the journey of one token through the model. No DOM.
// Flow registries pick the step builders per layer, so the UI never branches on attention or MLP kind.
import { fmtBytes, fmtInt, normKind, trim } from "./arch.js";

export const DEFAULT_POSITION = 4096;
const BYTES = 2; // bf16

const vec = (name, n) => `${name} [${n}]`;
const headsOf = (n, d) => `${n} head${n === 1 ? "" : "s"} × ${d}`;
const percent = (a, b) => `${Math.round((100 * a) / b)}%`;

// ---------- tensor groups ----------

const Q_RE = /(^|[._])q_proj\.weight$/;
const K_RE = /(^|[._])k_proj\.weight$/;
const QKV_RE = /(^|[._])qkv_proj\.weight$/;
const OUT_RE = /(^|[._])(o_proj|out_proj|wo)\./;
const ROUTER_RE = /(router|(^|\.)gate\.(weight|bias)|expert_bias|e_score_correction|shared_expert_gate)/;
const HC_RE = /(hyper_connection|mhc_)/;

const sum = (groups) => groups.reduce((s, g) => s + g.params, 0);
const match = (groups, re) => groups.filter((g) => re.test(g.pattern));
const firstShape = (groups, re) => match(groups, re)[0]?.shapes[0].shape ?? null;
const positive = (n, fallback) => (Number.isInteger(n) && n > 0 ? n : fallback);

/** Real tensors when present, else a config-derived estimate flagged as such. */
const weights = (groups, fallback) => {
  const params = sum(groups);
  return params ? { params, estimated: false } : { params: fallback ?? 0, estimated: true };
};

function splitFfn(groups) {
  const kinds = { hc: [], router: [], shared: [], routed: [], dense: [] };
  for (const g of groups) {
    const p = g.pattern;
    const kind = HC_RE.test(p) ? "hc" : ROUTER_RE.test(p) ? "router" : /shared/.test(p) ? "shared" : /\.experts\./.test(p) ? "routed" : "dense";
    kinds[kind].push(g);
  }
  return kinds;
}

// ---------- per-layer dims ----------

const gatedQuery = (config) => config.attn_output_gate === true || Boolean(config.output_gate_type && config.output_gate_type !== "none");
const rotaryFraction = (config) => Number(/"partial_rotary_factor":\s*(0\.\d+)/.exec(JSON.stringify(config))?.[1] ?? 1);

/** Q heads and KV heads come from this layer's projections, since they can differ from the config (Laguna). */
function softmaxDims(arch, config, attn) {
  const { headDim: d, heads, kvHeads } = arch.dims;
  const gated = gatedQuery(config);
  const q = firstShape(attn, Q_RE);
  const k = firstShape(attn, K_RE);
  const qkv = firstShape(attn, QKV_RE);
  const qHeads = q ? positive(q[0] / (d * (gated ? 2 : 1)), heads) : qkv ? positive(qkv[0] / d - 2 * kvHeads, heads) : heads;
  const kv = k ? positive(k[0] / d, kvHeads) : kvHeads;
  const rot = Math.round(d * (arch.pos === "Partial RoPE" ? rotaryFraction(config) : 1));
  return { qHeads, kvHeads: kv, gated, rope: { q: qHeads, k: kv, dim: rot }, kvPerToken: 2 * kv * d * BYTES, kvShape: `k, v [${kv} × ${d}] each` };
}

function mlaDims(arch, config) {
  const rank = config.kv_lora_rank ?? 0;
  const rope = config.qk_rope_head_dim ?? 0;
  return {
    qHeads: arch.dims.heads, kvHeads: 1, rank, ropeDim: rope, gated: false, rope: { q: arch.dims.heads, k: 1, dim: rope },
    kvPerToken: (rank + rope) * BYTES, kvShape: `c_kv [${rank}] + k_rope [${rope}]`,
  };
}

/** Tokens of cache this layer scans at position t. */
function cacheLen(arch, config, layer, t) {
  if (layer.attnType === "sliding_attention" && arch.slidingWindow) return Math.min(t, arch.slidingWindow);
  const chunk = config.attention_chunk_size;
  if (layer.attnType === "chunked_attention" && positive(chunk, 0)) return ((t - 1) % chunk) + 1;
  return t;
}

const attnFlowOf = (arch, layer) => (arch.attn === "MLA" ? "mla" : layer.attnType === "linear_attention" ? "linear" : "softmax");

function layerCtx(arch, config, layer, t) {
  const tl = layer.tensors;
  const flow = attnFlowOf(arch, layer);
  const dims = flow === "mla" ? mlaDims(arch, config) : flow === "softmax" ? softmaxDims(arch, config, tl.attn) : {};
  const out = match(tl.attn, OUT_RE);
  const window = layer.attnType === "sliding_attention" ? arch.slidingWindow : null;
  return {
    arch, config, layer, t, flow, tl, hidden: arch.dims.hidden, headDim: arch.dims.headDim, ...dims,
    len: cacheLen(arch, config, layer, t), window,
    attnOut: out, attnIn: tl.attn.filter((g) => !out.includes(g)), ffn: splitFfn(tl.ffn),
  };
}

// ---------- step construction ----------

const step = (fields) => ({ approx: false, kvBytes: 0, flops: 0, bytesRead: 0, ops: [], ...fields });
const matmul = ({ params, estimated }) => ({ flops: 2 * params, bytesRead: params * BYTES, approx: estimated });

const normStep = (id, part, title, pick) => (ctx) => {
  const w = weights(pick(ctx), ctx.hidden);
  return step({
    id, part, title, ...matmul(w),
    ops: [{ label: normKind(ctx.arch), from: vec("x", ctx.hidden), to: vec("x_norm", ctx.hidden) }],
    note: `Reads ${fmtInt(w.params)} norm weights (${fmtBytes(w.params * BYTES)}) and rescales the vector. The arithmetic is negligible next to the matrix multiplies.`,
  });
};

function residualStep(id, part, title, hcGroups) {
  return (ctx) => {
    const hc = sum(hcGroups(ctx));
    const mixing = hc ? ` It also applies ${fmtInt(hc)} hyper-connection mixing weights (${fmtBytes(hc * BYTES)}).` : "";
    return step({
      id, part, title, flops: ctx.hidden + 2 * hc, bytesRead: hc * BYTES,
      ops: [{ label: "residual add", from: `${vec("x", ctx.hidden)} + ${vec("block out", ctx.hidden)}`, to: vec("x", ctx.hidden) }],
      note: `Adds the block output back onto the residual stream, ${fmtInt(ctx.hidden)} additions.${mixing}`,
    });
  };
}

// ---------- attention steps ----------

function qkvStep(ctx) {
  const { hidden: h, headDim: d, qHeads, kvHeads, gated, attnIn } = ctx;
  const w = weights(attnIn, h * (qHeads + 2 * kvHeads) * d);
  const q = gated ? `q [${qHeads * d}] + gate [${qHeads * d}] = ${headsOf(qHeads, d)} each` : `q [${qHeads * d}] = ${headsOf(qHeads, d)}`;
  const ops = [
    { label: "q_proj", from: vec("x", h), to: q },
    { label: "k_proj", from: vec("x", h), to: `k [${kvHeads * d}] = ${headsOf(kvHeads, d)}` },
    { label: "v_proj", from: vec("x", h), to: `v [${kvHeads * d}] = ${headsOf(kvHeads, d)}` },
  ];
  return step({
    id: "qkv", part: "attn", title: "Query, key and value projections", ops, ...matmul(w),
    note: `Reads ${fmtBytes(w.params * BYTES)} of projection weights. ${qHeads} query heads share ${kvHeads} KV heads, so ${trim(qHeads / kvHeads)} queries read each cached key. At batch size 1 every weight byte feeds one multiply-add, so this step waits on memory, not compute.`,
  });
}

const MLA_OPS = [
  [/(q_a_proj|wq_a)\./, "x", "c_q"], [/(q_b_proj|wq_b)\./, "c_q", "q"], [/(^|[._])q_proj\./, "x", "q"],
  [/(kv_a_proj_with_mqa|wkv_a)\./, "x", "c_kv + k_rope"], [/(kv_b_proj|wkv_b)\./, "c_kv", "k_nope + v"],
];

function mlaOps(ctx) {
  const ops = MLA_OPS.flatMap(([re, from, to]) => {
    const g = match(ctx.attnIn, re).find((x) => x.shapes[0].shape.length === 2);
    const [out, inn] = g?.shapes[0].shape ?? [];
    const label = g?.pattern.replace(/\.weight$/, "").split(".").pop();
    return g ? [{ label, from: vec(from, inn), to: vec(to, out) }] : [];
  });
  return ops.length ? ops : [{ label: "q and kv projections", from: vec("x", ctx.hidden), to: `c_kv [${ctx.rank}] + k_rope [${ctx.ropeDim}]` }];
}

function mlaProjStep(ctx) {
  const w = weights(ctx.attnIn, 0);
  return step({
    id: "qkv", part: "attn", title: "Latent query and key/value projections", ops: mlaOps(ctx), ...matmul(w), approx: true,
    note: `Reads ${fmtBytes(w.params * BYTES)} of weights. Keys and values are compressed into a ${ctx.rank}-dimensional latent per token, which is all the cache stores.`,
  });
}

function linearProjStep(ctx) {
  const w = weights(ctx.attnIn, 0);
  const proj = ctx.attnIn.filter((g) => g.shapes[0].shape.length === 2 && g.shapes[0].shape[1] === ctx.hidden);
  const ops = proj.map((g) => ({ label: g.pattern.replace(/\.weight$/, "").split(".").pop(), from: vec("x", ctx.hidden), to: `[${g.shapes[0].shape[0]}]` }));
  return step({
    id: "lin_proj", part: "attn", title: "Linear attention input projections",
    ops: ops.length ? ops : [{ label: "in_proj", from: vec("x", ctx.hidden), to: "q, k, v and gates" }], ...matmul(w), approx: true,
    note: `Reads ${fmtBytes(w.params * BYTES)} of weights, including the short convolution that mixes the last few tokens.`,
  });
}

function stateStep(ctx) {
  const { config, arch } = ctx;
  const heads = config.linear_num_value_heads ?? arch.dims.heads;
  const kd = config.linear_key_head_dim ?? arch.dims.headDim;
  const vd = config.linear_value_head_dim ?? arch.dims.headDim;
  const elems = heads * kd * vd;
  return step({
    id: "state", part: "attn", title: "Recurrent state update", approx: true, flops: 4 * elems, bytesRead: elems * BYTES,
    ops: [{ label: "state", from: `S [${heads} × ${kd} × ${vd}] + k, v, q`, to: `S' [${heads} × ${kd} × ${vd}], o [${heads * vd}]` }],
    note: `Keeps a fixed ${fmtBytes(elems * BYTES)} state per layer at 2 bytes per value, read and rewritten every token. It does not grow with position, so this layer appends nothing to the KV cache. FLOPs are an estimate.`,
  });
}

function ropeStep(ctx) {
  if (ctx.arch.pos === "NoPE") return null;
  const { q, k, dim } = ctx.rope;
  const partial = ctx.arch.pos === "Partial RoPE" && ctx.flow === "softmax" ? ` Only ${dim} of ${ctx.headDim} dimensions per head rotate (partial RoPE).` : "";
  return step({
    id: "rope", part: "attn", title: "Rotary position embedding", flops: 3 * (q + k) * dim,
    ops: [{ label: "rope", from: `q [${q} × ${dim}], k [${k} × ${dim}]`, to: `same shapes, rotated by position ${fmtInt(ctx.t)}` }],
    note: `Rotates pairs of query and key values by angles that depend on the token position. No weights are read.${partial}`,
  });
}

function kvWriteStep(ctx) {
  const per = ctx.kvPerToken;
  const evicted = ctx.window ? ` Entries older than the ${fmtInt(ctx.window)}-token window are evicted, so this layer's cache stops growing at ${fmtBytes(per * ctx.window)}.` : "";
  const indexer = ctx.tl.attn.some((g) => /indexer/.test(g.pattern)) ? " This layer also has a sparse-attention indexer with its own keys, which this tool does not model." : "";
  return step({
    id: "kv_write", part: "attn", title: "Append to the KV cache", kvBytes: per,
    ops: [{ label: "append", from: ctx.kvShape, to: `cache += ${fmtBytes(per)}` }],
    note: `Adds ${fmtInt(per / BYTES)} values (${fmtBytes(per)}) for this token to this layer's cache.${evicted}${indexer}`,
  });
}

function attendStep(ctx) {
  const { qHeads, kvHeads, headDim: d, len, t } = ctx;
  const read = 2 * kvHeads * d * len * BYTES;
  const capped = len < t ? ` The window caps the scan at ${fmtInt(len)} of ${fmtInt(t)} positions.` : "";
  return step({
    id: "attend", part: "attn", title: "Attention over the KV cache", flops: 4 * qHeads * d * len, bytesRead: read,
    ops: [
      { label: "scores", from: `q [${qHeads} × ${d}] · K [${len} × ${kvHeads} × ${d}]`, to: `${qHeads} × ${len} scores` },
      { label: "softmax, weighted sum", from: `scores × V [${len} × ${kvHeads} × ${d}]`, to: vec("o", qHeads * d) },
    ],
    note: `At position ${fmtInt(t)} each of ${qHeads} query heads scans ${fmtInt(len)} cached keys and values, ${fmtBytes(read)} read from the cache and no weights. This cost grows with position.${capped}`,
  });
}

function attendMlaStep(ctx) {
  const { qHeads, rank, ropeDim, len, t } = ctx;
  const read = len * (rank + ropeDim) * BYTES;
  return step({
    id: "attend", part: "attn", title: "Attention over the latent cache", approx: true,
    flops: 2 * qHeads * len * (2 * rank + ropeDim), bytesRead: read,
    ops: [
      { label: "scores", from: `q' [${qHeads} × ${rank + ropeDim}] · cache [${len} × ${rank + ropeDim}]`, to: `${qHeads} × ${len} scores` },
      { label: "softmax, weighted sum", from: `scores × c_kv [${len} × ${rank}]`, to: vec("o'", qHeads * rank) },
    ],
    note: `At position ${fmtInt(t)} the ${qHeads} heads scan ${fmtInt(len)} latents, ${fmtBytes(read)} read. This assumes the absorbed form, where the key/value up-projection folds into the query and output sides, so the numbers are an estimate.`,
  });
}

function outProjStep(ctx) {
  const { hidden: h, headDim: d, qHeads, attnOut } = ctx;
  const width = ctx.flow === "linear" ? null : qHeads * d;
  const w = weights(attnOut, width ? width * h : 0);
  const [, inn] = firstShape(attnOut, /./) ?? [];
  const from = vec("o", inn ?? width ?? h);
  const gate = ctx.gated ? [{ label: "output gate", from: `${from} × sigmoid(gate)`, to: from }] : [];
  return step({
    id: "o_proj", part: "attn", title: "Output projection", ...matmul(w),
    ops: [...gate, { label: "o_proj", from, to: vec("x", h) }],
    note: `Reads ${fmtBytes(w.params * BYTES)} to mix the heads back to the hidden size of ${fmtInt(h)}.`,
  });
}

// ---------- feed-forward steps ----------

const actName = (act) => (act === "silu" ? "SiLU" : act);

function denseDim(ctx) {
  const gate = firstShape(ctx.ffn.dense, /(gate_proj|w1|fc1)\.weight$/);
  const fused = firstShape(ctx.ffn.dense, /gate_up_proj/);
  return gate?.[0] ?? (fused ? fused[0] / 2 : ctx.arch.dims.ffnDim);
}

function denseStep(ctx) {
  const f = denseDim(ctx);
  const w = weights(ctx.ffn.dense, f ? 3 * ctx.hidden * f : 0);
  const h = ctx.hidden;
  return step({
    id: "ffn", part: "ffn", title: "Feed-forward block", ...matmul(w),
    ops: [
      { label: "gate_proj, up_proj", from: vec("x", h), to: `gate, up [${f}] each` },
      { label: `${actName(ctx.arch.dims.act)}(gate) × up`, from: `gate [${f}], up [${f}]`, to: vec("a", f) },
      { label: "down_proj", from: vec("a", f), to: vec("x", h) },
    ],
    note: `Three ${fmtInt(h)} × ${fmtInt(f)} matrices, ${fmtBytes(w.params * BYTES)} read for one token. Every token uses all of it.`,
  });
}

function routerStep(ctx) {
  const m = ctx.arch.moe;
  const w = weights(ctx.ffn.router, m ? ctx.hidden * m.experts : 0);
  const E = m?.experts ?? "?";
  return step({
    id: "router", part: "ffn", title: "Router picks experts", ...matmul(w), approx: w.estimated || !m,
    ops: [
      { label: "router", from: vec("x", ctx.hidden), to: `${E} expert scores` },
      { label: "top-k", from: `${E} scores`, to: `${m?.topK ?? "?"} experts + weights` },
    ],
    note: `Scores every expert, then keeps the top ${m?.topK ?? "few"} for this token. The router reads ${fmtBytes(w.params * BYTES)}, small next to the experts it chooses between.`,
  });
}

function expertDim(ctx) {
  const m = ctx.arch.moe;
  const down = firstShape(ctx.ffn.routed, /down_proj|\.w2\./);
  const left = down?.filter((x) => x !== m?.experts && x !== ctx.hidden);
  return left?.[0] ?? m?.expertDim ?? null;
}

function expertsStep(ctx) {
  const m = ctx.arch.moe;
  const h = ctx.hidden;
  const d = expertDim(ctx);
  const frac = m ? m.topK / m.experts : 1;
  const fromTensors = sum(ctx.ffn.routed);
  const routedAll = fromTensors || (m && d ? m.experts * 3 * h * d : 0);
  const routed = Math.floor(routedAll * frac);
  const shared = weights(ctx.ffn.shared, m && d ? m.shared * 3 * h * d : 0);
  const params = routed + shared.params;
  const estimated = !fromTensors || shared.estimated || !m;
  const kind = m ? `${m.topK} of ${m.experts}` : "the selected";
  return step({
    id: "experts", part: "ffn", title: "Selected experts and shared expert", flops: 2 * params, bytesRead: params * BYTES, approx: estimated,
    ops: [
      { label: "expert gate_proj, up_proj", from: vec("x", h), to: `gate, up [${d}] each, per expert` },
      { label: "expert down_proj", from: vec("a", d), to: vec("y", h) },
      { label: "combine", from: `${m?.topK ?? "k"} outputs [${h}]`, to: `${vec("x", h)}, weighted sum` },
      ...(m?.shared ? [{ label: "shared expert", from: vec("x", h), to: `${vec("s", h)}, added to the sum` }] : []),
    ],
    note: `Reads ${kind} routed experts (${fmtBytes(routed * BYTES)}) plus ${fmtBytes(shared.params * BYTES)} for the shared expert. The layer holds ${fmtBytes(routedAll * BYTES)} of routed expert weights and this token touches ${percent(routed, routedAll || 1)} of them.`,
  });
}

// ---------- registries ----------

const hcOf = (ctx) => match(ctx.tl.other, HC_RE);
const attnShared = { norm1: normStep("norm1", "norm1", "Pre-attention norm", (c) => c.tl.norm1), res1: residualStep("residual1", "attn", "Residual add after attention", hcOf) };
const mlpShared = { norm2: normStep("norm2", "norm2", "Pre-feed-forward norm", (c) => c.tl.norm2), res2: residualStep("residual2", "ffn", "Residual add after feed-forward", (c) => c.ffn.hc) };

export const ATTN_FLOWS = {
  softmax: [attnShared.norm1, qkvStep, ropeStep, kvWriteStep, attendStep, outProjStep, attnShared.res1],
  linear: [attnShared.norm1, linearProjStep, stateStep, outProjStep, attnShared.res1],
  mla: [attnShared.norm1, mlaProjStep, ropeStep, kvWriteStep, attendMlaStep, outProjStep, attnShared.res1],
};
export const MLP_FLOWS = {
  dense: [mlpShared.norm2, denseStep, mlpShared.res2],
  moe: [mlpShared.norm2, routerStep, expertsStep, mlpShared.res2],
};

// ---------- the journey ----------

function checkPosition(position) {
  if (!Number.isInteger(position) || position < 1) throw new RangeError(`Token position must be a whole number of at least 1, got ${position}.`);
  return position;
}

const globalCtx = (arch, config, t) => ({ arch, config, t, hidden: arch.dims.hidden });

function embedStep({ arch, hidden: h }) {
  const { vocab } = arch.dims;
  return step({
    id: "embed", part: "embed", title: "Token embedding lookup", bytesRead: h * BYTES,
    ops: [{ label: "embed_tokens", from: "token id", to: vec("x", h) }],
    note: `Reads one row of ${fmtInt(h)} values (${fmtBytes(h * BYTES)}) from a ${fmtInt(vocab)} × ${fmtInt(h)} table of ${fmtBytes(vocab * h * BYTES)}. It is a lookup with no arithmetic.`,
  });
}

const finalNormStep = normStep("final_norm", "final_norm", "Final norm", (c) => c.arch.globals.final_norm);

function headStep({ arch, hidden: h }) {
  const { vocab } = arch.dims;
  const tied = arch.globals.head.length === 0 && arch.params.byPart.embedding > 0;
  return step({
    id: "lm_head", part: "head", title: "Output projection to logits", flops: 2 * h * vocab, bytesRead: h * vocab * BYTES,
    ops: [{ label: "lm_head", from: vec("x", h), to: vec("logits", vocab) }],
    note: `Reads the full ${fmtInt(vocab)} × ${fmtInt(h)} matrix (${fmtBytes(h * vocab * BYTES)}) to score every vocabulary token for one position.${tied ? " This checkpoint ties it to the embedding table." : ""}`,
  });
}

function layerSteps(arch, config, layer, t) {
  const ctx = layerCtx(arch, config, layer, t);
  return [...ATTN_FLOWS[ctx.flow], ...MLP_FLOWS[layer.mlpType]].map((build) => build(ctx)).filter(Boolean);
}

/** Full journey for one token: embed, the selected layer, final norm, LM head. */
export function stepsFor(arch, config, layerIndex, { position = DEFAULT_POSITION } = {}) {
  const t = checkPosition(position);
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const g = globalCtx(arch, config, t);
  return [embedStep(g), ...layerSteps(arch, config, layer, t), finalNormStep(g), headStep(g)];
}

const total = (steps, key) => steps.reduce((s, x) => s + x[key], 0);

/** Whole-model sums for one token. Looped models run every layer `arch.loops` times. */
export function modelTotals(arch, config, { position = DEFAULT_POSITION } = {}) {
  const t = checkPosition(position);
  const g = globalCtx(arch, config, t);
  const edge = [embedStep(g), finalNormStep(g), headStep(g)];
  const layers = arch.layers.map((layer) => {
    const steps = layerSteps(arch, config, layer, t);
    const kv = total(steps, "kvBytes");
    return { steps, kv, atPosition: kv * cacheLen(arch, config, layer, t) };
  });
  const over = (key) => total(edge, key) + arch.loops * layers.reduce((s, l) => s + total(l.steps, key), 0);
  return {
    flopsPerToken: over("flops"), bytesPerToken: over("bytesRead"),
    kvPerToken: arch.loops * layers.reduce((s, l) => s + l.kv, 0),
    kvAtPosition: arch.loops * layers.reduce((s, l) => s + l.atPosition, 0),
    approx: [...edge, ...layers.flatMap((l) => l.steps)].some((s) => s.approx),
  };
}
