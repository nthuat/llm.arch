// Pure domain: (Arch, config, layer, position) -> the journey of one token through the model. No DOM.
// Flow registries pick the step builders per layer, so the UI never branches on attention or MLP kind.
import { DEFAULT_BYTES, PARTS, addInputs, fmtBytes, fmtInt, fmtParams, gatedFfn, isRouted, normKind, readOut, trim } from "./arch.js";
import { blockAt, mechanismAt } from "./looks.js";
import { gdnGate, gdnShare } from "./mechanisms.js";

export const DEFAULT_POSITION = 4096;
const KV_BYTES = 2; // KV cache and recurrent state, assumed bf16 at runtime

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

const sum = (groups, key = "params") => groups.reduce((s, g) => s + g[key], 0);
const match = (groups, re) => groups.filter((g) => re.test(g.pattern));
// Packed weights and quantization metadata (0 params) have storage shapes, not the layer's dims.
const logical = (g) => !g.packed && g.params > 0;
const firstShape = (groups, re) => match(groups, re).find(logical)?.shapes[0].shape ?? null;
const positive = (n, fallback) => (Number.isInteger(n) && n > 0 ? n : fallback);

/** Real tensors and their stored bytes when present, else a config-derived bf16 estimate flagged as such. */
const weights = (groups, fallback = 0) => {
  const params = sum(groups);
  return params
    ? { params, bytes: sum(groups, "bytes"), estimated: false }
    : { params: fallback, bytes: fallback * DEFAULT_BYTES, estimated: true };
};

/** Stored bytes per parameter of a set of groups, for reading part of them. */
const bytesPerParam = (groups) => {
  const params = sum(groups);
  return params ? sum(groups, "bytes") / params : DEFAULT_BYTES;
};

function splitFfn(groups) {
  const kinds = { hc: [], router: [], shared: [], routed: [], dense: [] };
  for (const g of groups) {
    const p = g.pattern;
    const kind = HC_RE.test(p) ? "hc" : ROUTER_RE.test(p) ? "router" : /shared/.test(p) ? "shared" : isRouted(p) ? "routed" : "dense";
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
  return { qHeads, kvHeads: kv, gated, rope: { q: qHeads, k: kv, dim: rot }, kvPerToken: 2 * kv * d * KV_BYTES, kvShape: `k, v [${kv} × ${d}] each` };
}

function mlaDims(arch, config) {
  const rank = config.kv_lora_rank ?? 0;
  const rope = config.qk_rope_head_dim ?? 0;
  return {
    qHeads: arch.dims.heads, kvHeads: 1, rank, ropeDim: rope, gated: false, rope: { q: arch.dims.heads, k: 1, dim: rope },
    kvPerToken: (rank + rope) * KV_BYTES, kvShape: `c_kv [${rank}] + k_rope [${rope}]`,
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
    arch, config, layer, t, flow, tl, hidden: arch.dims.hidden, headDim: arch.dims.headDim, ...dims, gr: grAt(arch, layer.index),
    len: cacheLen(arch, config, layer, t), window,
    attnOut: out, attnIn: tl.attn.filter((g) => !out.includes(g)), ffn: splitFfn(tl.ffn),
  };
}

// ---------- step construction ----------

const step = (fields) => ({ approx: false, kvBytes: 0, flops: 0, bytesRead: 0, ops: [], ...fields });
const matmul = ({ params, bytes, estimated }) => ({ flops: 2 * params, bytesRead: bytes, approx: estimated });

const normStep = (id, part, title, pick) => (ctx) => {
  const w = weights(pick(ctx), ctx.hidden);
  return step({
    id, part, title, ...matmul(w), approx: false,
    ops: [{ label: normKind(ctx.arch), from: vec("x", ctx.hidden), to: vec("x_norm", ctx.hidden) }],
    note: `Reads ${fmtInt(w.params)} norm weights (${fmtBytes(w.bytes)}) and rescales the vector. The arithmetic is negligible next to the matrix multiplies.`,
  });
};

const OUTPUT_OF = { attn: "attention", ffn: "feed-forward" };
const addTitle = (block, add) => `Residual add after ${addInputs(block, add).map((i) => OUTPUT_OF[i]).join(" and ")}`;

/** The residual add `add` of the layer's block: one sub-block output, or both of a parallel layer, back onto the stream. */
function residualStep(id, part, add, hcGroups) {
  return (ctx) => {
    const h = ctx.hidden;
    const inputs = addInputs(ctx.arch.block, add);
    const hc = weights(hcGroups(ctx));
    const mixing = hc.params ? ` It also applies ${fmtInt(hc.params)} hyper-connection mixing weights (${fmtBytes(hc.bytes)}).` : "";
    const both = inputs.length > 1;
    return step({
      id, part, title: addTitle(ctx.arch.block, add), flops: h * inputs.length + 2 * hc.params, bytesRead: hc.bytes,
      ops: [{ label: "residual add", from: both ? `x + ${inputs.join(" + ")}, each [${h}]` : `${vec("x", h)} + ${vec("block out", h)}`, to: vec("x", h) }],
      note: `Adds ${both ? "the attention and feed-forward outputs" : "the block output"} back onto the residual stream, ${fmtInt(h * inputs.length)} additions.${mixing}`,
    });
  };
}

// ---------- the gated residual (Qwen4MoeTextGatedResidual) ----------

/** The gated residual, the hyper-connection layout whose code was read (Qwen4), with its stream count; null for any other layout, which keeps the plain norm and add steps. */
const isGr = (m) => m?.short === "GR" && Number.isInteger(m.facts.branches);
const grOf = (arch) => arch.mechanisms.find((m) => m.id === "hyper_connections" && isGr(m)) ?? null;
const grAt = (arch, index) => {
  const m = mechanismAt(arch, index, "hyper_connections");
  return isGr(m) ? m : null;
};

/** The layer's tensor groups whose names match, whichever part they are filed under. */
const named = (ctx, re) => Object.values(ctx.tl).flat().filter((g) => re.test(g.pattern));

/** GatedResidual.forward up to the mixed input: hc_norm per stream, a sigmoid gate per channel from a low-rank map of all streams, the mean of the gated streams. */
function grMixOps(k, h) {
  const all = `${k} × ${h}`;
  return [
    { label: "hc_norm", from: `x [${all}]`, to: `x_norm [${all}], RMSNorm per stream` },
    { label: "mix gate", from: `x_norm [${k * h}]`, to: `g [${all}] = sigmoid(up(SiLU(down(x_norm) / ${k})))` },
    { label: "gated mean", from: `g × x_norm [${all}]`, to: `x [${h}], the mean of the ${k} streams` },
  ];
}

const grSizes = (k, h, r) => `hc_norm and the gate's down (${fmtInt(k * h)} → ${r}) and up (${r} → ${fmtInt(k * h)}) matrices`;

/** The mix before a sub-block (attn_hyper_connection or mlp_hyper_connection): the mixed input, and the per-stream scales block_inject gives the add after it. */
function grMixStep(id, part, title, re, into) {
  return (ctx) => {
    const { hidden: h, gr } = ctx;
    const k = gr.facts.branches;
    const r = gr.facts.bottleneckRank ?? "?";
    const w = weights(named(ctx, re));
    return step({
      id, part, title, ...matmul(w), flops: 2 * w.params + 2 * k * h,
      ops: [...grMixOps(k, h), { label: "inject scales", from: `x_norm [${k * h}]`, to: `s [${k}] = 2·sigmoid(block_inject(x_norm) / ${k})` }],
      note: `Reads ${fmtInt(w.params)} weights (${fmtBytes(w.bytes)}): ${grSizes(k, h, r)}, and block_inject (${fmtInt(k * h)} → ${k}). It RMS-normalises each of the ${k} streams, scales every channel by its gate and averages the streams into the ${fmtInt(h)}-wide input of ${into}. The ${k} scales s, each between 0 and 2, wait for the add after it.`,
    });
  };
}

/** The add after a sub-block: its output y, times each stream's scale s, onto every stream (Qwen4MoeTextDecoderLayer.forward). */
function grInjectStep(id, part, add) {
  return (ctx) => {
    const { hidden: h } = ctx;
    const k = ctx.gr.facts.branches;
    return step({
      id, part, title: addTitle(ctx.arch.block, add), flops: 2 * k * h,
      ops: [{ label: "inject", from: `x [${k} × ${h}] + s[${k}] × y [${h}]`, to: `x [${k} × ${h}]` }],
      note: `Adds the block output y to each of the ${k} streams, times that stream's scale s from the mix before the block: ${fmtInt(k * h)} multiply-adds and no weights read.`,
    });
  };
}

// ---------- attention steps ----------

const INDEXER_RE = /(^|\.)indexer\./;
const QK_NORM_RE = /(^|\.)(q|k)_(norm|layernorm)\.weight$/;

/** QK-Norm on every head, which the reference code of each family that has it runs right after the projections and before RoPE. */
const qkNormOf = (ctx) => {
  const m = mechanismAt(ctx.arch, ctx.layer.index, "qk_norm");
  return m?.facts.scope === "per head" ? m : null;
};

/** Qwen Sparse Attention's indexer at this layer, when the checkpoint has its tensors. */
const qsaOf = (ctx) => {
  const m = mechanismAt(ctx.arch, ctx.layer.index, "sparse_attention");
  return m?.short === "QSA" && ctx.tl.attn.some((g) => INDEXER_RE.test(g.pattern)) ? m : null;
};

/** Keys a QSA query keeps among `len` (select_compression_indices): its top complete blocks within the budget, plus the unfinished block's tokens. */
function qsaKept({ budgetBlocks, blockSize }, len) {
  const blocks = Math.floor(len / blockSize);
  const top = Math.min(budgetBlocks, blocks);
  return { blocks, top, tail: len % blockSize, kept: top * blockSize + (len % blockSize) };
}

/**
 * Qwen4MoeTextQSAIndexer.forward. The attention calls it after cache.update, but it reads only the layer input and its own cache, so it
 * is shown first, where it does not split the attention circuit. Its block keys go to the cache once a block of indexer_compress_ratio
 * tokens is full, so the cache grows by one key per block: an average per token.
 */
function indexerStep(ctx) {
  const qsa = qsaOf(ctx);
  if (!qsa) return null;
  const f = qsa.facts;
  const u = (x) => x ?? "?";
  const { hidden: h, len: n, t } = ctx;
  const w = weights(match(ctx.tl.attn, INDEXER_RE));
  const hd = f.indexerHeadDim;
  const B = f.blockSize;
  const { blocks, top, tail, kept } = f.budgetBlocks && B ? qsaKept(f, n) : {};
  const keys = hd && blocks !== undefined ? blocks * hd * KV_BYTES : 0;
  const perToken = hd && B ? (hd * KV_BYTES) / B : 0;
  return step({
    id: "indexer", part: "attn", title: "QSA indexer picks the keys", approx: true,
    flops: 2 * w.params + (hd && blocks !== undefined ? 2 * u(f.indexerHeads) * hd * blocks : 0), bytesRead: w.bytes + keys, kvBytes: perToken,
    ops: [
      { label: "index_qk_proj", from: vec("x", h), to: `q [${u(f.indexerHeads)} × ${u(hd)}], k [${u(hd)}]` },
      { label: "q_layernorm, RoPE", from: `q [${u(f.indexerHeads)} × ${u(hd)}]`, to: `RMS-normalised, rotated by position ${fmtInt(t)}` },
      { label: "block keys", from: `k [${u(hd)}], held until its block of ${u(B)} is full`, to: "mean, k_layernorm, RoPE at the block's start, cached" },
      { label: "score blocks", from: `q · K [${blocks === undefined ? "?" : fmtInt(blocks)} × ${u(hd)}]`, to: `${blocks === undefined ? "?" : fmtInt(blocks)} scores = ReLU, sum over ${u(f.indexerHeads)} heads, / √${u(hd)}` },
      { label: "pick", from: `${blocks === undefined ? "?" : fmtInt(blocks)} block scores`, to: `top ${top ?? "?"} blocks + ${tail ?? "?"} newest tokens = ${kept === undefined ? "?" : fmtInt(kept)} keys` },
    ],
    note: `The attention code calls the indexer after it writes k and v to the cache, but the indexer reads only the layer input and its own cache, so it is shown first. `
      + `It reads ${fmtBytes(w.bytes)} of weights and the ${blocks === undefined ? "?" : fmtInt(blocks)} cached block keys (${fmtBytes(keys)}). `
      + `Its cache grows by one ${u(hd)}-wide key per ${u(B)} tokens, ${fmtBytes(perToken)} per token on average. FLOPs are an estimate.`,
  });
}

function qkvStep(ctx) {
  const { hidden: h, headDim: d, qHeads, kvHeads, gated } = ctx;
  // The indexer's projection and the QK-Norm weights belong to their own steps.
  const attnIn = ctx.attnIn.filter((g) => !INDEXER_RE.test(g.pattern) && !(qkNormOf(ctx) && QK_NORM_RE.test(g.pattern)));
  const w = weights(attnIn, h * (qHeads + 2 * kvHeads) * d);
  const q = gated ? `q [${qHeads * d}] + gate [${qHeads * d}] = ${headsOf(qHeads, d)} each` : `q [${qHeads * d}] = ${headsOf(qHeads, d)}`;
  const ops = [
    { label: "q_proj", from: vec("x", h), to: q },
    { label: "k_proj", from: vec("x", h), to: `k [${kvHeads * d}] = ${headsOf(kvHeads, d)}` },
    { label: "v_proj", from: vec("x", h), to: `v [${kvHeads * d}] = ${headsOf(kvHeads, d)}` },
  ];
  return step({
    id: "qkv", part: "attn", title: "Query, key and value projections", ops, ...matmul(w),
    note: `Reads ${fmtBytes(w.bytes)} of projection weights. ${qHeads} query heads share ${kvHeads} KV heads, so ${trim(qHeads / kvHeads)} queries read each cached key. At batch size 1 every weight byte feeds one multiply-add, so this step waits on memory, not compute.`,
  });
}

const MLA_OPS = [
  [/(q_a_proj|wq_a)\./, "x", "c_q"], [/(q_b_proj|wq_b)\./, "c_q", "q"], [/(^|[._])q_proj\./, "x", "q"],
  [/(kv_a_proj_with_mqa|wkv_a)\./, "x", "c_kv + k_rope"], [/(kv_b_proj|wkv_b)\./, "c_kv", "k_nope + v"],
];

function mlaOps(ctx) {
  const ops = MLA_OPS.flatMap(([re, from, to]) => {
    const g = match(ctx.attnIn, re).find((x) => logical(x) && x.shapes[0].shape.length === 2);
    const [out, inn] = g?.shapes[0].shape ?? [];
    const label = g?.pattern.replace(/\.weight$/, "").split(".").pop();
    return g ? [{ label, from: vec(from, inn), to: vec(to, out) }] : [];
  });
  return ops.length ? ops : [{ label: "q and kv projections", from: vec("x", ctx.hidden), to: `c_kv [${ctx.rank}] + k_rope [${ctx.ropeDim}]` }];
}

function mlaProjStep(ctx) {
  const w = weights(ctx.attnIn, 0);
  return step({
    id: "qkv", part: "attn", title: "Latent query and key/value projections", ops: mlaOps(ctx), ...matmul(w),
    note: `Reads ${fmtBytes(w.bytes)} of weights. Keys and values are compressed into a ${ctx.rank}-dimensional latent per token, which is all the cache stores.`,
  });
}

function linearProjStep(ctx) {
  const w = weights(ctx.attnIn, 0);
  const proj = ctx.attnIn.filter((g) => logical(g) && g.shapes[0].shape.length === 2 && g.shapes[0].shape[1] === ctx.hidden);
  const ops = proj.map((g) => ({ label: g.pattern.replace(/\.weight$/, "").split(".").pop(), from: vec("x", ctx.hidden), to: `[${g.shapes[0].shape[0]}]` }));
  return step({
    id: "lin_proj", part: "attn", title: "Linear attention input projections",
    ops: ops.length ? ops : [{ label: "in_proj", from: vec("x", ctx.hidden), to: "q, k, v and gates" }], ...matmul(w),
    note: `Reads ${fmtBytes(w.bytes)} of weights, including the short convolution that mixes the last few tokens.`,
  });
}

/** The Gated DeltaNet at this layer, the linear attention whose code was read (Qwen4, Qwen3-Next); null for any other. */
const gdnOf = (ctx) => (ctx.flow === "linear" ? mechanismAt(ctx.arch, ctx.layer.index, "gated_deltanet") : null);

/**
 * Qwen4MoeTextGatedDeltaNet.forward up to the state: the causal conv with SiLU over q, k and v, g and beta from a and b, then
 * torch_recurrent_gated_delta_rule: q and k L2-normalised and repeated over the v heads they serve, q / √d_k, and per state value one
 * multiply for the decay, two for the read Sᵀk, two for the write k ⊗ delta and two for the output Sᵀq.
 */
function gdnStateOps(f, heads, kd, vd) {
  const u = (x) => x ?? "?";
  const qk = f.qkHeads;
  const share = gdnShare(f);
  const width = qk ? 2 * qk * kd + heads * vd : null;
  const held = width && f.convKernel ? ` The conv keeps the last ${f.convKernel - 1} inputs of each of its ${fmtInt(width)} channels, ${fmtInt(width * (f.convKernel - 1))} values.` : "";
  return {
    ops: [
      { label: "conv + SiLU", from: `q, k, v [${u(width)}]`, to: `same, each channel convolved over its last ${u(f.convKernel)} inputs` },
      { label: "L2 norm, 1/√" + kd, from: `q, k [${u(qk)} × ${kd}]`, to: `unit length, q × 1/√${kd}, each serving ${share} v heads` },
      { label: "decay, write rate", from: `a, b [${heads}]`, to: "g = −exp(A_log)·softplus(a + dt_bias), β = sigmoid(b)" },
      { label: "delta rule", from: `S [${heads} × ${kd} × ${vd}] + k, v, q`, to: `S' [${heads} × ${kd} × ${vd}], o [${heads * vd}]` },
    ],
    convFlops: width && f.convKernel ? 2 * width * f.convKernel : 0,
    words: `A causal conv (kernel ${u(f.convKernel)}) with SiLU mixes each q, k and v channel over its last ${u(f.convKernel)} inputs. q and k are L2-normalised, q is scaled by 1/√${kd}, and each q/k head serves ${share} v heads. `
      + `Each token the state S is multiplied by exp(g), β·(v − Sᵀk) is written along k, and o = Sᵀq is read out: 7 FLOPs per state value.${held} `,
  };
}

function stateStep(ctx) {
  const { config, arch } = ctx;
  const heads = config.linear_num_value_heads ?? arch.dims.heads;
  const kd = config.linear_key_head_dim ?? arch.dims.headDim;
  const vd = config.linear_value_head_dim ?? arch.dims.headDim;
  const elems = heads * kd * vd;
  const gdn = gdnOf(ctx);
  const rule = gdn ? gdnStateOps(gdn.facts, heads, kd, vd) : null;
  // Every Gated DeltaNet path keeps the state in float32: torch_recurrent_gated_delta_rule casts its inputs to float32 and builds the state from
  // them (Qwen4 and Qwen3-Next alike), fla's kernels allocate it as float32, and the cache copies it with zeros_like.
  const per = gdn ? 4 : KV_BYTES;
  return step({
    id: "state", part: "attn", title: "Recurrent state update", approx: true, flops: rule ? 7 * elems + rule.convFlops : 4 * elems, bytesRead: elems * per,
    ops: rule?.ops ?? [{ label: "state", from: `S [${heads} × ${kd} × ${vd}] + k, v, q`, to: `S' [${heads} × ${kd} × ${vd}], o [${heads * vd}]` }],
    note: `${rule?.words ?? ""}Keeps a fixed ${fmtBytes(elems * per)} state per layer at ${per} bytes per value${gdn ? " (the delta rule keeps it in float32)" : ""}, read and rewritten every token. It does not grow with position, so this layer appends nothing to the KV cache. FLOPs are an estimate.`,
  });
}

function ropeStep(ctx) {
  if (ctx.arch.pos === "NoPE") return null;
  const { q, k, dim } = ctx.rope;
  const d = ctx.headDim;
  const pRope = ctx.flow === "softmax" ? mechanismAt(ctx.arch, ctx.layer.index, "partial_rope") : null;
  const mrope = pRope?.facts.mropeSection
    ? ` M-RoPE: the ${dim / 2} rotated pairs follow the time, height and width positions, ${pRope.facts.mropeSection}${pRope.facts.mropeInterleaved ? " interleaved" : ""}; for a text token all three are its position.`
    : "";
  const partial = ctx.arch.pos === "Partial RoPE" && ctx.flow === "softmax" ? ` Only ${dim} of ${d} dimensions per head rotate (partial RoPE).${mrope}` : "";
  const qkNorm = ctx.flow === "softmax" ? qkNormOf(ctx) : null;
  const w = qkNorm ? weights(match(ctx.attnIn, QK_NORM_RE).filter((g) => !INDEXER_RE.test(g.pattern))) : { params: 0, bytes: 0 };
  const norm = qkNorm ? [{ label: "q_norm, k_norm", from: `q [${q} × ${d}], k [${k} × ${d}]`, to: "same shapes, RMS-normalised per head" }] : [];
  return step({
    id: "rope", part: "attn", title: qkNorm ? "QK-Norm and rotary position embedding" : "Rotary position embedding", flops: 3 * (q + k) * dim + (qkNorm ? 4 * (q + k) * d : 0), bytesRead: w.bytes,
    ops: [...norm, { label: "rope", from: `q [${q} × ${dim}], k [${k} × ${dim}]`, to: `same shapes, rotated by position ${fmtInt(ctx.t)}` }],
    note: qkNorm
      ? `RMS-normalises every query and key head with q_norm and k_norm (${fmtBytes(w.bytes)} of weights), then rotates pairs of their values by angles that depend on the token position.${partial}`
      : `Rotates pairs of query and key values by angles that depend on the token position. No weights are read.${partial}`,
  });
}

function kvWriteStep(ctx) {
  const per = ctx.kvPerToken;
  const evicted = ctx.window ? ` Entries older than the ${fmtInt(ctx.window)}-token window are evicted, so this layer's cache stops growing at ${fmtBytes(per * ctx.window)}.` : "";
  const indexer = qsaOf(ctx) ? " The indexer's own block keys are counted in its step."
    : ctx.tl.attn.some((g) => /indexer/.test(g.pattern)) ? " This layer also has a sparse-attention indexer with its own keys, which this tool does not model." : "";
  return step({
    id: "kv_write", part: "attn", title: "Append to the KV cache", kvBytes: per,
    ops: [{ label: "append", from: ctx.kvShape, to: `cache += ${fmtBytes(per)}` }],
    note: `Adds ${fmtInt(per / KV_BYTES)} values (${fmtBytes(per)}) for this token to this layer's cache.${evicted}${indexer}`,
  });
}

function attendStep(ctx) {
  const { qHeads, kvHeads, headDim: d, len, t } = ctx;
  const read = 2 * kvHeads * d * len * KV_BYTES;
  const capped = len < t ? ` The window caps the scan at ${fmtInt(len)} of ${fmtInt(t)} positions.` : "";
  const scores = { label: "scores", from: `q [${qHeads} × ${d}] · K [${len} × ${kvHeads} × ${d}]`, to: `${qHeads} × ${len} scores` };
  const sum = { label: "softmax, weighted sum", from: `scores × V [${len} × ${kvHeads} × ${d}]`, to: vec("o", qHeads * d) };
  const qsa = qsaOf(ctx);
  const f = qsa?.facts;
  if (f?.budgetBlocks && f.blockSize) {
    // build_attention_mask_from_topk masks every key the indexer did not pick; the eager and SDPA paths still score all of them.
    const { top, tail, kept } = qsaKept(f, len);
    return step({
      id: "attend", part: "attn", title: "Attention over the indexer's keys", flops: 4 * qHeads * d * len, bytesRead: read,
      ops: [scores, { label: "indexer mask", from: `${qHeads} × ${len} scores`, to: `${fmtInt(kept)} kept, the rest set to −∞` }, sum],
      note: `At position ${fmtInt(t)} each query keeps ${fmtInt(kept)} of the ${fmtInt(len)} cached keys: the indexer's top ${top} blocks of ${f.blockSize} and the ${tail} newest tokens of the unfinished block. `
        + `The others are masked to −∞ before the softmax. The counts are for the transformers attention, which scores all ${fmtInt(len)} keys and then masks them: ${fmtBytes(read)} read from the cache and no weights. `
        + `A kernel that reads only the kept keys would do ${percent(kept, len)} of this.`,
    });
  }
  return step({
    id: "attend", part: "attn", title: "Attention over the KV cache", flops: 4 * qHeads * d * len, bytesRead: read,
    ops: [scores, sum],
    note: `At position ${fmtInt(t)} each of ${qHeads} query heads scans ${fmtInt(len)} cached keys and values, ${fmtBytes(read)} read from the cache and no weights. This cost grows with position.${capped}`,
  });
}

function attendMlaStep(ctx) {
  const { qHeads, rank, ropeDim, len, t } = ctx;
  const read = len * (rank + ropeDim) * KV_BYTES;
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
  const { hidden: h, qHeads, attnOut } = ctx;
  const { linear_num_value_heads: lvh, linear_value_head_dim: lvd } = ctx.config;
  const width = ctx.flow === "linear" ? (lvh && lvd ? lvh * lvd : null) : qHeads * ctx.arch.dims.vHeadDim;
  const w = weights(attnOut, width ? width * h : 0);
  const [, inn] = firstShape(attnOut, /./) ?? [];
  const from = vec("o", inn ?? width ?? h);
  const gdn = gdnOf(ctx);
  const gate = ctx.gated ? [{ label: "output gate", from: `${from} × sigmoid(gate)`, to: from }] : [];
  // A linear layer's matrix keeps its own name (out_proj in a Gated DeltaNet), and the GDN's gated RMSNorm (self.norm(core_attn_out, z)) runs first.
  const name = ctx.flow === "linear" ? (attnOut[0]?.pattern.match(/(\w+)\.weight$/)?.[1] ?? (gdn ? "out_proj" : "o_proj")) : "o_proj";
  const vd = lvd ?? ctx.arch.dims.headDim;
  const o = inn ?? width;
  const norm = gdn ? [{ label: "gated RMSNorm", from: `o [${o ? o / vd : "?"} × ${vd}], z [${o ?? "?"}]`, to: `${from} = RMSNorm(o) per head × ${gdnGate(gdn.facts)}(z)` }] : [];
  const normWords = gdn ? `First each ${fmtInt(vd)}-wide head of o is RMS-normalised, scaled by the norm's weights and multiplied by ${gdnGate(gdn.facts)}(z). Then ${name} reads` : "Reads";
  return step({
    id: "o_proj", part: "attn", title: gdn ? "Gated output norm and projection" : "Output projection", ...matmul(w),
    ops: [...gate, ...norm, { label: name, from, to: vec("x", h) }],
    note: `${normWords} ${fmtBytes(w.bytes)} to mix the heads back to the hidden size of ${fmtInt(h)}.`,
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
  const act = actName(ctx.arch.dims.act);
  const gated = gatedFfn(ctx.layer);
  const ops = gated
    ? [
      { label: "gate_proj, up_proj", from: vec("x", h), to: `gate, up [${f}] each` },
      { label: `${act}(gate) × up`, from: `gate [${f}], up [${f}]`, to: vec("a", f) },
    ]
    : [
      { label: "up projection", from: vec("x", h), to: vec("up", f) },
      { label: `${act}(up)`, from: vec("up", f), to: vec("a", f) },
    ];
  return step({
    id: "ffn", part: "ffn", title: "Feed-forward block", ...matmul(w),
    ops: [...ops, { label: gated ? "down_proj" : "down projection", from: vec("a", f), to: vec("x", h) }],
    note: `${gated ? "Three" : "Two"} ${fmtInt(h)} × ${fmtInt(f)} matrices, ${fmtBytes(w.bytes)} read for one token. Every token uses all of it.`,
  });
}

/** The router's words come from the family's rule (routers.js), the one the MoE panel shows; a family whose code was not read gets general words. */
function routerStep(ctx) {
  const m = ctx.arch.moe;
  const w = weights(ctx.ffn.router, m ? ctx.hidden * m.experts : 0);
  const E = m?.experts ?? "?";
  const rule = m?.router;
  return step({
    id: "router", part: "ffn", title: "Router picks experts", ...matmul(w), approx: w.estimated || !m,
    ops: [
      { label: "router", from: vec("x", ctx.hidden), to: rule?.scores ?? `${E} expert scores` },
      rule?.pick ?? { label: "top-k", from: `${E} scores`, to: `${m?.topK ?? "?"} experts + weights` },
    ],
    note: `${rule?.text ?? `Scores every expert, then keeps the top ${m?.topK ?? "few"} for this token.`} The router reads ${fmtBytes(w.bytes)}, small next to the experts it chooses between.`,
  });
}

function expertDim(ctx) {
  const m = ctx.arch.moe;
  const down = firstShape(ctx.ffn.routed, /down_proj|\.w2\.|output_linear/);
  const left = down?.filter((x) => x !== m?.experts && x !== ctx.hidden);
  return left?.[0] ?? m?.expertDim ?? null;
}

function expertsStep(ctx) {
  const m = ctx.arch.moe;
  const h = ctx.hidden;
  const d = expertDim(ctx);
  const frac = m ? m.topK / m.experts : 1;
  const all = weights(ctx.ffn.routed, m && d ? m.experts * 3 * h * d : 0);
  const routed = { params: Math.floor(all.params * frac), bytes: Math.floor(all.bytes * frac) };
  const shared = weights(ctx.ffn.shared, m && d ? m.shared * 3 * h * d : 0);
  const params = routed.params + shared.params;
  const estimated = all.estimated || (m?.shared > 0 && shared.estimated) || !m;
  const kind = m ? `${m.topK} of ${m.experts}` : "the selected";
  return step({
    id: "experts", part: "ffn", title: "Selected experts and shared expert", flops: 2 * params, bytesRead: routed.bytes + shared.bytes, approx: estimated,
    ops: [
      { label: "expert gate_proj, up_proj", from: vec("x", h), to: `gate, up [${d}] each, per expert` },
      { label: "expert down_proj", from: vec("a", d), to: vec("y", h) },
      { label: "combine", from: `${m?.topK ?? "k"} outputs [${h}]`, to: `${vec("x", h)}, weighted sum` },
      ...(m?.shared ? [{ label: "shared expert", from: vec("x", h), to: m.sharedGate ? vec("s", h) : `${vec("s", h)}, added to the sum` }] : []),
      ...(m?.sharedGate ? [{ label: "shared_expert_gate", from: vec("x", h), to: "g [1], sigmoid(g) × s added to the sum" }] : []),
    ],
    note: `Reads ${kind} routed experts (${fmtBytes(routed.bytes)}) plus ${fmtBytes(shared.bytes)} for the shared expert. The layer holds ${fmtBytes(all.bytes)} of routed expert weights and this token touches ${percent(routed.params, all.params || 1)} of them.`,
  });
}

// ---------- the n-gram input ----------

/**
 * The n-gram embedding module at the start of a layer, in the order Qwen4MoeTextPLELayer.forward runs it: hashed table lookups, the
 * projections, the per-stream gate, the conv of the normed gated value added back to it, and the add to every stream.
 */
function ngramStep(ctx) {
  const { arch, hidden: h, tl } = ctx;
  const f = mechanismAt(arch, ctx.layer.index, "ngram_embedding")?.facts ?? {};
  const w = weights(tl.ngram);
  const lookups = Number.isInteger(f.ngramSize) && Number.isInteger(f.hashHeadsPerOrder) ? (f.ngramSize - 1) * f.hashHeadsPerOrder : null;
  const width = Number.isInteger(f.embedDim) ? f.embedDim : null;
  const key = firstShape(tl.ngram, /(^|[._])key_proj\.weight$/);
  const streams = mechanismAt(arch, ctx.layer.index, "hyper_connections")?.facts.branches ?? (key && width ? key[0] / h : null);
  const row = width && lookups ? Math.round(width * bytesPerParam(match(arch.globals.embed, /ngram_embedding/))) : 0;
  const e = width ? vec("e", width) : "e";
  const all = streams ? `${streams} × ${h}` : `streams × ${h}`;
  // _short_conv keeps (kernel − 1) × dilation past inputs per channel (short_conv_state_len), and the module the last ngram_size − 1 token ids.
  const [channels, , kernel] = firstShape(tl.ngram, /(^|[._])conv1d\.weight$/) ?? [];
  const past = kernel && Number.isInteger(f.ngramSize) ? (kernel - 1) * f.ngramSize : null;
  const held = past ? ` The conv keeps the last ${past} gated values of each of its ${fmtInt(channels)} channels, ${fmtInt(past * channels)} values, and the module the last ${f.ngramSize - 1} token ids, the same at any length.` : "";
  return step({
    id: "ngram", part: "ngram", title: "N-gram embedding added to the streams", ...matmul(w), bytesRead: w.bytes + row, approx: w.estimated,
    ops: [
      { label: "hash and look up", from: `token ids t${f.ngramSize ? ` back to t−${f.ngramSize - 1}` : " and the ones before"}`, to: `${e}${lookups ? ` = ${lookups} rows × ${width / lookups}` : ""}` },
      { label: "value_proj, key_proj", from: e, to: `value [${h}], keys [${all}]` },
      { label: "gate: norm, dot, signed √, sigmoid", from: `g [${streams ?? "streams"}] = RMSNorm(keys) · RMSNorm(x) / √${h}`, to: `v [${all}] = sigmoid(sign(g)·√|g|) × value` },
      { label: "norm_conv, conv, add back", from: `v [${all}]`, to: `out [${all}] = v + SiLU(conv(RMSNorm(v)))` },
      { label: "add to the streams", from: `x [${all}] + out [${all}]`, to: `x [${all}]` },
    ],
    note: `Reads ${lookups ? `${lookups} table rows` : "its table rows"}${row ? ` (${fmtBytes(row)})` : ""} at the hashed positions, so the ${f.tableParams ? `${fmtParams(f.tableParams)} values of the ` : ""}table cost nothing beyond those rows. Then it reads ${fmtInt(w.params)} weights (${fmtBytes(w.bytes)}) of projections, norms and the conv, gates the value per stream against that stream, and adds the result to ${streams ? `all ${streams}` : "every"} streams before the layer's first norm. Across an end-of-sequence token, or before the text starts, the earlier ids read as EOS.${held}`,
  });
}

// ---------- registries ----------

const hcOf = (ctx) => match(ctx.tl.other, HC_RE);

export const ATTN_FLOWS = {
  softmax: [indexerStep, qkvStep, ropeStep, kvWriteStep, attendStep, outProjStep],
  linear: [linearProjStep, stateStep, outProjStep],
  mla: [mlaProjStep, ropeStep, kvWriteStep, attendMlaStep, outProjStep],
};
export const MLP_FLOWS = {
  dense: [denseStep],
  moe: [routerStep, expertsStep],
};

const norm1Step = normStep("norm1", "norm1", "Pre-attention norm", (c) => c.tl.norm1);
const sharedNormStep = normStep("norm1", "norm1", "Norm shared by attention and feed-forward", (c) => c.tl.norm1);

/** The step builders of each station of a layer's block, in arch.js BLOCKS. */
const STATION_STEPS = {
  ngram: () => [ngramStep],
  norm1: (ctx) => [ctx.gr ? grMixStep("gr_mix1", "norm1", "GR mix before attention", /(^|\.)attn_hyper_connection\./, "attention")
    : ctx.arch.block.stations.includes("norm2") ? norm1Step : sharedNormStep],
  attn: (ctx) => ATTN_FLOWS[ctx.flow],
  add1: (ctx) => [ctx.gr ? grInjectStep("residual1", "attn", "add1") : residualStep("residual1", "attn", "add1", hcOf)],
  norm2: (ctx) => [ctx.gr ? grMixStep("gr_mix2", "norm2", "GR mix before the feed-forward block", /(^|\.)mlp_hyper_connection\./, "the feed-forward block")
    : normStep("norm2", "norm2", "Pre-feed-forward norm", (c) => c.tl.norm2)],
  ffn: (ctx) => MLP_FLOWS[ctx.layer.mlpType],
  add2: (ctx) => [ctx.gr ? grInjectStep("residual2", "ffn", "add2") : residualStep("residual2", "ffn", "add2", (c) => c.ffn.hc)],
};

// ---------- the journey ----------

function checkPosition(position) {
  if (!Number.isInteger(position) || position < 1) throw new RangeError(`Token position must be a whole number of at least 1, got ${position}.`);
  return position;
}

const globalCtx = (arch, config, t) => ({ arch, config, t, hidden: arch.dims.hidden });

/** The embedding lookup. With a gated residual, Qwen4MoeTextModel.forward then copies the vector into every stream (hidden_states.repeat). */
function embedStep({ arch, hidden: h }) {
  const { vocab } = arch.dims;
  const per = bytesPerParam(arch.globals.embed);
  const row = Math.round(h * per);
  const k = grOf(arch)?.facts.branches;
  return step({
    id: "embed", part: "embed", title: "Token embedding lookup", bytesRead: row,
    ops: [
      { label: "embed_tokens", from: "token id", to: vec("x", h) },
      ...(k ? [{ label: "copy to the streams", from: vec("x", h), to: `x [${k} × ${h}], the same vector in each` }] : []),
    ],
    note: `Reads one row of ${fmtInt(h)} values (${fmtBytes(row)}) from a ${fmtInt(vocab)} × ${fmtInt(h)} table of ${fmtBytes(Math.round(vocab * h * per))}. It is a lookup with no arithmetic.${k ? ` The vector is then copied into each of the ${k} residual streams.` : ""}`,
  });
}

/**
 * The last norm. Where it is the gated residual's read-out (Qwen4MoeTextModel.forward ends in hyper_connection_mixer, a GatedResidual with
 * use_combine=False), the step is the whole read-out: hc_norm per stream, the gate, and the mean that the output layer reads.
 */
function finalNormStep(ctx) {
  const plain = normStep("final_norm", "final_norm", "Final norm", (c) => c.arch.globals.final_norm)(ctx);
  const hc = readOut(ctx.arch);
  if (!isGr(hc)) return plain;
  const h = ctx.hidden;
  const k = hc.facts.branches;
  const { final_norm: norm, other } = ctx.arch.globals;
  const w = weights([...norm, ...other].filter((g) => /(^|\.)hyper_connection_mixer\./.test(g.pattern)));
  return step({
    id: "read_out", part: "final_norm", title: PARTS.final_norm.label(ctx.arch), ...matmul(w), flops: 2 * w.params + 2 * k * h,
    ops: grMixOps(k, h),
    note: `Reads ${fmtInt(w.params)} weights (${fmtBytes(w.bytes)}): ${grSizes(k, h, hc.facts.bottleneckRank ?? "?")} of hyper_connection_mixer. It RMS-normalises each of the ${k} streams, scales every channel by its gate and averages the streams into the ${fmtInt(h)}-wide vector the output layer reads.`,
  });
}

function headStep({ arch, hidden: h }) {
  const { vocab } = arch.dims;
  const tied = arch.tiedEmbeddings; // a tied head reads the embedding table, even when a copy is stored
  const bytes = Math.round(h * vocab * bytesPerParam(tied ? arch.globals.embed : arch.globals.head));
  return step({
    id: "lm_head", part: "head", title: "Output projection to logits", flops: 2 * h * vocab, bytesRead: bytes,
    ops: [{ label: "lm_head", from: vec("x", h), to: vec("logits", vocab) }],
    note: `Reads the full ${fmtInt(vocab)} × ${fmtInt(h)} matrix (${fmtBytes(bytes)}) to score every vocabulary token for one position.${tied ? " This checkpoint ties it to the embedding table." : ""}`,
  });
}

function layerSteps(arch, config, layer, t) {
  const ctx = layerCtx(arch, config, layer, t);
  return blockAt(arch, layer.index).stations.flatMap((station) => STATION_STEPS[station](ctx)).map((build) => build(ctx)).filter(Boolean);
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
    // A cache that grows by one key per block of tokens (QSA's indexer) is an average per token.
    kvApprox: layers.some((l) => l.steps.some((s) => s.kvBytes && s.approx)),
  };
}
