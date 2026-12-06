// Pure domain: (ModelSource, Arch) -> Mechanism[]. No DOM, no network, and no import of arch.js (arch.js calls this).
//
// A mechanism is detected from config keys and safetensors tensor names, with real numbers read from the config
// or tensor shapes. Every explanation was written against a modeling file that was actually read; `ref` names that
// file. When a checkpoint's own model_type was not read but its tensor layout matches a file that was, `ref` says so.

/**
 * @typedef {"qk_norm"|"partial_rope"|"gated_deltanet"|"kimi_delta_attention"|"sparse_attention"|"hyper_connections"|"ngram_embedding"|"extra_embedding"|"output_gate"|"sandwich_norm"|"attention_sinks"|"mla"} MechanismId
 * @typedef {Object} Mechanism
 * @property {MechanismId} id
 * @property {string} name     full display name
 * @property {string} short    box label
 * @property {number[]|null} layers  zero-based decoder layers where the evidence sits; null when only global tensors show it
 * @property {Record<string, number|string|boolean>} facts  real values from config or tensor shapes
 * @property {string[]} evidence     config keys (with values) and collapsed tensor patterns that triggered it
 * @property {string} explain        2-3 sentences, grounded in the modeling code named by `ref`
 * @property {string} ref            modeling-code path, or "tensor names only" when no code was found
 */

const TENSORS_ONLY = "tensor names only";
const TF = "transformers/src/transformers/models";
const EXCLUDED_SCOPE = /(^|\.)(mtp|mtp_layers|visual|vision_tower|vision_model)(\.|$)/;
const LAYER_RE = /layers\.(\d+)\./;

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const prod = (shape) => shape.reduce((a, b) => a * b, 1);
/** Same rule as arch.js collapse, repeated so this module stays free of arch.js. */
const collapse = (name) => name.replace(/(?<=[._])\d+(?=\.)/g, "N");
const cleanFacts = (facts) => Object.fromEntries(Object.entries(facts).filter(([, v]) => v !== null && v !== undefined));
const first = (...values) => values.map(num).find((v) => v !== null) ?? null;

// ---------- context ----------

/** What every detector sees: the main model's tensors (MTP, vision and out-of-range layers dropped) and its config. */
function makeContext(source, arch) {
  const { config, rawConfig } = source;
  const dims = arch.dims;
  const layerOf = (name) => {
    const found = name.match(LAYER_RE);
    return found ? Number(found[1]) : null;
  };
  const entries = [...source.tensors]
    .filter(([name]) => !EXCLUDED_SCOPE.test(name) && (layerOf(name) ?? 0) < dims.layers)
    .map(([name, t]) => ({ name, shape: t.shape, layer: layerOf(name) }));
  const matching = (re, shapeTest = () => true) => entries.filter((e) => re.test(e.name) && shapeTest(e.shape));
  const modelType = String(config.model_type ?? rawConfig.model_type ?? "").toLowerCase().replace(/_text$/, "");
  return {
    config, rawConfig, dims, modelType, repo: source.repo,
    layerTypes: arch.layers.map((l) => l.attnType),
    has: (re) => entries.some((e) => re.test(e.name)),
    count: (re) => matching(re).length,
    firstShape: (re) => matching(re)[0]?.shape ?? null,
    shapes: (re) => [...new Set(matching(re).map((e) => e.shape.join("x")))].map((s) => s.split("x").map(Number)),
    layersWith: (re, shapeTest) => [...new Set(matching(re, shapeTest).map((e) => e.layer).filter((l) => l !== null))].sort((a, b) => a - b),
    params: (re) => matching(re).reduce((sum, e) => sum + prod(e.shape), 0),
    patterns: (re) => [...new Set(matching(re).map((e) => collapse(e.name)))].slice(0, 3),
    cfg: (key) => config[key] ?? rawConfig[key],
  };
}

const evidenceOf = (c, { keys = [], tensors = [] }) => [
  ...keys.filter((k) => c.cfg(k) !== undefined).map((k) => `${k}${isObject(c.cfg(k)) || Array.isArray(c.cfg(k)) ? "" : ` = ${c.cfg(k)}`}`),
  ...tensors.flatMap((re) => c.patterns(re)),
];

/**
 * `refs` maps a model_type to the file read for it; `{repo}` stands for the checkpoint's own repo when it ships its
 * modeling code. Another model_type with the same tensor layout gets the first ref, with that caveat said out loud.
 */
function refOf(c, variant) {
  const own = variant.refs[c.modelType];
  if (own) return own.replace("{repo}", c.repo);
  const [read, ref] = Object.entries(variant.refs)[0];
  return `${ref.replace("{repo}", c.repo)}; same tensor layout, but the code for model_type ${c.modelType || "(none)"} was not read (read: ${read})`;
}

/**
 * A registry entry. `variants` are tried in order; each `match(c)` returns null or
 * { layers, facts, keys, tensors } where keys and tensors list the evidence to show.
 */
const entry = (id, variants) => ({
  id,
  variants,
  detect(c) {
    for (const v of variants) {
      const hit = v.match(c);
      if (!hit) continue;
      const facts = cleanFacts(hit.facts);
      return {
        id, name: v.name, short: v.short, layers: hit.layers?.length ? hit.layers : null, facts,
        evidence: evidenceOf(c, hit), explain: v.explain(facts, c), ref: v.tensorsOnly ? TENSORS_ONLY : refOf(c, v),
      };
    }
    return null;
  },
});

const QWEN4 = `${TF}/qwen4_moe/modeling_qwen4_moe.py`;
const QWEN3_NEXT = `${TF}/qwen3_next/modeling_qwen3_next.py`;

// ---------- qk_norm ----------

const Q_NORM = /(^|\.)(self_attn|attn|attention)\.q_(norm|layernorm)\.weight$/;
const K_NORM = /(^|\.)(self_attn|attn|attention)\.k_(norm|layernorm)\.weight$/;

const qkNorm = entry("qk_norm", [{
  name: "QK-Norm", short: "QK-Norm",
  refs: {
    qwen3: `${TF}/qwen3/modeling_qwen3.py (Qwen3Attention)`,
    qwen4_moe: `${QWEN4} (Qwen4MoeTextAttention)`,
    laguna: "{repo}/modeling_laguna.py (LagunaAttention)",
    gemma3: `${TF}/gemma3/modeling_gemma3.py (Gemma3Attention)`,
  },
  match(c) {
    const shape = c.firstShape(Q_NORM);
    if (!shape) return null;
    const width = shape[0];
    // MLA models also name a norm q_norm, but over the q latent (q_lora_rank), which is not a per-head norm.
    const scope = width === c.dims.headDim ? "per head" : width === c.dims.heads * c.dims.headDim ? "whole projection" : null;
    if (!scope) return null;
    return {
      layers: c.layersWith(Q_NORM, (s) => s[0] === width),
      facts: { applied: c.has(K_NORM) ? "query and key" : "query only", scope, normWidth: width },
      tensors: [Q_NORM, K_NORM],
    };
  },
  explain: (f) => `RMSNorm with a learned ${f.normWidth}-wide weight is applied to the ${f.applied} vectors ${f.scope === "per head" ? "of every attention head " : ""}right after the projections. In the reference code it runs before the rotary embedding is applied.`,
}]);

// ---------- partial_rope ----------

/** RoPE fraction for a layer type: a per-type rope_parameters entry (missing key means full rotation), else the flat value. */
function ropeFraction(c, type) {
  const rp = c.cfg("rope_parameters");
  if (isObject(rp?.[type])) return num(rp[type].partial_rotary_factor) ?? 1;
  return first(rp?.partial_rotary_factor, c.cfg("partial_rotary_factor"), c.cfg("rotary_pct")) ?? 1;
}

const partialRope = entry("partial_rope", [{
  name: "Partial RoPE", short: "pRoPE",
  refs: {
    qwen4_moe: `${QWEN4} (Qwen4MoeTextRotaryEmbedding, apply_rotary_pos_emb)`,
    laguna: "{repo}/modeling_laguna.py (LagunaRotaryEmbedding)",
  },
  match(c) {
    if (c.cfg("use_rope") === false) return null;
    const layers = c.layerTypes.map((t, i) => (t !== "linear_attention" && ropeFraction(c, t) < 1 ? i : -1)).filter((i) => i >= 0);
    if (!layers.length) return null;
    const fraction = ropeFraction(c, c.layerTypes[layers[0]]);
    const linear = c.layerTypes.includes("linear_attention");
    const covered = layers.length === c.dims.layers;
    const types = [...new Set(layers.map((i) => c.layerTypes[i]))].join(", ");
    // Multimodal RoPE (Qwen4MoeTextRotaryEmbedding): the rotated pairs follow three positions, split by rope_parameters.mrope_section.
    const rp = c.cfg("rope_parameters");
    const section = Array.isArray(rp?.mrope_section) && rp.mrope_section.length === 3 && rp.mrope_section.every(Number.isInteger) ? rp.mrope_section : null;
    return {
      layers,
      facts: {
        fraction, headDim: c.dims.headDim, rotatedDims: Math.floor(c.dims.headDim * fraction),
        appliedTo: covered ? "all layers" : linear ? "softmax-attention layers only; linear-attention layers have no RoPE" : `${types} layers only; other layers rotate the whole head`,
        ...(section ? { mropeSection: section.join("/"), mropeInterleaved: rp.mrope_interleaved === true } : {}),
      },
      keys: ["partial_rotary_factor", "rotary_pct", "rope_parameters"],
    };
  },
  explain: (f) => `Rotary embedding rotates only the first ${f.rotatedDims} of each ${f.headDim}-wide query and key vector (fraction ${f.fraction}); the other dimensions pass through unrotated. ${/linear/.test(f.appliedTo) ? "Linear-attention layers have no rotary embedding at all, because the rotation is only applied inside softmax attention." : `It applies to ${f.appliedTo}.`}${mropeWords(f)}`,
}]);

/**
 * Qwen4MoeTextRotaryEmbedding.forward expands the position ids to (time, height, width), and recomposition_frequencies gives each rotated
 * pair one of them, interleaved by mrope_section; Qwen4MoeTextModel.forward passes the same position three times for text.
 */
export const mropeWords = (f) => (f.mropeSection
  ? ` It is M-RoPE: each of the ${f.rotatedDims / 2} rotated pairs takes its angle from one of three positions, time, height or width, ${f.mropeSection} pairs each${f.mropeInterleaved ? ", interleaved" : ""}. For a text token all three are its position; image tokens get their place in the image grid.`
  : "");

// ---------- gated_deltanet and kimi_delta_attention ----------

const GDN_A_LOG = /(^|\.)linear_attn\.A_log$/;
const GDN_PROJ = /(^|\.)linear_attn\.in_proj_qkvz?\./;

const GDN_REFS = {
  qwen4_moe: `${QWEN4} (Qwen4MoeTextGatedDeltaNet)`,
  qwen3_next: `${QWEN3_NEXT} (Qwen3NextGatedDeltaNet)`,
};
const GDN_KEYS = ["linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "output_gate_type"];
/** Head counts and sizes from the config, with the value heads and the conv kernel from tensor shapes when it is silent. */
const gdnFacts = (c, aLog, conv) => ({
  qkHeads: first(c.cfg("linear_num_key_heads")), vHeads: first(c.cfg("linear_num_value_heads"), aLog?.[0]),
  qkHeadDim: first(c.cfg("linear_key_head_dim")), vHeadDim: first(c.cfg("linear_value_head_dim")),
  convKernel: first(c.cfg("linear_conv_kernel_dim"), conv?.[2]),
  outputGateActivation: typeof c.cfg("output_gate_type") === "string" ? c.cfg("output_gate_type") : null,
});
/**
 * The forward pass as the code runs it: g = −exp(A_log)·softplus(a + dt_bias) and the state is multiplied by exp(g) each token; q and k are
 * L2-normalised (use_qk_l2norm_in_kernel) and q scaled by 1/√d_k; beta = sigmoid(b) scales the delta-rule write; the output norm gates with
 * output_gate_type or hidden_act in Qwen4 and with SiLU in Qwen3-Next, whose config has no output_gate_type.
 */
/** The output norm's gate, as Qwen4 (output_gate_type, else hidden_act) and Qwen3-Next (always SiLU) run it. */
export const gdnGate = (f) => (!f.outputGateActivation || f.outputGateActivation === "silu" ? "SiLU" : f.outputGateActivation);
/** How many value heads each q/k head serves (repeat_interleave(num_v_heads // num_k_heads)), or "?". */
export const gdnShare = (f) => (f.qkHeads && f.vHeads ? f.vHeads / f.qkHeads : "?");

const gdnExplain = (f) => `Linear attention: a causal depthwise convolution (kernel ${f.convKernel ?? "?"}) with SiLU mixes neighbouring tokens in q, k and v, then a gated delta rule updates a fixed-size recurrent state per value head, so the layer keeps no growing KV cache. `
  + `q and k are L2-normalised and q is scaled by 1/√${f.qkHeadDim ?? "?"}; each q/k head serves ${gdnShare(f)} value heads. Each token, the state is first multiplied by exp(−exp(A_log)·softplus(a + dt_bias)), a decay between 0 and 1. `
  + "Then sigmoid(b), the write strength, sets how much of the gap between v and the state's read-out for k is written in. a and b are projected from the layer input. "
  + `The output is RMS-normalised per head and multiplied by ${gdnGate(f)}(z), a gate also projected from the layer input, before out_proj.`;

const gatedDeltaNet = entry("gated_deltanet", [
  {
    name: "Gated DeltaNet", short: "GDN", refs: GDN_REFS,
    match(c) {
      if (!c.has(GDN_PROJ) || !c.has(GDN_A_LOG)) return null;
      return {
        layers: c.layersWith(GDN_A_LOG),
        facts: gdnFacts(c, c.firstShape(GDN_A_LOG), c.firstShape(/(^|\.)linear_attn\.conv1d\.weight$/)),
        keys: GDN_KEYS,
        tensors: [GDN_PROJ, GDN_A_LOG, /(^|\.)linear_attn\.dt_bias$/, /(^|\.)linear_attn\.conv1d\.weight$/],
      };
    },
    explain: gdnExplain,
  },
  {
    // Every transformers config that defines linear_num_key_heads (qwen3_next, qwen3_5, qwen3_5_moe, qwen4, qwen4_moe, qwen4_exp,
    // olmo_hybrid, lara_mini) builds its linear-attention layers as a Gated DeltaNet, so the config names it without tensors.
    name: "Gated DeltaNet", short: "GDN", refs: GDN_REFS,
    match(c) {
      const layers = c.layerTypes.flatMap((t, i) => (t === "linear_attention" ? [i] : []));
      if (num(c.cfg("linear_num_key_heads")) === null || !layers.length) return null;
      return { layers, facts: gdnFacts(c, null, null), keys: GDN_KEYS };
    },
    explain: gdnExplain,
  },
]);

const KDA_TENSORS = /(^|\.)self_attn\.(f_a_proj|g_a_proj|b_proj)\.weight$/;
const KDA_A_LOG = /(^|\.)self_attn\.A_log$/;

const KDA_REFS = { kimi_linear: `${TF}/kimi_linear/modeling_kimi_linear.py (KimiLinearDeltaAttention, KimiLinearForgetGate)` };
const KDA_KEYS = ["linear_attn_config", "kda_use_full_proj", "kda_allow_neg_eigval"];
const KDA_CONV = /(^|\.)self_attn\.q_conv1d\.weight$/;
/** Head count, head size and conv kernel from linear_attn_config, with tensor shapes when it is silent. */
const kdaFacts = (c, aLog, conv) => {
  const lac = isObject(c.cfg("linear_attn_config")) ? c.cfg("linear_attn_config") : {};
  return { heads: first(lac.num_heads, aLog?.[2]), headDim: first(lac.head_dim), convKernel: first(lac.short_conv_kernel_size, conv?.[2]) };
};
const kdaExplain = () => "Linear attention with a delta-rule recurrent state, like Gated DeltaNet, but the forget gate has one decay per channel instead of one per head: it is a low-rank projection (f_a_proj then f_b_proj) plus dt_bias, scaled by exp(A_log) and passed through softplus. The write strength is sigmoid(b_proj), q, k and v each get a short causal convolution, and the output is normalised by an RMSNorm gated through g_a_proj and g_b_proj.";

const kimiDeltaAttention = entry("kimi_delta_attention", [
  {
    name: "Kimi Delta Attention (KDA)", short: "KDA", refs: KDA_REFS,
    match(c) {
      if (!c.has(KDA_TENSORS) || !c.has(KDA_A_LOG)) return null;
      return {
        layers: c.layersWith(KDA_A_LOG),
        facts: kdaFacts(c, c.firstShape(KDA_A_LOG), c.firstShape(KDA_CONV)),
        keys: KDA_KEYS,
        tensors: [KDA_TENSORS, KDA_A_LOG, KDA_CONV],
      };
    },
    explain: kdaExplain,
  },
  {
    // The transformers configs that carry linear_attn_config (kimi_linear, glm5_next) build their linear-attention layers as KDA,
    // and so does Solar Open2 (solar_open2, with kda_* keys beside it), so the config names it without tensors.
    name: "Kimi Delta Attention (KDA)", short: "KDA", refs: KDA_REFS,
    match(c) {
      const layers = c.layerTypes.flatMap((t, i) => (t === "linear_attention" ? [i] : []));
      if (!isObject(c.cfg("linear_attn_config")) || !layers.length) return null;
      return { layers, facts: kdaFacts(c, null, null), keys: KDA_KEYS };
    },
    explain: kdaExplain,
  },
]);

// ---------- sparse_attention ----------

const INDEXER = /(^|\.)self_attn\.indexer\./;

const QSA_REFS = { qwen4_moe: `${QWEN4} (Qwen4MoeTextQSAIndexer; config docstring of indexer_budget and indexer_compress_ratio)` };
const QSA_KEYS = ["indexer_budget", "indexer_compress_ratio", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim"];

/** The indexer's sizes from the config, with index_qk_proj's and q_layernorm's shapes when it is silent (null on the config alone). */
function qsaFacts(c, proj) {
  const headDim = first(c.cfg("indexer_head_dim"), c.firstShape(/indexer\.q_layernorm\.weight$/)?.[0]);
  const kvHeads = first(c.cfg("indexer_kv_heads")) ?? 1;
  const budget = first(c.cfg("indexer_budget"));
  const block = first(c.cfg("indexer_compress_ratio"));
  return {
    tokenBudget: budget, blockSize: block, budgetBlocks: budget && block ? Math.floor(budget / block) : null,
    indexerHeads: first(c.cfg("indexer_n_heads"), headDim && proj ? proj[0] / headDim - kvHeads : null), indexerKvHeads: kvHeads, indexerHeadDim: headDim,
  };
}

/**
 * Qwen4MoeTextQSAIndexer.forward: q is RMS-normed and rotated at its token's position; keys are mean-pooled per group of
 * indexer_compress_ratio, then RMS-normed and rotated at the group's first position; scores are ReLU(q·k) summed over heads / √d.
 * select_compression_indices: only complete groups compete for indexer_budget // group_size picks, and with include_tail the
 * unfinished group's tokens (at most group_size − 1) are added outside the budget.
 */
function qsaExplain(f) {
  const u = (x) => x ?? "?";
  return `Each of these attention layers has a small indexer that picks the keys each query may attend to. index_qk_proj gives each token ${u(f.indexerHeads)} query heads and ${u(f.indexerKvHeads)} key of ${u(f.indexerHeadDim)} dims. `
    + "The query heads are RMS-normalised and rotated (RoPE) at the token's position. "
    + `The indexer's own keys, not attention's, are taken in groups of ${u(f.blockSize)} tokens: each group's keys are averaged, then RMS-normalised and rotated at the group's first position. `
    + `A group's score is ReLU(q·k) summed over the ${u(f.indexerHeads)} query heads, divided by √${u(f.indexerHeadDim)}. `
    + `Only complete groups compete: the top ${u(f.budgetBlocks)} (${u(f.tokenBudget)} tokens) are kept. `
    + `The tokens of the unfinished group, at most ${f.blockSize ? f.blockSize - 1 : "?"}, are added outside the budget. Attention then reads the selected tokens only.`;
}

const sparseAttention = entry("sparse_attention", [
  {
    name: "Qwen Sparse Attention (QSA)", short: "QSA", refs: QSA_REFS,
    match(c) {
      const proj = c.firstShape(/(^|\.)self_attn\.indexer\.index_qk_proj\.weight$/);
      if (!proj) return null;
      return { layers: c.layersWith(INDEXER), facts: qsaFacts(c, proj), keys: QSA_KEYS, tensors: [INDEXER] };
    },
    explain: qsaExplain,
  },
  {
    // configuration_qwen4_moe.py: indexer_n_heads "enables QSA on full-attention layers", __post_init__ renames every full_attention
    // entry to indexed_attention, and validate_architecture allows no other kind beside linear_attention. indexer_compress_ratio
    // (the indexer's key groups) is QSA's own key, so the config names it on every layer that is not linear without tensors.
    name: "Qwen Sparse Attention (QSA)", short: "QSA", refs: QSA_REFS,
    match(c) {
      const layers = c.layerTypes.flatMap((t, i) => (t !== "linear_attention" ? [i] : []));
      if (num(c.cfg("indexer_n_heads")) === null || num(c.cfg("indexer_compress_ratio")) === null || !layers.length) return null;
      return { layers, facts: qsaFacts(c, null), keys: QSA_KEYS };
    },
    explain: qsaExplain,
  },
  {
    name: "DeepSeek Sparse Attention (DSA)", short: "DSA",
    refs: { deepseek_v32: `${TF}/deepseek_v32/modeling_deepseek_v32.py (DeepseekV32Indexer)` },
    match(c) {
      const wk = c.firstShape(/(^|\.)self_attn\.indexer\.wk\.weight$/);
      const wq = c.firstShape(/(^|\.)self_attn\.indexer\.wq_b\.weight$/);
      if (!wk || !wq) return null;
      const headDim = first(c.cfg("index_head_dim"), wk[0]);
      return {
        layers: c.layersWith(INDEXER),
        facts: { topK: first(c.cfg("index_topk")), indexerHeads: first(c.cfg("index_n_heads"), wq[0] / headDim), indexerHeadDim: headDim },
        keys: ["index_topk", "index_n_heads", "index_head_dim"],
        tensors: [INDEXER],
      };
    },
    explain: (f) => `A lightweight indexer with its own projections (wq_b, wk) scores every earlier token for each query: ReLU of the dot product per indexer head (${f.indexerHeads ?? "?"} heads of ${f.indexerHeadDim ?? "?"} dims), combined with learned per-head weights. Only the top ${f.topK ?? "?"} tokens are kept, and the main attention runs over those alone.`,
  },
  {
    name: "Sparse attention indexer", short: "Indexer", tensorsOnly: true,
    match(c) {
      if (!c.has(INDEXER)) return null;
      return { layers: c.layersWith(INDEXER), facts: { indexerTensorGroups: c.patterns(INDEXER).length }, keys: ["index_topk", "indexer_budget"], tensors: [INDEXER] };
    },
    explain: () => "Each attention layer carries an extra indexer sub-module (self_attn.indexer.*), which usually scores tokens so attention can skip most of them. The checkpoint shows the tensors only; no modeling code was found for this model_type.",
  },
]);

// ---------- hyper_connections ----------

const HC_GATED = /(^|\.)\w*hyper_connection\w*\.(block_inject_weight|input_mix_weight_down)/;
const HC_MIXER = /(^|\.)(mhc|\w*hyper_connection)\w*\.(proj_res|bias_res)/;
const HC_ANY = /(^|\.)(\w*hyper_connection\w*|mhc\w*)\./;
const HC_KEYS = ["hc_count", "hc_mult", "mhc_expansion_rate", "expansion_rate"];

const hyperConnections = entry("hyper_connections", [
  {
    name: "Gated Residual (GR)", short: "GR",
    refs: { qwen4_moe: `${QWEN4} (Qwen4MoeTextGatedResidual, Qwen4MoeTextDecoderLayer, Qwen4MoeTextModel.forward)` },
    match(c) {
      if (!c.has(HC_GATED) || c.has(HC_MIXER)) return null;
      const inject = c.firstShape(/hyper_connection\.block_inject_weight\.weight$/);
      const down = c.firstShape(/hyper_connection\.input_mix_weight_down\.weight$/);
      const branches = first(c.cfg("hc_count"), inject?.[0]);
      const viaConfig = num(c.cfg("hc_count")) !== null;
      return {
        layers: c.layersWith(HC_GATED),
        facts: {
          branches, bottleneckRank: first(c.cfg("hc_lowrank"), down?.[0]),
          branchesFrom: viaConfig ? `config hc_count; block_inject_weight has ${inject?.[0]} rows` : "rows of block_inject_weight",
          gatedSublayers: "attention and feed-forward in every layer, plus a final read-out",
        },
        keys: ["hc_count", "hc_lowrank"],
        tensors: [HC_GATED, /hyper_connection\.hc_norm\.weight$/],
      };
    },
    // Qwen4MoeTextModel.forward copies the embedding into hc_count streams; GatedResidual.forward computes the gate and the scales from hc_norm(x).
    explain: (f) => {
      const k = f.branches ?? "?";
      return `The residual stream is kept as ${k} parallel branches, each starting as a copy of the token's embedding. Before each sub-block, the input mix RMS-normalises every branch (hc_norm), `
        + `scales each channel by the gate sigmoid(up(SiLU(down(x) / ${k}))) with bottleneck rank ${f.bottleneckRank ?? "?"}, and averages the branches into the block input. `
        + `From the same normalised branches it computes each branch's scale s_i = 2·sigmoid(block_inject(x) / ${k}), between 0 and 2. After the block, R'_i = R_i + s_i * y, so branches are never mixed with one another. `
        + "A last mix of the same kind, hyper_connection_mixer, reads the branches out into one vector for the output layer.";
    },
  },
  {
    name: "Manifold-constrained Hyper-Connections (mHC)", short: "mHC",
    refs: { motif: "{repo}/modeling_motif.py (MHCLayer, MotifDecoderLayer._forward_with_mhc); paper arXiv 2512.24880 as cited in that file" },
    match(c) {
      if (!c.has(HC_MIXER)) return null;
      const res = c.firstShape(/\.bias_res$/);
      const branches = first(c.cfg("mhc_expansion_rate"), res?.[0]);
      return {
        layers: c.layersWith(HC_MIXER),
        facts: {
          branches, sinkhornIterations: first(c.cfg("mhc_sinkhorn_iters")),
          branchesFrom: num(c.cfg("mhc_expansion_rate")) !== null ? `config mhc_expansion_rate; bias_res is ${res?.join("x")}` : "shape of bias_res",
          mixersPerLayer: new Set(c.patterns(/\.proj_res\./).map((p) => p.match(/([^.]+)\.proj_res\./)?.[1])).size,
        },
        keys: ["mhc_enabled", "mhc_expansion_rate", "mhc_sinkhorn_iters"],
        tensors: [HC_MIXER],
      };
    },
    explain: (f) => `The residual stream is widened to ${f.branches} parallel branches. Around each sub-block, learned weights collapse the branches into one input (h_pre) and spread the output back over them (h_post), while a ${f.branches}x${f.branches} matrix H_res mixes the old branches with each other. H_res is made doubly stochastic by ${f.sinkhornIterations ?? "several"} Sinkhorn-Knopp normalisation steps.`,
  },
  {
    name: "Manifold-constrained Hyper-Connections (mHC)", short: "mHC",
    refs: { deepseek_v4: `${TF}/deepseek_v4/modeling_deepseek_v4.py (DeepseekV4HyperConnection docstring and forward)` },
    match(c) {
      if (num(c.cfg("hc_mult")) === null || c.has(HC_GATED)) return null;
      return {
        layers: c.layersWith(HC_ANY),
        facts: { branches: first(c.cfg("hc_mult")), branchesFrom: "config hc_mult", sinkhornIterations: first(c.cfg("hc_sinkhorn_iters")) },
        keys: ["hc_mult", "hc_sinkhorn_iters"], tensors: [HC_ANY],
      };
    },
    explain: (f) => `The residual stream is replaced by ${f.branches} streams. A learned per-token combination matrix mixes the streams, and Sinkhorn normalisation (${f.sinkhornIterations ?? "several"} iterations) keeps it doubly stochastic.`,
  },
  {
    name: "Hyper-connections", short: "HC", tensorsOnly: true,
    match(c) {
      if (!c.has(HC_ANY)) return null;
      const branches = HC_KEYS.map((k) => first(c.cfg(k))).find((v) => v !== null) ?? null;
      return { layers: c.layersWith(HC_ANY), facts: { branches }, keys: HC_KEYS, tensors: [HC_ANY] };
    },
    explain: () => "Each layer has extra residual-branch tensors (hyper-connection or mHC style). The checkpoint shows the tensors only; no modeling code was found for this layout.",
  },
]);

// ---------- ngram_embedding ----------

const NGRAM_QWEN4 = /ple_embedding\.ngram_embedding\.(shard_\d+\.)?weight$/;
const NGRAM_ANY = /(ngram|n_gram)[a-z_]*(\.shard_\d+)?\.weight$|embed_tokens_per_layer\.weight$|per_layer_[a-z_]*embed[a-z_]*\.weight$/;

// _shift_right_ignore_eos: a context token before the last EOS, or before the text, becomes EOS; Qwen4MoeTextModel.forward pads with EOS too.
const ngramEmbedding = entry("ngram_embedding", [
  {
    name: "N-gram embedding", short: "N-gram",
    refs: { qwen4_moe: `${QWEN4} (Qwen4MoeTextNGramEmbedding, Qwen4MoeTextPLELayer)` },
    match(c) {
      if (!c.has(NGRAM_QWEN4)) return null;
      const orders = first(c.cfg("ngram_size"));
      const ids = c.cfg("ple_layer_ids");
      return {
        layers: c.layersWith(NGRAM_QWEN4),
        facts: {
          ngramOrders: orders ? `2 to ${orders}` : null, ngramSize: orders, hashHeadsPerOrder: first(c.cfg("heads_per_ngram")),
          configLayerIds: Array.isArray(ids) ? ids.join(", ") : null,
          tableParams: c.params(NGRAM_QWEN4), tableShards: c.count(NGRAM_QWEN4), embedDim: first(c.cfg("ple_embed_dim")),
          convKernel: first(c.cfg("ple_conv_kernel_size")),
        },
        keys: ["ngram_size", "heads_per_ngram", "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_vocab_size_base"],
        tensors: [NGRAM_QWEN4, /(^|\.)ple\.(key_proj|value_proj)\.weight$/],
      };
    },
    explain: (f) => `Each token is combined with the previous one or two tokens (n-grams of ${f.ngramOrders ?? "?"} tokens), hashed into ${f.hashHeadsPerOrder ?? "?"} independent table lookups per order, and the looked-up vectors are concatenated. The window restarts after each end-of-sequence token: an earlier token across it, or before the text starts, reads as EOS. In the layer that has this module, a projection of the vector (value_proj) is gated per residual branch by how well that branch matches its own key, made from the vector by key_proj, and the gated value plus a dilated depthwise convolution of its RMS-normalised copy is added to the branches. The config counts layers from 1 (ple_layer_ids), so these tensors sit at zero-based decoder layer index ${f.configLayerIds ? Number(String(f.configLayerIds).split(",")[0]) - 1 : "?"}.`,
  },
]);

// A checkpoint with extra embedding tables and no module in a layer to read them: only the tables show, on the token embedding.
const extraEmbedding = entry("extra_embedding", [{
  name: "N-gram or per-layer embedding", short: "N-gram", tensorsOnly: true,
  match(c) {
    if (!c.has(NGRAM_ANY) || c.has(NGRAM_QWEN4)) return null;
    return { layers: c.layersWith(NGRAM_ANY), facts: { tableParams: c.params(NGRAM_ANY), tables: c.count(NGRAM_ANY) }, keys: ["ngram_size"], tensors: [NGRAM_ANY] };
  },
  explain: () => "The checkpoint holds extra embedding tables beyond the token embedding (n-gram or per-layer lookups). The tensors are the only evidence; no modeling code was found for this layout.",
}]);

// ---------- output_gate ----------

const Q_PROJ = /(^|\.)self_attn\.q_proj\.weight$/;
const G_PROJ = /(^|\.)self_attn\.g_proj\.weight$/;
const Q_GATE = /(^|\.)self_attn\.wq_b_gate\.weight$/;

const gateWidths = (c, shapes) => [...new Set(shapes.map((s) => s[0]))].sort((a, b) => a - b);
/** Per head when the config says so or the rows are fewer than one head dim; otherwise one gate per channel. */
const gateGranularity = (c, shapes) =>
  c.cfg("gating") === "per-head" || !shapes.every(([rows]) => rows >= c.dims.headDim && rows % c.dims.headDim === 0) ? "per head" : "per channel";

const outputGate = entry("output_gate", [
  {
    name: "Attention output gate", short: "Gate",
    refs: {
      qwen3_next: `${QWEN3_NEXT} (Qwen3NextAttention)`,
      qwen4_moe: `${QWEN4} (Qwen4MoeTextAttention)`,
    },
    match(c) {
      const wide = c.dims.heads * c.dims.headDim * 2;
      const isFused = (s) => s[0] === wide;
      if (!c.has(Q_PROJ) || !c.layersWith(Q_PROJ, isFused).length) return null;
      return {
        layers: c.layersWith(Q_PROJ, isFused),
        facts: { activation: "sigmoid", granularity: "per channel", gateWidth: wide / 2, gateSource: `second half of each head's ${2 * c.dims.headDim} q_proj outputs` },
        keys: ["attn_output_gate"], tensors: [Q_PROJ],
      };
    },
    // q_proj(x).view(..., -1, head_dim * 2) then chunk(2, dim=-1): each head's query and gate sit side by side, not in two halves of the matrix.
    explain: (f, c) => `q_proj is twice as wide as the heads need: each head gets ${2 * c.dims.headDim} outputs, its ${c.dims.headDim}-wide query and then a ${c.dims.headDim}-wide gate (${f.gateWidth.toLocaleString("en-US")} gate channels in all). After attention, every output channel is multiplied by sigmoid(gate) before o_proj.`,
  },
  {
    name: "Attention output gate", short: "Gate",
    refs: { laguna: "{repo}/modeling_laguna.py (LagunaAttention)" },
    match(c) {
      const shapes = c.shapes(G_PROJ);
      if (c.modelType !== "laguna" || !shapes.length) return null;
      const widths = gateWidths(c, shapes);
      return {
        layers: c.layersWith(G_PROJ),
        facts: { granularity: gateGranularity(c, shapes), gateWidth: widths.length === 1 ? widths[0] : widths.join(" or "), activation: "softplus" },
        keys: ["gating"], tensors: [G_PROJ],
      };
    },
    explain: (f) => `A separate projection g_proj reads the layer input and produces ${f.granularity === "per head" ? "one gate per head" : "one gate per channel"} (${f.gateWidth} values). The attention output is multiplied by softplus(gate) before o_proj.`,
  },
  {
    name: "Attention output gate", short: "Gate", tensorsOnly: true,
    match(c) {
      const shapes = c.shapes(G_PROJ);
      if (!shapes.length) return null;
      const widths = gateWidths(c, shapes);
      return {
        layers: c.layersWith(G_PROJ),
        facts: { granularity: gateGranularity(c, shapes), gateWidth: widths.length === 1 ? widths[0] : widths.join(" or ") },
        keys: ["use_gqa_gate", "gating"], tensors: [G_PROJ],
      };
    },
    explain: (f) => `Softmax-attention layers carry a g_proj projection of ${f.gateWidth} outputs (${f.granularity}), which is the shape of an attention output gate. The checkpoint shows the tensors only; the gate's activation and placement were not read from code.`,
  },
  {
    name: "Attention output gate", short: "Gate",
    refs: { motif: "{repo}/modeling_motif.py (MotifGDLAttention)" },
    match(c) {
      const shape = c.firstShape(Q_GATE);
      if (!shape) return null;
      return {
        layers: c.layersWith(Q_GATE),
        facts: { activation: "sigmoid", granularity: "per channel", gateWidth: shape[0], gateSource: "projected from the q latent" },
        keys: ["elementwise_attn_output_gate", "headwise_attn_output_gate"], tensors: [Q_GATE],
      };
    },
    explain: (f) => `wq_b_gate projects the compressed query latent to ${f.gateWidth} channels. The attention output is multiplied by sigmoid of that gate, element by element, before the output projection.`,
  },
  {
    name: "Attention output gate", short: "Gate", tensorsOnly: true,
    match(c) {
      const on = c.cfg("attn_output_gate") === true;
      return on ? { layers: null, facts: { source: "config only" }, keys: ["attn_output_gate"], tensors: [] } : null;
    },
    explain: () => "The config turns on an attention output gate (attn_output_gate). No tensor shape or modeling code was available to say more.",
  },
]);

// ---------- sandwich_norm ----------

const SANDWICH_NORMS = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"];
const norm = (name) => new RegExp(`(^|\\.)layers\\.\\d+\\.${name}\\.weight$`);
const POST_FFN = norm("post_feedforward_layernorm");
const PRE_FFN = norm("pre_feedforward_layernorm");

const sandwichNorm = entry("sandwich_norm", [
  {
    name: "Sandwich norm", short: "Sandwich",
    refs: { gemma3: `${TF}/gemma3/modeling_gemma3.py (Gemma3DecoderLayer.forward)` },
    match(c) {
      if (!c.has(POST_FFN) || !c.has(PRE_FFN)) return null;
      return {
        layers: c.layersWith(POST_FFN),
        facts: { normsPerLayer: SANDWICH_NORMS.filter((n) => c.has(norm(n))).length, norms: SANDWICH_NORMS.join(", ") },
        keys: [], tensors: [PRE_FFN, POST_FFN, norm("post_attention_layernorm")],
      };
    },
    explain: (f) => `Each sub-block is wrapped by norms on both sides: input_layernorm before attention, post_attention_layernorm on the attention output before it joins the residual, and the same pair (pre_feedforward_layernorm, post_feedforward_layernorm) around the feed-forward block. That is ${f.normsPerLayer} RMSNorms per layer instead of the usual 2.`,
  },
  {
    name: "Post-sublayer norm", short: "Post-norm", tensorsOnly: true,
    match(c) {
      const re = /(^|\.)layers\.\d+\.(post_feedforward_layernorm|post_mlp_layernorm|post_self_attn_layernorm)\.weight$/;
      return c.has(re) ? { layers: c.layersWith(re), facts: {}, keys: [], tensors: [re] } : null;
    },
    explain: () => "Layers carry a norm after the feed-forward or attention block as well as before it. The tensors are the only evidence; no modeling code was found for this layout.",
  },
]);

// ---------- attention_sinks ----------

const SINKS = /(^|\.)self_attn\.sinks$/;

const attentionSinks = entry("attention_sinks", [{
  name: "Attention sinks", short: "Sinks",
  refs: { gpt_oss: `${TF}/gpt_oss/modeling_gpt_oss.py (GptOssAttention, eager_attention_forward)` },
  match(c) {
    const shape = c.firstShape(SINKS);
    return shape ? { layers: c.layersWith(SINKS), facts: { sinkLogitsPerLayer: shape[0] }, keys: [], tensors: [SINKS] } : null;
  },
  explain: (f) => `Each layer has ${f.sinkLogitsPerLayer} learned sink logits, one per query head. The logit is appended to that head's attention scores before the softmax and its share of the probability is then dropped, so a head can put weight on "nothing" instead of being forced to spread it over real tokens.`,
}]);

// ---------- mla ----------

const KV_A = /(^|\.)self_attn\.kv_a_proj_with_mqa\.weight$/;
const WKV_A = /(^|\.)self_attn\.wkv_a\.weight$/;

function mlaFacts(c, kvA, qA) {
  const rope = first(c.cfg("qk_rope_head_dim"));
  const rank = first(c.cfg("kv_lora_rank"), kvA && rope ? kvA[0] - rope : null);
  return {
    kvLoraRank: rank, qLoraRank: first(c.cfg("q_lora_rank"), qA?.[0]),
    qkNopeHeadDim: first(c.cfg("qk_nope_head_dim"), rope ? c.dims.headDim - rope : null), qkRopeHeadDim: rope,
    vHeadDim: first(c.cfg("v_head_dim")), perTokenLatentWidth: kvA ? kvA[0] : rank && rope ? rank + rope : null,
  };
}

const mla = entry("mla", [
  {
    name: "Multi-head latent attention (MLA)", short: "MLA",
    refs: {
      deepseek_v3: `${TF}/deepseek_v3/modeling_deepseek_v3.py (DeepseekV3Attention)`,
      deepseek_v32: `${TF}/deepseek_v32/modeling_deepseek_v32.py (DeepseekV32Attention, a DeepSeek-V3 MLA with an indexer)`,
    },
    match(c) {
      const kvA = c.firstShape(KV_A);
      if (!kvA) return null;
      return {
        layers: c.layersWith(KV_A), facts: mlaFacts(c, kvA, c.firstShape(/(^|\.)self_attn\.q_a_proj\.weight$/)),
        keys: ["kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"], tensors: [KV_A, /(^|\.)self_attn\.kv_b_proj\.weight$/],
      };
    },
    explain: (f) => `Keys and values come from one small latent instead of per-head projections. kv_a_proj_with_mqa maps each token to a ${f.kvLoraRank}-wide latent plus a ${f.qkRopeHeadDim}-wide rotary key shared by all heads; kv_b_proj expands the latent into each head's ${f.qkNopeHeadDim}-wide no-RoPE key and ${f.vHeadDim}-wide value. Only those ${f.perTokenLatentWidth} values per token are needed to rebuild K and V${f.qLoraRank ? `, and queries use a ${f.qLoraRank}-wide bottleneck too` : ""}.`,
  },
  {
    name: "Grouped Differential Latent Attention (GDLA)", short: "GDLA",
    refs: { motif: "{repo}/modeling_motif.py (MotifGDLAttention docstring and forward)" },
    match(c) {
      const kvA = c.firstShape(WKV_A);
      if (!kvA) return null;
      return {
        layers: c.layersWith(WKV_A), facts: mlaFacts(c, kvA, c.firstShape(/(^|\.)self_attn\.wq_a\.weight$/)),
        keys: ["attention_cls", "kv_lora_rank", "q_lora_rank", "qk_rope_head_dim", "v_head_dim"], tensors: [WKV_A, /(^|\.)self_attn\.wkv_b\.weight$/],
      };
    },
    explain: (f) => `Queries and keys/values go through low-rank projections as in MLA: wkv_a gives a ${f.kvLoraRank}-wide latent plus a ${f.qkRopeHeadDim}-wide rotary part, and RoPE is applied only to those ${f.qkRopeHeadDim} dimensions. On top of that the heads are grouped differentially: in each group the last head is a noise head, and its output, scaled by sigmoid(lambda_proj(x)), is subtracted from the output of the other heads in the group.`,
  },
  {
    name: "Multi-head latent attention (MLA)", short: "MLA", tensorsOnly: true,
    match(c) {
      return num(c.cfg("kv_lora_rank")) ? { layers: null, facts: mlaFacts(c, null, null), keys: ["kv_lora_rank", "q_lora_rank", "qk_rope_head_dim"], tensors: [] } : null;
    },
    explain: (f) => `The config sets kv_lora_rank = ${f.kvLoraRank}, which means keys and values are built from a latent of that width. No tensor names were available to confirm it.`,
  },
]);

// ---------- registry ----------

/** One entry per mechanism id, in display order. */
export const MECHANISMS = [qkNorm, partialRope, gatedDeltaNet, kimiDeltaAttention, sparseAttention, hyperConnections, ngramEmbedding, extraEmbedding, outputGate, sandwichNorm, attentionSinks, mla];

/** @returns {Mechanism[]} in registry order */
export function detectMechanisms(source, arch) {
  const c = makeContext(source, arch);
  return MECHANISMS.map((m) => m.detect(c)).filter(Boolean);
}

/** "all 40 layers", "layer 1", "layers 3, 7, …, 39", "layers 2 to 9" or a short list. */
export function formatLayers(layers, total) {
  if (!layers) return "not tied to one layer";
  if (layers.length === total) return `all ${total} layers`;
  if (layers.length === 1) return `layer ${layers[0]}`;
  const step = layers[1] - layers[0];
  const even = layers.every((l, i) => i === 0 || l - layers[i - 1] === step);
  if (even && layers.length >= 4) return step === 1 ? `layers ${layers[0]} to ${layers.at(-1)}` : `layers ${layers[0]}, ${layers[1]}, …, ${layers.at(-1)}`;
  if (layers.length <= 8) return `layers ${layers.join(", ")}`;
  return `${layers.length} layers: ${layers.slice(0, 3).join(", ")}, …, ${layers.at(-1)}`;
}
