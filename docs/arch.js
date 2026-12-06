// Pure domain: ModelSource -> Arch. No DOM, no network.
import { detectMechanisms } from "./mechanisms.js";
import { routerOf } from "./routers.js";

export const EXPERT_COUNT_KEYS = ["num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"];
export const EXPERT_TOPK_KEYS = ["num_experts_per_tok", "experts_top_k", "num_experts_per_token", "moe_topk", "moe_k"];
const LONG_LIST = 8;
const LONG_DICT = 200;
const LAYER_RE = /layers\.(\d+)\./;
const LAYER_PREFIX_RE = /^.*?layers\.\d+\./;
// A decoder layer of the main model, by the prefixes vLLM's get_spec_layer_idx_from_weight_name accepts.
const MAIN_LAYER_RE = /^(?:model\.)?(?:language_model\.)?layers\.(\d+)\./;
const MOE_EVIDENCE = /\.(experts|moe)\./;

/**
 * Whether a tensor holds routed experts: experts.N.* or a fused experts.* stack, or Granite's one stack per layer
 * (block_sparse_moe.input_linear and output_linear, [experts, out, in]). Shared experts are not routed.
 */
export const isRouted = (name) => /\.experts\.|(^|\.)block_sparse_moe\.(input|output)_linear\./.test(name) && !/shared/.test(name);

// ---------- formatting ----------

export const fmtInt = (n) => Number(n).toLocaleString("en-US");

export function fmtParams(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  return n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n);
}

/** 262144 -> 262k, 1048576 -> 1M. */
export function short(n) {
  return n >= 1e6 ? `${Math.round(n / 1e6)}M` : `${Math.round(n / 1e3)}k`;
}

export const trim = (n) => +n.toFixed(2);
const KIB = 1024;

/** B below 1 KiB, then KiB, MiB, GiB (binary), two decimals at most. */
export function fmtBytes(n) {
  if (n < KIB) return `${n} B`;
  if (n < KIB ** 2) return `${trim(n / KIB)} KiB`;
  return n < KIB ** 3 ? `${trim(n / KIB ** 2)} MiB` : `${trim(n / KIB ** 3)} GiB`;
}

/** FLOP below 1e3, then KFLOP, MFLOP, GFLOP (decimal), two decimals at most. */
export function fmtFlops(n) {
  if (n < 1e3) return `${n} FLOP`;
  if (n < 1e6) return `${trim(n / 1e3)} KFLOP`;
  return n < 1e9 ? `${trim(n / 1e6)} MFLOP` : `${trim(n / 1e9)} GFLOP`;
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const ratio = (a, b) => +(a / b).toFixed(2);

// ---------- PARTS registry ----------
// One table drives tensor classification, the config-key filter, the clickable
// diagram blocks and the explanations. Order matters: first match wins.
// `side` parts are tested first and win even when the name contains `layers.N.`.
// `bucket` is the param-breakdown group the part belongs to.
// `label(arch)` and `explain(arch, layer)` are what the page calls the part and says about it in this model.

function attnExplain(arch, layer) {
  const { heads, kvHeads } = arch.dims;
  const heading = kvHeads === heads ? "" : `${heads} query heads share ${kvHeads} KV heads. `;
  if (layer.attnType === "linear_attention") {
    return "Linear attention keeps a fixed-size recurrent state instead of a KV cache that grows with context.";
  }
  if (layer.attnType === "sliding_attention") {
    const span = arch.slidingWindow ? `the previous ${fmtInt(arch.slidingWindow)} tokens` : "a fixed window of previous tokens";
    return `Sliding-window attention: each token attends only to ${span}, so this layer's KV cache stays bounded. ${heading}`.trim();
  }
  if (layer.attnType === "chunked_attention") {
    return "Chunked attention: tokens attend only within their own fixed-size chunk, so the KV cache per layer stays bounded.";
  }
  const kinds = {
    MLA: "Multi-head latent attention compresses keys and values into a small latent vector per token to shrink the KV cache.",
    MQA: `All ${heads} query heads share a single KV head, so the KV cache is ${heads}x smaller than full multi-head attention.`,
    MHA: `Each of the ${heads} query heads has its own key and value head, so the KV cache is the largest of the common variants.`,
    GQA: `${heads} query heads share ${kvHeads} KV heads (groups of ${ratio(heads, kvHeads)}), so the KV cache is ${ratio(heads, kvHeads)}x smaller than full multi-head attention.`,
  };
  const pos = {
    RoPE: "Positions come from rotary embeddings (RoPE) applied to queries and keys.",
    "Partial RoPE": "Positions come from rotary embeddings (RoPE) applied to only part of each head dimension.",
    NoPE: "No positional encoding is applied here.",
  };
  return `${kinds[arch.attn]} ${pos[arch.pos]}`;
}

function ffnExplain(arch, layer) {
  const { hidden, ffnDim, act } = arch.dims;
  const m = arch.moe;
  if (layer.mlpType === "moe") {
    if (!m) return "This layer routes each token to a few expert feed-forward blocks; the config does not give the expert counts.";
    const shared = m.shared ? ` plus ${plural(m.shared, "shared expert")}` : "";
    const size = m.expertDim ? ` with hidden size ${fmtInt(m.expertDim)}` : "";
    // The file name and class only: the whole path is one unbreakable run wider than the side panel.
    const source = m.router?.ref.replace(/^.*\/([^/]+) \((\w+)\)$/, "$1, $2");
    const router = m.router ? ` The router: ${m.router.text[0].toLowerCase()}${m.router.text.slice(1, -1)} (${source}).` : "";
    const gate = m.sharedGate ? " The shared expert's output is scaled by sigmoid(shared_expert_gate(x)) before it is added." : "";
    return `A router sends each token to ${m.topK} of ${m.experts} experts${shared}; only those run. Each expert is a small feed-forward block${size}.${router}${gate}`;
  }
  const width = ffnDim ? ` to ${fmtInt(ffnDim)}` : "";
  const base = gatedFfn(layer)
    ? `A ${ffnAct(arch, layer)} feed-forward block: two parallel projections expand each token from ${fmtInt(hidden)}${width}, one is activated and multiplied into the other, and a third projects back to ${fmtInt(hidden)}.`
    : `A ${act} feed-forward block: one projection expands each token from ${fmtInt(hidden)}${width}, ${act} is applied to every value, and a second projects it back to ${fmtInt(hidden)}.`;
  return m ? `This layer is dense: every token uses the whole block instead of being routed to experts. ${base}` : base;
}

const listed = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}` : String(xs[0]));

/** The vision tower's path as the figure's box writes it, such as "patch 16 → 27 blocks → merge 2×2". */
export const visionPath = (v) => `patch ${v.patch ?? "?"} → ${v.depth ?? "?"} blocks${v.merge ? ` → merge ${v.merge}×${v.merge}` : ""}`;

/** The vision tower's output is written over the image placeholder tokens' embeddings: masked_scatter in Qwen4MoeModel, Qwen3VLModel and Qwen2_5_VLModel.forward. */
function visionExplain(arch) {
  const v = arch.vision;
  const u = (x) => x ?? "?";
  const merge = v.merge ? ` and merges each ${v.merge}×${v.merge} group of patches into one ${v.out ? `${fmtInt(v.out)}-wide ` : ""}vector` : "";
  const deep = v.deepstack.length
    ? ` Features after vision blocks ${listed(v.deepstack)} are also added to the image tokens' hidden states after decoder layers ${listed(v.deepstack.map((_, i) => i))}.`
    : "";
  return `A vision encoder, run only when the input has images. It cuts each image into ${u(v.patch)}×${u(v.patch)}-pixel patches, runs them through ${u(v.depth)} blocks${merge}. `
    + `Its output vectors take the place of the embeddings of the image placeholder tokens, before layer 0, so the decoder reads them like any other token.${deep}`;
}

/** The hyper-connection mechanism, when the checkpoint's only final norm is the norm inside its read-out (hyper_connection_mixer.hc_norm). */
export const readOut = (arch) =>
  (arch.globals.final_norm.some((g) => /hyper_connection_mixer\./.test(g.pattern)) ? arch.mechanisms.find((m) => m.id === "hyper_connections") ?? null : null);

/** The gate of Qwen4MoeTextGatedResidual.forward, written for k streams: a low-rank map of the normed streams, SiLU, then a sigmoid per channel. */
const grGate = (k) => `sigmoid(up(SiLU(down(x) / ${k})))`;

/** Qwen4MoeTextGatedResidual.forward with use_combine=False: hc_norm per stream, a low-rank sigmoid gate per channel, the mean of the streams. */
function readOutExplain(arch) {
  const { short, facts } = readOut(arch);
  const hidden = fmtInt(arch.dims.hidden);
  const k = facts.branches ?? "?";
  return `There is no separate final norm (no model.norm). The decoder ends in the ${short} read-out, hyper_connection_mixer: its hc_norm, the only norm before the output layer, `
    + `RMS-normalises each of the ${k} streams of ${hidden} values. A gate, ${grGate(k)} with rank ${facts.bottleneckRank ?? "?"}, then scales every channel, and the streams are averaged into the one `
    + `${hidden}-wide vector the output layer reads. The tensors below are its hc_norm and the gate's input_mix_weight_down and input_mix_weight_up.`;
}

/** The gated residual (Qwen4), whose input mix stands where a plain model has its norms. */
const gatedResidual = (arch) => arch.mechanisms.find((m) => m.id === "hyper_connections" && m.short === "GR") ?? null;

/** Qwen4MoeTextGatedResidual.forward before a sub-block: hc_norm is the norm, inside the mix that feeds the sub-block and scales the add after it. */
function grNormExplain(arch, { facts }, module, into) {
  const hidden = fmtInt(arch.dims.hidden);
  const k = facts.branches ?? "?";
  return `The norm before ${into} is hc_norm, inside the gated residual's input mix (${module}): it RMS-normalises each of the ${k} streams of ${hidden} values. `
    + `A gate, ${grGate(k)} with rank ${facts.bottleneckRank ?? "?"}, then scales every channel, and the gated streams are averaged into the ${hidden}-wide input of ${into}. `
    + `The same module's block_inject gives each stream a scale, 2·sigmoid(block_inject(x) / ${k}), for the add after ${into}.`;
}

/**
 * The multi-stream MTP layout (Qwen4): transformers drops mtp.* on load, so this follows vLLM's Qwen4ExpMTP (vllm/models/qwen4_exp/nvidia/mtp.py).
 * forward (348-368) RMS-normalises the main model's pre-read-out streams as one vector (pre_fc_norm_hidden is hidden × streams wide), applies
 * fc_hidden to each stream, and passes fc_embedding(pre_fc_norm_embedding(next embedding)) as the pending block output, which the layer's
 * first mix adds to every stream at weight 1 (nvidia/hyperconnection.py combine_and_mix). It runs layers[spec_step_idx % num_mtp_layers]
 * (370, 385), then its own hyper_connection_mixer, and keeps that pass's streams for the next draft step. With no embed_tokens or LM head
 * tensors of its own, eagle/utils.py _should_share gives it the main model's.
 */
function streamMtpExplain(arch) {
  const g = arch.globals.mtp;
  const has = (re) => g.some((t) => re.test(t.pattern));
  const normWidth = g.find((t) => /(^|\.)mtp\.pre_fc_norm_hidden\.weight$/.test(t.pattern))?.shapes[0].shape[0];
  if (!normWidth || !has(/(^|\.)mtp\.fc_hidden\.weight$/) || !has(/(^|\.)mtp\.fc_embedding\.weight$/) || has(/(^|\.)mtp\.(embed_tokens|shared_head|lm_head)\./)) return null;
  const h = arch.dims.hidden;
  const streams = h && normWidth % h === 0 ? normWidth / h : "?";
  const layers = g.filter((t) => /(^|\.)mtp\.layers\.N\.self_attn\.o_proj\.weight$/.test(t.pattern)).flatMap((t) => t.shapes).reduce((n, sh) => n + sh.count, 0) || "?";
  const attn = has(/mtp\.layers\.N\.self_attn\.indexer\./) ? "QSA attention" : "attention";
  const ffn = has(/mtp\.layers\.N\.mlp\.experts\./) ? "an MoE feed-forward" : "a feed-forward";
  const gr = has(/mtp\.layers\.N\.(attn|mlp)_hyper_connection\./) ? ", with gated residuals" : "";
  const readOut = has(/(^|\.)mtp\.hyper_connection_mixer\./) ? " and reads the streams out with its own hyper_connection_mixer" : "";
  return "Multi-token prediction, for speculative decoding only: transformers drops these tensors when it loads the model, and vLLM's Qwen4ExpMTP runs them. "
    + `It takes the ${streams} streams the last layer leaves before the read-out, RMS-normalises all ${fmtInt(normWidth)} values together (pre_fc_norm_hidden), and applies one fc_hidden to each stream. `
    + "It adds the next token's embedding, after pre_fc_norm_embedding and fc_embedding, to every stream. "
    + `Then it runs ${layers} layer${layers === 1 ? "" : "s"} of its own (${attn} and ${ffn}${gr})${readOut}; the main model's LM head turns the result into a draft of the token after next. `
    + "It has no embedding or LM head of its own. One pass drafts one token; for more, vLLM runs "
    + `${layers === 1 ? "the same layer" : "its next layer"} again on the streams the pass left. It is not on the main forward path.`;
}

const normExplain = (arch, where) =>
  `${normKind(arch)} rescales each token's ${fmtInt(arch.dims.hidden)}-dimensional vector to a stable magnitude ${where}, with one learned weight per hidden unit.`;

export const PARTS = {
  mtp: {
    label: () => "MTP head", scope: "global", side: true, bucket: "mtp",
    match: /(^|\.)mtp/, configKeys: /mtp|nextn|speculative/,
    explain: (arch) => streamMtpExplain(arch)
      ?? "Multi-token prediction: an extra prediction head with its own transformer layer. It is used for speculative decoding to draft several tokens ahead, and it is not on the main forward path.",
  },
  vision: {
    label: () => "Vision tower", scope: "global", side: true, bucket: "vision",
    match: /(^|\.)(visual|vision_tower|vision_model)\./, configKeys: /vision|image|patch|visual|video/,
    explain: visionExplain,
  },
  // The n-gram embedding's matrices, gate norms and conv, in the layer that holds it. Placed before `attn` so ple.conv1d does not fall into attention.
  // Its tables are global and stay in the embedding bucket, where the `embed` part matches them first.
  ngram: {
    label: () => "N-gram embedding", scope: "layer", bucket: "core",
    match: /(^|\.)ple\./, configKeys: /ple|ngram/,
    explain: (arch) => arch.mechanisms.find((m) => m.id === "ngram_embedding")?.explain
      ?? "An n-gram embedding module: hashed lookup tables keyed on short token sequences, added to the residual stream.",
  },
  // Qwen4's gated residual files its input mix here: attn_hyper_connection before attention, mlp_hyper_connection before the feed-forward block.
  norm1: {
    label: (arch) => (arch.block.stations.includes("norm2") ? `${normKind(arch)} 1` : normKind(arch)), scope: "layer", bucket: "core",
    match: /(input_layernorm|attn_norm|attention_norm|\bln_1|\.norm1|pre_attention_layernorm|(^|\.)attn_hyper_connection\.)/,
    configKeys: /norm_eps|rms_norm|layer_norm|norm_type|^hidden_size$|^hc_(count|lowrank)$/,
    explain: (arch) => (gatedResidual(arch) ? grNormExplain(arch, gatedResidual(arch), "attn_hyper_connection", "attention")
      : normExplain(arch, arch.block.stations.includes("norm2") ? "before attention" : "before attention and the feed-forward block, which both read its output")),
  },
  norm2: {
    label: (arch) => `${normKind(arch)} 2`, scope: "layer", bucket: "core",
    match: /(post_attention_layernorm|pre_feedforward_layernorm|post_feedforward_layernorm|ffn_norm|mlp_norm|\bln_2|\.norm2|pre_mlp_layernorm|(^|\.)mlp_hyper_connection\.)/,
    configKeys: /norm_eps|rms_norm|layer_norm|norm_type|^hidden_size$|^hc_(count|lowrank)$/,
    explain: (arch) => (gatedResidual(arch) ? grNormExplain(arch, gatedResidual(arch), "mlp_hyper_connection", "the feed-forward block") : normExplain(arch, "before the feed-forward block")),
  },
  attn: {
    label: () => "Attention", scope: "layer", bucket: "core",
    match: /(self_attn|linear_attn|attention|\.attn\.|mixer|conv1d|(^|[._])(q|k|v|o|qkv)_proj|in_proj|out_proj|A_log|dt_bias|kv_a_|kv_b_|q_a_|q_b_)/,
    // The n-gram module's keys (heads_per_ngram, ple_conv_kernel_size) name heads and a conv of their own, not attention's.
    configKeys: /^(?!ple_|.*ngram).*(head|attn|attention|rope|rotary|window|kv_lora|q_lora|qk_|layer_types|gqa|linear_|conv|position|sliding|nope|chunk)/,
    explain: attnExplain,
  },
  ffn: {
    label: () => "Feed forward", scope: "layer", bucket: "core",
    match: /(mlp|moe|ffn|feed_forward|expert|router|gate_proj|up_proj|down_proj)/,
    configKeys: /expert|moe|intermediate|hidden_act|router|mlp|shared|topk|top_k|dense|routed|n_group|scoring/,
    explain: ffnExplain,
  },
  embed: {
    label: () => "Token embedding", scope: "global", side: true, bucket: "embedding", // n-gram tables can sit inside layers
    match: /embed(?!_out\.)|(^|\.)(wte|tok_embeddings)\./, configKeys: /vocab|(?<!position_)embed|ngram|tie_word|pad_token/,
    explain: (arch) => {
      const extra = arch.globals.embed.some((g) => /ngram|shard/.test(g.pattern))
        ? " This checkpoint also has n-gram embedding shards: extra lookup tables keyed on short token sequences."
        : "";
      return `A lookup table that turns each of the ${fmtInt(arch.dims.vocab)} token ids into a ${fmtInt(arch.dims.hidden)}-dimensional vector.${extra}`;
    },
  },
  // Qwen4 has no model.norm: its decoder ends in the hyper-connection read-out, whose hc_norm is the only norm before the head; the read-out's gate files here too.
  final_norm: {
    label: (arch) => (readOut(arch) ? `${readOut(arch).short} read-out · ${normKind(arch)}` : `Final ${normKind(arch)}`), scope: "global", bucket: "core",
    match: /(^|\.)(norm|final_layernorm|final_layer_norm|final_norm|ln_f|norm_f)\.(weight|bias)$|(^|\.)hyper_connection_mixer\.\w+\.weight$/,
    configKeys: /norm_eps|rms_norm|layer_norm|norm_type/,
    explain: (arch) => (readOut(arch) ? readOutExplain(arch) : `The last ${normKind(arch)} before the output projection, so the logits are computed from a normalized hidden vector.`),
  },
  head: {
    label: () => "Linear output layer", scope: "global", bucket: "embedding",
    match: /(^|\.)(lm_head|embed_out|output|score)\.(weight|bias)/, configKeys: /(?<!ngram_)vocab|tie_word|(?<!router_)logit|lm_head/,
    explain: (arch) => {
      const why = arch.globals.head.length > 0
        ? " The config ties it to the embedding table, so the stored copy is not counted again."
        : totalParams(arch) > 0
          ? " This checkpoint has no separate output matrix, so the head reuses the embedding table (tied weights)."
          : " The config ties it to the embedding table.";
      return `Projects each ${fmtInt(arch.dims.hidden)}-dimensional hidden vector to ${fmtInt(arch.dims.vocab)} logits, one per vocabulary token.${arch.tiedEmbeddings ? why : ""}`;
    },
  },
  other: {
    label: () => "Other tensors", scope: "global", bucket: "core",
    match: /./, configKeys: /^$/,
    explain: (arch) => `Tensors that match no known block name, such as per-layer scalars or extra router state. There are ${arch.globals.other.length} global groups here; see each layer for the rest.`,
  },
};

export const PART_IDS = Object.keys(PARTS);

const STORED_ONLY = ["mtp", "vision", "ngram", "other"];

/**
 * The parts the figure draws for this model, in PARTS order: the stations of its layer block, the global parts, and the MTP head,
 * vision tower, n-gram embedding and unmatched tensors only when it has them.
 */
export function drawnParts(arch) {
  const stored = (id) => arch.globals[id]?.length > 0 || arch.layers.some((l) => l.tensors[id]?.length);
  return PART_IDS.filter((id) => (STORED_ONLY.includes(id) ? stored(id) : PARTS[id].scope === "layer" ? arch.block.stations.includes(id) : true));
}
const idsOf = (scope) => PART_IDS.filter((id) => PARTS[id].scope === scope);
export const LAYER_PARTS = [...idsOf("layer"), "other"]; // unmatched tensors inside a layer land in "other"
export const GLOBAL_PARTS = idsOf("global");

/**
 * The decoder-layer indices [from, to) that hold MTP modules. DeepSeek-V3 and GLM-4.5 store num_nextn_predict_layers of them
 * right after the main layers, each with its own embedding and head copies: the rule vLLM's get_spec_layer_idx_from_weight_name applies.
 */
function mtpLayersOf(cfg) {
  const count = positiveInt(cfg.num_nextn_predict_layers) ? cfg.num_nextn_predict_layers : 0;
  return { from: cfg.num_hidden_layers, to: cfg.num_hidden_layers + count };
}

/** Which part a tensor name belongs to, and its decoder layer index (null for globals). `mtp` is the layer range mtpLayersOf gives. */
export function classify(name, mtp = { from: 0, to: 0 }) {
  const main = Number(name.match(MAIN_LAYER_RE)?.[1] ?? -1);
  if (main >= mtp.from && main < mtp.to) return { part: "mtp", layer: null };
  const side = PART_IDS.find((id) => PARTS[id].side && PARTS[id].match.test(name));
  if (side) return { part: side, layer: null };
  const found = name.match(LAYER_RE);
  const layer = found ? Number(found[1]) : null;
  const scope = layer === null ? "global" : "layer";
  const part = PART_IDS.find((id) => PARTS[id].scope === scope && !PARTS[id].side && PARTS[id].match.test(name));
  return { part: part ?? "other", layer };
}

// ---------- tensors ----------

/** layers.3.mlp.experts.7.w -> layers.N.mlp.experts.N.w; leaves conv1d/fc1 alone. */
export const collapse = (name) => name.replace(/(?<=[._])\d+(?=\.)/g, "N");

const prod = (shape) => shape.reduce((a, b) => a * b, 1);

// ---------- dtypes and quantization ----------

const DTYPE_BITS = {
  BOOL: 8, U8: 8, I8: 8, F8_E4M3: 8, F8_E5M2: 8, F8_E8M0: 8,
  I16: 16, U16: 16, F16: 16, BF16: 16, I32: 32, U32: 32, F32: 32, I64: 64, U64: 64, F64: 64,
};
const bitsOf = (dtype) => DTYPE_BITS[dtype] ?? 16;
/** Bytes per parameter for config-only estimates (bf16). */
export const DEFAULT_BYTES = 2;
// Scales, zero points, group indices and bitsandbytes quant state: read with the weights, but not parameters.
const QUANT_META_RE = /(^|[._])(qzeros|scales|g_idx|zero_point|weight_scale(_inv|_2)?|input_scale|weight_shape|(nested_)?absmax|(nested_)?quant_map|SCB)$|\.quant_state\./;

/** The checkpoint's quantization, from quantization_config at the top level or in text_config. */
export function quantOf(rawConfig) {
  const q = rawConfig.quantization_config ?? rawConfig.text_config?.quantization_config;
  if (!q) return null;
  const method = String(q.quant_method ?? "unknown");
  const groupBits = Object.values(q.config_groups ?? {}).map((g) => g?.weights?.num_bits).find(Number.isInteger);
  const fallback = q.load_in_8bit || /fp8/i.test(method) ? 8 : 4; // MXFP4, NVFP4 and bitsandbytes 4-bit
  return { method, bits: q.bits ?? groupBits ?? fallback };
}

/**
 * Stored bytes, and parameters counted as unpacked values: packed integer tensors hold several per element. Without quantization, a 64-bit
 * integer tensor is a buffer, not a parameter (Qwen4's n-gram hash constants are nn.Buffer of torch.long), so it counts no parameters.
 */
function tensorSize(name, { dtype, shape }, quant) {
  const elements = prod(shape);
  const bits = bitsOf(dtype);
  const bytes = (elements * bits) / 8;
  if (!quant) return { params: /^[IU]64$/.test(dtype) ? 0 : elements, bytes, packed: false };
  if (QUANT_META_RE.test(name)) return { params: 0, bytes, packed: false };
  const packed = /^[IU]\d+$/.test(dtype) && bits > quant.bits;
  return { params: packed ? (elements * bits) / quant.bits : elements, bytes, packed };
}

function groupTensors(entries) {
  const groups = new Map();
  for (const [pattern, { dtype, shape }, size] of entries) {
    const group = groups.get(pattern) ?? { pattern, shapes: new Map(), params: 0, bytes: 0, packed: false };
    const key = `${dtype} ${shape.join("x")}`;
    group.shapes.set(key, { shape, dtype, count: (group.shapes.get(key)?.count ?? 0) + 1 });
    group.params += size.params;
    group.bytes += size.bytes;
    group.packed ||= size.packed;
    groups.set(pattern, group);
  }
  return [...groups.keys()].sort().map((pattern) => {
    const group = groups.get(pattern);
    return { ...group, shapes: [...group.shapes.values()].sort((a, b) => b.count - a.count) };
  });
}

const emptyBuckets = (ids) => Object.fromEntries(ids.map((id) => [id, []]));

/** One pass over all tensors: classify, bucket, and count params. A tied head's stored copy counts 0 params. */
function scanTensors(tensors, nLayers, quant, tiedHead, mtp) {
  const layers = Array.from({ length: nLayers }, () => ({ parts: emptyBuckets(LAYER_PARTS), moe: false }));
  const globals = emptyBuckets(GLOBAL_PARTS);
  const byPart = { core: 0, embedding: 0, mtp: 0, vision: 0 };
  let routed = 0;
  for (const [name, tensor] of tensors) {
    const found = classify(name, mtp);
    const inLayer = found.layer !== null && found.layer < nLayers;
    const part = inLayer || found.layer === null ? found.part : "other";
    const stored = tensorSize(name, tensor, quant);
    const size = tiedHead && part === "head" ? { ...stored, params: 0 } : stored;
    byPart[PARTS[part].bucket] += size.params;
    if (PARTS[part].bucket === "core" && isRouted(name)) routed += size.params;
    if (inLayer) {
      layers[found.layer].parts[part].push([collapse(name.replace(LAYER_PREFIX_RE, "")), tensor, size]);
      layers[found.layer].moe ||= MOE_EVIDENCE.test(name) || isRouted(name);
    } else {
      globals[part].push([collapse(name), tensor, size]);
    }
  }
  return { layers, globals, byPart, routed };
}

const mapValues = (obj, fn) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, fn(v)]));

export const totalParams = (arch) => Object.values(arch.params.byPart).reduce((a, b) => a + b, 0);

// ---------- config ----------

const firstInt = (cfg, keys) => keys.map((k) => cfg[k]).find(Number.isInteger) ?? null;

function dimsOf(cfg) {
  const heads = cfg.num_attention_heads;
  // MLA q/k heads are nope + rope wide; newer transformers write head_dim = qk_rope_head_dim into these configs.
  const mla = cfg.kv_lora_rank && Number.isInteger(cfg.qk_nope_head_dim) && Number.isInteger(cfg.qk_rope_head_dim);
  const headDim = mla ? cfg.qk_nope_head_dim + cfg.qk_rope_head_dim : cfg.head_dim || Math.floor(cfg.hidden_size / heads);
  return {
    vocab: cfg.vocab_size, hidden: cfg.hidden_size, layers: cfg.num_hidden_layers, heads,
    kvHeads: cfg.num_key_value_heads || heads,
    headDim, vHeadDim: cfg.v_head_dim || headDim, kvLatent: cfg.kv_lora_rank || null,
    context: cfg.max_position_embeddings ?? null,
    ffnDim: cfg.intermediate_size ?? null,
    act: String(cfg.hidden_act ?? "silu"),
  };
}

function layerTypesOf(cfg, n) {
  if (Array.isArray(cfg.layer_types)) return Array.from({ length: n }, (_, i) => String(cfg.layer_types[i] ?? "full_attention"));
  if (Array.isArray(cfg.gqa_layers)) {
    const full = new Set(cfg.gqa_layers); // Solar Open2: the other layers are linear attention
    return Array.from({ length: n }, (_, i) => (full.has(i) ? "full_attention" : "linear_attention"));
  }
  if (Array.isArray(cfg.linear_attn_config?.kda_layers)) {
    const linear = new Set(cfg.linear_attn_config.kda_layers.map((l) => l - 1)); // Kimi-Linear: numbered from 1, the other layers full
    return Array.from({ length: n }, (_, i) => (linear.has(i) ? "linear_attention" : "full_attention"));
  }
  if (positiveInt(cfg.full_attention_interval)) { // Qwen3-Next: every n-th layer, counting from 1, the rest linear
    return Array.from({ length: n }, (_, i) => ((i + 1) % cfg.full_attention_interval === 0 ? "full_attention" : "linear_attention"));
  }
  const isFull = globalLayerRule(cfg);
  return Array.from({ length: n }, (_, i) => (isFull(i) ? "full_attention" : "sliding_attention"));
}

const positiveInt = (v) => Number.isInteger(v) && v > 0;
// How transformers applies sliding_window when a config has no layer_types. These pass it to every layer's attention:
const SLIDING_EVERY_LAYER = new Set(["mistral", "mixtral", "starcoder2", "phi3"]);
// These make every period-th layer full, the period read from sliding_window_pattern (Gemma 2 ignores the key):
const SLIDING_PERIOD = { gemma2: 2, gemma3_text: 6, cohere2: 4 };

/** Configs that encode the sliding/global mix as a rule instead of a layer_types list. */
function globalLayerRule(cfg) {
  if (positiveInt(cfg.global_attention_every_n_layers)) { // Ergo: every n-th layer, counting from 1
    return (i) => (i + 1) % cfg.global_attention_every_n_layers === 0;
  }
  const interleaved = cfg.use_sliding_window && cfg.sliding_window_pattern === "interleave";
  if (interleaved && positiveInt(cfg.sliding_window_period)) { // Motif: layers at multiples of the period
    return (i) => i % cfg.sliding_window_period === 0;
  }
  // A window at least as long as the context never slides (Phi-3.5 sets 262144 over 131072 positions).
  const slides = positiveInt(cfg.sliding_window) && cfg.sliding_window < (cfg.max_position_embeddings ?? Infinity);
  if (!slides) return () => true;
  if (Object.hasOwn(SLIDING_PERIOD, cfg.model_type)) {
    const keyed = cfg.model_type !== "gemma2" && positiveInt(cfg.sliding_window_pattern);
    const period = keyed ? cfg.sliding_window_pattern : SLIDING_PERIOD[cfg.model_type];
    return (i) => (i + 1) % period === 0;
  }
  return SLIDING_EVERY_LAYER.has(cfg.model_type) ? () => false : () => true;
}

/**
 * The expert counts, the router's rule for a family whose code was read (routers.js), and whether the checkpoint gates its shared
 * expert: Qwen2-MoE, Qwen3-Next and Qwen4 scale it by sigmoid(shared_expert_gate(x)); DeepSeek-V3 adds it as it is.
 */
function moeOf(cfg, tensors) {
  const experts = firstInt(cfg, EXPERT_COUNT_KEYS);
  const topK = firstInt(cfg, EXPERT_TOPK_KEYS);
  if (!experts || !topK) return null;
  const shared = firstInt(cfg, ["n_shared_experts", "num_shared_experts"]) ?? (cfg.shared_expert_intermediate_size ? 1 : 0);
  const sharedGate = shared > 0 && [...tensors.keys()].some((name) => /(^|\.)shared_expert_gate\.weight$/.test(name));
  return { experts, topK, shared, expertDim: cfg.moe_intermediate_size ?? null, router: routerOf(cfg, experts, topK), sharedGate };
}

/**
 * The vision tower's path, from vision_config, with the tensors where it is silent: the patch size, the block count, the patch merge
 * (spatial_merge_size, Qwen's merger), the width of its output and the vision blocks deepstack also feeds into the decoder. Null with no tower.
 */
function visionOf(source) {
  const vc = source.rawConfig.vision_config ?? {};
  const names = [...source.tensors.keys()].filter((name) => PARTS.vision.match.test(name));
  if (!names.length && !source.rawConfig.vision_config) return null;
  const blocks = new Set(names.map((name) => name.match(/(?:blocks|layers)\.(\d+)\./)?.[1]).filter(Boolean));
  const patchEmbed = names.find((name) => /patch_embed(ding)?\.(proj\.)?weight$/.test(name));
  const deepstack = Array.isArray(vc.deepstack_visual_indexes) ? vc.deepstack_visual_indexes : [];
  return {
    patch: firstInt(vc, ["patch_size", "spatial_patch_size"]) ?? (patchEmbed ? source.tensors.get(patchEmbed).shape.at(-1) : null),
    depth: firstInt(vc, ["depth", "num_hidden_layers"]) ?? (blocks.size || null),
    merge: firstInt(vc, ["spatial_merge_size"]),
    out: firstInt(vc, ["out_hidden_size"]),
    deepstack,
  };
}

function denseFirstOf(cfg) {
  if (Array.isArray(cfg.mlp_layer_types)) return cfg.mlp_layer_types.filter((t) => t === "dense").length;
  if (Array.isArray(cfg.mlp_only_layers)) return cfg.mlp_only_layers.length;
  return firstInt(cfg, ["first_k_dense_replace", "n_dense_first_layers"]) ?? 0;
}

const attnKindOf = (cfg, { heads, kvHeads }) =>
  cfg.kv_lora_rank ? "MLA" : kvHeads === heads ? "MHA" : kvHeads === 1 ? "MQA" : "GQA";

function posOf(cfg) {
  if (cfg.use_rope === false) return "NoPE";
  return /"partial_rotary_factor":\s*0\./.test(JSON.stringify(cfg)) ? "Partial RoPE" : "RoPE";
}

/** Smallest p so that types is types[:p] repeated. */
export function period(types) {
  const n = types.length;
  for (let p = 1; p <= n; p++) {
    if (n % p === 0 && types.every((t, i) => t === types[i % p])) return p;
  }
  return 0;
}

const gcd = (a, b) => (b ? gcd(b, a % b) : a);

function patternOf(types) {
  const kinds = [...new Set(types)];
  if (kinds.length < 2) return null;
  const counts = kinds.map((k) => types.filter((t) => t === k).length);
  const g = counts.reduce(gcd);
  const p = period(types);
  return { cycle: types.slice(0, p), repeat: types.length / p, ratio: counts.map((c) => c / g).sort((a, b) => b - a).join(":") };
}

// ---------- how a layer joins the residual stream ----------

/**
 * @typedef {"norm1" | "attn" | "add1" | "norm2" | "ffn" | "add2"} StationId
 * @typedef {Object} Block  How a decoder layer joins attention and the feed-forward block to the residual stream.
 * @property {"sequential" | "parallel"} kind  the layout the stack and the thumbnail draw
 * @property {StationId[]} stations  the layer's waypoints in the order a token crosses them
 * @property {Partial<Record<"add1" | "add2", StationId>>} skips  each residual add, and the station its skip branches off below
 */
export const BLOCKS = {
  /** x += attn(norm1(x)), then x += ffn(norm2(x)). */
  sequential: { kind: "sequential", stations: ["norm1", "attn", "add1", "norm2", "ffn", "add2"], skips: { add1: "norm1", add2: "norm2" } },
  /** x += attn(norm1(x)) + ffn(norm1(x)): one norm feeds both. */
  parallel: { kind: "parallel", stations: ["norm1", "attn", "ffn", "add2"], skips: { add2: "norm1" } },
  /** x += attn(norm1(x)) + ffn(norm2(x)): a norm for each. */
  parallelNorms: { kind: "parallel", stations: ["norm1", "attn", "norm2", "ffn", "add2"], skips: { add2: "norm1" } },
};

/**
 * The model types whose decoder layer runs attention and the feed-forward block side by side on the same input, as transformers
 * builds them, with the norms per layer the config implies (0 when the config makes the layer sequential).
 */
const PARALLEL_NORMS = {
  phi: () => 1, // PhiDecoderLayer: input_layernorm only
  cohere: () => 1, cohere2: () => 1, cohere2_moe: () => 1, cohere_compass_text: () => 1, // CohereDecoderLayer and its copies
  stablelm: (c) => (c.use_parallel_residual === true ? 1 : 0), // StableLmDecoderLayer: no post_attention_layernorm when parallel
  gpt_neox: (c) => (c.use_parallel_residual === false ? 0 : 2), // GPTNeoXLayer: post_attention_layernorm feeds the MLP
  // FalconDecoderLayer: ln_attn and ln_mlp in the new architecture, unless num_ln_in_parallel_attn is 1; else input_layernorm only
  falcon: (c) => (c.new_decoder_architecture === true ? (c.num_ln_in_parallel_attn === 1 ? 1 : 2) : c.parallel_attn === false ? 0 : 1),
};

/** The block of every layer: the config says whether it is parallel, and the first layer's norm tensors say how many norms it has. */
function blockOf(cfg, parts) {
  const configured = PARALLEL_NORMS[cfg.model_type]?.(cfg) ?? 0;
  if (!configured) return BLOCKS.sequential;
  const norms = parts.norm2.length ? 2 : parts.norm1.length ? 1 : configured;
  return norms === 2 ? BLOCKS.parallelNorms : BLOCKS.parallel;
}

/** The sub-block outputs a residual add puts on the stream: the attention and feed-forward stations since the add before it. */
export function addInputs(block, add) {
  const at = block.stations.indexOf(add);
  const from = block.stations.slice(0, at).findLastIndex((s) => s.startsWith("add")) + 1;
  return block.stations.slice(from, at).filter((s) => s === "attn" || s === "ffn");
}

const HYPER_RE = /hyper_connection|(^|\.)hc_|mhc/;

/**
 * Whether a layer's feed-forward block multiplies a gate in (SwiGLU, GeGLU), from its weight matrices: the routed experts in an
 * MoE layer, the dense block otherwise. A plain MLP has two matrices of one size (fc1 and fc2, c_fc and c_proj); a gated block has
 * a third, or a fused gate-and-up matrix twice the size of the down matrix. With no weight tensors the block is assumed gated.
 */
export function gatedFfn(layer) {
  const block = (g) => (layer.mlpType === "moe" ? isRouted(g.pattern) : !HYPER_RE.test(g.pattern));
  const mats = layer.tensors.ffn.filter((g) => block(g) && g.params > 0 && g.shapes[0].shape.length >= 2 && !/bias$/.test(g.pattern));
  return !(mats.length === 2 && mats[0].params === mats[1].params);
}

/** What the figure calls a layer's feed-forward activation: SwiGLU, gated <act>, or the plain activation of an ungated MLP. */
export function ffnAct(arch, layer) {
  const { act } = arch.dims;
  if (!gatedFfn(layer)) return act;
  return act === "silu" ? "SwiGLU" : `gated ${act}`;
}

/** norm kind from tensor evidence: a norm bias means LayerNorm. */
export function normKind(arch) {
  const withBias = (g) => g.pattern.endsWith(".bias");
  const first = arch.layers[0]?.tensors;
  return first && [...first.norm1, ...first.norm2].some(withBias) ? "LayerNorm" : "RMSNorm";
}

export function buildArch(source) {
  const cfg = source.config;
  const dims = dimsOf(cfg);
  const types = layerTypesOf(cfg, dims.layers);
  const quant = quantOf(source.rawConfig);
  // Only an explicit true: many configs omit the key. Qwen2.5 AWQ ships an lm_head copy despite tying.
  const tieFlag = cfg.tie_word_embeddings === true;
  const mtp = mtpLayersOf(cfg);
  const tiedHead = tieFlag && [...source.tensors.keys()].some((name) => classify(name, mtp).part === "embed");
  const scan = scanTensors(source.tensors, dims.layers, quant, tiedHead, mtp);
  const moe = moeOf(cfg, source.tensors);
  const hasTensors = source.tensors.size > 0;
  const denseFirst = denseFirstOf(cfg);
  const isMoe = (i) => Boolean(hasTensors ? scan.layers[i].moe : moe && i >= denseFirst);
  const experts = firstInt(cfg, EXPERT_COUNT_KEYS);
  const topK = firstInt(cfg, EXPERT_TOPK_KEYS);
  const active = experts && topK ? scan.byPart.core - scan.routed + Math.floor((scan.routed * topK) / experts) : scan.byPart.core;
  const adapter = source.baseOf?.adapterRepo ?? source.repo;
  const arch = {
    repo: source.repo,
    title: adapter.split("/").pop(),
    dims,
    attn: attnKindOf(cfg, dims),
    pos: posOf(cfg),
    moe,
    vision: visionOf(source),
    quant,
    tiedEmbeddings: tieFlag || (scan.globals.head.length === 0 && scan.byPart.embedding > 0),
    slidingWindow: cfg.use_sliding_window === false ? null : cfg.sliding_window ?? cfg.local_attention_window ?? null,
    loops: cfg.num_loops || 1,
    params: { byPart: scan.byPart, activeCore: active },
    block: blockOf(cfg, scan.layers[0].parts),
    layers: types.map((attnType, index) => ({
      index, attnType, mlpType: isMoe(index) ? "moe" : "dense",
      tensors: mapValues(scan.layers[index].parts, groupTensors),
    })),
    globals: mapValues(scan.globals, groupTensors),
    pattern: patternOf(types),
  };
  return { ...arch, mechanisms: detectMechanisms(source, arch) };
}

// ---------- config display ----------

/** Long lists and dicts shortened, like inspect_arch's summarize. */
export function summarize(value) {
  if (Array.isArray(value) && value.length > LONG_LIST) {
    const counts = new Map();
    value.forEach((v) => counts.set(String(v), (counts.get(String(v)) ?? 0) + 1));
    const kinds = [...counts].map(([k, n]) => `${k}×${n}`).join(", ");
    return `${value.length} items (${kinds}); first 4: ${JSON.stringify(value.slice(0, 4))}`;
  }
  if (value !== null && typeof value === "object") {
    const text = JSON.stringify(value);
    return text.length < LONG_DICT ? text : `${text.slice(0, LONG_DICT)}…`;
  }
  return String(value);
}

/** [key, summarized value] for config keys the part cares about. Vision keys live outside text_config. */
export function configEntries(source, partId) {
  const { text_config: _unused, ...top } = source.rawConfig;
  const merged = { ...top, ...source.config };
  return Object.entries(merged)
    .filter(([key]) => PARTS[partId].configKeys.test(key))
    .map(([key, value]) => [key, summarize(value)]);
}
