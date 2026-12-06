// Pure: what the figure, the layer ruler and the design cards call things.
import { fmtInt } from "./arch.js";
import { mechanismAt } from "./looks.js";

export const ATTN_TYPE = { sliding_attention: "Sliding window", linear_attention: "Linear attention", chunked_attention: "Chunked attention" };

const ATTN_LONG = { GQA: "Grouped-query attention", MHA: "Multi-head attention", MQA: "Multi-query attention", MLA: "Multi-head latent attention" };

/** The mechanism whose layers include every layer of this attention type, or null. */
function coveringMechanism(arch, type, id) {
  const m = arch.mechanisms.find((x) => x.id === id);
  const indexes = arch.layers.filter((l) => l.attnType === type).map((l) => l.index);
  return m?.layers && indexes.every((i) => m.layers.includes(i)) ? m : null;
}

/** What the layer-pattern ruler calls an attention type: the mechanism that covers all of those layers, else null. */
export function kindName(arch, type) {
  const pick = ["gated_deltanet", "kimi_delta_attention", "sparse_attention"].map((id) => coveringMechanism(arch, type, id)).find(Boolean);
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

/** The attention box's title (`long`) and what a run block or a legend calls it (`short`). */
export function attnNames(arch, type) {
  const hasSliding = arch.layers.some((l) => l.attnType === "sliding_attention");
  if (type === "linear_attention") {
    const m = coveringMechanism(arch, type, "gated_deltanet") ?? coveringMechanism(arch, type, "kimi_delta_attention");
    return m ? { long: m.name, short: m.name.length <= 16 ? m.name : m.short } : { long: "Linear attention", short: "Linear attn" };
  }
  if (type === "sliding_attention") return { long: "Sliding-window attention", short: "Sliding window" };
  if (type === "chunked_attention") return { long: "Chunked attention", short: "Chunked" };
  const sparse = coveringMechanism(arch, type, "sparse_attention");
  if (sparse) return { long: sparse.name.replace(/\s*\(.*\)$/, ""), short: sparse.short };
  return { long: ATTN_LONG[arch.attn] ?? "Attention", short: hasSliding ? "Full attention" : arch.attn };
}

const linearOf = (arch) => coveringMechanism(arch, "linear_attention", "gated_deltanet") ?? coveringMechanism(arch, "linear_attention", "kimi_delta_attention");
/** The attention kinds a hybrid model mixes, linear first as the ruler lists them; null for a model with one kind of attention head. */
const hybridKinds = (arch) => (arch.layers.some((l) => l.attnType === "linear_attention") && arch.layers.some((l) => l.attnType !== "linear_attention") ? kindLegend(arch) : null);
const softmaxHeads = ({ attn, dims: d }) => (attn === "MLA"
  ? `MLA, ${d.heads} heads, KV latent ${d.kvLatent}, q/k head dim ${d.headDim}, v head dim ${d.vHeadDim}`
  : `${attn}, ${d.heads} Q / ${d.kvHeads} KV heads, head dim ${d.headDim}`);

/**
 * The overview's attention row. The config's head counts hold only for the softmax layers, so a hybrid model names each kind with its
 * layer count, and its linear layers with their own heads.
 */
export function attentionSummary(arch) {
  const kinds = hybridKinds(arch);
  if (!kinds) return softmaxHeads(arch);
  const linear = linearOf(arch)?.facts ?? {};
  const u = (x) => x ?? "?";
  const heads = linear.qkHeads ? `${linear.qkHeads} q/k and ${u(linear.vHeads)} v heads of ${u(linear.vHeadDim)}` : linear.heads ? `${linear.heads} heads of ${u(linear.headDim)}` : null;
  return kinds.map((k) => `${k.name} ×${k.count}: ${k.type === "linear_attention" ? heads ?? "heads not known" : softmaxHeads(arch)}`).join("; ");
}

/** The overview's positions row: the scheme, M-RoPE's sections, and where a hybrid model's linear layers have no positions at all. */
export function positionsSummary(arch) {
  const pRope = arch.mechanisms.find((m) => m.id === "partial_rope");
  const mrope = pRope?.facts.mropeSection ? ` (M-RoPE ${pRope.facts.mropeSection})` : "";
  const kinds = hybridKinds(arch);
  const gdn = coveringMechanism(arch, "linear_attention", "gated_deltanet");
  // The Gated DeltaNet code (Qwen4, Qwen3-Next) applies no rotary embedding; the other linear kinds keep the plain row.
  if (!kinds || !gdn || arch.pos === "NoPE") return `${arch.pos}${mrope}`;
  const name = (type) => kinds.find((k) => k.type === type)?.name;
  const softmax = kinds.filter((k) => k.type !== "linear_attention").map((k) => k.name).join(" and ");
  return `${arch.pos}${mrope} in the ${softmax} layers; none in the ${name("linear_attention")} layers`;
}

/** What the figure's header calls the head counts: in a hybrid model they hold only for the softmax kind, so the key names it. */
export function headsKey(arch) {
  const kinds = hybridKinds(arch);
  const softmax = kinds?.filter((k) => k.type !== "linear_attention") ?? [];
  return softmax.length === 1 ? `${attnNames(arch, softmax[0].type).short} HEADS` : "HEADS";
}

/** What a thumbnail writes on its attention box: at most six characters, such as GQA, GDN, QSA or SWA. */
export function attnTag(arch, type) {
  if (type === "linear_attention") return (coveringMechanism(arch, type, "gated_deltanet") ?? coveringMechanism(arch, type, "kimi_delta_attention"))?.short ?? "Linear";
  if (type === "sliding_attention") return "SWA";
  if (type === "chunked_attention") return "Chunk";
  return coveringMechanism(arch, type, "sparse_attention")?.short ?? arch.attn;
}

// QSA's query also reads the unfinished block's tokens, the newest ones, outside its budget of complete blocks.
const sparseGloss = (m) => (!m ? null : m.facts.blockSize > 1 ? "reads top blocks + newest tokens" : "reads only its best tokens");

/** A short plain sentence for the inside of a box, below its sub-label: at most 32 characters, so it fits the box at the sentence size. */
export function glossOf(arch, layerIndex) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const kind = {
    linear_attention: "reads a fixed-size running state",
    sliding_attention: arch.slidingWindow ? `reads only the last ${fmtInt(arch.slidingWindow)} tokens` : "reads only recent tokens",
    chunked_attention: "reads only its own chunk",
  }[layer.attnType];
  const attn = kind
    ?? (mechanismAt(arch, layer.index, "mla") ? "reads a compressed cache" : null)
    ?? sparseGloss(mechanismAt(arch, layer.index, "sparse_attention"))
    ?? "each token reads earlier tokens";
  const ffn = layer.mlpType === "moe" && arch.moe ? `each token gets ${arch.moe.topK} ${arch.moe.topK === 1 ? "expert" : "experts"}` : "works on each token on its own";
  return { embed: "looks up one vector per token", attn, ffn, head: "scores every vocabulary token" };
}
