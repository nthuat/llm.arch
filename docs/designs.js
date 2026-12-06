// Pure: which layers draw the same diagram, what sets each group apart, and what changes between two layers.
// Two layers share a design when they have the same attention and feed-forward type and the same
// drawn mechanisms (the ones that have an effect on the diagram) in force.
import { LOOKS } from "./looks.js";
import { ATTN_TYPE, kindName } from "./names.js";

/** @typedef {{ key: string, attnType: string, mlpType: string, mechanisms: string[], layers: number[], label: string, traits: string[] }} Design */

const RECURRENT = ["gated_deltanet", "kimi_delta_attention"];
const KNOWN = new Set([...RECURRENT, "qk_norm", "partial_rope", "sparse_attention"]);

/** The mechanisms that redraw this layer: tied to certain layers, and with an effect on the diagram. */
const drawnAt = (arch, i) => arch.mechanisms.filter((m) => m.layers?.includes(i) && LOOKS[m.id] && !LOOKS[m.id].global);

/** One value per question a reader asks of a layer. Equal profiles draw the same diagram. */
function profileOf(arch, i) {
  const layer = arch.layers[i];
  const ids = drawnAt(arch, i).map((m) => m.id);
  const recurrent = layer.attnType === "linear_attention" || ids.some((id) => RECURRENT.includes(id));
  let rope = "rope";
  if (recurrent || arch.pos === "NoPE") rope = "none";
  else if (ids.includes("partial_rope")) rope = "partial";
  return {
    recurrent, rope, kind: layer.attnType, mlp: layer.mlpType === "moe" ? "moe" : "dense",
    qkNorm: ids.includes("qk_norm"), sparse: ids.includes("sparse_attention"),
    extra: ids.filter((id) => !KNOWN.has(id)),
  };
}

/** "Attention output gate" reads as "attention output gate" mid-sentence; a long name gives way to its short form. */
function shortOf(arch, id) {
  const m = arch.mechanisms.find((x) => x.id === id);
  if (!m) return id;
  if (m.name.length > 22) return m.short;
  const plain = m.name.replace(/^Attention /, "");
  return /^[A-Z][a-z]/.test(plain) ? plain[0].toLowerCase() + plain.slice(1) : plain;
}
const KIND_PHRASE = { sliding_attention: "sliding-window attention", chunked_attention: "chunked attention", full_attention: "full attention" };

/**
 * What each question says about a layer. `trait` is how a design card names it (null: nothing to say),
 * `change` how a layer that arrives with it is described.
 */
const QUESTIONS = [
  { of: (p) => p.recurrent, trait: (v) => v && "recurrent state, no KV cache", change: (v) => (v ? "recurrent state instead of a KV cache" : "a KV cache instead of a recurrent state") },
  { of: (p) => p.kind, trait: (v, p) => !p.recurrent && ATTN_TYPE[v]?.toLowerCase(), change: (v, p, from) => !p.recurrent && !from.recurrent && KIND_PHRASE[v] && `${KIND_PHRASE[v]} instead of ${KIND_PHRASE[from.kind] ?? "another kind"}` },
  { of: (p) => p.sparse, trait: (v) => v && "sparse attention", change: (v) => (v ? "sparse mask" : "no sparse mask") },
  { of: (p) => p.qkNorm, trait: (v) => v && "QK-Norm", change: (v) => (v ? "QK-Norm" : "no QK-Norm") },
  { of: (p) => p.rope, trait: (v) => ({ none: "no RoPE", partial: "partial RoPE", rope: "RoPE" })[v], change: (v) => ({ none: "no RoPE", partial: "partial RoPE", rope: "full RoPE" })[v] },
  { of: (p) => p.mlp, trait: (v) => (v === "moe" ? "MoE feed-forward" : "dense feed-forward"), change: (v) => (v === "moe" ? "MoE feed-forward instead of dense" : "dense feed-forward instead of MoE") },
];

function attentionName(arch, layer) {
  const covered = kindName(arch, layer.attnType);
  if (covered) return covered;
  if (layer.attnType === "full_attention") return arch.attn === "MLA" ? "MLA" : "Full attention";
  return ATTN_TYPE[layer.attnType] ?? layer.attnType.replace(/_/g, " ");
}

const cache = new WeakMap();
/** A design's label joins its attention and feed-forward names the way the block joins them: one after the other, or summed side by side. */
export const LABEL_JOIN = { sequential: "→", parallel: "+" };

/** @returns {Design[]} one per set of layers that draw the same diagram, ordered by first layer */
export function designsOf(arch) {
  if (cache.has(arch)) return cache.get(arch);
  const groups = new Map();
  arch.layers.forEach((layer, i) => {
    const ids = drawnAt(arch, i).map((m) => m.id);
    const key = [layer.attnType, layer.mlpType, ...ids].join("|");
    if (!groups.has(key)) groups.set(key, { key, attnType: layer.attnType, mlpType: layer.mlpType, mechanisms: ids, layers: [], profile: profileOf(arch, i) });
    groups.get(key).layers.push(i);
  });
  const all = [...groups.values()];
  const designs = all.map(({ profile, ...d }) => {
    const first = arch.layers[d.layers[0]];
    const varies = (q) => new Set(all.map((g) => q.of(g.profile))).size > 1;
    const traits = QUESTIONS.filter(varies).map((q) => q.trait(q.of(profile), profile)).filter(Boolean);
    const extras = profile.extra.filter((id) => all.some((g) => !g.profile.extra.includes(id))).map((id) => shortOf(arch, id));
    const ffn = first.mlpType === "moe" ? "MoE" : "Dense FFN";
    return { ...d, label: `${attentionName(arch, first)} ${LABEL_JOIN[arch.block.kind]} ${ffn}`, traits: [...traits, ...extras] };
  });
  cache.set(arch, designs);
  return designs;
}

/** @returns {Design} the design that draws `layerIndex` */
export function designOf(arch, layerIndex) {
  return designsOf(arch).find((d) => d.layers.includes(layerIndex));
}

/** What changes on screen when the diagram goes from layer `fromLayer` to layer `toLayer`; empty when they share a design. */
export function changes(arch, fromLayer, toLayer) {
  const a = profileOf(arch, fromLayer);
  const b = profileOf(arch, toLayer);
  const list = QUESTIONS.filter((q) => q.of(a) !== q.of(b)).map((q) => q.change(q.of(b), b, a)).filter(Boolean);
  const gained = b.extra.filter((id) => !a.extra.includes(id)).map((id) => shortOf(arch, id));
  const lost = a.extra.filter((id) => !b.extra.includes(id)).map((id) => `no ${shortOf(arch, id)}`);
  return [...list, ...gained, ...lost];
}

/** "0, 1, 2, …, 38": the first three layers and the last, or all of them when there are few. */
export function layerList(layers) {
  return layers.length <= 5 ? layers.join(", ") : `${layers.slice(0, 3).join(", ")}, …, ${layers.at(-1)}`;
}
