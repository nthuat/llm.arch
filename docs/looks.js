// Pure: how each detected mechanism shows in the figure. One registry, so a new mechanism is one entry and no branch anywhere else.
import { fmtInt, fmtParams, normKind } from "./arch.js";
import { formatLayers, gdnGate, gdnShare } from "./mechanisms.js";

const n = fmtInt;
/** A count with its thousands separators; a width the checkpoint gives as text, such as "48 or 72", is left as it is. */
const num = (v) => (typeof v === "number" ? n(v) : v);

/**
 * A plain sentence for a panel. In the text, [x] marks a mono number and {x} an amber one (what a single token uses).
 * @typedef {{ key: string, text: string, panel?: "attn" | "resid" }} Fact
 */
/**
 * How one mechanism changes the figure. Every field is optional. A function takes (mechanism, { arch, layer }) and may return null for "nothing to say".
 * - tag:     pill text on the attention box (QK-Norm, pRoPE 64/256, gate σ, window 128, sinks 64).
 * - fact:    one plain sentence, or a list of them, in the attention panel (the residual panel when `panel` says so).
 * - rows:    extra boxes in the full block: { after: "attn" | "ffn", label }.
 * - inset:   the illustration row in a panel: "mask" | "state" | "streams".
 * - streams: the residual path is drawn as this many parallel lines: { n, short, title, read, write }; n is null when the checkpoint does not say.
 * - embed:   text added to the embedding box's sub-label.
 * - input:   a box beside the block that reads the token ids and adds its output to the residual streams where the layer starts:
 *            { part, title, only, sub, gloss }. `part` is the PARTS id the box opens and the station the step view crosses. `only` names
 *            the layers that have it when some do not, since the stack draws one layer for a run of them (null when all do).
 * - global:  the mechanism draws on every layer, whichever layer is selected.
 * @typedef {{ tag?: Function, fact?: Function, rows?: Function, inset?: "mask" | "state" | "streams" | "ngram", streams?: Function, embed?: Function, input?: Function, global?: boolean }} Look
 */

const have = (f, ...keys) => keys.every((k) => f[k] !== undefined && f[k] !== null);

/** `conv`, where the code was read (Gated DeltaNet), is what the causal conv keeps: the last kernel − 1 inputs of each channel. */
const stateFact = (heads, dk, dv, conv = 0) => ({
  key: "STATE", text: `No KV cache. A fixed state of [${n(heads)}] heads × [${n(dk)} × ${n(dv)}] = [${n(heads * dk * dv)}] values${conv ? `, and [${n(conv)}] more in the conv` : ""}, the same at any length.`,
});

// What each hyper-connection variant calls its read step and its write step, as its modeling code names them.
const BRANCH_WORDS = {
  // Qwen4MoeTextGatedResidual.forward: both gates are computed per token from the RMS-normalised streams.
  GR: { title: "Gated residual", read: "mix", write: "inject", facts: (k) => [
    { key: "MIX", text: `Before each sub-block, the [${n(k)}] streams are RMS-normalised, gated per channel from all of them, and averaged.` },
    { key: "INJECT", text: "After it, the output is added to every stream, times a scale from 0 to 2 that the mix computed for this token." },
  ] },
  mHC: { title: "Hyper-connections (mHC)", read: "h_pre", write: "h_post", facts: (k) => [
    { key: "H_PRE", text: `h_pre collapses the [${n(k)}] streams into one input for the sub-block, as a weighted sum.` },
    { key: "H_POST", text: "h_post spreads the output back over the streams, while H_res mixes the old streams among themselves." },
  ] },
};
const BRANCH_FALLBACK = { title: "Hyper-connections", read: "collapse", write: "expand", facts: () => [
  { key: "READ", text: "Before each sub-block, the parallel streams are collapsed into one input." },
  { key: "WRITE", text: "After it, the output is added back to every stream." },
] };
const pick = (o, ...keys) => Object.fromEntries(keys.map((k) => [k, o[k]]));
const wordsOf = (m) => BRANCH_WORDS[m.short] ?? BRANCH_FALLBACK;

/** @type {Record<string, Look>} In display order: the mechanisms that define the attention come first, the small tags after. */
export const LOOKS = {
  sparse_attention: {
    inset: "mask",
    fact: (m) => {
      const f = m.facts;
      if (have(f, "tokenBudget", "budgetBlocks", "blockSize")) return { key: m.short, text: `Each query reads its top [${n(f.budgetBlocks)}] complete blocks of [${n(f.blockSize)}] ([${n(f.tokenBudget)}] tokens), plus up to [${n(f.blockSize - 1)}] tokens of its unfinished block.` };
      return have(f, "topK") ? { key: m.short, text: `Each query reads only its top [${n(f.topK)}] earlier tokens, picked by a small indexer.` } : null;
    },
  },
  // The forward pass of Qwen4MoeTextGatedDeltaNet and Qwen3NextGatedDeltaNet beside the state: the norms on q and k, the decay and write, the gated output norm.
  gated_deltanet: {
    inset: "state",
    fact: (m) => {
      const f = m.facts;
      return [
        have(f, "vHeads", "qkHeadDim", "vHeadDim") ? stateFact(f.vHeads, f.qkHeadDim, f.vHeadDim, have(f, "qkHeads", "convKernel") ? (2 * f.qkHeads * f.qkHeadDim + f.vHeads * f.vHeadDim) * (f.convKernel - 1) : 0) : null,
        { key: "Q, K", text: `L2-normalised, q scaled by 1/√[${f.qkHeadDim ?? "?"}]; each q/k head serves [${gdnShare(f)}] v heads.` },
        { key: "DECAY", text: "Each token the state decays by exp(−exp(A_log)·softplus(a + dt_bias)), and sigmoid(b) sets how much of v − Sᵀk is written." },
        { key: "NORM", text: `The output is RMS-normed per head, times ${gdnGate(f)}(z), before out_proj.` },
      ].filter(Boolean);
    },
  },
  kimi_delta_attention: {
    inset: "state",
    fact: (m) => (have(m.facts, "heads", "headDim") ? stateFact(m.facts.heads, m.facts.headDim, m.facts.headDim) : null),
  },
  mla: {
    fact: (m, { arch }) => (have(m.facts, "perTokenLatentWidth")
      ? { key: "LATENT", text: `kv_a squeezes each token's [${n(arch.dims.hidden)}] values to [${n(m.facts.perTokenLatentWidth)}]; only those are cached. kv_b rebuilds every head's k and v from them.` }
      : null),
  },
  qk_norm: { tag: () => "QK-Norm" },
  partial_rope: {
    tag: (m) => (have(m.facts, "rotatedDims", "headDim") ? `pRoPE ${n(m.facts.rotatedDims)}/${n(m.facts.headDim)}` : "pRoPE"),
    fact: (m) => {
      const f = m.facts;
      if (!have(f, "rotatedDims", "headDim")) return null;
      const mrope = f.mropeSection ? `: M-RoPE, [${f.mropeSection.replaceAll("/", "]/[")}] pairs for time, height, width` : "";
      return { key: "ROPE", text: `Rotary positions turn only [${n(f.rotatedDims)}] of each head's [${n(f.headDim)}] dims${mrope}.` };
    },
  },
  output_gate: {
    tag: () => "gate σ",
    fact: (m) => {
      const f = m.facts;
      const how = [f.activation, f.granularity].filter(Boolean).join(", ");
      const width = have(f, "gateWidth") ? `, [${num(f.gateWidth)}] wide` : "";
      const source = f.gateSource ? (/^projected/.test(f.gateSource) ? ` The gate is ${f.gateSource}.` : ` The gate comes from the ${f.gateSource}.`) : "";
      return { key: "GATE", text: `The attention output is gated${how ? `: ${how}${width}` : ""}.${source}` };
    },
  },
  sliding_window: {
    tag: (m) => `window ${n(m.facts.window)}`,
    fact: (m) => ({ key: "WINDOW", text: `Each token attends to the last [${n(m.facts.window)}] tokens and nothing older.` }),
  },
  attention_sinks: {
    tag: (m) => (have(m.facts, "sinkLogitsPerLayer") ? `sinks ${n(m.facts.sinkLogitsPerLayer)}` : "sinks"),
    fact: (m) => (have(m.facts, "sinkLogitsPerLayer") ? { key: "SINKS", text: `[${n(m.facts.sinkLogitsPerLayer)}] learned sink logits, one per head, can soak up attention.` } : null),
  },
  hyper_connections: {
    inset: "streams",
    streams: (m) => ({ n: Number.isInteger(m.facts.branches) ? m.facts.branches : null, short: m.short, ...pick(wordsOf(m), "title", "read", "write") }),
    fact: (m) => wordsOf(m).facts(m.facts.branches ?? "several").map((fact) => ({ ...fact, panel: "resid" })),
  },
  sandwich_norm: {
    rows: (m, { arch }) => [{ after: "attn", label: `Post-attention ${normKind(arch)}` }, { after: "ffn", label: `Post-feed-forward ${normKind(arch)}` }],
  },
  ngram_embedding: {
    inset: "ngram",
    input: (m, { arch }) => {
      const f = m.facts;
      const grams = have(f, "ngramSize") ? `2–${f.ngramSize}-grams` : "n-grams";
      return {
        part: "ngram", title: "N-gram embedding",
        only: m.layers && m.layers.length < arch.layers.length ? formatLayers(m.layers, arch.layers.length) : null,
        sub: `${have(f, "tableParams") ? fmtParams(f.tableParams) : "?"} table · ${grams} × ${f.hashHeadsPerOrder ?? "?"} heads`,
        gloss: have(f, "ngramSize") ? `hashes each token with the 1–${f.ngramSize - 1} before it` : "hashes each token with those before it",
      };
    },
  },
  // Tables with no module in a layer to read them: they show only as extra size on the token embedding.
  extra_embedding: {
    global: true,
    embed: (m) => (have(m.facts, "tableParams") ? ` · + n-gram ${fmtParams(m.facts.tableParams)}` : " · + n-gram"),
  },
};

const mechanismsAt = (arch, layerIndex) => {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  const here = (m) => LOOKS[m.id]?.global || m.layers === null || m.layers.includes(layer.index);
  // The window is not detected from tensors: it is a property of the layer's kind, so it joins the list here.
  const window = layer.attnType === "sliding_attention" && arch.slidingWindow
    ? [{ id: "sliding_window", name: "Sliding window", short: "window", layers: null, facts: { window: arch.slidingWindow } }]
    : [];
  return [...arch.mechanisms.filter(here), ...window];
};

const order = Object.keys(LOOKS);

/** The mechanisms that show on this layer, each with its look, in registry order. Mechanisms the registry does not know are left out. */
export function looksAt(arch, layerIndex) {
  const layer = arch.layers[layerIndex] ?? arch.layers[0];
  return mechanismsAt(arch, layer.index)
    .filter((m) => LOOKS[m.id])
    .sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id))
    .map((m) => ({ m, look: LOOKS[m.id], ctx: { arch, layer } }));
}

/** The detected mechanism with this id on this layer, or null. */
export const mechanismAt = (arch, layerIndex, id) => mechanismsAt(arch, layerIndex).find((m) => m.id === id) ?? null;

/**
 * The block of one layer: the arch's block, with the part of each side input the layer begins with ahead of its first station.
 * It is the arch's own block when the layer has none.
 */
export function blockAt(arch, layerIndex) {
  const inputs = collect(arch, layerIndex, "input");
  return inputs.length ? { ...arch.block, stations: [...inputs.map((i) => i.part), ...arch.block.stations] } : arch.block;
}

/** Everything one field of the looks has to say about a layer, flattened: [] where nothing applies. */
export function collect(arch, layerIndex, field) {
  return looksAt(arch, layerIndex).flatMap(({ m, look, ctx }) => (look[field] ? [].concat(look[field](m, ctx) ?? []) : []));
}
