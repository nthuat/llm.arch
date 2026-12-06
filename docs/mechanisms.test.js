import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { MECHANISMS, detectMechanisms, formatLayers } from "./mechanisms.js";
import { archOf } from "../fixtures/models.js";

const BASE = {
  vocab_size: 100, hidden_size: 64, num_hidden_layers: 4, num_attention_heads: 4, num_key_value_heads: 2,
  head_dim: 16, intermediate_size: 128, model_type: "toy",
};
const H = 64;

/** A plain Llama-style layer: nothing here should be detected. */
const llamaLayer = (i) => ({
  [`model.layers.${i}.input_layernorm.weight`]: [H],
  [`model.layers.${i}.self_attn.q_proj.weight`]: [64, H],
  [`model.layers.${i}.self_attn.k_proj.weight`]: [32, H],
  [`model.layers.${i}.self_attn.v_proj.weight`]: [32, H],
  [`model.layers.${i}.self_attn.o_proj.weight`]: [H, 64],
  [`model.layers.${i}.post_attention_layernorm.weight`]: [H],
  [`model.layers.${i}.mlp.gate_proj.weight`]: [128, H],
});
const layers = (n, extra = () => ({})) => Object.assign({}, ...Array.from({ length: n }, (_, i) => ({ ...llamaLayer(i), ...extra(i) })));

const detect = (config, shapes, rawConfig = config) => {
  const source = {
    repo: "org/Toy", baseOf: null, config: { ...BASE, ...config }, rawConfig: { ...BASE, ...rawConfig },
    tensors: new Map(Object.entries(shapes).map(([name, shape]) => [name, { dtype: "BF16", shape }])),
  };
  return detectMechanisms(source, buildArch(source));
};
const only = (list, id) => list.find((m) => m.id === id);
const ids = (list) => list.map((m) => m.id);

describe("a plain Llama-style model", () => {
  it("detects nothing", () => assert.deepEqual(detect({}, layers(4)), []));
  it("has one registry entry per id, each used once", () => {
    const seen = MECHANISMS.map((m) => m.id);
    assert.equal(new Set(seen).size, seen.length);
  });
});

describe("tensors outside the main decoder", () => {
  it("ignores MTP, vision and layers past num_hidden_layers", () => {
    const stray = {
      "mtp.layers.0.self_attn.q_norm.weight": [16],
      "model.visual.blocks.0.attn.q_norm.weight": [16],
      "model.layers.9.self_attn.q_norm.weight": [16],
    };
    assert.deepEqual(detect({}, { ...layers(4), ...stray }), []);
  });
});

describe("qk_norm", () => {
  const norms = (width) => (i) => ({ [`model.layers.${i}.self_attn.q_norm.weight`]: [width], [`model.layers.${i}.self_attn.k_norm.weight`]: [width] });
  it("fires on per-head q and k norms and reports their layers and width", () => {
    const m = only(detect({}, layers(4, norms(16))), "qk_norm");
    assert.deepEqual(m.layers, [0, 1, 2, 3]);
    assert.deepEqual(m.facts, { applied: "query and key", scope: "per head", normWidth: 16 });
    assert.ok(m.evidence.includes("model.layers.N.self_attn.q_norm.weight"));
  });
  it("accepts a norm over the whole projection, and reports only the layers that have it", () => {
    const m = only(detect({}, layers(4, (i) => (i === 2 ? norms(64)(i) : {}))), "qk_norm");
    assert.equal(m.facts.scope, "whole projection");
    assert.deepEqual(m.layers, [2]);
  });
  it("skips a q_norm over an MLA latent and the indexer's own norms", () => {
    assert.equal(only(detect({}, layers(4, norms(1024))), "qk_norm"), undefined);
    const indexer = (i) => ({ [`model.layers.${i}.self_attn.indexer.q_layernorm.weight`]: [16] });
    assert.equal(only(detect({}, layers(4, indexer)), "qk_norm"), undefined);
  });
});

describe("partial_rope", () => {
  it("reports the rotated dims and only the softmax layers when linear layers have no RoPE", () => {
    const config = { partial_rotary_factor: 0.5, layer_types: ["linear_attention", "linear_attention", "linear_attention", "full_attention"] };
    const m = only(detect(config, layers(4)), "partial_rope");
    assert.deepEqual(m.layers, [3]);
    assert.equal(m.facts.fraction, 0.5);
    assert.equal(m.facts.rotatedDims, 8);
    assert.match(m.facts.appliedTo, /linear-attention layers have no RoPE/);
  });
  it("reads a per-layer-type fraction, where a missing key means full rotation", () => {
    const config = {
      layer_types: ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
      rope_parameters: { full_attention: { partial_rotary_factor: 0.25 }, sliding_attention: { rope_theta: 1e4 } },
    };
    const m = only(detect(config, layers(4)), "partial_rope");
    assert.deepEqual(m.layers, [0]);
    assert.equal(m.facts.rotatedDims, 4);
  });
  it("lists every layer when all of them use the fraction", () => {
    assert.deepEqual(only(detect({ rope_parameters: { partial_rotary_factor: 0.5 } }, layers(4)), "partial_rope").layers, [0, 1, 2, 3]);
  });
  it("says Qwen4's rotation is M-RoPE: its 32 pairs follow time, height and width, 11/11/10 interleaved (Qwen4MoeTextRotaryEmbedding.recomposition_frequencies)", () => {
    const m = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "partial_rope");
    assert.equal(m.facts.mropeSection, "11/11/10");
    assert.equal(m.facts.mropeInterleaved, true);
    assert.match(m.explain, / It is M-RoPE: each of the 32 rotated pairs takes its angle from one of three positions, time, height or width, 11\/11\/10 pairs each, interleaved\. For a text token all three are its position; image tokens get their place in the image grid\.$/);
    assert.doesNotMatch(only(archOf("poolside__Laguna-S-2.1").mechanisms, "partial_rope").explain, /M-RoPE/);
  });
  it("is absent for a factor of 1, no factor, or use_rope false", () => {
    for (const config of [{ partial_rotary_factor: 1 }, {}, { partial_rotary_factor: 0.5, use_rope: false }]) {
      assert.equal(only(detect(config, layers(4)), "partial_rope"), undefined);
    }
  });
});

describe("gated_deltanet and kimi_delta_attention", () => {
  const gdn = (i) => (i < 3 ? {
    [`model.layers.${i}.linear_attn.in_proj_qkv.weight`]: [96, H],
    [`model.layers.${i}.linear_attn.A_log`]: [8],
    [`model.layers.${i}.linear_attn.dt_bias`]: [8],
    [`model.layers.${i}.linear_attn.conv1d.weight`]: [96, 1, 4],
  } : {});
  const config = { linear_num_key_heads: 2, linear_num_value_heads: 8, linear_key_head_dim: 16, linear_value_head_dim: 8, linear_conv_kernel_dim: 4 };
  it("fires on linear_attn tensors and reports head counts from config", () => {
    const m = only(detect(config, layers(4, gdn)), "gated_deltanet");
    assert.deepEqual(m.layers, [0, 1, 2]);
    assert.deepEqual(m.facts, { qkHeads: 2, vHeads: 8, qkHeadDim: 16, vHeadDim: 8, convKernel: 4 });
  });
  it("falls back to tensor shapes when the config is silent", () => {
    const m = only(detect({}, layers(4, gdn)), "gated_deltanet");
    assert.equal(m.facts.vHeads, 8);
    assert.equal(m.facts.convKernel, 4);
  });
  it("fires on the config alone for a repo without tensors, on the linear-attention layers", () => {
    const m = only(detect({ ...config, full_attention_interval: 4 }, {}), "gated_deltanet");
    assert.deepEqual(m.layers, [0, 1, 2]);
    assert.deepEqual(m.facts, { qkHeads: 2, vHeads: 8, qkHeadDim: 16, vHeadDim: 8, convKernel: 4 });
    assert.deepEqual(m.evidence, ["linear_num_key_heads = 2", "linear_num_value_heads = 8", "linear_key_head_dim = 16", "linear_value_head_dim = 8", "linear_conv_kernel_dim = 4"]);
  });
  it("states the decay as the code computes it, exp(−exp(A_log)·softplus(a + dt_bias)), and what q, k, b and z do", () => {
    const { explain } = only(detect(config, layers(4, gdn)), "gated_deltanet");
    assert.match(explain, /the state is first multiplied by exp\(−exp\(A_log\)·softplus\(a \+ dt_bias\)\), a decay between 0 and 1\./);
    assert.doesNotMatch(explain, /exp\(A_log\) times softplus/);
    assert.match(explain, /q and k are L2-normalised and q is scaled by 1\/√16; each q\/k head serves 4 value heads\./, "repeat_interleave(num_v_heads \/\/ num_k_heads)");
    assert.match(explain, /sigmoid\(b\), the write strength, sets how much of the gap between v and the state's read-out for k is written in\./);
    assert.match(explain, /RMS-normalised per head and multiplied by SiLU\(z\)/, "Qwen3NextRMSNormGated gates with SiLU");
    assert.match(only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "gated_deltanet").explain, /multiplied by sigmoid\(z\), a gate also projected from the layer input, before out_proj\.$/, "Qwen4 reads output_gate_type");
    assert.doesNotMatch(only(archOf("Qwen__Qwen3-Next-80B-A3B-Instruct").mechanisms, "gated_deltanet").explain, /in_proj_z/, "Qwen3-Next's z comes out of in_proj_qkvz");
  });
  it("does not fire on the same tensor names under self_attn, which is Kimi Delta Attention", () => {
    const kda = (i) => ({
      [`model.layers.${i}.self_attn.b_proj.weight`]: [4, H],
      [`model.layers.${i}.self_attn.f_a_proj.weight`]: [16, H],
      [`model.layers.${i}.self_attn.A_log`]: [1, 1, 4, 1],
      [`model.layers.${i}.self_attn.q_conv1d.weight`]: [64, 1, 4],
    });
    const found = detect({ linear_attn_config: { head_dim: 16, num_heads: 4, short_conv_kernel_size: 4 } }, layers(4, kda));
    assert.equal(only(found, "gated_deltanet"), undefined);
    assert.deepEqual(only(found, "kimi_delta_attention").facts, { heads: 4, headDim: 16, convKernel: 4 });
  });
});

describe("sparse_attention", () => {
  const qsa = (i) => ({
    [`model.layers.${i}.self_attn.indexer.index_qk_proj.weight`]: [20, H],
    [`model.layers.${i}.self_attn.indexer.q_layernorm.weight`]: [4],
  });
  it("names the Qwen indexer QSA and derives the budget in blocks", () => {
    const m = only(detect({ indexer_budget: 64, indexer_compress_ratio: 4, indexer_n_heads: 4, indexer_kv_heads: 1, indexer_head_dim: 4 }, layers(4, qsa)), "sparse_attention");
    assert.equal(m.short, "QSA");
    assert.deepEqual(m.facts, { tokenBudget: 64, blockSize: 4, budgetBlocks: 16, indexerHeads: 4, indexerKvHeads: 1, indexerHeadDim: 4 });
  });
  it("explains the QSA indexer in the order Qwen4MoeTextQSAIndexer.forward and select_compression_indices run it", () => {
    const { explain } = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "sparse_attention");
    assert.match(explain, /index_qk_proj gives each token 4 query heads and 1 key of 128 dims\./);
    assert.match(explain, /The query heads are RMS-normalised and rotated \(RoPE\) at the token's position\./);
    assert.match(explain, /The indexer's own keys, not attention's, are taken in groups of 4 tokens: each group's keys are averaged, then RMS-normalised and rotated at the group's first position\./);
    assert.match(explain, /A group's score is ReLU\(q·k\) summed over the 4 query heads, divided by √128\./);
    assert.match(explain, /Only complete groups compete: the top 512 \(2048 tokens\) are kept\./);
    assert.match(explain, /The tokens of the unfinished group, at most 3, are added outside the budget\./);
    assert.match(explain, /Attention then reads the selected tokens only\.$/);
  });
  it("names QSA from the config alone, on every layer that is not linear, as configuration_qwen4_moe.py builds them (indexer_n_heads enables it)", () => {
    const withTensors = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "sparse_attention");
    const bare = only(archOf("Qwen__Qwen4-35B-A3B", { configOnly: true }).mechanisms, "sparse_attention");
    assert.equal(bare.short, "QSA");
    assert.deepEqual(bare.layers, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    assert.deepEqual(bare.layers, withTensors.layers);
    assert.deepEqual(bare.facts, withTensors.facts);
    assert.equal(bare.explain, withTensors.explain);
    assert.match(bare.ref, /qwen4_moe\/modeling_qwen4_moe\.py \(Qwen4MoeTextQSAIndexer/);
    assert.equal(only(detect({ indexer_n_heads: 4 }, layers(4, () => ({}))), "sparse_attention"), undefined, "indexer_n_heads alone is not QSA's");
  });
  it("says the indexer sits in each of these layers, not in a full-attention layer", () => {
    const { explain } = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "sparse_attention");
    assert.match(explain, /^Each of these attention layers has a small indexer that picks the keys each query may attend to\./);
    assert.doesNotMatch(explain, /full-attention/);
  });
  it("derives the indexer head count from the projection when the config lacks it", () => {
    assert.equal(only(detect({}, layers(4, qsa)), "sparse_attention").facts.indexerHeads, 4);
  });
  it("names the DeepSeek indexer DSA, with top-k and heads", () => {
    const dsa = (i) => ({
      [`model.layers.${i}.self_attn.indexer.wq_b.weight`]: [32, 24],
      [`model.layers.${i}.self_attn.indexer.wk.weight`]: [8, H],
    });
    const m = only(detect({ index_topk: 128, index_n_heads: 4, index_head_dim: 8 }, layers(4, dsa)), "sparse_attention");
    assert.equal(m.short, "DSA");
    assert.deepEqual(m.facts, { topK: 128, indexerHeads: 4, indexerHeadDim: 8 });
  });
  it("uses a generic name and says tensors only for an unknown indexer", () => {
    const m = only(detect({}, layers(4, (i) => ({ [`model.layers.${i}.self_attn.indexer.proj.weight`]: [4, 4] }))), "sparse_attention");
    assert.equal(m.name, "Sparse attention indexer");
    assert.equal(m.ref, "tensor names only");
  });
});

describe("hyper_connections", () => {
  const gated = (i) => ({
    [`model.layers.${i}.attn_hyper_connection.block_inject_weight.weight`]: [3, 3 * H],
    [`model.layers.${i}.attn_hyper_connection.input_mix_weight_down.weight`]: [8, 3 * H],
    [`model.layers.${i}.attn_hyper_connection.hc_norm.weight`]: [3 * H],
  });
  const mhc = (i) => ({
    [`model.layers.${i}.mhc_attn.proj_res.weight`]: [9, 3 * H],
    [`model.layers.${i}.mhc_attn.bias_res`]: [3, 3],
    [`model.layers.${i}.mhc_ffn.proj_res.weight`]: [9, 3 * H],
    [`model.layers.${i}.mhc_ffn.bias_res`]: [3, 3],
  });
  it("reads the gated residual's branch count from config and cross-checks the tensor rows", () => {
    const m = only(detect({ hc_count: 3, hc_lowrank: 8 }, layers(4, gated)), "hyper_connections");
    assert.equal(m.short, "GR");
    assert.equal(m.facts.branches, 3);
    assert.equal(m.facts.bottleneckRank, 8);
    assert.match(m.facts.branchesFrom, /hc_count.*3 rows/);
  });
  it("explains the gated residual as Qwen4MoeTextGatedResidual.forward computes it: SiLU and / hc_count in the gate, the scale from the same streams", () => {
    const { explain } = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "hyper_connections");
    assert.match(explain, /^The residual stream is kept as 4 parallel branches, each starting as a copy of the token's embedding\./);
    assert.match(explain, /scales each channel by the gate sigmoid\(up\(SiLU\(down\(x\) \/ 4\)\)\) with bottleneck rank 256/);
    assert.match(explain, /each branch's scale s_i = 2·sigmoid\(block_inject\(x\) \/ 4\), between 0 and 2\./);
    assert.match(explain, /hyper_connection_mixer, reads the branches out into one vector for the output layer\.$/);
  });
  it("derives the branch count from tensor shapes when the config lacks it", () => {
    const m = only(detect({}, layers(4, gated)), "hyper_connections");
    assert.equal(m.facts.branches, 3);
    assert.equal(m.facts.branchesFrom, "rows of block_inject_weight");
  });
  it("calls a variant with a branch mixer mHC", () => {
    const m = only(detect({ mhc_expansion_rate: 3, mhc_sinkhorn_iters: 20 }, layers(4, mhc)), "hyper_connections");
    assert.equal(m.short, "mHC");
    assert.equal(m.facts.branches, 3);
    assert.equal(m.facts.mixersPerLayer, 2);
    assert.match(m.explain, /doubly stochastic/);
  });
  it("falls back to tensor names only for an unknown layout", () => {
    const m = only(detect({ hc_mult: undefined }, layers(4, (i) => ({ [`model.layers.${i}.hyper_connection.w`]: [3, 3] }))), "hyper_connections");
    assert.equal(m.ref, "tensor names only");
  });
});

describe("ngram_embedding", () => {
  const shards = { "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": [10, 4], "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": [10, 4] };
  it("sums the table shards, reports the layer, and converts the config's 1-based layer id", () => {
    const m = only(detect({ ngram_size: 3, heads_per_ngram: 2, ple_layer_ids: [2], ple_conv_kernel_size: 4 }, { ...layers(4), ...shards }), "ngram_embedding");
    assert.deepEqual(m.layers, [1]);
    assert.equal(m.facts.tableParams, 80);
    assert.equal(m.facts.tableShards, 2);
    assert.equal(m.facts.ngramOrders, "2 to 3");
    assert.equal(m.facts.ngramSize, 3);
    assert.equal(m.facts.convKernel, 4);
    assert.match(m.explain, /zero-based decoder layer index 1/);
  });
  it("explains that the gated value is added with a conv of its normed copy, as Qwen4MoeTextPLELayer.forward does", () => {
    const { explain } = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "ngram_embedding");
    assert.match(explain, /In the layer that has this module, a projection of the vector \(value_proj\) is gated per residual branch by how well that branch matches its own key, made from the vector by key_proj, and the gated value plus a dilated depthwise convolution of its RMS-normalised copy is added to the branches\./);
    assert.doesNotMatch(explain, /the vector is gated/);
  });
  it("says the n-gram window restarts after an end-of-sequence token, as _shift_right_ignore_eos does", () => {
    const { explain } = only(archOf("Qwen__Qwen4-35B-A3B").mechanisms, "ngram_embedding");
    assert.match(explain, /The window restarts after each end-of-sequence token: an earlier token across it, or before the text starts, reads as EOS\./);
  });
  it("is absent without n-gram tables", () => assert.equal(only(detect({ ngram_size: 3 }, layers(4)), "ngram_embedding"), undefined));
  it("leaves tables with no module to a mechanism of their own, so the two never both show", () => {
    const all = detect({ ngram_size: 3 }, { ...layers(4), ...shards });
    assert.equal(only(all, "extra_embedding"), undefined);
    const bare = detect({}, { ...layers(4), "model.language_model.embed_tokens_per_layer.weight": [10, 4] });
    assert.equal(only(bare, "ngram_embedding"), undefined);
    assert.equal(only(bare, "extra_embedding").name, "N-gram or per-layer embedding");
    assert.equal(only(bare, "extra_embedding").facts.tableParams, 40);
    assert.equal(only(bare, "extra_embedding").ref, "tensor names only");
  });
});

describe("output_gate", () => {
  it("detects a q_proj twice as wide as the heads, only on the layers that have it", () => {
    const fused = (i) => (i === 3 ? { "model.layers.3.self_attn.q_proj.weight": [128, H] } : {});
    const m = only(detect({}, layers(4, fused)), "output_gate");
    assert.deepEqual(m.layers, [3]);
    assert.deepEqual(m.facts, { activation: "sigmoid", granularity: "per channel", gateWidth: 64, gateSource: "second half of each head's 32 q_proj outputs" });
  });
  it("places the gate as q_proj(x).view(..., head_dim * 2).chunk(2) does: beside each head's query, not in the matrix's second half (Qwen4, Qwen3-Next)", () => {
    for (const id of ["Qwen__Qwen4-35B-A3B", "Qwen__Qwen3-Next-80B-A3B-Instruct"]) {
      const m = only(archOf(id).mechanisms, "output_gate");
      assert.equal(m.facts.gateSource, "second half of each head's 512 q_proj outputs", id);
      assert.match(m.explain, /^q_proj is twice as wide as the heads need: each head gets 512 outputs, its 256-wide query and then a 256-wide gate \(\d,\d{3} gate channels in all\)\. /, id);
      assert.doesNotMatch(m.explain, /its second half/, id);
    }
  });
  it("detects a per-head g_proj, with softplus only for the model whose code was read", () => {
    const gate = (i) => ({ [`model.layers.${i}.self_attn.g_proj.weight`]: [4, H] });
    const laguna = only(detect({ model_type: "laguna", gating: "per-head" }, layers(4, gate)), "output_gate");
    assert.equal(laguna.facts.granularity, "per head");
    assert.equal(laguna.facts.activation, "softplus");
    const other = only(detect({ model_type: "other" }, layers(4, gate)), "output_gate");
    assert.equal(other.facts.activation, undefined);
    assert.equal(other.ref, "tensor names only");
  });
  it("detects a per-channel g_proj and a wq_b_gate", () => {
    const wide = (i) => ({ [`model.layers.${i}.self_attn.g_proj.weight`]: [64, H] });
    assert.equal(only(detect({}, layers(4, wide)), "output_gate").facts.granularity, "per channel");
    const latent = (i) => ({ [`model.layers.${i}.self_attn.wq_b_gate.weight`]: [64, 32] });
    assert.equal(only(detect({}, layers(4, latent)), "output_gate").facts.gateSource, "projected from the q latent");
  });
  it("accepts a config-only flag and is absent otherwise", () => {
    assert.equal(only(detect({ attn_output_gate: true }, layers(4)), "output_gate").layers, null);
    assert.equal(only(detect({ attn_output_gate: false }, layers(4)), "output_gate"), undefined);
  });
});

describe("sandwich_norm", () => {
  const sandwich = (i) => ({
    [`model.layers.${i}.pre_feedforward_layernorm.weight`]: [H],
    [`model.layers.${i}.post_feedforward_layernorm.weight`]: [H],
  });
  it("counts the four norms per layer", () => {
    const m = only(detect({}, layers(4, sandwich)), "sandwich_norm");
    assert.equal(m.facts.normsPerLayer, 4);
    assert.deepEqual(m.layers, [0, 1, 2, 3]);
  });
  it("treats a lone post-feed-forward norm as tensors only", () => {
    const post = (i) => ({ [`model.layers.${i}.post_feedforward_layernorm.weight`]: [H] });
    assert.equal(only(detect({}, layers(4, post)), "sandwich_norm").ref, "tensor names only");
  });
});

describe("attention_sinks", () => {
  it("reads the sink logit count per layer", () => {
    const sinks = (i) => ({ [`model.layers.${i}.self_attn.sinks`]: [4] });
    const m = only(detect({}, layers(4, sinks)), "attention_sinks");
    assert.equal(m.facts.sinkLogitsPerLayer, 4);
    assert.deepEqual(m.layers, [0, 1, 2, 3]);
  });
});

describe("mla", () => {
  const mla = (i) => ({
    [`model.layers.${i}.self_attn.kv_a_proj_with_mqa.weight`]: [40, H],
    [`model.layers.${i}.self_attn.q_a_proj.weight`]: [24, H],
  });
  it("reads latent, rope and head dims from config", () => {
    const m = only(detect({ kv_lora_rank: 32, q_lora_rank: 24, qk_nope_head_dim: 16, qk_rope_head_dim: 8, v_head_dim: 16 }, layers(4, mla)), "mla");
    assert.deepEqual(m.facts, { kvLoraRank: 32, qLoraRank: 24, qkNopeHeadDim: 16, qkRopeHeadDim: 8, vHeadDim: 16, perTokenLatentWidth: 40 });
  });
  it("derives the latent rank from kv_a_proj_with_mqa when the config omits it", () => {
    assert.equal(only(detect({ qk_rope_head_dim: 8 }, layers(4, mla)), "mla").facts.kvLoraRank, 32);
  });
  it("names the grouped differential variant from wkv_a", () => {
    const gdla = (i) => ({ [`model.layers.${i}.self_attn.wkv_a.weight`]: [40, H] });
    assert.equal(only(detect({ kv_lora_rank: 32, qk_rope_head_dim: 8 }, layers(4, gdla)), "mla").short, "GDLA");
  });
  it("is config-only when no tensors show it", () => {
    const m = only(detect({ kv_lora_rank: 32, qk_rope_head_dim: 8 }, layers(4)), "mla");
    assert.equal(m.ref, "tensor names only");
    assert.equal(m.layers, null);
  });
});

describe("refs", () => {
  it("names the model's own code for a read model_type and says so otherwise", () => {
    const norms = (i) => ({ [`model.layers.${i}.self_attn.q_norm.weight`]: [16] });
    assert.match(only(detect({ model_type: "qwen3" }, layers(4, norms)), "qk_norm").ref, /^transformers\/src\/transformers\/models\/qwen3\/modeling_qwen3\.py \(Qwen3Attention\)$/);
    assert.match(only(detect({ model_type: "mystery" }, layers(4, norms)), "qk_norm").ref, /code for model_type mystery was not read/);
  });
});

describe("buildArch", () => {
  it("attaches the detected mechanisms to the arch", () => {
    const norms = (i) => ({ [`model.layers.${i}.self_attn.q_norm.weight`]: [16] });
    const source = { repo: "org/Toy", baseOf: null, config: BASE, rawConfig: BASE, tensors: new Map(Object.entries(layers(4, norms)).map(([n, shape]) => [n, { dtype: "BF16", shape }])) };
    assert.deepEqual(ids(buildArch(source).mechanisms), ["qk_norm"]);
  });
});

describe("formatLayers", () => {
  it("compacts layer lists", () => {
    assert.equal(formatLayers([0, 1, 2, 3], 4), "all 4 layers");
    assert.equal(formatLayers([1], 40), "layer 1");
    assert.equal(formatLayers([3, 7, 11, 15, 39], 40), "layers 3, 7, 11, 15, 39");
    assert.equal(formatLayers([3, 7, 11, 15, 19, 23, 27, 31, 35, 39], 40), "layers 3, 7, …, 39");
    assert.equal(formatLayers([2, 3, 4, 5], 40), "layers 2 to 5");
    assert.equal(formatLayers(null, 40), "not tied to one layer");
  });
});
