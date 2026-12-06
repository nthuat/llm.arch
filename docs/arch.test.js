import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, describe, it } from "node:test";
import { PARTS, buildArch, collapse, configEntries, drawnParts, period, summarize, totalParams } from "./arch.js";
import { renderSvg } from "./diagram.js";
import { HfError, fetchModel, parseRepoInput } from "./hf.js";
import { MODEL_IDS, archOf, sourceOf } from "../fixtures/models.js";

const BASE = {
  vocab_size: 100, hidden_size: 64, num_hidden_layers: 4, num_attention_heads: 48, num_key_value_heads: 8,
  head_dim: 128, max_position_embeddings: 1048576, intermediate_size: 256,
};

const source = (config, shapes = {}, extra = {}) => ({
  repo: "org/Model", baseOf: null, config, rawConfig: config, ...extra,
  tensors: new Map(Object.entries(shapes).map(([name, shape]) => [name, { dtype: "BF16", shape }])),
});

const group = (groups, pattern) => groups.find((g) => g.pattern === pattern);

describe("collapse", () => {
  it("replaces layer, expert and shard indices", () => {
    assert.equal(collapse("layers.3.mlp.experts.17.w"), "layers.N.mlp.experts.N.w");
    assert.equal(collapse("ngram_embedding.shard_10.weight"), "ngram_embedding.shard_N.weight");
  });
  it("leaves digits inside names alone", () => {
    assert.equal(collapse("blocks.0.conv1d.weight"), "blocks.N.conv1d.weight");
    assert.equal(collapse("layers.2.mlp.fc1.weight"), "layers.N.mlp.fc1.weight");
  });
});

describe("period", () => {
  it("finds the repeating cycle", () => {
    assert.equal(period(["f", "s", "s", "s", "f", "s", "s", "s"]), 4);
    assert.equal(period(["a", "a", "a"]), 1);
    assert.equal(period(["a", "b", "a"]), 3);
  });
});

describe("layer types from config", () => {
  it("Solar gqa_layers are full attention, the rest linear", () => {
    const arch = buildArch(source({ ...BASE, num_hidden_layers: 8, gqa_layers: [0, 4] }));
    const kinds = arch.layers.map((l) => l.attnType);
    assert.equal(kinds.filter((k) => k === "linear_attention").length, 6);
    assert.deepEqual(arch.pattern, { cycle: kinds.slice(0, 4), repeat: 2, ratio: "3:1" });
  });
  it("layer_types wins and defaults to full_attention otherwise", () => {
    const mixed = buildArch(source({ ...BASE, layer_types: ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"] }));
    assert.deepEqual(mixed.layers.map((l) => l.attnType[0]), ["f", "s", "s", "s"]);
    assert.equal(buildArch(source(BASE)).pattern, null);
  });
  it("use_rope false is NoPE and partial rotary is Partial RoPE", () => {
    assert.equal(buildArch(source({ ...BASE, use_rope: false })).pos, "NoPE");
    assert.equal(buildArch(source({ ...BASE, rope_parameters: { partial_rotary_factor: 0.5 } })).pos, "Partial RoPE");
    assert.equal(buildArch(source(BASE)).pos, "RoPE");
  });
});

describe("attention kind", () => {
  it("detects MLA from kv_lora_rank, otherwise MHA, MQA or GQA", () => {
    assert.equal(buildArch(source({ ...BASE, kv_lora_rank: 512 })).attn, "MLA");
    assert.equal(buildArch(source({ ...BASE, num_key_value_heads: 48 })).attn, "MHA");
    assert.equal(buildArch(source({ ...BASE, num_key_value_heads: 1 })).attn, "MQA");
    assert.equal(buildArch(source(BASE)).attn, "GQA");
  });
});

const MOE_CFG = { ...BASE, num_experts: 2, experts_top_k: 1, moe_intermediate_size: 32, shared_expert_intermediate_size: 32 };
const MOE_SHAPES = {
  "model.layers.0.mlp.gate_proj.weight": [8, 4],
  "model.layers.1.mlp.experts.0.gate_proj.weight": [2, 4],
  "model.layers.1.mlp.experts.1.gate_proj.weight": [2, 4],
  "model.layers.2.mlp.experts.gate_up_proj": [2, 4, 4],
  "model.layers.3.moe.router.weight": [2, 4],
};

describe("mlpType comes from tensor evidence", () => {
  it("marks a dense first layer and MoE for the rest, and reads experts_top_k", () => {
    const arch = buildArch(source(MOE_CFG, MOE_SHAPES));
    assert.deepEqual(arch.layers.map((l) => l.mlpType), ["dense", "moe", "moe", "moe"]);
    assert.deepEqual(arch.moe, { experts: 2, topK: 1, shared: 1, expertDim: 32, router: null, sharedGate: false });
  });
  it("groups experts of one layer into a single pattern with a count", () => {
    const ffn = buildArch(source(MOE_CFG, MOE_SHAPES)).layers[1].tensors.ffn;
    assert.deepEqual(group(ffn, "mlp.experts.N.gate_proj.weight").shapes, [{ shape: [2, 4], dtype: "BF16", count: 2 }]);
    assert.equal(group(ffn, "mlp.experts.N.gate_proj.weight").params, 16);
  });
  it("falls back to config when there are no tensors", () => {
    const arch = buildArch(source({ ...MOE_CFG, first_k_dense_replace: 1 }));
    assert.deepEqual(arch.layers.map((l) => l.mlpType), ["dense", "moe", "moe", "moe"]);
    assert.equal(totalParams(arch), 0);
  });
});

describe("part classification", () => {
  it("reads GPT-NeoX's embed_out as the output head and final_layer_norm as the final norm (Pythia)", () => {
    const pythia = archOf("EleutherAI__pythia-160m");
    const patterns = (part) => pythia.globals[part].map((g) => g.pattern);
    assert.deepEqual(patterns("embed"), ["gpt_neox.embed_in.weight"]);
    assert.deepEqual(patterns("head"), ["embed_out.weight"]);
    assert.deepEqual(patterns("final_norm"), ["gpt_neox.final_layer_norm.bias", "gpt_neox.final_layer_norm.weight"]);
    assert.deepEqual(patterns("other"), []);
    assert.doesNotMatch(renderSvg(pythia), /· tied/);
  });
  const shapes = {
    "model.embed_tokens.weight": [100, 64],
    "model.layers.0.input_layernorm.weight": [64],
    "model.layers.0.self_attn.q_proj.weight": [64, 64],
    "model.layers.0.self_attn.q_norm.weight": [128],
    "model.layers.0.post_attention_layernorm.weight": [64],
    "model.layers.0.mlp.down_proj.weight": [64, 256],
    "model.layers.0.layer_scalar": [1],
    "model.norm.weight": [64],
    "lm_head.weight": [100, 64],
    "mtp.layers.0.self_attn.q_proj.weight": [8, 8],
    "model.visual.blocks.0.attn.qkv.weight": [4, 4],
    "model.layers.1.ple.ngram_embedding.shard_0.weight": [10, 4],
    "model.layers.1.ple.ngram_embedding.shard_1.weight": [10, 4],
    "ngram_embedding.shard_0.weight": [10, 4],
  };
  const arch = buildArch(source(BASE, shapes));
  const l0 = arch.layers[0].tensors;
  it("splits a layer into norm1, attn, norm2, ffn and other", () => {
    assert.deepEqual(l0.norm1.map((g) => g.pattern), ["input_layernorm.weight"]);
    assert.deepEqual(l0.attn.map((g) => g.pattern).sort(), ["self_attn.q_norm.weight", "self_attn.q_proj.weight"]);
    assert.deepEqual(l0.norm2.map((g) => g.pattern), ["post_attention_layernorm.weight"]);
    assert.deepEqual(l0.ffn.map((g) => g.pattern), ["mlp.down_proj.weight"]);
    assert.deepEqual(l0.other.map((g) => g.pattern), ["layer_scalar"]);
  });
  it("sends globals, mtp, vision and n-gram embeddings to the global parts", () => {
    assert.deepEqual(arch.globals.final_norm.map((g) => g.pattern), ["model.norm.weight"]);
    assert.deepEqual(arch.globals.head.map((g) => g.pattern), ["lm_head.weight"]);
    assert.deepEqual(arch.globals.mtp.map((g) => g.pattern), ["mtp.layers.N.self_attn.q_proj.weight"]);
    assert.deepEqual(arch.globals.vision.map((g) => g.pattern), ["model.visual.blocks.N.attn.qkv.weight"]);
    const ngram = group(arch.globals.embed, "model.layers.N.ple.ngram_embedding.shard_N.weight");
    assert.equal(ngram.shapes[0].count, 2);
    assert.ok(group(arch.globals.embed, "ngram_embedding.shard_N.weight"));
    assert.deepEqual(arch.layers[1].tensors.other, []);
  });
});

describe("the n-gram embedding module (Qwen4)", () => {
  const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
  const patterns = (groups) => groups.map((g) => g.pattern);
  it("keeps the module's matrices, norms and conv out of attention and the unmatched tensors", () => {
    assert.deepEqual(patterns(qwen4.layers[1].tensors.ngram), ["ple.conv1d.weight", "ple.key_proj.weight", "ple.norm_conv.weight", "ple.norm_key.weight", "ple.norm_query.weight", "ple.value_proj.weight"]);
    assert.ok(!patterns(qwen4.layers[1].tensors.attn).some((p) => p.startsWith("ple.")));
    assert.ok(!patterns(qwen4.layers[1].tensors.other).some((p) => p.startsWith("ple.")));
    assert.deepEqual(qwen4.layers.filter((l) => l.tensors.ngram.length).map((l) => l.index), [1]);
  });
  it("leaves the tables in the embedding bucket and the buckets as they were", () => {
    assert.ok(qwen4.globals.embed.some((g) => /ngram_embedding\.shard_N\.weight$/.test(g.pattern)));
    // The 35 values of the three I64 hash buffers (layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes) are not parameters.
    assert.deepEqual(qwen4.params.byPart, { core: 34020488320, embedding: 21497577507 - 35, mtp: 858624768, vision: 446571248 });
    assert.deepEqual(qwen4.globals.embed.filter((g) => g.shapes[0].dtype === "I64").map((g) => [g.pattern.split(".").at(-1), g.params, g.bytes]),
      [["layer_multipliers", 0, 24], ["ngram_heads_offsets", 0, 128], ["ngram_heads_vocab_sizes", 0, 128]]);
  });
  it("lists the part among the drawn ones only for a model that has it", () => {
    assert.ok(drawnParts(qwen4).includes("ngram"));
    assert.ok(!drawnParts(archOf("Qwen__Qwen3-0.6B")).includes("ngram"));
  });
  it("names the part and takes its config keys", () => {
    assert.equal(PARTS.ngram.label(qwen4), "N-gram embedding");
    assert.match(PARTS.ngram.explain(qwen4), /hashed into 8 independent table lookups/);
    assert.ok(PARTS.ngram.configKeys.test("ple_layer_ids") && PARTS.ngram.configKeys.test("heads_per_ngram"));
  });
});

describe("param breakdown", () => {
  const shapes = {
    "model.embed_tokens.weight": [10, 4],
    "model.layers.0.mlp.experts.0.w": [2, 4],
    "model.layers.0.mlp.experts.1.w": [2, 4],
    "model.layers.0.mlp.shared_expert.w": [2, 4],
    "mtp.layers.0.mlp.experts.0.w": [1, 4],
    "model.visual.blocks.0.w": [1, 4],
  };
  const cfg = { ...BASE, num_hidden_layers: 1, num_experts: 2, num_experts_per_tok: 1 };
  it("splits core, embedding, mtp and vision, and discounts unrouted experts", () => {
    const { params } = buildArch(source(cfg, shapes));
    assert.deepEqual(params.byPart, { core: 24, embedding: 40, mtp: 4, vision: 4 });
    assert.equal(params.activeCore, 16);
  });
  it("active equals core without MoE keys", () => {
    assert.equal(buildArch(source({ ...BASE, num_hidden_layers: 1 }, shapes)).params.activeCore, 24);
  });
});

describe("routed experts stored as one stack per layer (Granite MoE)", () => {
  const granite = archOf("ibm-granite__granite-3.1-1b-a400m-instruct");
  it("reads every layer as MoE and counts 8 of the 32 experts as active", () => {
    assert.deepEqual([...new Set(granite.layers.map((l) => l.mlpType))], ["moe"]);
    assert.equal(granite.params.activeCore, 378_323_968);
  });
});

describe("MTP layers stored after the decoder layers (DeepSeek-V3, GLM-4.5)", () => {
  const shapes = {
    "model.embed_tokens.weight": [10, 4],
    "lm_head.weight": [10, 4],
    "model.layers.0.mlp.experts.0.w": [2, 4],
    "model.layers.0.mlp.experts.1.w": [2, 4],
    "model.layers.1.embed_tokens.weight": [10, 4],
    "model.layers.1.shared_head.head.weight": [10, 4],
    "model.layers.1.shared_head.norm.weight": [4],
    "model.layers.1.eh_proj.weight": [4, 8],
    "model.layers.1.enorm.weight": [4],
    "model.layers.1.hnorm.weight": [4],
    "model.layers.1.self_attn.q_proj.weight": [4, 4],
    "model.layers.1.mlp.experts.0.w": [2, 4],
  };
  const cfg = { ...BASE, num_hidden_layers: 1, num_nextn_predict_layers: 1, num_experts: 2, num_experts_per_tok: 1 };
  const arch = buildArch(source(cfg, shapes));
  it("counts every tensor of the MTP layer as MTP, its embedding and head copies included", () => {
    assert.deepEqual(arch.params.byPart, { core: 16, embedding: 80, mtp: 40 + 40 + 4 + 32 + 4 + 4 + 16 + 8, vision: 0 });
    assert.deepEqual(arch.globals.embed.map((g) => g.pattern), ["model.embed_tokens.weight"]);
    assert.deepEqual(arch.globals.head.map((g) => g.pattern), ["lm_head.weight"]);
    assert.deepEqual(arch.globals.other, []);
  });
  it("leaves the MTP layer out of the active parameters", () => {
    assert.equal(arch.params.activeCore, 8);
  });
});

describe("the MTP head's words (vLLM's Qwen4ExpMTP, vllm/models/qwen4_exp/nvidia/mtp.py; transformers drops mtp.* on load)", () => {
  const qwen4 = PARTS.mtp.explain(archOf("Qwen__Qwen4-35B-A3B"));
  it("says what it reads: the pre-read-out streams, normed as one vector, and the next token's embedding (forward, 348-368)", () => {
    assert.match(qwen4, /It takes the 4 streams the last layer leaves before the read-out, RMS-normalises all 8,192 values together \(pre_fc_norm_hidden\), and applies one fc_hidden to each stream\./);
    assert.match(qwen4, /It adds the next token's embedding, after pre_fc_norm_embedding and fc_embedding, to every stream\./);
  });
  it("says what it runs and that it borrows the main model's embedding and LM head (eagle/utils.py _should_share)", () => {
    assert.match(qwen4, /Then it runs 1 layer of its own \(QSA attention and an MoE feed-forward, with gated residuals\) and reads the streams out with its own hyper_connection_mixer; the main model's LM head turns the result into a draft of the token after next\./);
    assert.match(qwen4, /It has no embedding or LM head of its own\./);
  });
  it("drafts one token per pass, the same layer run again for more (layers[spec_step_idx % num_mtp_layers]), not several at once", () => {
    assert.match(qwen4, /One pass drafts one token; for more, vLLM runs the same layer again on the streams the pass left\./);
    assert.doesNotMatch(qwen4, /several tokens ahead/);
  });
  it("keeps the general words for the families whose MTP code was not read", () => {
    for (const id of ["deepseek-ai__DeepSeek-V3", "Qwen__Qwen3-Next-80B-A3B-Instruct", "Motif-Technologies__Motif-3"]) {
      assert.match(PARTS.mtp.explain(archOf(id)), /^Multi-token prediction: an extra prediction head with its own transformer layer\./, id);
    }
  });
});

describe("explanations", () => {
  const text = (arch, part, layer = 0) => PARTS[part].explain(arch, arch.layers[layer]);
  it("GQA states the group size and KV cache saving", () => {
    assert.match(text(buildArch(source(BASE)), "attn"), /^48 query heads share 8 KV heads \(groups of 6\), so the KV cache is 6x smaller than full multi-head attention\./);
  });
  it("describes a plain MLP as one projection up and one down, with no gate (Phi-2)", () => {
    const phi = archOf("microsoft__phi-2");
    assert.match(text(phi, "ffn"), /^A gelu_new feed-forward block: one projection expands each token from 2,560 to 10,240, gelu_new is applied to every value, and a second projects it back to 2,560\.$/);
    assert.match(text(archOf("Qwen__Qwen3-0.6B"), "ffn"), /^A SwiGLU feed-forward block: two parallel projections/);
  });
  it("says the one norm of a parallel layer feeds attention and the feed-forward block (Phi-2)", () => {
    assert.match(text(archOf("microsoft__phi-2"), "norm1"), /before attention and the feed-forward block, which both read its output/);
    assert.match(text(archOf("EleutherAI__pythia-160m"), "norm1"), /magnitude before attention,/);
    assert.match(text(archOf("Qwen__Qwen3-0.6B"), "norm1"), /magnitude before attention,/);
  });
  it("sliding window, linear and MLA layers describe their own mechanism", () => {
    const arch = buildArch(source({ ...BASE, sliding_window: 512, layer_types: ["full_attention", "sliding_attention", "linear_attention", "full_attention"] }));
    assert.match(text(arch, "attn", 1), /only to the previous 512 tokens, so this layer's KV cache stays bounded/);
    assert.match(text(arch, "attn", 2), /fixed-size recurrent state instead of a KV cache that grows with context/);
    assert.match(text(buildArch(source({ ...BASE, kv_lora_rank: 8 })), "attn"), /compresses keys and values into a small latent vector per token/);
  });
  it("MoE and dense layers differ in the ffn explanation", () => {
    const arch = buildArch(source({ ...MOE_CFG, num_experts: 256, experts_top_k: 10 }, MOE_SHAPES));
    assert.match(text(arch, "ffn", 1), /^A router sends each token to 10 of 256 experts plus 1 shared expert; only those run\./);
    assert.match(text(arch, "ffn", 0), /^This layer is dense/);
  });
});

describe("the read-out's norm (Qwen4MoeTextModel.forward ends with hyper_connection_mixer, a GatedResidual with use_combine=False)", () => {
  const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
  it("names the chip as the stack names its box, and lists the mixer's hc_norm and the gate's weights as its tensors", () => {
    assert.equal(PARTS.final_norm.label(qwen4), "GR read-out · RMSNorm");
    assert.match(renderSvg(qwen4, { layer: 3 }), />GR read-out · RMSNorm</);
    assert.deepEqual(qwen4.globals.final_norm.map((g) => g.pattern.replace("model.language_model.", "")),
      ["hyper_connection_mixer.hc_norm.weight", "hyper_connection_mixer.input_mix_weight_down.weight", "hyper_connection_mixer.input_mix_weight_up.weight"]);
    assert.deepEqual(qwen4.globals.other, []);
  });
  it("says there is no model.norm, that hc_norm, inside the mixer, is the only norm before the output layer, and what the gate computes", () => {
    assert.equal(PARTS.final_norm.explain(qwen4),
      "There is no separate final norm (no model.norm). The decoder ends in the GR read-out, hyper_connection_mixer: its hc_norm, the only norm before the output layer, "
      + "RMS-normalises each of the 4 streams of 2,048 values. A gate, sigmoid(up(SiLU(down(x) / 4))) with rank 256, then scales every channel, and the streams are averaged into the one "
      + "2,048-wide vector the output layer reads. The tensors below are its hc_norm and the gate's input_mix_weight_down and input_mix_weight_up.");
  });
  it("keeps the final norm of a model that has its own (Qwen3, and Motif-3's model.norm after its mHC streams)", () => {
    for (const id of ["Qwen__Qwen3-0.6B", "Motif-Technologies__Motif-3"]) {
      const arch = archOf(id);
      assert.equal(PARTS.final_norm.label(arch), "Final RMSNorm", id);
      assert.match(PARTS.final_norm.explain(arch), /^The last RMSNorm before the output projection/, id);
    }
  });
});

describe("the gated residual's input mixes (Qwen4MoeTextDecoderLayer: attn_hyper_connection, then mlp_hyper_connection)", () => {
  const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
  const names = (groups) => groups.map((g) => g.pattern);
  it("files each mix under the norm it stands for, not under the feed-forward block or Other tensors", () => {
    for (const layer of [0, 1, 3]) {
      const t = qwen4.layers[layer].tensors;
      assert.deepEqual(names(t.norm1), ["attn_hyper_connection.block_inject_weight.weight", "attn_hyper_connection.hc_norm.weight", "attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.input_mix_weight_up.weight"], `layer ${layer}`);
      assert.deepEqual(names(t.norm2), names(t.norm1).map((p) => p.replace("attn_", "mlp_")), `layer ${layer}`);
      assert.ok(!names(t.ffn).some((p) => /hyper_connection/.test(p)), `layer ${layer}`);
      assert.deepEqual(t.other, [], `layer ${layer}`);
    }
    assert.equal(qwen4.layers[3].tensors.ffn.reduce((a, g) => a + g.params, 0), 808978432, "the MoE block alone, as the figure's panel counts it");
    assert.ok(!drawnParts(qwen4).includes("other"));
  });
  it("says that the norm is hc_norm inside the mix, what the mix computes, and that it scales the add after the sub-block", () => {
    assert.equal(PARTS.norm1.explain(qwen4, qwen4.layers[3]),
      "The norm before attention is hc_norm, inside the gated residual's input mix (attn_hyper_connection): it RMS-normalises each of the 4 streams of 2,048 values. "
      + "A gate, sigmoid(up(SiLU(down(x) / 4))) with rank 256, then scales every channel, and the gated streams are averaged into the 2,048-wide input of attention. "
      + "The same module's block_inject gives each stream a scale, 2·sigmoid(block_inject(x) / 4), for the add after attention.");
    assert.match(PARTS.norm2.explain(qwen4, qwen4.layers[3]), /^The norm before the feed-forward block is hc_norm, inside the gated residual's input mix \(mlp_hyper_connection\)/);
    assert.match(PARTS.norm1.explain(archOf("Qwen__Qwen3-0.6B")), /^RMSNorm rescales each token's 1,024-dimensional vector/);
  });
});

describe("the config keys each part lists", () => {
  const qwen4 = sourceOf("Qwen__Qwen4-35B-A3B");
  const keys = (part) => configEntries(qwen4, part).map(([k]) => k);
  it("leaves the n-gram module's, the router's and the context's keys to their own parts", () => {
    assert.ok(!keys("attn").some((k) => /ngram|^ple_/.test(k)), keys("attn").join(", "));
    assert.deepEqual(keys("head"), ["tie_word_embeddings", "vocab_size"]);
    assert.ok(!keys("embed").includes("max_position_embeddings"));
    assert.ok(keys("attn").includes("max_position_embeddings") && keys("ngram").includes("heads_per_ngram") && keys("ngram").includes("ple_conv_kernel_size"));
    assert.ok(keys("norm1").includes("hc_count") && keys("norm1").includes("hc_lowrank"));
  });
});

describe("the feed-forward part's explanation on an MoE layer", () => {
  it("says how the router picks, cites the router's code, and says the shared expert is gated where it is", () => {
    const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
    const text = PARTS.ffn.explain(qwen4, qwen4.layers[3]);
    assert.match(text, /^A router sends each token to 8 of 256 experts plus 1 shared expert; only those run\. Each expert is a small feed-forward block with hidden size 512\./);
    assert.match(text, / The router: softmax over all 256 experts' scores, then the top 8; their 8 weights are rescaled to sum to 1 \(modeling_qwen4_moe\.py, Qwen4MoeTextTopKRouter\)\./);
    assert.match(text, / The shared expert's output is scaled by sigmoid\(shared_expert_gate\(x\)\) before it is added\.$/);
    const deepseek = archOf("deepseek-ai__DeepSeek-V3");
    assert.doesNotMatch(PARTS.ffn.explain(deepseek, deepseek.layers[3]), /shared_expert_gate/);
    const laguna = archOf("poolside__Laguna-S-2.1");
    assert.doesNotMatch(PARTS.ffn.explain(laguna, laguna.layers[2]), /The router:/);
  });
  it("wraps inside the 387 px side panel: no unbroken run is longer than a class name, for any model with a router line", () => {
    for (const id of MODEL_IDS) {
      const arch = archOf(id);
      const layer = arch.layers.find((l) => l.mlpType === "moe");
      if (!arch.moe?.router || !layer) continue;
      const longest = Math.max(...PARTS.ffn.explain(arch, layer).split(/\s+/).map((w) => w.length));
      assert.ok(longest <= 32, `${id}: a ${longest}-character run`);
    }
  });
});

describe("the vision tower (Qwen4MoeModel.forward writes its output over the image tokens' embeddings)", () => {
  const vision = (arch) => PARTS.vision.explain(arch);
  it("reads its path from vision_config: patch size, block count and the patch merge", () => {
    const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
    assert.deepEqual(qwen4.vision, { patch: 16, depth: 27, merge: 2, out: 2048, deepstack: [] });
    assert.match(vision(qwen4), /16×16-pixel patches, runs them through 27 blocks and merges each 2×2 group of patches into one 2,048-wide vector/);
    assert.match(vision(qwen4), /take the place of the embeddings of the image placeholder tokens, before layer 0/);
    assert.doesNotMatch(vision(qwen4), /extra tokens/);
  });
  it("counts the blocks and reads the patch from the tensors when vision_config is silent, and writes ? for the rest", () => {
    const arch = buildArch(source(BASE, {
      "model.visual.patch_embed.proj.weight": [8, 3, 2, 14, 14], "model.visual.blocks.0.norm1.weight": [8], "model.visual.blocks.1.norm1.weight": [8],
    }));
    assert.deepEqual(arch.vision, { patch: 14, depth: 2, merge: null, out: null, deepstack: [] });
    assert.match(vision(arch), /14×14-pixel patches, runs them through 2 blocks\. Its output vectors take the place/);
  });
  it("says which decoder layers deepstack also feeds (Qwen3-VL)", () => {
    const raw = { vision_config: { depth: 24, patch_size: 16, spatial_merge_size: 2, out_hidden_size: 64, deepstack_visual_indexes: [5, 11, 17] }, text_config: BASE };
    const arch = buildArch({ ...source(BASE, { "model.visual.blocks.0.norm1.weight": [8] }), rawConfig: raw });
    assert.match(vision(arch), /Features after vision blocks 5, 11 and 17 are also added to the image tokens' hidden states after decoder layers 0, 1 and 2\./);
  });
  it("is absent without a vision tower", () => assert.equal(archOf("Qwen__Qwen3-0.6B").vision, null));
});

describe("parallel attention and feed-forward", () => {
  const blockOf = (config, shapes = {}) => buildArch(source({ ...BASE, ...config }, shapes)).block.stations;
  it("follows transformers per model type", () => {
    assert.deepEqual(blockOf({ model_type: "phi" }), ["norm1", "attn", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "cohere2" }), ["norm1", "attn", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "gpt_neox" }), ["norm1", "attn", "norm2", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "gpt_neox", use_parallel_residual: false }), ["norm1", "attn", "add1", "norm2", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "stablelm" }), ["norm1", "attn", "add1", "norm2", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "stablelm", use_parallel_residual: true }), ["norm1", "attn", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "falcon" }), ["norm1", "attn", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "falcon", parallel_attn: false }), ["norm1", "attn", "add1", "norm2", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "falcon", new_decoder_architecture: true }), ["norm1", "attn", "norm2", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "llama" }), ["norm1", "attn", "add1", "norm2", "ffn", "add2"]);
  });
  it("counts the norms from the first layer's tensors before the config", () => {
    const one = { "model.layers.0.input_layernorm.weight": [64], "model.layers.0.input_layernorm.bias": [64] };
    assert.deepEqual(blockOf({ model_type: "gpt_neox" }, one), ["norm1", "attn", "ffn", "add2"]);
    assert.deepEqual(blockOf({ model_type: "phi" }, { ...one, "model.layers.0.post_attention_layernorm.weight": [64] }), ["norm1", "attn", "norm2", "ffn", "add2"]);
  });
});

describe("config display", () => {
  it("summarizes long lists and dicts", () => {
    assert.match(summarize(Array(10).fill("full_attention")), /^10 items \(full_attention×10\)/);
    assert.equal(summarize([1, 2]), "[1,2]");
    assert.ok(summarize({ a: "x".repeat(300) }).endsWith("…"));
  });
  it("filters keys per part and reaches vision keys outside text_config", () => {
    const raw = { architectures: ["X"], vision_config: { depth: 3 }, text_config: { ...BASE, rms_norm_eps: 1e-6 } };
    const src = { ...source(raw.text_config), rawConfig: raw };
    assert.deepEqual(configEntries(src, "vision"), [["vision_config", '{"depth":3}']]);
    assert.ok(configEntries(src, "norm1").some(([k]) => k === "rms_norm_eps"));
    assert.ok(configEntries(src, "attn").some(([k]) => k === "num_key_value_heads"));
  });
});

describe("diagram", () => {
  const arch = buildArch(source(MOE_CFG, MOE_SHAPES));
  const words = (svg) => [...svg.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1].replace(/<[^>]+>/g, "")).join(" | ");
  it("titles the feed-forward panel and its box by the selected layer", () => {
    const dense = words(renderSvg(arch, { layer: 0, part: "ffn" }));
    const moe = words(renderSvg(arch, { layer: 1, part: "ffn" }));
    assert.match(dense, /Feed-forward · SwiGLU/);
    assert.doesNotMatch(dense, /Mixture of experts/);
    assert.match(moe, /FEED-FORWARD \| Mixture of experts/);
    assert.match(moe, /each token gets 1 expert/);
  });
  it("marks every block clickable and rings only the selected one", () => {
    const svg = renderSvg(arch, { layer: 1, part: "attn" });
    for (const id of ["embed", "norm1", "attn", "norm2", "ffn", "final_norm", "head"]) assert.match(svg, new RegExp(`data-part="${id}"`));
    assert.equal((svg.match(/stroke="#a24a08" stroke-width="2.5"/g) ?? []).length, 1);
    assert.equal((renderSvg(arch, { part: null }).match(/stroke-width="2.5"/g) ?? []).length, 0);
  });
  it("names each norm by the kind the model uses", () => {
    const names = (id) => [...new Set([...renderSvg(archOf(id)).matchAll(/aria-label="([^"]*Norm[^"]*)"/g)].map((m) => m[1]))];
    assert.deepEqual(names("bigcode__starcoder2-3b"), ["LayerNorm 1", "LayerNorm 2", "Final LayerNorm"]);
    assert.deepEqual(names("microsoft__phi-2"), ["LayerNorm", "Final LayerNorm"]); // its only norm in a layer has no number
    assert.deepEqual(names("Qwen__Qwen3-0.6B"), ["RMSNorm 1", "RMSNorm 2", "Final RMSNorm"]);
    assert.deepEqual(["norm1", "norm2", "final_norm"].map((id) => PARTS[id].label(archOf("EleutherAI__pythia-160m"))), ["LayerNorm 1", "LayerNorm 2", "Final LayerNorm"]);
  });
  it("offers a part only when the figure draws it", () => {
    const core = ["norm1", "norm2", "attn", "ffn", "embed", "final_norm", "head"];
    assert.deepEqual(drawnParts(archOf("Qwen__Qwen3-0.6B")), core);
    assert.deepEqual(drawnParts(archOf("microsoft__phi-2")), core.filter((id) => id !== "norm2"));
    assert.deepEqual(drawnParts(archOf("microsoft__phi-2", { configOnly: true })), core.filter((id) => id !== "norm2"));
    assert.deepEqual(drawnParts(archOf("deepseek-ai__DeepSeek-V3")), ["mtp", ...core]);
  });
  it("MLA shows the KV latent and separate q/k and v head dims instead of hidden / heads", () => {
    const cfg = { ...BASE, kv_lora_rank: 512, qk_nope_head_dim: 128, qk_rope_head_dim: 64, v_head_dim: 128 };
    const text = words(renderSvg(buildArch(source(cfg))));
    assert.match(text, /48 heads · latent 512/);
    assert.match(text, /48 heads · q\/k 128 \+ 64 RoPE · v 128 · latent 512/);
  });
  it("escapes the title and declares the SVG namespace", () => {
    const svg = renderSvg(arch, { title: "A <b> & \"c\"" });
    assert.ok(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"'));
    assert.ok(svg.includes("A &lt;b&gt; &amp; &quot;c&quot;"));
  });
  it("draws the run that holds the selected layer in full, says how many times the pattern repeats, and offers the other run as a block", () => {
    const cfg = { ...MOE_CFG, layer_types: ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "sliding_attention"], num_hidden_layers: 8 };
    const svg = renderSvg(buildArch(source(cfg)), { layer: 5 });
    const text = words(svg);
    assert.match(text, /× 2 {2}· 8 layers/);
    assert.match(text, /drawn: layer 5/);
    assert.match(text, /3× {2}layers 1–3/);
    assert.match(svg, /data-layer="0"/);
    assert.doesNotMatch(svg, /data-layer="5"/);
  });
});

describe("parseRepoInput", () => {
  it("accepts links and org/name", () => {
    assert.equal(parseRepoInput("https://huggingface.co/poolside/Laguna-S-2.1/tree/main"), "poolside/Laguna-S-2.1");
    assert.equal(parseRepoInput("hf.co/Qwen/Qwen3.6-27B"), "Qwen/Qwen3.6-27B");
    assert.equal(parseRepoInput("  org/name "), "org/name");
  });
  it("rejects anything else with a message", () => {
    for (const bad of ["", "gpt2", "https://example.com/a/b", "https://huggingface.co/datasets/a/b", "a/b/c", "a b/c"]) {
      assert.throws(() => parseRepoInput(bad), (e) => e instanceof HfError && e.kind === "invalid_input" && e.message.length > 10, bad);
    }
  });
});

describe("fetchModel against a fake Hugging Face", () => {
  const realFetch = globalThis.fetch;
  afterEach(() => { globalThis.fetch = realFetch; });

  const safetensors = (table) => {
    const json = new TextEncoder().encode(JSON.stringify(table));
    const bytes = new Uint8Array(8 + json.length);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
    bytes.set(json, 8);
    return bytes;
  };
  const json = (body, status = 200) => new Response(JSON.stringify(body), { status });
  const fakeHf = (routes) => {
    globalThis.fetch = async (url, init) => {
      const key = String(url).replace("https://huggingface.co/", "");
      const route = routes[key];
      if (!route) return new Response("nope", { status: 404 });
      return typeof route === "function" ? route(init) : route;
    };
  };
  const text = { ...BASE };
  const header = { "model.embed_tokens.weight": { dtype: "BF16", shape: [100, 64], data_offsets: [0, 1] }, __metadata__: { format: "pt" } };
  const part = (bytes) => new Response(bytes, { status: 206 });

  it("unwraps text_config and reads a single safetensors header", async () => {
    fakeHf({
      "api/models/org/vlm": json({ siblings: [{ rfilename: "config.json" }, { rfilename: "model.safetensors" }] }),
      "org/vlm/resolve/main/config.json": json({ vision_config: {}, text_config: text }),
      "org/vlm/resolve/main/model.safetensors": () => part(safetensors(header)),
    });
    const model = await fetchModel("org/vlm");
    assert.equal(model.config.hidden_size, 64);
    assert.ok(model.rawConfig.vision_config);
    assert.deepEqual(model.tensors.get("model.embed_tokens.weight"), { dtype: "BF16", shape: [100, 64] });
  });

  it("follows a LoRA adapter to its base and reads sharded headers", async () => {
    fakeHf({
      "api/models/org/lora": json({ siblings: [{ rfilename: "adapter_config.json" }] }),
      "org/lora/resolve/main/adapter_config.json": json({ base_model_name_or_path: "org/base", r: 16 }),
      "api/models/org/base": json({ siblings: [{ rfilename: "config.json" }, { rfilename: "model.safetensors.index.json" }] }),
      "org/base/resolve/main/config.json": json(text),
      "org/base/resolve/main/model.safetensors.index.json": json({ weight_map: { a: "s1.safetensors", b: "s2.safetensors" } }),
      "org/base/resolve/main/s1.safetensors": () => part(safetensors({ a: { dtype: "F32", shape: [2], data_offsets: [0, 8] } })),
      "org/base/resolve/main/s2.safetensors": () => part(safetensors({ b: { dtype: "F32", shape: [3], data_offsets: [0, 12] } })),
    });
    const model = await fetchModel("org/lora");
    assert.deepEqual(model.baseOf, { adapterRepo: "org/lora", rank: 16 });
    assert.equal(model.repo, "org/base");
    assert.deepEqual([...model.tensors.keys()].sort(), ["a", "b"]);
    assert.equal(buildArch(model).title, "lora");
  });

  it("reports each step as numbers, and names the adapter while it reads the base", async () => {
    fakeHf({
      "api/models/org/lora": json({ siblings: [{ rfilename: "adapter_config.json" }] }),
      "org/lora/resolve/main/adapter_config.json": json({ base_model_name_or_path: "org/base", r: 16 }),
      "api/models/org/base": json({ siblings: [{ rfilename: "config.json" }, { rfilename: "model.safetensors.index.json" }] }),
      "org/base/resolve/main/config.json": json(text),
      "org/base/resolve/main/model.safetensors.index.json": json({ weight_map: { a: "s1.safetensors", b: "s2.safetensors" } }),
      "org/base/resolve/main/s1.safetensors": () => part(safetensors({ a: { dtype: "F32", shape: [2], data_offsets: [0, 8] } })),
      "org/base/resolve/main/s2.safetensors": () => part(safetensors({ b: { dtype: "F32", shape: [3], data_offsets: [0, 12] } })),
    });
    const events = [];
    await fetchModel("org/lora", (e) => events.push(e));
    const seen = events.map((e) => [e.phase, e.repo, e.adapter, e.done, e.total]);
    assert.deepEqual(seen, [
      ["lookup", "org/lora", null, undefined, undefined],
      ["lookup", "org/base", "org/lora", undefined, undefined],
      ["config", "org/base", "org/lora", undefined, undefined],
      ["headers", "org/base", "org/lora", 0, 2],
      ["headers", "org/base", "org/lora", 1, 2],
      ["headers", "org/base", "org/lora", 2, 2],
    ]);
  });

  it("returns an empty tensor map when there are no safetensors", async () => {
    fakeHf({
      "api/models/org/bin": json({ siblings: [{ rfilename: "config.json" }, { rfilename: "pytorch_model.bin" }] }),
      "org/bin/resolve/main/config.json": json(text),
    });
    assert.equal((await fetchModel("org/bin")).tensors.size, 0);
  });

  it("maps failures to typed errors", async () => {
    fakeHf({
      "api/models/org/gated": json({ gated: "auto", siblings: [{ rfilename: "config.json" }] }),
      "org/gated/resolve/main/config.json": new Response("", { status: 401 }),
      "api/models/org/private": new Response("", { status: 401 }),
      "api/models/org/odd": json({ siblings: [{ rfilename: "config.json" }] }),
      "org/odd/resolve/main/config.json": json({ model_type: "mamba" }),
    });
    const kindOf = (repo) => fetchModel(repo).then(() => "ok", (e) => e.kind);
    assert.equal(await kindOf("org/gated"), "gated");
    assert.equal(await kindOf("org/private"), "not_found");
    assert.equal(await kindOf("org/missing"), "not_found");
    assert.equal(await kindOf("org/odd"), "unsupported");
    globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
    assert.equal(await kindOf("org/any"), "network");
  });

  it("rejects a malformed safetensors header and a server that ignores Range", async () => {
    const bad = { x: { dtype: "F32", shape: [-1], data_offsets: [0, 1] } };
    fakeHf({
      "api/models/org/bad": json({ siblings: [{ rfilename: "config.json" }, { rfilename: "model.safetensors" }] }),
      "org/bad/resolve/main/config.json": json(text),
      "org/bad/resolve/main/model.safetensors": () => part(safetensors(bad)),
    });
    await assert.rejects(fetchModel("org/bad"), (e) => e.kind === "bad_data");
    fakeHf({
      "api/models/org/full": json({ siblings: [{ rfilename: "config.json" }, { rfilename: "model.safetensors" }] }),
      "org/full/resolve/main/config.json": json(text),
      "org/full/resolve/main/model.safetensors": () => new Response(safetensors(header), { status: 200 }),
    });
    await assert.rejects(fetchModel("org/full"), (e) => e.kind === "bad_data");
  });
});

describe("sliding-window layer patterns without layer_types", () => {
  const types = (extra) => buildArch(source({ ...BASE, num_hidden_layers: 8, ...extra })).layers.map((l) => l.attnType);
  const full = (list) => list.flatMap((t, i) => (t === "full_attention" ? [i] : []));

  it("global_attention_every_n_layers makes every n-th layer global, counting from 1 (Ergo)", () => {
    const list = types({ global_attention_every_n_layers: 4, local_attention_window: 512 });
    assert.deepEqual(full(list), [3, 7]);
    assert.equal(list.filter((t) => t === "sliding_attention").length, 6);
  });
  it("reads the window from local_attention_window when sliding_window is absent", () => {
    const arch = buildArch(source({ ...BASE, global_attention_every_n_layers: 4, local_attention_window: 512 }));
    assert.equal(arch.slidingWindow, 512);
  });
  it("interleave with a period makes layers at multiples of the period global (Motif)", () => {
    const list = types({ use_sliding_window: true, sliding_window: 128, sliding_window_pattern: "interleave", sliding_window_period: 4 });
    assert.deepEqual(full(list), [0, 4]);
  });
});


describe("shared cases with the Python self-check (fixtures/arch-cases.json)", () => {
  const { base, cases } = JSON.parse(readFileSync(new URL("../fixtures/arch-cases.json", import.meta.url), "utf8"));
  const read = {
    layerTypes: (arch) => arch.layers.map((l) => l.attnType),
    attn: (arch) => arch.attn,
    headDim: (arch) => arch.dims.headDim,
    vHeadDim: (arch) => arch.dims.vHeadDim,
    kvLatent: (arch) => arch.dims.kvLatent,
    params: (arch) => Object.fromEntries(Object.entries(arch.params.byPart).filter(([, n]) => n)),
    activeCore: (arch) => arch.params.activeCore,
  };
  for (const c of cases) {
    it(c.name, () => {
      const config = { ...base, ...c.config };
      const tensors = new Map(Object.entries(c.tensors ?? {}).map(([name, [dtype, shape]]) => [name, { dtype, shape }]));
      const arch = buildArch({ repo: "org/Case", config, rawConfig: config, tensors });
      for (const [key, want] of Object.entries(c.expect)) assert.deepEqual(read[key](arch), want, key);
    });
  }
});
