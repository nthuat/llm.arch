import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf, sourceOf } from "../fixtures/models.js";
import { buildArch } from "./arch.js";
import { ATTN_TYPE, attentionSummary, attnNames, glossOf, kindLegend, kindName, positionsSummary } from "./names.js";

const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
const plain = archOf("Qwen__Qwen3-0.6B");

describe("the overview's attention and positions rows", () => {
  it("names each kind of a hybrid model with its layers and its own heads, and leaves a one-kind model's row as it was", () => {
    assert.equal(attentionSummary(qwen4), "Gated DeltaNet ×30: 16 q/k and 32 v heads of 128; QSA ×10: GQA, 16 Q / 2 KV heads, head dim 256");
    assert.equal(attentionSummary(plain), "GQA, 16 Q / 8 KV heads, head dim 128");
  });
  it("says where a hybrid model's positions apply, with M-RoPE's sections, and that its Gated DeltaNet layers have none", () => {
    assert.equal(positionsSummary(qwen4), "Partial RoPE (M-RoPE 11/11/10) in the QSA layers; none in the Gated DeltaNet layers");
    assert.equal(positionsSummary(archOf("Qwen__Qwen3-Next-80B-A3B-Instruct")), "Partial RoPE in the full attention layers; none in the Gated DeltaNet layers");
    assert.equal(positionsSummary(plain), "RoPE");
    assert.equal(positionsSummary(archOf("upstage__Solar-Open2-250B")), "NoPE", "KDA's code was not read for this");
  });
});

describe("names", () => {
  it("names Qwen4's softmax layers QSA from the config alone, as the side panel's heading and the layer ruler say them", () => {
    const bare = archOf("Qwen__Qwen4-35B-A3B", { configOnly: true });
    assert.equal(kindName(bare, "full_attention"), "QSA");
    assert.equal(kindName(qwen4, "full_attention"), "QSA");
    assert.equal(kindName(bare, "linear_attention"), "Gated DeltaNet");
    assert.equal(kindName(plain, "full_attention"), null, "a kind no mechanism covers keeps its own name");
  });
  it("names a pattern kind by the mechanism that covers it", () => {
    assert.equal(kindName(qwen4, "linear_attention"), "Gated DeltaNet");
    assert.equal(kindName(qwen4, "full_attention"), "QSA");
    assert.equal(kindName(plain, "full_attention"), null);
  });

  it("names and counts each attention kind for the layer ruler's legend", () => {
    assert.deepEqual(kindLegend(qwen4), [
      { type: "linear_attention", name: "Gated DeltaNet", count: 30 },
      { type: "full_attention", name: "QSA", count: 10 },
    ]);
    assert.deepEqual(kindLegend(plain), [{ type: "full_attention", name: "full attention", count: 28 }]);
  });

  it("names Gated DeltaNet from the config alone, as the start page cards read it", () => {
    for (const id of ["Qwen__Qwen3-Next-80B-A3B-Instruct", "Qwen__Qwen4-35B-A3B"]) {
      assert.equal(attnNames(archOf(id, { configOnly: true }), "linear_attention").long, "Gated DeltaNet", id);
    }
  });

  it("names Kimi Delta Attention from the config alone, by its linear_attn_config", () => {
    for (const id of ["upstage__Solar-Open2-250B", "moonshotai__Kimi-Linear-48B-A3B-Instruct"]) {
      assert.equal(attnNames(archOf(id, { configOnly: true }), "linear_attention").long, "Kimi Delta Attention (KDA)", id);
    }
  });

  it("leaves a linear layer generic when neither the config nor the tensors name it", () => {
    const { config } = sourceOf("upstage__Solar-Open2-250B");
    const { linear_attn_config, kda_use_full_proj, kda_allow_neg_eigval, ...bare } = config;
    assert.equal(attnNames(buildArch({ repo: "x/y", config: bare, rawConfig: bare, tensors: new Map() }), "linear_attention").long, "Linear attention");
  });

  it("names Kimi-Linear's kda_layers Kimi Delta Attention and the rest full attention", () => {
    assert.deepEqual(kindLegend(archOf("moonshotai__Kimi-Linear-48B-A3B-Instruct")), [
      { type: "linear_attention", name: "KDA", count: 20 },
      { type: "full_attention", name: "full attention", count: 7 },
    ]);
    assert.equal(attnNames(archOf("moonshotai__Kimi-Linear-48B-A3B-Instruct"), "full_attention").long, "Multi-head latent attention");
  });

  it("names StarCoder2's layers sliding-window attention, since its window applies to every layer", () => {
    const starcoder = archOf("bigcode__starcoder2-3b");
    assert.deepEqual(kindLegend(starcoder), [{ type: "sliding_attention", name: "sliding attention", count: 30 }]);
    assert.equal(glossOf(starcoder, 0).attn, "reads only the last 4,096 tokens");
  });

  it("titles the attention box by the kind and gives a run block a short name", () => {
    assert.deepEqual(attnNames(qwen4, "full_attention"), { long: "Qwen Sparse Attention", short: "QSA" });
    assert.deepEqual(attnNames(qwen4, "linear_attention"), { long: "Gated DeltaNet", short: "Gated DeltaNet" });
    assert.equal(attnNames(plain, "full_attention").long, "Grouped-query attention");
    assert.equal(attnNames(archOf("openai__gpt-oss-20b"), "full_attention").short, "Full attention");
    assert.equal(ATTN_TYPE.sliding_attention, "Sliding window");
  });

  it("glosses each box in plain words that fit inside it", () => {
    assert.equal(glossOf(qwen4, 0).attn, "reads a fixed-size running state");
    assert.equal(glossOf(qwen4, 3).ffn, "each token gets 8 experts");
    assert.equal(glossOf(qwen4, 3).attn, "reads top blocks + newest tokens", "the unfinished block's tokens are read outside the budget");
    assert.equal(glossOf(plain, 0).ffn, "works on each token on its own");
    assert.equal(glossOf(archOf("openai__gpt-oss-20b"), 0).attn, "reads only the last 128 tokens");
    assert.equal(glossOf(archOf("deepseek-ai__DeepSeek-V3"), 3).attn, "reads a compressed cache");
    for (const id of MODEL_IDS) {
      const arch = archOf(id);
      for (const layer of [0, arch.layers.length - 1]) {
        for (const [part, gloss] of Object.entries(glossOf(arch, layer))) assert.ok(gloss.length <= 32, `${id} ${part}: ${gloss}`);
      }
    }
  });
});
