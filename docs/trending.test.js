import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { candidatesOf, cardOf, compactParams, dedupeByType, specialOf, summaryOf } from "./trending.js";
import { archOf as fixtureArch, sourceOf } from "../fixtures/models.js";

const qwen4Bare = fixtureArch("Qwen__Qwen4-35B-A3B", { configOnly: true });

// Trimmed from the live API response of 2026-12-05: one entry per reason a model is kept or dropped.
const model = (id, extra = {}) => ({
  id, gated: false, likes: 10, trendingScore: 100, safetensors: { total: 1e9 }, tags: [], pipeline_tag: "text-generation", ...extra,
});
const live = [
  model("Qwen/Qwen4-35B-A3B", { pipeline_tag: "image-text-to-text", trendingScore: 4349, likes: 4841, safetensors: { total: 56823261843 } }),
  model("unsloth/Qwen4-35B-A3B-GGUF", { safetensors: undefined, tags: ["base_model:quantized:Qwen/Qwen4-35B-A3B"] }),
  model("kandinskylab/Kandinsky-ImageSR-2.0", { pipeline_tag: "image-to-image" }),
  model("google/medgemma-2-26B-A4B-it", { gated: "manual" }),
  model("LumineResearch/Lumine2", { tags: ["base_model:finetune:Qwen/Qwen3.5-9B"] }),
  model("Qwen/Qwen4-35B-A3B-FP8", { tags: ["base_model:quantized:Qwen/Qwen4-35B-A3B"] }),
  model("amazon/Ergo", { tags: ["base_model:finetune:Amazon/Ergo-Base"] }),
];

describe("candidatesOf", () => {
  const kept = candidatesOf(live);

  it("keeps open text models with weights, in API order", () => {
    assert.deepEqual(kept.map((c) => c.repo), ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8", "amazon/Ergo"]);
  });
  it("carries what the card needs", () => {
    assert.deepEqual(kept[0], { repo: "Qwen/Qwen4-35B-A3B", params: 56823261843, trendingScore: 4349, likes: 4841, pipeline: "image-text-to-text" });
  });
  it("drops copies of another organization's model but keeps the organization's own variants", () => {
    assert.ok(!kept.some((c) => c.repo.startsWith("unsloth/") || c.repo.startsWith("LumineResearch/")));
    assert.ok(kept.some((c) => c.repo === "Qwen/Qwen4-35B-A3B-FP8"));
    assert.ok(kept.some((c) => c.repo === "amazon/Ergo"), "the org match ignores case");
  });
  it("does not choke on an entry without tags", () => {
    assert.equal(candidatesOf([{ ...model("a/b"), tags: undefined }]).length, 1);
  });
});

const config = (extra) => ({
  hidden_size: 256, num_hidden_layers: 8, num_attention_heads: 8, num_key_value_heads: 2, vocab_size: 1000,
  intermediate_size: 512, max_position_embeddings: 131072, ...extra,
});
const archOf = (repo, cfg) => buildArch({ repo, baseOf: null, config: cfg, rawConfig: cfg, tensors: new Map() });
const candidate = (repo) => ({ repo, params: 3e9, trendingScore: 1, likes: 1, pipeline: "text-generation" });

describe("cardOf", () => {
  it("describes a dense, one-design model", () => {
    const card = cardOf(candidate("acme/Plain-3B"), archOf("acme/Plain-3B", config({})), 4, "plain");
    assert.equal(card.org, "acme");
    assert.equal(card.name, "Plain-3B");
    assert.equal(card.rank, 4);
    assert.equal(card.modelType, "plain");
    assert.equal(card.layers, 8);
    assert.equal(card.designs.length, 1);
    assert.equal(card.main, card.designs[0]);
    assert.equal(card.moe, null);
    assert.equal(card.context, 131072);
    assert.equal(card.attn, "GQA");
  });

  it("refuses a config that has no layers to draw", () => {
    assert.throws(() => cardOf(candidate("a/b"), { layers: [], dims: {}, moe: null, mechanisms: [] }, 1, "t"), /no decoder layers/);
  });

  it("picks the design with the most layers as main, and reports the experts of a MoE", () => {
    const layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
    const arch = archOf("acme/Mix", config({ layer_types, sliding_window: 512, num_experts: 64, num_experts_per_tok: 4, moe_intermediate_size: 128 }));
    const card = cardOf(candidate("acme/Mix"), arch, 1, "mix");
    assert.equal(card.designs.length, 2);
    assert.equal(card.main.layers.length, 6);
    assert.deepEqual(card.moe, { experts: 64, active: 4 });
  });

  it("has no context when the config gives none", () => {
    const { max_position_embeddings, ...rest } = config({});
    assert.equal(cardOf(candidate("a/b"), archOf("a/b", rest), 1, "t").context, null);
  });
});

describe("dedupeByType", () => {
  it("keeps the first card of each model type, in order", () => {
    const cards = [{ repo: "a/1", modelType: "x" }, { repo: "a/2", modelType: "y" }, { repo: "a/3", modelType: "x" }];
    assert.deepEqual(dedupeByType(cards).map((c) => c.repo), ["a/1", "a/2"]);
  });
});

describe("summaryOf", () => {
  const design = (label, n, attnType = "full_attention") => ({ label, attnType, layers: Array(n).fill(0) });
  const texts = (card) => summaryOf(card).map((p) => p.text);
  it("gives the label of a single design", () => {
    assert.deepEqual(texts({ designs: [design("GQA → SwiGLU", 32)] }), ["GQA → SwiGLU"]);
  });
  it("lists each design with its layer count, by attention name when those differ", () => {
    assert.deepEqual(texts({ designs: [design("Gated DeltaNet → MoE", 30), design("QSA → MoE", 10)] }), ["Gated DeltaNet ×30", "QSA ×10"]);
  });
  it("reads the attention name of a parallel design too", () => {
    assert.deepEqual(texts({ designs: [design("MHA + Dense FFN", 3), design("Sliding window + Dense FFN", 9)] }), ["MHA ×3", "Sliding window ×9"]);
  });
  it("keeps the full label when the attention names alone would collide", () => {
    assert.deepEqual(texts({ designs: [design("GQA → Dense FFN", 3), design("GQA → MoE", 37)] }), ["GQA → Dense FFN ×3", "GQA → MoE ×37"]);
  });
  it("calls Qwen4's softmax layers QSA on its start card, read from the config alone as the start page reads it", () => {
    const { config } = sourceOf("Qwen__Qwen4-35B-A3B");
    const card = cardOf(candidate("Qwen/Qwen4-35B-A3B"), qwen4Bare, 1, config.model_type);
    assert.deepEqual(texts(card), ["Gated DeltaNet ×30", "QSA ×10"]);
  });
  it("carries each design's attention type for its swatch", () => {
    const parts = summaryOf({ designs: [design("Gated DeltaNet → MoE", 30, "linear_attention"), design("QSA → MoE", 10)] });
    assert.deepEqual(parts.map((p) => p.kind), ["linear_attention", "full_attention"]);
  });
});

describe("compactParams", () => {
  it("keeps at most three digits", () => {
    assert.deepEqual([56823261843, 1105550933760, 3340000000, 15002556640, 275493760, 210619581312].map(compactParams),
      ["56.8B", "1.1T", "3.3B", "15B", "275M", "211B"]);
  });
});

describe("specialOf", () => {
  const plain = cardOf(candidate("acme/Plain-3B"), archOf("acme/Plain-3B", config({})), 1, "plain");
  it("shows the basics of a model whose layers all draw alike", () => {
    assert.deepEqual(specialOf(plain), { text: "GQA · RoPE · 131k context", plain: true });
  });
  it("shows the traits of the main design when it has some", () => {
    const traits = ["recurrent state, no KV cache", "no RoPE"];
    assert.deepEqual(specialOf({ ...plain, main: { ...plain.main, traits } }), { text: traits.join(" · "), plain: false });
  });
});
