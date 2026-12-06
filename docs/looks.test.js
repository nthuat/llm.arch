import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf } from "../fixtures/models.js";
import { LOOKS, blockAt, collect, looksAt, mechanismAt } from "./looks.js";

const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
const gptOss = archOf("openai__gpt-oss-20b");
const ids = (arch, layer) => looksAt(arch, layer).map(({ m }) => m.id);
const text = (facts) => facts.map((f) => f.text.replace(/[[\]{}]/g, "")).join(" ");

describe("looksAt", () => {
  it("lists the mechanisms of a softmax layer and of a linear layer separately", () => {
    assert.deepEqual(ids(qwen4, 3).filter((id) => id !== "hyper_connections"), ["sparse_attention", "qk_norm", "partial_rope", "output_gate"]);
    assert.deepEqual(ids(qwen4, 0).filter((id) => id !== "hyper_connections"), ["gated_deltanet"]);
    assert.deepEqual(ids(qwen4, 1).filter((id) => id !== "hyper_connections"), ["gated_deltanet", "ngram_embedding"]);
  });

  it("draws a global mechanism on every layer, and joins the sliding window to a sliding layer", () => {
    const tables = { ...qwen4, mechanisms: [{ id: "extra_embedding", name: "N-gram or per-layer embedding", short: "N-gram", layers: [1], facts: { tableParams: 5e9 } }] };
    for (const layer of [0, 3, 39]) assert.deepEqual(collect(tables, layer, "embed"), [" · + n-gram 5.00B"]);
    assert.ok(ids(gptOss, 0).includes("sliding_window"));
    assert.ok(!ids(gptOss, 1).includes("sliding_window"));
  });

  it("gives the pills of each layer in a fixed order", () => {
    assert.deepEqual(collect(qwen4, 3, "tag"), ["QK-Norm", "pRoPE 64/256", "gate σ"]);
    assert.deepEqual(collect(gptOss, 0, "tag"), ["window 128", "sinks 64"]);
    assert.deepEqual(collect(qwen4, 0, "tag"), []);
  });

  it("says the mask for sparse attention and the state for linear attention", () => {
    assert.equal(looksAt(qwen4, 3).find(({ look }) => look.inset === "mask").m.id, "sparse_attention");
    assert.equal(looksAt(qwen4, 0).find(({ look }) => look.inset === "state").m.id, "gated_deltanet");
    assert.ok(looksAt(qwen4, 3).every(({ look }) => look.inset !== "state"));
  });

  it("turns each fact into one plain sentence with the real numbers", () => {
    const facts = collect(qwen4, 3, "fact");
    assert.match(text(facts), /Each query reads its top 512 complete blocks of 4 \(2,048 tokens\), plus up to 3 tokens of its unfinished block\./);
    assert.match(text(facts), /turn only 64 of each head's 256 dims/);
    assert.match(text(collect(qwen4, 0, "fact").filter((f) => !f.panel)), /fixed state of 32 heads × 128 × 128 = 524,288 values/);
    assert.match(text(collect(gptOss, 0, "fact")), /last 128 tokens/);
  });

  it("sends the hyper-connection facts to the residual panel and the sandwich rows to the block", () => {
    assert.ok(collect(qwen4, 3, "fact").filter((f) => f.panel === "resid").length >= 2);
    const sandwich = { ...archOf("Qwen__Qwen3-0.6B"), mechanisms: [{ id: "sandwich_norm", name: "Sandwich norm", short: "Sandwich", layers: null, facts: {} }] };
    assert.deepEqual(collect(sandwich, 2, "rows").map((r) => r.after), ["attn", "ffn"]);
    assert.equal(collect(sandwich, 2, "rows")[0].label, "Post-attention RMSNorm");
  });

  it("finds a mechanism by id on a layer, and not on a layer it skips", () => {
    assert.equal(mechanismAt(qwen4, 3, "sparse_attention").short, "QSA");
    assert.equal(mechanismAt(qwen4, 0, "sparse_attention"), null);
  });

  it("builds every look of every model on every design's first layer without throwing, and with no empty text", () => {
    for (const id of MODEL_IDS) for (const config of [false, true]) {
      const arch = archOf(id, { configOnly: config });
      for (const layer of new Set([0, arch.layers.length >> 1, arch.layers.length - 1])) {
        for (const field of ["tag", "fact", "rows", "embed"]) {
          for (const item of collect(arch, layer, field)) {
            const s = typeof item === "string" ? item : item.text ?? item.label;
            assert.ok(s && !/undefined|NaN|null/.test(s), `${id} layer ${layer} ${field}: ${s}`);
          }
        }
      }
    }
  });
});

describe("numbers in facts", () => {
  it("writes every number of a thousand or more with its separators", () => {
    const text = collect(qwen4, 3, "fact").map((f) => f.text).join(" ");
    assert.match(text, /\[4,096\] wide/);
    assert.doesNotMatch(text, /\b\d{4,}\b/);
    for (const id of MODEL_IDS) {
      const arch = archOf(id);
      for (const layer of new Set([0, arch.layers.length >> 1, arch.layers.length - 1])) {
        for (const field of ["fact", "tag"]) {
          for (const item of collect(arch, layer, field)) {
            const s = typeof item === "string" ? item : item.text;
            assert.doesNotMatch(s, /(?<![\d,.])\d{4,}(?![\d,])/, `${id} layer ${layer} ${field}: ${s}`);
          }
        }
      }
    }
  });

  it("leaves a gate width the checkpoint gives as text as it is, and words its source as a sentence", () => {
    assert.match(collect(archOf("poolside__Laguna-S-2.1"), 0, "fact").map((f) => f.text).join(" "), /\[48 or 72\] wide/);
    assert.match(collect(archOf("Motif-Technologies__Motif-3"), 2, "fact").map((f) => f.text).join(" "), /The gate is projected from the q latent\./);
  });
});

describe("LOOKS", () => {
  it("marks only the tables with no module as global", () => {
    assert.deepEqual(Object.keys(LOOKS).filter((id) => LOOKS[id].global), ["extra_embedding"]);
  });
});

describe("a side input at the start of a layer", () => {
  it("is the n-gram embedding on layer 1 of Qwen4 and on no other layer", () => {
    const [input] = collect(qwen4, 1, "input");
    assert.equal(input.part, "ngram");
    assert.equal(input.title, "N-gram embedding");
    assert.equal(input.sub, "20.48B table · 2–3-grams × 8 heads");
    assert.equal(input.gloss, "hashes each token with the 1–2 before it");
    for (const layer of [0, 2, 3, 39]) assert.deepEqual(collect(qwen4, layer, "input"), []);
  });
  it("takes its numbers from the checkpoint, and writes ? for one it lacks", () => {
    const bare = { ...qwen4, mechanisms: qwen4.mechanisms.map((m) => (m.id === "ngram_embedding" ? { ...m, facts: {} } : m)) };
    assert.equal(collect(bare, 1, "input")[0].sub, "? table · n-grams × ? heads");
    const four = { ...qwen4, mechanisms: qwen4.mechanisms.map((m) => (m.id === "ngram_embedding" ? { ...m, facts: { ...m.facts, ngramSize: 4, hashHeadsPerOrder: 6 } } : m)) };
    assert.equal(collect(four, 1, "input")[0].sub, "20.48B table · 2–4-grams × 6 heads");
    assert.match(collect(four, 1, "input")[0].gloss, /the 1–3 before it/);
  });
  it("puts its part ahead of the block's stations on that layer only", () => {
    assert.deepEqual(blockAt(qwen4, 1).stations, ["ngram", "norm1", "attn", "add1", "norm2", "ffn", "add2"]);
    assert.equal(blockAt(qwen4, 0), qwen4.block);
    assert.deepEqual(blockAt(qwen4, 1).skips, qwen4.block.skips);
  });
});
