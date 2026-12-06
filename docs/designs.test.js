import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { archOf } from "../fixtures/models.js";
import { BLOCKS } from "./arch.js";
import { changes, designOf, designsOf, layerList } from "./designs.js";

// designs.js reads only layers, mechanisms, pos, attn and block, so the fixtures are built from those.
const mech = (id, name, short, layers) => ({ id, name, short, layers });
const range = (n) => [...Array(n).keys()];
const make = ({ n, attnType = () => "full_attention", mlpType = () => "dense", mechanisms = [], pos = "RoPE", attn = "GQA" }) => ({
  layers: range(n).map((index) => ({ index, attnType: attnType(index), mlpType: mlpType(index) })),
  mechanisms, pos, attn, block: BLOCKS.sequential,
});

const qwen4 = (() => {
  const full = range(40).filter((i) => i % 4 === 3);
  const linear = range(40).filter((i) => i % 4 !== 3);
  return make({
    n: 40, mlpType: () => "moe", pos: "Partial RoPE",
    attnType: (i) => (i % 4 === 3 ? "full_attention" : "linear_attention"),
    mechanisms: [
      mech("gated_deltanet", "Gated DeltaNet", "GDN", linear),
      mech("sparse_attention", "Qwen Sparse Attention (QSA)", "QSA", full),
      mech("qk_norm", "QK-Norm", "QK-Norm", full),
      mech("partial_rope", "Partial RoPE", "pRoPE", full),
      mech("hyper_connections", "Gated Residual (GR)", "GR", range(40)),
      mech("ngram_embedding", "N-gram embedding", "N-gram", [1]),
    ],
  });
})();

describe("designsOf", () => {
  it("splits a hybrid model into the layers that draw the same diagram", () => {
    const [first, , third] = designsOf(qwen4);
    assert.equal(designsOf(qwen4).length, 3);
    assert.deepEqual(third.layers, range(40).filter((i) => i % 4 === 3));
    assert.equal(first.layers.length, 29);
    assert.equal(first.layers[0], 0);
    assert.equal(first.label, "Gated DeltaNet → MoE");
    assert.equal(third.label, "QSA → MoE");
  });

  it("gives the one layer that holds the n-gram input its own design, named like its neighbours", () => {
    const [plain, holder] = designsOf(qwen4);
    assert.deepEqual(holder.layers, [1]);
    assert.equal(holder.label, plain.label);
    assert.equal(designOf(qwen4, 0), plain);
    assert.equal(designOf(qwen4, 1), holder);
  });

  it("ignores a mechanism the diagram draws on every layer, such as extra embedding tables", () => {
    const tables = { ...qwen4, mechanisms: qwen4.mechanisms.filter((m) => m.id !== "ngram_embedding").concat(mech("extra_embedding", "N-gram or per-layer embedding", "N-gram", [1])) };
    assert.equal(designsOf(tables).length, 2);
    assert.equal(designOf(tables, 1).layers.includes(0), true);
  });

  it("says what sets each design apart", () => {
    const [first, holder, third] = designsOf(qwen4);
    assert.deepEqual(first.traits, ["recurrent state, no KV cache", "no RoPE"]);
    assert.deepEqual(holder.traits, ["recurrent state, no KV cache", "no RoPE", "N-gram embedding"]);
    assert.deepEqual(third.traits, ["sparse attention", "QK-Norm", "partial RoPE"]);
  });

  it("gives a model with one design a single design", () => {
    const qwen3 = make({ n: 28, mechanisms: [mech("qk_norm", "QK-Norm", "QK-Norm", range(28))] });
    const designs = designsOf(qwen3);
    assert.equal(designs.length, 1);
    assert.equal(designs[0].layers.length, 28);
    assert.deepEqual(designs[0].traits, []);
  });

  it("gives the leading dense layers of a DeepSeek-like model their own design", () => {
    const deepseek = make({ n: 61, attn: "MLA", mlpType: (i) => (i < 3 ? "dense" : "moe"), mechanisms: [mech("mla", "MLA", "MLA", range(61))] });
    const [dense, moe] = designsOf(deepseek);
    assert.deepEqual(dense.layers, [0, 1, 2]);
    assert.equal(moe.layers.length, 58);
    assert.equal(dense.label, "MLA → Dense FFN");
    assert.deepEqual([dense.traits, moe.traits], [["dense feed-forward"], ["MoE feed-forward"]]);
  });

  it("joins the names with + when attention and the feed-forward block run side by side (Phi-2)", () => {
    assert.equal(designsOf(archOf("microsoft__phi-2"))[0].label, "Full attention + Dense FFN");
    assert.equal(designsOf(archOf("Qwen__Qwen3-0.6B"))[0].label, "Full attention → Dense FFN");
  });

  it("finds the design of a layer", () => {
    assert.equal(designOf(qwen4, 7).label, "QSA → MoE");
    assert.equal(designOf(qwen4, 6).label, "Gated DeltaNet → MoE");
  });
});

describe("changes", () => {
  it("names what a full-attention layer gains over a linear one, and what it loses the other way", () => {
    assert.deepEqual(changes(qwen4, 2, 3), ["a KV cache instead of a recurrent state", "sparse mask", "QK-Norm", "partial RoPE"]);
    assert.deepEqual(changes(qwen4, 3, 4), ["recurrent state instead of a KV cache", "no sparse mask", "no QK-Norm", "no RoPE"]);
  });

  it("is empty between layers of one design", () => {
    assert.deepEqual(changes(qwen4, 3, 7), []);
  });

  it("names the n-gram embedding a layer gains over its neighbour, and loses going back", () => {
    assert.deepEqual(changes(qwen4, 0, 1), ["N-gram embedding"]);
    assert.deepEqual(changes(qwen4, 1, 2), ["no N-gram embedding"]);
  });

  it("names the feed-forward change", () => {
    const m = make({ n: 4, mlpType: (i) => (i < 1 ? "dense" : "moe") });
    assert.deepEqual(changes(m, 0, 1), ["MoE feed-forward instead of dense"]);
  });
});

describe("layerList", () => {
  it("lists a few layers whole and a long run with an ellipsis", () => {
    assert.equal(layerList([3, 7]), "3, 7");
    assert.equal(layerList(range(30)), "0, 1, 2, …, 29");
  });
});
