import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { renderSvg } from "./diagram.js";
import { kindLegend, kindName } from "./effects.js";
import { layoutOf, place } from "./layout.js";
import { blockMask } from "./maskgen.js";
import { wrap } from "./textfit.js";

const CONFIG = {
  vocab_size: 100, hidden_size: 64, num_hidden_layers: 1, num_attention_heads: 4, num_key_value_heads: 2,
  head_dim: 16, intermediate_size: 128, max_position_embeddings: 1000,
};
const SHAPES = {
  "model.embed_tokens.weight": [100, 64], "model.norm.weight": [64], "lm_head.weight": [100, 64],
  "model.layers.0.input_layernorm.weight": [64], "model.layers.0.self_attn.q_proj.weight": [64, 64],
  "model.layers.0.self_attn.k_proj.weight": [32, 64], "model.layers.0.self_attn.v_proj.weight": [32, 64],
  "model.layers.0.self_attn.o_proj.weight": [64, 64], "model.layers.0.post_attention_layernorm.weight": [64],
  "model.layers.0.mlp.gate_proj.weight": [128, 64], "model.layers.0.mlp.up_proj.weight": [128, 64], "model.layers.0.mlp.down_proj.weight": [64, 128],
};
const plain = buildArch({
  repo: "org/Model", baseOf: null, config: CONFIG, rawConfig: CONFIG,
  tensors: new Map(Object.entries(SHAPES).map(([name, shape]) => [name, { dtype: "BF16", shape }])),
});

const mech = (id, short, layers, facts, extra = {}) => ({ id, name: extra.name ?? short, short, layers, facts, evidence: [], explain: `${short} explained in a few words.`, ref: "test", ...extra });
const QSA_LAYERS = [3, 7];
const GDN_LAYERS = [0, 1, 2, 4, 5, 6];
/** Eight layers in the 3:1 pattern of Qwen4: linear, linear, linear, full. */
const qwen4 = {
  ...plain,
  layers: Array.from({ length: 8 }, (_, index) => ({ ...plain.layers[0], index, attnType: QSA_LAYERS.includes(index) ? "full_attention" : "linear_attention" })),
  mechanisms: [
    mech("qk_norm", "QK-Norm", QSA_LAYERS, { normWidth: 16 }),
    mech("partial_rope", "pRoPE", QSA_LAYERS, { rotatedDims: 4, headDim: 16 }, { name: "Partial RoPE" }),
    mech("gated_deltanet", "GDN", GDN_LAYERS, { qkHeads: 2, vHeads: 4, qkHeadDim: 8, vHeadDim: 8, convKernel: 4 }, { name: "Gated DeltaNet" }),
    mech("sparse_attention", "QSA", QSA_LAYERS, { tokenBudget: 64, blockSize: 4, budgetBlocks: 16, indexerHeads: 2, indexerKvHeads: 1, indexerHeadDim: 8 }, { name: "Qwen Sparse Attention (QSA)" }),
    mech("hyper_connections", "GR", null, { branches: 4, bottleneckRank: 8 }, { name: "Gated Residual (GR)" }),
    mech("ngram_embedding", "N-gram", [1], { ngramOrders: "2 to 3", tableParams: 2e9, configLayerIds: "2" }, { name: "N-gram embedding" }),
    mech("output_gate", "Gate", QSA_LAYERS, { activation: "sigmoid", granularity: "per channel" }, { name: "Attention output gate" }),
  ],
};
const painters = Object.fromEntries(["gr", "sparseMask", "mla", "deltanet"].map((id) => [id, () => `<g data-inset="${id}"/>`]));
const layout = (arch, layer) => layoutOf(arch, layer, painters);
const row = (l, id) => l.rows.find((r) => r.id === id);
const insetIds = (l) => l.insets.map((s) => s.id.split(":")[0]);
const calloutText = (l) => l.callouts.flatMap((c) => c.lines).join("\n");

describe("a model with no mechanisms", () => {
  it("keeps the plain layout", () => {
    const l = layout(plain, 0);
    assert.equal(row(l, "norm1").label, "RMSNorm 1");
    assert.equal(row(l, "add1").kind, "add");
    assert.deepEqual(l.sides.map((s) => s.id), ["rope"]);
    assert.deepEqual(l.tags, []);
  });
});

describe("effects of detected mechanisms", () => {
  const attention = layout(qwen4, 3);
  const linear = layout(qwen4, 0);

  it("draws QK-Norm and the partial RoPE box beside a softmax layer only", () => {
    assert.deepEqual(attention.sides.map((s) => s.id), ["qknorm", "rope"]);
    assert.match(attention.sides[1].label, /Partial RoPE/);
    assert.match(attention.sides[1].label, /4 of 16/);
    assert.deepEqual(linear.sides, []);
  });

  it("names the attention row by the mechanism that runs in the selected layer", () => {
    assert.match(row(attention, "attn").label, /Sparse/);
    assert.match(row(linear, "attn").label, /Gated DeltaNet/);
  });

  it("puts the real head counts in the callout", () => {
    assert.match(calloutText(linear), /\[2\] QK heads/);
    assert.match(calloutText(linear), /\[4\] V heads/);
    assert.match(calloutText(attention), /QSA:/);
    assert.match(calloutText(attention), /\[64\] tokens/);
  });

  it("replaces every norm and add with the input-mix and inject rows and a branch count", () => {
    for (const l of [attention, linear]) {
      assert.equal(row(l, "norm1").label, "GR input mix (RMSNorm)");
      assert.equal(row(l, "norm2").label, "GR input mix (RMSNorm)");
      assert.equal(row(l, "final_norm").label, "Final GR input mix (RMSNorm)");
      assert.equal(row(l, "add1").label, "GR inject");
      assert.equal(row(l, "add2").kind, "box");
      assert.equal(l.tags[0].text, "4 parallel residual streams");
      assert.ok(l.skips.every((s) => s.read));
    }
  });

  it("adds each inset only where its mechanism is detected for the layer", () => {
    assert.deepEqual(insetIds(attention).sort(), ["gr", "sparseMask", "swiglu"]);
    assert.deepEqual(insetIds(linear).sort(), ["deltanet", "gr", "swiglu"]);
    assert.deepEqual(insetIds(layout(plain, 0)), ["swiglu"]);
  });

  it("shows the n-gram table on every layer", () => {
    for (const l of [attention, linear]) assert.match(calloutText(l), /\[2\.00B\] params/);
    assert.match(calloutText(attention), /orders \[2 to 3\]/);
  });

  it("keeps the context callout attached when the RoPE box is dropped", () => {
    const c = linear.callouts.find((x) => x.lines.some((line) => /context length/.test(line)));
    assert.equal(c.anchor, "attn");
    assert.doesNotThrow(() => place(linear));
  });

  it("names pattern kinds by mechanism", () => {
    assert.equal(kindName(qwen4, "linear_attention"), "Gated DeltaNet");
    assert.equal(kindName(qwen4, "full_attention"), "QSA");
    assert.equal(kindName(plain, "full_attention"), null);
  });

  it("lists the pattern by the layer numbers of the strip and marks the selected layer", () => {
    const arch = { ...qwen4, pattern: { cycle: ["linear_attention", "linear_attention", "linear_attention", "full_attention"], repeat: 2, ratio: "3:1" } };
    const svg = renderSvg(arch, { layer: 3, theme: "light" });
    assert.match(svg, /Layers 0, 4: Gated DeltaNet/);
    assert.match(svg, /Layers 3, 7: QSA/);
    assert.match(svg, /← layer 3</);
    assert.doesNotMatch(svg, /Layer 4:/);
  });

  it("names and counts each attention kind for the layer strip's legend", () => {
    assert.deepEqual(kindLegend(qwen4), [
      { type: "linear_attention", name: "Gated DeltaNet", count: 6 },
      { type: "full_attention", name: "QSA", count: 2 },
    ]);
    assert.deepEqual(kindLegend(plain), [{ type: "full_attention", name: "full attention", count: 1 }]);
  });

  it("leaves the layer-pattern panel out of the page view, where the layer strip shows the pattern", () => {
    const arch = { ...qwen4, pattern: { cycle: ["linear_attention", "linear_attention", "linear_attention", "full_attention"], repeat: 2, ratio: "3:1" } };
    assert.match(renderSvg(arch, { layer: 3 }), /3:1 ratio/);
    assert.doesNotMatch(renderSvg(arch, { layer: 3, theme: "night", strip: true }), /3:1 ratio/);
  });

  it("adds the sandwich norm rows between the sublayers and their adds", () => {
    const sandwich = { ...plain, mechanisms: [mech("sandwich_norm", "Sandwich", null, {})] };
    const l = layout(sandwich, 0);
    const ids = l.rows.map((r) => r.id);
    assert.ok(ids.indexOf("post_attn") === ids.indexOf("attn") + 1);
    assert.ok(ids.indexOf("post_ffn") === ids.indexOf("ffn") + 1);
    const p = place(l);
    assert.equal(p.links.length, l.rows.length - 1);
  });
});

describe("placing the effects", () => {
  const p = place(layout(qwen4, 3));

  it("stacks side boxes on one row without overlap, each arrow inside the row", () => {
    const [a, b] = p.sides;
    assert.ok(a.y + a.h / 2 < b.y - b.h / 2);
    const attn = p.rows.find((r) => r.id === "attn");
    for (const s of p.sides) assert.ok(s.y >= attn.top && s.y <= attn.bottom);
  });

  it("keeps insets on the canvas and out of each other", () => {
    for (const s of p.insets) {
      assert.ok(s.x + s.w <= p.width && s.y + s.h <= p.height, s.id);
    }
    for (const [i, a] of p.insets.entries()) {
      for (const b of p.insets.slice(i + 1)) {
        const apart = a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
        assert.ok(apart, `${a.id} overlaps ${b.id}`);
      }
    }
  });

  it("keeps the canvas width when the selected layer changes", () => {
    const moeLayers = qwen4.layers.map((l) => ({ ...l, mlpType: "moe" }));
    const long = qwen4.mechanisms.map((m) => ({ ...m, explain: "A long explanation of the mechanism. ".repeat(12) }));
    const arch = { ...qwen4, layers: moeLayers, moe: { experts: 16, active: 2, shared: 1 }, mechanisms: long,
      pattern: { cycle: ["linear_attention", "linear_attention", "linear_attention", "full_attention"], repeat: 2, ratio: "3:1" } };
    const widths = [0, 3].map((i) => place(layout(arch, i)).width);
    assert.equal(widths[0], widths[1]);
  });

  it("orders stacked insets by their anchor rows so leaders do not cross", () => {
    const anchored = p.insets.filter((s) => s.anchorRow && s.x === p.insets[0].x);
    for (let i = 1; i < anchored.length; i++) assert.ok(anchored[i].anchorRow.y >= anchored[i - 1].anchorRow.y);
  });

  it("keeps the step-through trail: every waypoint has a block and a hop", () => {
    for (const layer of [0, 3]) {
      const q = place(layout(qwen4, layer));
      for (const id of ["tok", "embed", "norm1", "attn", "add1", "norm2", "ffn", "add2", "final_norm", "head", "out"]) {
        assert.equal(q.blocks[id].length, 4, id);
        assert.ok(q.hops[id][0] > q.hops[id][1], id);
      }
    }
  });
});

describe("the mask drawn for sparse attention", () => {
  it("lets each query see its own visible tokens and never a later one", () => {
    const { rows, block } = blockMask(4);
    rows.forEach((row, q) => row.forEach((hit, k) => {
      if (k > q && Math.floor(k / block) === Math.floor(q / block)) assert.equal(hit, false);
      if (k === q) assert.equal(hit, true);
    }));
  });

  it("keeps whole earlier blocks only", () => {
    const { rows, block } = blockMask(4);
    rows.forEach((row, q) => {
      for (let b = 0; b < Math.floor(q / block); b++) {
        const hits = row.slice(b * block, (b + 1) * block).filter(Boolean).length;
        assert.ok(hits === 0 || hits === block);
      }
    });
  });

  it("falls back to token-level selection when there are no blocks", () => {
    assert.equal(blockMask(undefined).block, 1);
  });
});

describe("text fitting", () => {
  it("wraps words without dropping any", () => {
    const text = "one two three four five six seven eight nine ten";
    const lines = wrap(text, 10, 80);
    assert.equal(lines.join(" "), text);
    assert.ok(lines.length > 1);
  });
});
