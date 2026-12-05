import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { renderSvg } from "./diagram.js";
import { renderStepSvg, scatter } from "./stage.js";
import { stepsFor } from "./steps.js";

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
const arch = buildArch({
  repo: "org/Model", baseOf: null, config: CONFIG, rawConfig: CONFIG,
  tensors: new Map(Object.entries(SHAPES).map(([name, shape]) => [name, { dtype: "BF16", shape }])),
});
const steps = stepsFor(arch, CONFIG, 0, { position: 10 });
const draw = (idx, compact = false) => renderStepSvg(arch, { layer: 0, steps, idx, pos: 10, compact });

describe("step-through picture", () => {
  it("draws a different picture for every step, wide and compact", () => {
    for (const compact of [false, true]) {
      const pictures = steps.map((_, idx) => draw(idx, compact));
      assert.equal(new Set(pictures).size, steps.length);
      for (const svg of pictures) assert.doesNotMatch(svg, /undefined|NaN|\[object/);
    }
  });
  it("writes the shapes of the current step's operations on the stage", () => {
    const idx = steps.findIndex((s) => s.id === "attend");
    assert.ok(draw(idx).includes(steps[idx].ops[1].to));
    const ffn = steps.findIndex((s) => s.id === "ffn");
    assert.ok(draw(ffn).includes(steps[ffn].ops[2].to));
  });
  it("keeps the column's blocks clickable", () => {
    for (const part of ["embed", "norm1", "attn", "norm2", "ffn", "final_norm", "head"]) assert.ok(draw(3).includes(`data-part="${part}"`), part);
  });
  it("draws a step id it has no picture for as a chain of its operations", () => {
    const odd = [steps[0], { id: "brand_new", part: "attn", title: "New thing", ops: [{ label: "mystery_op", from: "a [1]", to: "b [2]" }] }, steps.at(-1)];
    const svg = renderStepSvg(arch, { layer: 0, steps: odd, idx: 1, pos: 10 });
    assert.ok(svg.includes("mystery_op") && svg.includes("b [2]"));
  });
});

describe("export", () => {
  it("carries no step state, whatever was last drawn on the page", () => {
    const before = renderSvg(arch, { layer: 0 });
    draw(4);
    const after = renderSvg(arch, { layer: 0 });
    assert.equal(after, before);
    assert.doesNotMatch(after, /s-active|s-done|class="trail"|step-view|Space Grotesk/);
    assert.ok(after.includes('fill="#fff"'));
  });
});

describe("scatter", () => {
  it("picks k distinct cells inside the grid", () => {
    for (const [k, n] of [[8, 128], [2, 4], [4, 4], [6, 64], [0, 16], [9, 4]]) {
      const picks = scatter(k, n);
      assert.equal(picks.length, Math.min(k, n));
      assert.equal(new Set(picks).size, picks.length);
      assert.ok(picks.every((i) => i >= 0 && i < n));
    }
  });
});
