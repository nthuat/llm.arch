import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { renderSvg, thumbnailSvg } from "./diagram.js";
import { renderStepSvg } from "./stage.js";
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

// Inks only the night skin uses: its paper, its amber, its translucent white-on-dark text and its hot wash.
const NIGHT_INKS = ["#0b0d15", "#ffc53d", "#e9ebf5", "rgba(255,197,61"];
const noNightInks = (svg) => NIGHT_INKS.forEach((ink) => assert.ok(!svg.includes(ink), `unexpected night ink ${ink}`));

describe("page themes", () => {
  it("draws the day diagram with none of the night inks, and the night diagram with them", () => {
    noNightInks(renderSvg(arch, { theme: "day", part: "attn", strip: true }));
    assert.ok(renderSvg(arch, { theme: "night" }).includes("#0b0d15"));
  });

  it("draws every day step with none of the night inks", () => {
    steps.forEach((_, idx) => noNightInks(renderStepSvg(arch, { layer: 0, steps, idx, pos: 10, theme: "day" })));
    steps.forEach((_, idx) => noNightInks(renderStepSvg(arch, { layer: 0, steps, idx, pos: 10, theme: "day", compact: true })));
  });

  it("keeps the night step picture as the default", () => {
    const args = { layer: 0, steps, idx: 1, pos: 10 };
    assert.equal(renderStepSvg(arch, args), renderStepSvg(arch, { ...args, theme: "night" }));
    assert.ok(renderStepSvg(arch, args).includes("#ffc53d"));
  });

  it("draws the thumbnail in the theme it is given", () => {
    noNightInks(thumbnailSvg(arch, 0, "day"));
    assert.ok(thumbnailSvg(arch, 0).includes("#10131e"));
    assert.equal(thumbnailSvg(arch, 0), thumbnailSvg(arch, 0, "night"));
    assert.notEqual(thumbnailSvg(arch, 0, "day"), thumbnailSvg(arch, 0));
  });

  it("leaves the export as the white paper after a page render of either theme", () => {
    const before = renderSvg(arch, { layer: 0 });
    renderSvg(arch, { theme: "day" });
    renderSvg(arch, { theme: "night" });
    renderStepSvg(arch, { layer: 0, steps, idx: 1, pos: 10, theme: "day" });
    assert.equal(renderSvg(arch, { layer: 0 }), before);
    assert.equal(before, renderSvg(arch, { layer: 0, theme: "light" }));
    assert.ok(before.includes('fill="#fff"'));
    noNightInks(before);
  });
});
