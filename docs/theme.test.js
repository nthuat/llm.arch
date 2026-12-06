import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { renderSvg, thumbnailSvg } from "./diagram.js";
import { renderStepSvg } from "./stage.js";
import { stepsFor } from "./steps.js";
import { THEMES } from "./svg.js";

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

// Inks only one skin uses. A day render holds none of the night ones, and a night render none of the day ones.
const NIGHT_INKS = [THEMES.night.paper, THEMES.night.amber, THEMES.night.ink, "rgba(255,197,61"];
const DAY_INKS = [THEMES.day.ink, THEMES.day.amber, THEMES.day.muted, 'fill="#fff"'];
const noneOf = (inks, svg) => inks.forEach((ink) => assert.ok(!svg.includes(ink), `unexpected ink ${ink}`));

describe("page themes", () => {
  it("draws the day diagram with none of the night inks, and the night diagram with none of the day ones", () => {
    noneOf(NIGHT_INKS, renderSvg(arch, { theme: "day", part: "attn" }));
    noneOf(DAY_INKS, renderSvg(arch, { theme: "night", part: "attn" }));
    assert.ok(renderSvg(arch, { theme: "night" }).includes(THEMES.night.paper));
  });

  it("draws the day diagram by default, with nothing selected", () => {
    const svg = renderSvg(arch);
    assert.equal(svg, renderSvg(arch, { theme: "day" }));
    assert.ok(svg.includes('fill="#fff"'));
    assert.equal((svg.match(/stroke-width="2.5"/g) ?? []).length, 0);
    assert.equal((renderSvg(arch, { part: "attn" }).match(/stroke-width="2.5"/g) ?? []).length, 1);
  });

  it("draws every day step with none of the night inks", () => {
    steps.forEach((_, idx) => noneOf(NIGHT_INKS, renderStepSvg(arch, { layer: 0, steps, idx, pos: 10, theme: "day" })));
    steps.forEach((_, idx) => noneOf(NIGHT_INKS, renderStepSvg(arch, { layer: 0, steps, idx, pos: 10, theme: "day", compact: true })));
  });

  it("keeps the night step picture as the default", () => {
    const args = { layer: 0, steps, idx: 1, pos: 10 };
    assert.equal(renderStepSvg(arch, args), renderStepSvg(arch, { ...args, theme: "night" }));
    assert.ok(renderStepSvg(arch, args).includes(THEMES.night.amber));
  });

  it("draws the thumbnail in the theme it is given, night by default", () => {
    noneOf(NIGHT_INKS, thumbnailSvg(arch, 0, "day"));
    noneOf(DAY_INKS, thumbnailSvg(arch, 0, "night"));
    assert.equal(thumbnailSvg(arch, 0), thumbnailSvg(arch, 0, "night"));
    assert.notEqual(thumbnailSvg(arch, 0, "day"), thumbnailSvg(arch, 0));
  });

  it("leaves the export as the white paper after a page render of either theme", () => {
    const before = renderSvg(arch, { layer: 0 });
    renderSvg(arch, { theme: "night" });
    renderStepSvg(arch, { layer: 0, steps, idx: 1, pos: 10, theme: "day" });
    assert.equal(renderSvg(arch, { layer: 0 }), before);
    noneOf(NIGHT_INKS, before);
  });
});

describe("the page's colour tokens", () => {
  const css = readFileSync(new URL("./index.html", import.meta.url), "utf8");
  const block = (selector) => css.slice(css.indexOf(selector)).match(/\{([^}]*)\}/)[1];
  const tokens = (body) => Object.fromEntries([...body.matchAll(/--([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
  const page = { night: tokens(block(":root {")), day: tokens(block(':root[data-theme="light"] {')) };

  const full = (hex) => (hex.length === 4 ? `#${[...hex.slice(1)].map((c) => c + c).join("")}` : hex);
  const luminance = (hex) => {
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(full(hex).slice(i, i + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const contrast = (a, b) => { const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };

  for (const theme of ["day", "night"]) {
    it(`gives the ${theme} page the same attention colours, paper and amber as the ${theme} figure`, () => {
      const T = THEMES[theme];
      for (const [type, color] of Object.entries(T.kind)) assert.equal(page[theme][`kind-${type}`], color, `--kind-${type}`);
      assert.equal(page[theme].paper, T.paper);
      assert.equal(page[theme].hot, T.amber);
    });

    it(`keeps the text on a pressed ${theme} layer button readable on every attention colour`, () => {
      for (const color of Object.values(THEMES[theme].kind)) assert.ok(contrast(page[theme]["on-k"], color) >= 4.5, `${page[theme]["on-k"]} on ${color}`);
    });
  }
});
