import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { renderSvg } from "./diagram.js";
import { renderStepSvg, scatter } from "./stage.js";
import { columnGeometry } from "./stack.js";
import { stepsFor } from "./steps.js";
import { archOf, sourceOf } from "../fixtures/models.js";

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

describe("step-through picture of a parallel layer (Phi-2)", () => {
  const phi = archOf("microsoft__phi-2");
  const journey = stepsFor(phi, sourceOf("microsoft__phi-2").config, 0, { position: 10 });
  const at = (id) => renderStepSvg(phi, { layer: 0, steps: journey, idx: journey.findIndex((s) => s.id === id), pos: 10 });
  it("draws a different picture for every step, with nothing missing", () => {
    const pictures = journey.map((_, idx) => renderStepSvg(phi, { layer: 0, steps: journey, idx, pos: 10 }));
    assert.equal(new Set(pictures).size, journey.length);
    for (const svg of pictures) assert.doesNotMatch(svg, /undefined|NaN|\[object/);
  });
  it("sends the attention output on to the one add, and brings it into that add beside the feed-forward output", () => {
    assert.match(at("o_proj"), />to the add after the feed-forward block</);
    assert.match(at("residual2"), />attention out</);
    assert.doesNotMatch(at("residual2"), /data-step="residual1"/);
  });
  it("lights the route from the shared norm into the attention lane", () => {
    const route = columnGeometry(phi, 0).hops.attn[2];
    assert.ok(at("qkv").includes(`d="${route}"`));
  });
});

describe("step-through picture of a layer with the n-gram input (Qwen4 layer 1)", () => {
  const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
  const journey = stepsFor(qwen4, sourceOf("Qwen__Qwen4-35B-A3B").config, 1, { position: 10 });
  const draw = (id, compact = false) => renderStepSvg(qwen4, { layer: 1, steps: journey, idx: journey.findIndex((s) => s.id === id), pos: 10, compact });
  it("draws a different picture for every step, wide and compact, with nothing missing", () => {
    for (const compact of [false, true]) {
      const pictures = journey.map((_, idx) => renderStepSvg(qwen4, { layer: 1, steps: journey, idx, pos: 10, compact }));
      assert.equal(new Set(pictures).size, journey.length);
      for (const svg of pictures) assert.doesNotMatch(svg, /undefined|NaN|\[object/);
    }
  });
  it("keeps the n-gram box clickable, and writes the step's operations on the stage", () => {
    assert.ok(draw("gr_mix1").includes('data-part="ngram"'));
    const step = journey.find((s) => s.id === "ngram");
    for (const op of step.ops) assert.ok(draw("ngram").includes(op.label), op.label);
    assert.ok(draw("ngram").includes(step.ops.at(-1).to));
  });
  it("writes every operation of the gated residual's mix and read-out on the stage, down to the 2,048 values the head reads", () => {
    for (const id of ["gr_mix1", "gr_mix2", "read_out"]) {
      const step = journey.find((s) => s.id === id);
      for (const op of step.ops) assert.ok(draw(id).includes(op.label), `${id}: ${op.label}`);
    }
    assert.ok(draw("read_out").includes("x [2048], the mean of the 4 streams"));
    assert.ok(draw("residual1").includes("x [4 × 2048] + s[4] × y [2048]"));
  });
  it("lights the route from the token-ids stub into the box and from the box into the add on the streams", () => {
    const route = columnGeometry(qwen4, 1).hops.ngram[2];
    assert.ok(draw("ngram").includes(`d="${route}"`));
    assert.ok(!draw("embed").includes(`d="${route}"`));
  });
  it("runs the leader from the embedding under the vision tower beside it, not through it", () => {
    const { blocks } = columnGeometry(qwen4, 1);
    const [, ey, , eh] = blocks.embed;
    const [vx, vy, vw, vh] = blocks.vision;
    const leader = draw("embed").match(/<path class="leader" d="M[\d.]+,[\d.]+ V([\d.]+) H([\d.]+) L/);
    assert.ok(leader, "the leader leaves the embedding's bottom edge");
    assert.ok(Number(leader[1]) > Math.max(ey + eh / 2, vy + vh / 2), "and turns below both boxes");
    assert.ok(Number(leader[2]) > vx + vw / 2, "then passes the tower before it turns to the stage");
  });
  it("leaves every other layer's picture as it was, with no n-gram box", () => {
    const steps0 = stepsFor(qwen4, sourceOf("Qwen__Qwen4-35B-A3B").config, 0, { position: 10 });
    const svg = renderStepSvg(qwen4, { layer: 0, steps: steps0, idx: 1, pos: 10 });
    assert.doesNotMatch(svg, /data-part="ngram"|N-gram embedding/);
  });
});

describe("step-through picture of a Gated DeltaNet layer (Qwen4 layer 0, Qwen3-Next layer 0)", () => {
  const picture = (id, stepId) => {
    const arch = archOf(id);
    const steps = stepsFor(arch, sourceOf(id).config, 0, { position: 10 });
    return renderStepSvg(arch, { layer: 0, steps, idx: steps.findIndex((s) => s.id === stepId), pos: 10, compact: true });
  };
  const wires = (svg) => [...svg.matchAll(/<path class="wire[^"]*" d="([^"]+)"/g)].map((m) => m[1]);
  const boxX = (svg, name) => Number(new RegExp(`<text x="([\\d.]+)"[^>]*>${name}</text>`).exec(svg)[1]);
  it("sends z around the recurrent state into the gated norm before out_proj, not into the state (self.norm(core_attn_out, z))", () => {
    const svg = picture("Qwen__Qwen4-35B-A3B", "o_proj");
    const fromZ = wires(svg).filter((d) => d.startsWith(`M${boxX(svg, "in_proj_z")},443`));
    assert.equal(fromZ.length, 1, "one wire leaves in_proj_z");
    assert.doesNotMatch(fromZ[0], /V414/, "it does not join the wires into the state");
    assert.ok(wires(svg).some((d) => d.startsWith(`M${boxX(svg, "in_proj_qkv")},443 V414`)), "q, k and v still go to the state");
    assert.match(svg, />z \[4096\]</);
    assert.match(svg, />gated RMSNorm ×</);
    assert.match(svg, />out_proj</);
  });
  it("branches z off in_proj_qkvz where one matrix makes q, k, v and z (Qwen3-Next)", () => {
    const svg = picture("Qwen__Qwen3-Next-80B-A3B-Instruct", "o_proj");
    const x = boxX(svg, "in_proj_qkvz");
    assert.ok(wires(svg).some((d) => d.startsWith(`M${x},443 V414`)), "q, k and v go to the state");
    assert.ok(wires(svg).some((d) => d.startsWith(`M${x},420 H390`)), "z leaves the same matrix for the gate");
  });
  it("writes the conv, the norms on q and k and the gates on the wire into the state, and the delta rule in it", () => {
    const svg = picture("Qwen__Qwen4-35B-A3B", "state");
    for (const s of ["conv + SiLU", "L2 norm, 1/√128", "decay, write rate", "S [32 × 128 × 128] + k, v, q"]) assert.ok(svg.includes(`>${s}<`), s);
  });
});

describe("step-through picture of a QSA layer (Qwen4 layer 3)", () => {
  const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
  const journey = stepsFor(qwen4, sourceOf("Qwen__Qwen4-35B-A3B").config, 3, { position: 4096 });
  const draw = (id) => renderStepSvg(qwen4, { layer: 3, steps: journey, idx: journey.findIndex((s) => s.id === id), pos: 4096, compact: true });
  it("writes the indexer's operations as their own chain", () => {
    for (const op of journey.find((s) => s.id === "indexer").ops) assert.ok(draw("indexer").includes(`>${op.label}<`), op.label);
  });
  it("names QK-Norm on the rotation dials and the keys the mask keeps beside the scores", () => {
    assert.ok(draw("rope").includes(">q_norm, RoPE<") && draw("rope").includes(">k_norm, RoPE<"));
    assert.ok(draw("attend").includes(">2,048 kept<"));
  });
});

describe("feed-forward step", () => {
  const ffnPicture = (id) => {
    const arch = archOf(id);
    const steps = stepsFor(arch, sourceOf(id).config, 0, { position: 10 });
    return renderStepSvg(arch, { layer: 0, steps, idx: steps.findIndex((s) => s.id === "ffn"), pos: 10 });
  };
  const boxes = (svg) => [...svg.matchAll(/<text [^>]*font-weight="bold"[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
  it("draws a plain MLP as up, activation and down, with no gate and no multiply (Phi-2, StarCoder2)", () => {
    for (const id of ["microsoft__phi-2", "bigcode__starcoder2-3b"]) {
      const svg = ffnPicture(id);
      assert.doesNotMatch(svg, />×</, id);
      assert.doesNotMatch(svg, />gate</, id);
      assert.ok(boxes(svg).includes("up projection") && boxes(svg).includes("down projection"), id);
    }
  });
  it("keeps the gate and the multiply of a gated block (Qwen3)", () => {
    const svg = ffnPicture("Qwen__Qwen3-0.6B");
    assert.match(svg, />×</);
    assert.ok(boxes(svg).includes("gate_proj") && boxes(svg).includes("up_proj"));
  });
});

describe("mixture-of-experts step", () => {
  const moePicture = (id, layer) => {
    const arch = archOf(id);
    const steps = stepsFor(arch, sourceOf(id).config, layer, { position: 10 });
    return renderStepSvg(arch, { layer, steps, idx: steps.findIndex((s) => s.id === "experts"), pos: 10 });
  };
  const texts = (svg) => [...svg.matchAll(/<text [^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
  it("draws the shared expert's gate in the combine where the checkpoint has it (Qwen4), and not where it does not (DeepSeek-V3)", () => {
    const qwen4 = texts(moePicture("Qwen__Qwen4-35B-A3B", 3));
    assert.ok(qwen4.includes("+ sigmoid(g) × s [2048]"), qwen4.join(" | "));
    assert.ok(qwen4.includes("256 softmax") && qwen4.includes("8 experts,") && qwen4.includes("weights sum to 1"), qwen4.join(" | "));
    const deepseek = texts(moePicture("deepseek-ai__DeepSeek-V3", 3));
    assert.ok(deepseek.includes("+ s [7168], added to the sum"), deepseek.join(" | "));
    assert.ok(!deepseek.some((t) => /sigmoid\(g\)/.test(t)));
  });
});

describe("export", () => {
  it("carries no step state, whatever was last drawn on the page", () => {
    const before = renderSvg(arch, { layer: 0 });
    draw(4);
    const after = renderSvg(arch, { layer: 0 });
    assert.equal(after, before);
    assert.doesNotMatch(after, /s-active|s-done|class="trail"|step-view/);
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
