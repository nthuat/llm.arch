import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { archOf } from "../fixtures/models.js";
import { matricesOf, scaleOf } from "./weights.js";

const group = (pattern, shape, extra = {}) => ({ pattern, shapes: [{ shape, dtype: "BF16", count: 1 }], params: shape.reduce((a, b) => a * b, 1), packed: false, ...extra });
const attn = (arch, layer = 0) => matricesOf(arch.layers[layer].tensors.attn, arch.quant);
const named = (matrices, name) => matrices.find((m) => m.name === name);

describe("matricesOf", () => {
  it("reads a plain GQA layer as [out, in]", () => {
    const m = attn(archOf("Qwen__Qwen3-30B-A3B"));
    assert.deepEqual([named(m, "q_proj").out, named(m, "q_proj").in], [4096, 2048]);
    assert.deepEqual([named(m, "k_proj").out, named(m, "k_proj").in], [512, 2048]);
  });

  it("reads MLA's down projection as the latent plus the rotary key", () => {
    const m = attn(archOf("deepseek-ai__DeepSeek-V3"), 3);
    assert.deepEqual([named(m, "kv_a_proj_with_mqa").out, named(m, "kv_a_proj_with_mqa").in], [576, 7168]);
  });

  it("unpacks MXFP4 expert blocks to the logical input size and flags them packed", () => {
    const arch = archOf("openai__gpt-oss-20b");
    const experts = matricesOf(arch.layers[0].tensors.ffn, arch.quant).filter((m) => m.packed);
    assert.ok(experts.length >= 2);
    for (const m of experts) assert.equal(m.in, 2880, m.name);
    assert.equal(named(experts, "gate_up_proj").out, 5760);
    assert.equal(named(experts, "gate_up_proj").count, 32);
  });

  it("leaves out scales, biases, sinks and conv kernels", () => {
    const arch = archOf("openai__gpt-oss-20b");
    const names = matricesOf([...arch.layers[0].tensors.attn, ...arch.layers[0].tensors.ffn], arch.quant).map((m) => m.pattern);
    assert.ok(names.length > 0);
    for (const p of names) assert.doesNotMatch(p, /_scales|_bias|\.bias|sinks|conv1d/);
    const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
    for (const m of matricesOf(qwen4.layers[0].tensors.attn, qwen4.quant)) assert.doesNotMatch(m.pattern, /A_log|dt_bias|conv1d/);
  });

  it("unpacks AWQ along the output side and GPTQ along the input side", () => {
    const packed = (pattern, shape) => group(pattern, shape, { shapes: [{ shape, dtype: "I32", count: 1 }], packed: true });
    const awq = matricesOf([packed("self_attn.q_proj.qweight", [896, 112])], { method: "awq", bits: 4 });
    assert.deepEqual([awq[0].name, awq[0].out, awq[0].in, awq[0].packed], ["q_proj", 896, 896, true]);
    const gptq = matricesOf([packed("mlp.down_proj.qweight", [608, 896])], { method: "gptq", bits: 4 });
    assert.deepEqual([gptq[0].out, gptq[0].in], [896, 4864]);
    assert.deepEqual(matricesOf([group("self_attn.q_proj.scales", [7, 896]), group("self_attn.q_proj.qzeros", [7, 112])], { method: "awq", bits: 4 }), []);
  });

  it("draws a packed tensor it cannot unpack as stored, flagged packed", () => {
    const odd = group("self_attn.q_proj.weight", [1000, 1], { shapes: [{ shape: [1000, 1], dtype: "U8", count: 1 }], packed: true });
    const [m] = matricesOf([odd], { method: "bitsandbytes", bits: 4 });
    assert.deepEqual([m.out, m.in, m.packed], [1000, 1, true]);
  });

  it("puts a fused expert tensor's expert count in `count`, and finds the input side by the hidden size", () => {
    const fused = [group("mlp.experts.gate_up_proj", [32, 2880, 5760]), group("mlp.experts.down_proj", [32, 2880, 2880])];
    const [gateUp] = matricesOf(fused, null, { hidden: 2880 });
    assert.deepEqual([gateUp.count, gateUp.out, gateUp.in], [32, 5760, 2880]);
    const [standard] = matricesOf([group("mlp.experts.gate_up_proj", [32, 5760, 2880])], null, { hidden: 2880 });
    assert.deepEqual([standard.out, standard.in], [5760, 2880]);
  });

  it("returns no matrices for a config-only layer", () => {
    const arch = archOf("Qwen__Qwen4-35B-A3B", { configOnly: true });
    assert.deepEqual(attn(arch), []);
  });
});

describe("scaleOf", () => {
  const m = (out, i) => ({ out, in: i });
  it("scales linearly when the matrices are alike, with a grid step that reads", () => {
    const s = scaleOf([m(4096, 2048), m(512, 2048)], 100);
    assert.equal(s.sqrt, false);
    assert.equal(s.f(4096), 100);
    assert.ok(s.f(s.unit) >= 9);
    assert.match(s.note, /drawn to scale/);
  });

  it("switches to √ when the big dimensions span more than 40×, and says so", () => {
    const s = scaleOf([m(24576, 1536), m(576, 7168), m(7168, 128)], 100);
    assert.equal(s.sqrt, true);
    assert.equal(s.unit, null);
    assert.match(s.note, /√ scale/);
    assert.ok(s.f(24576) > s.f(576));
  });

  it("does not throw on nothing to draw", () => {
    assert.doesNotThrow(() => scaleOf([], 100));
  });
});
