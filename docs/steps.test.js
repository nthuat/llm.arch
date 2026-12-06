import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch, fmtBytes, fmtFlops } from "./arch.js";
import { modelTotals, stepsFor } from "./steps.js";
import { archOf, sourceOf } from "../fixtures/models.js";

const BASE = {
  vocab_size: 100, hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4, num_key_value_heads: 2,
  head_dim: 16, intermediate_size: 128, max_position_embeddings: 1000,
};

const model = (config, shapes) => {
  const source = {
    repo: "org/Model", baseOf: null, config, rawConfig: config,
    // A value is a bf16 shape or a { dtype, shape } tensor.
    tensors: new Map(Object.entries(shapes).map(([name, t]) => [name, Array.isArray(t) ? { dtype: "BF16", shape: t } : t])),
  };
  return { arch: buildArch(source), config };
};

const denseLayer = (i, { qOut = 64 } = {}) => ({
  [`model.layers.${i}.input_layernorm.weight`]: [64],
  [`model.layers.${i}.self_attn.q_proj.weight`]: [qOut, 64],
  [`model.layers.${i}.self_attn.k_proj.weight`]: [32, 64],
  [`model.layers.${i}.self_attn.v_proj.weight`]: [32, 64],
  [`model.layers.${i}.self_attn.o_proj.weight`]: [64, qOut],
  [`model.layers.${i}.post_attention_layernorm.weight`]: [64],
  [`model.layers.${i}.mlp.gate_proj.weight`]: [128, 64],
  [`model.layers.${i}.mlp.up_proj.weight`]: [128, 64],
  [`model.layers.${i}.mlp.down_proj.weight`]: [64, 128],
});

const GLOBALS = { "model.embed_tokens.weight": [100, 64], "model.norm.weight": [64], "lm_head.weight": [100, 64] };
const dense = (config = BASE, qOut1 = 64) => model(config, { ...GLOBALS, ...denseLayer(0), ...denseLayer(1, { qOut: qOut1 }) });

const byId = (steps, id) => steps.find((s) => s.id === id);
const ids = (steps) => steps.map((s) => s.id);
const journey = ({ arch, config }, layer, position = 10) => stepsFor(arch, config, layer, { position });

describe("dense GQA layer", () => {
  const steps = journey(dense(), 0);
  it("walks embed, the layer, final norm and the head in order", () => {
    assert.deepEqual(ids(steps), ["embed", "norm1", "qkv", "rope", "kv_write", "attend", "o_proj", "residual1", "norm2", "ffn", "residual2", "final_norm", "lm_head"]);
    assert.ok(steps.every((s) => ["embed", "norm1", "attn", "norm2", "ffn", "final_norm", "head"].includes(s.part)));
  });
  it("shows the real projection shapes and counts 2 FLOPs per weight", () => {
    const qkv = byId(steps, "qkv");
    assert.deepEqual(qkv.ops[0], { label: "q_proj", from: "x [64]", to: "q [64] = 4 heads × 16" });
    assert.equal(qkv.ops[1].to, "k [32] = 2 heads × 16");
    assert.equal(qkv.flops, 2 * (64 * 64 + 2 * 32 * 64));
    assert.equal(qkv.bytesRead, qkv.flops);
    assert.equal(byId(steps, "ffn").flops, 2 * 3 * 64 * 128);
    assert.equal(byId(steps, "o_proj").flops, 2 * 64 * 64);
  });
  it("prices attention by position and appends one K and V per token", () => {
    const attend = byId(steps, "attend");
    assert.equal(attend.flops, 4 * 4 * 16 * 10);
    assert.equal(attend.bytesRead, 2 * 2 * 16 * 10 * 2);
    assert.equal(byId(steps, "kv_write").kvBytes, 2 * 2 * 16 * 2);
  });
  it("embed reads one row and does no arithmetic, the head multiplies the full matrix", () => {
    assert.deepEqual([byId(steps, "embed").flops, byId(steps, "embed").bytesRead], [0, 64 * 2]);
    assert.deepEqual([byId(steps, "lm_head").flops, byId(steps, "lm_head").bytesRead], [2 * 64 * 100, 64 * 100 * 2]);
  });
  it("rejects a position that is not a positive whole number", () => {
    for (const bad of [0, -3, 1.5, NaN]) assert.throws(() => journey(dense(), 0, bad), RangeError);
  });
});

describe("plain MLP layer", () => {
  const phi = { arch: archOf("microsoft__phi-2"), config: sourceOf("microsoft__phi-2").config };
  const ffn = byId(journey(phi, 0), "ffn");
  it("reads two matrices and applies the activation to the up projection, with no gate (Phi-2 fc1, fc2)", () => {
    assert.match(ffn.note, /^Two 2,560 × 10,240 matrices/);
    assert.deepEqual(ffn.ops.map((o) => o.label), ["up projection", "gelu_new(up)", "down projection"]);
  });
});

describe("parallel attention and feed-forward (Phi-2, Pythia)", () => {
  const read = (id) => ({ arch: archOf(id), config: sourceOf(id).config });
  const phi = journey(read("microsoft__phi-2"), 0);
  const pythia = journey(read("EleutherAI__pythia-160m"), 0);
  it("walks one shared norm, attention, the feed-forward block and one add that sums both (Phi-2)", () => {
    assert.deepEqual(ids(phi), ["embed", "norm1", "qkv", "rope", "kv_write", "attend", "o_proj", "ffn", "residual2", "final_norm", "lm_head"]);
    assert.equal(byId(phi, "norm1").title, "Norm shared by attention and feed-forward");
  });
  it("gives each branch its own norm when the checkpoint stores two (Pythia)", () => {
    assert.deepEqual(ids(pythia), ["embed", "norm1", "qkv", "rope", "kv_write", "attend", "o_proj", "norm2", "ffn", "residual2", "final_norm", "lm_head"]);
    assert.equal(byId(pythia, "norm2").flops, 2 * 2 * 768); // post_attention_layernorm's weight and bias, read for the feed-forward branch
  });
  it("adds both outputs onto the stream at the one add", () => {
    const add = byId(phi, "residual2");
    assert.equal(add.title, "Residual add after attention and feed-forward");
    assert.equal(add.flops, 2 * 2560);
    assert.deepEqual(add.ops[0], { label: "residual add", from: "x + attn + ffn, each [2560]", to: "x [2560]" });
  });
  it("reads the parallel layout from the config when there are no tensors", () => {
    const configOnly = (id) => ({ arch: archOf(id, { configOnly: true }), config: sourceOf(id).config });
    assert.deepEqual(ids(journey(configOnly("microsoft__phi-2"), 0)), ids(phi));
    assert.deepEqual(ids(journey(configOnly("EleutherAI__pythia-160m"), 0)), ids(pythia));
  });
});

describe("experts stored as one stack per layer (Granite MoE)", () => {
  const granite = { arch: archOf("ibm-granite__granite-3.1-1b-a400m-instruct"), config: sourceOf("ibm-granite__granite-3.1-1b-a400m-instruct").config };
  it("reads 8 of the 32 stacked experts at their real width", () => {
    const experts = byId(journey(granite, 0), "experts");
    assert.equal(experts.ops[0].to, "gate, up [512] each, per expert");
    assert.equal(experts.approx, false);
    assert.match(experts.note, /touches 25% of them/);
  });
});

describe("the router and experts steps say what the MoE panel says", () => {
  const at = (id, layer) => stepsFor(archOf(id), sourceOf(id).config, layer, { position: 10 });
  const ops = (step) => step.ops.map((o) => `${o.label}: ${o.from} → ${o.to}`);
  it("routes Qwen4 by softmax, then the top 8, rescaled, and gates its shared expert", () => {
    const steps = at("Qwen__Qwen4-35B-A3B", 3);
    assert.deepEqual(ops(byId(steps, "router")), ["router: x [2048] → 256 softmax probs", "top-k: 256 probs → 8 experts, weights sum to 1"]);
    assert.match(byId(steps, "router").note, /^Softmax over all 256 experts' scores, then the top 8; their 8 weights are rescaled to sum to 1\. The router reads /);
    assert.deepEqual(ops(byId(steps, "experts")).slice(3), ["shared expert: x [2048] → s [2048]", "shared_expert_gate: x [2048] → g [1], sigmoid(g) × s added to the sum"]);
  });
  it("routes DeepSeek-V3 by groups and adds its shared expert ungated", () => {
    const steps = at("deepseek-ai__DeepSeek-V3", 3);
    assert.deepEqual(ops(byId(steps, "router")), ["router: x [7168] → 256 sigmoid scores", "top-k in 4 of 8 groups: 256 scores + bias → 8 experts, weights × 2.5"]);
    assert.deepEqual(ops(byId(steps, "experts")).slice(3), ["shared expert: x [7168] → s [7168], added to the sum"]);
  });
  it("routes gpt-oss and Granite by the top k of the scores, then a softmax over those k", () => {
    assert.deepEqual(ops(byId(at("openai__gpt-oss-20b", 0), "router")), ["router: x [2880] → 32 scores", "top-k, softmax: 32 scores → 4 experts, softmax weights"]);
    const granite = byId(at("ibm-granite__granite-3.1-1b-a400m-instruct", 0), "router");
    assert.match(granite.note, /^The top 8 of the 32 experts' scores, then a softmax over those 8 gives their weights\./);
  });
  it("keeps the general words for a family whose router code was not read", () => {
    const router = byId(at("poolside__Laguna-S-2.1", 2), "router");
    assert.deepEqual(ops(router), ["router: x [3072] → 256 expert scores", "top-k: 256 scores → 10 experts + weights"]);
    assert.match(router.note, /^Scores every expert, then keeps the top 10 for this token\./);
  });
});

describe("the gated residual's streams, as Qwen4MoeTextModel.forward and Qwen4MoeTextGatedResidual.forward run them (Qwen4)", () => {
  const qwen4 = { arch: archOf("Qwen__Qwen4-35B-A3B"), config: sourceOf("Qwen__Qwen4-35B-A3B").config };
  const steps = journey(qwen4, 3);
  const line = (o) => `${o.label}: ${o.from} → ${o.to}`;
  const mix = ["hc_norm: x [4 × 2048] → x_norm [4 × 2048], RMSNorm per stream", "mix gate: x_norm [8192] → g [4 × 2048] = sigmoid(up(SiLU(down(x_norm) / 4)))", "gated mean: g × x_norm [4 × 2048] → x [2048], the mean of the 4 streams"];
  const grWeights = 8192 + 2 * 8192 * 256 + 4 * 8192; // hc_norm, input_mix_weight_down and _up, block_inject_weight

  it("copies the embedding into every stream (hidden_states.repeat)", () => {
    assert.deepEqual(byId(steps, "embed").ops.map(line), ["embed_tokens: token id → x [2048]", "copy to the streams: x [2048] → x [4 × 2048], the same vector in each"]);
    assert.match(byId(steps, "embed").note, /The vector is then copied into each of the 4 residual streams\.$/);
  });
  it("mixes the streams into the sub-block's input before each sub-block, with the GatedResidual's own weights, and makes the scales for the add", () => {
    assert.deepEqual(ids(steps), ["embed", "gr_mix1", "indexer", "qkv", "rope", "kv_write", "attend", "o_proj", "residual1", "gr_mix2", "router", "experts", "residual2", "read_out", "lm_head"]);
    for (const [id, into] of [["gr_mix1", "attention"], ["gr_mix2", "the feed-forward block"]]) {
      const step = byId(steps, id);
      assert.deepEqual(step.ops.map(line), [...mix, "inject scales: x_norm [8192] → s [4] = 2·sigmoid(block_inject(x_norm) / 4)"], id);
      assert.equal(step.bytesRead, 2 * grWeights, id);
      assert.equal(step.flops, 2 * grWeights + 2 * 4 * 2048, id);
      assert.match(step.note, new RegExp(`averages the streams into the 2,048-wide input of ${into}\\.`), id);
    }
    assert.equal(byId(steps, "gr_mix1").part, "norm1");
    assert.equal(byId(steps, "gr_mix2").part, "norm2");
  });
  it("adds the sub-block's output to every stream, times that stream's scale, and reads no weights there", () => {
    for (const id of ["residual1", "residual2"]) {
      const add = byId(steps, id);
      assert.deepEqual(add.ops.map(line), ["inject: x [4 × 2048] + s[4] × y [2048] → x [4 × 2048]"], id);
      assert.equal(add.bytesRead, 0, id);
      assert.equal(add.flops, 2 * 4 * 2048, id);
    }
  });
  it("ends in the read-out: hc_norm, the gate and the mean to the 2,048 values the head reads, with all of hyper_connection_mixer's weights", () => {
    const last = byId(steps, "read_out");
    assert.equal(last.title, "GR read-out · RMSNorm");
    assert.equal(last.part, "final_norm");
    assert.deepEqual(last.ops.map(line), mix);
    assert.equal(last.ops.at(-1).to.split(",")[0], byId(steps, "lm_head").ops[0].from);
    assert.equal(last.bytesRead, 2 * (8192 + 2 * 8192 * 256));
    assert.match(last.note, /^Reads 4,202,496 weights \(8\.02 MiB\): hc_norm and the gate's down \(8,192 → 256\) and up \(256 → 8,192\) matrices of hyper_connection_mixer\./);
  });
  it("keeps the plain norm and add steps for a model with no gated residual, and for mHC, whose code these steps were not written from", () => {
    assert.equal(byId(journey(dense(), 0), "final_norm").title, "Final norm");
    assert.deepEqual(byId(journey(dense(), 0), "embed").ops.length, 1);
    const motif = journey({ arch: archOf("Motif-Technologies__Motif-3"), config: sourceOf("Motif-Technologies__Motif-3").config }, 0);
    assert.deepEqual(ids(motif).filter((id) => /norm|residual|mix|read/.test(id)), ["norm1", "residual1", "norm2", "residual2", "final_norm"]);
  });
});

describe("per-layer head counts", () => {
  it("reads Q heads from each layer's q_proj, not the config", () => {
    const m = dense(BASE, 128);
    assert.equal(byId(journey(m, 0), "qkv").ops[0].to, "q [64] = 4 heads × 16");
    const wide = journey(m, 1);
    assert.equal(byId(wide, "qkv").ops[0].to, "q [128] = 8 heads × 16");
    assert.equal(byId(wide, "attend").flops, 4 * 8 * 16 * 10);
  });
});

describe("MoE layer", () => {
  const config = { ...BASE, num_experts: 4, experts_top_k: 2, moe_intermediate_size: 8, shared_expert_intermediate_size: 8 };
  const moeShapes = (i) => ({
    ...denseLayer(i),
    [`model.layers.${i}.mlp.gate_proj.weight`]: undefined,
    [`model.layers.${i}.mlp.experts.gate_up_proj`]: [4, 16, 64],
    [`model.layers.${i}.mlp.experts.down_proj`]: [4, 64, 8],
    [`model.layers.${i}.mlp.gate.weight`]: [4, 64],
    [`model.layers.${i}.mlp.shared_expert.gate_proj.weight`]: [8, 64],
    [`model.layers.${i}.mlp.shared_expert.up_proj.weight`]: [8, 64],
    [`model.layers.${i}.mlp.shared_expert.down_proj.weight`]: [64, 8],
  });
  const clean = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v));
  const steps = journey(model(config, { ...GLOBALS, ...clean(moeShapes(0)), ...clean(moeShapes(1)) }), 0);

  it("swaps the dense FFN step for a router and the selected experts", () => {
    assert.deepEqual(ids(steps).slice(8, 12), ["norm2", "router", "experts", "residual2"]);
  });
  it("reads only topK of the routed experts plus the shared expert and the router", () => {
    const routedAll = 4 * 16 * 64 + 4 * 64 * 8;
    const shared = 3 * 8 * 64;
    assert.equal(byId(steps, "experts").bytesRead, (routedAll / 2 + shared) * 2);
    assert.equal(byId(steps, "experts").flops, 2 * (routedAll / 2 + shared));
    assert.equal(byId(steps, "router").bytesRead, 4 * 64 * 2);
    assert.ok(byId(steps, "experts").bytesRead < (routedAll + shared) * 2);
  });
  it("is exact, not an estimate, when every expert tensor is present and there is no shared expert", () => {
    const noShared = { ...BASE, num_experts: 4, experts_top_k: 2, moe_intermediate_size: 8 };
    const routedOnly = (i) => Object.fromEntries(Object.entries(clean(moeShapes(i))).filter(([name]) => !name.includes("shared")));
    const exact = journey(model(noShared, { ...GLOBALS, ...routedOnly(0), ...routedOnly(1) }), 0);
    assert.equal(byId(exact, "experts").approx, false);
  });
});

describe("sliding window", () => {
  const config = { ...BASE, layer_types: ["sliding_attention", "full_attention"], sliding_window: 4 };
  const m = dense(config);
  it("caps the scanned length at the window on sliding layers only", () => {
    assert.equal(byId(journey(m, 0, 10), "attend").flops, 4 * 4 * 16 * 4);
    assert.equal(byId(journey(m, 1, 10), "attend").flops, 4 * 4 * 16 * 10);
    assert.equal(byId(journey(m, 0, 3), "attend").flops, 4 * 4 * 16 * 3);
  });
  it("still appends KV on a sliding layer and says the window evicts old entries", () => {
    const write = byId(journey(m, 0), "kv_write");
    assert.equal(write.kvBytes, 128);
    assert.match(write.note, /4-token window/);
  });
  it("caps kvAtPosition per layer while kvPerToken stays uncapped", () => {
    const totals = modelTotals(m.arch, m.config, { position: 10 });
    assert.equal(totals.kvPerToken, 2 * 128);
    assert.equal(totals.kvAtPosition, 128 * 4 + 128 * 10);
  });
});

describe("linear attention layer", () => {
  const config = { ...BASE, layer_types: ["linear_attention", "full_attention"] };
  const shapes = {
    ...GLOBALS, ...denseLayer(1),
    "model.layers.0.input_layernorm.weight": [64],
    "model.layers.0.linear_attn.in_proj_qkv.weight": [96, 64],
    "model.layers.0.linear_attn.out_proj.weight": [64, 64],
    "model.layers.0.post_attention_layernorm.weight": [64],
    "model.layers.0.mlp.gate_proj.weight": [128, 64],
  };
  const m = model(config, shapes);
  const steps = journey(m, 0);
  it("has no cache steps and appends 0 KV bytes", () => {
    assert.ok(!ids(steps).includes("kv_write") && !ids(steps).includes("attend"));
    assert.equal(steps.reduce((s, x) => s + x.kvBytes, 0), 0);
  });
  it("labels the state update as an estimate and the note says the state is fixed-size", () => {
    const state = byId(steps, "state");
    assert.equal(state.approx, true);
    assert.match(state.note, /fixed/);
  });
  it("only the full-attention layer adds to the model's KV per token", () => {
    assert.equal(modelTotals(m.arch, m.config).kvPerToken, 128);
  });
});

describe("MLA layer", () => {
  const config = { ...BASE, kv_lora_rank: 8, qk_rope_head_dim: 4 };
  const m = model(config, {
    ...GLOBALS, ...denseLayer(0), ...denseLayer(1),
    "model.layers.0.self_attn.q_a_proj.weight": [8, 64],
  });
  const steps = journey(m, 0);
  it("caches kv_lora_rank + rope dim per token and marks the attend step approximate", () => {
    assert.equal(byId(steps, "kv_write").kvBytes, (8 + 4) * 2);
    assert.equal(byId(steps, "attend").approx, true);
    assert.equal(byId(steps, "attend").bytesRead, 10 * (8 + 4) * 2);
  });
  it("totals use the latent cache for every layer", () => {
    assert.equal(modelTotals(m.arch, m.config).kvPerToken, 2 * 24);
  });
});

describe("rotary embeddings", () => {
  it("skips the RoPE step for NoPE", () => {
    assert.ok(!ids(journey(dense({ ...BASE, use_rope: false }), 0)).includes("rope"));
  });
  it("mentions partial rotary and counts only the rotated slice", () => {
    const rope = byId(journey(dense({ ...BASE, rope_parameters: { partial_rotary_factor: 0.5 } }), 0), "rope");
    assert.match(rope.note, /8 of 16/);
    assert.equal(rope.flops, 3 * (4 + 2) * 8);
  });
});

describe("a QSA layer, as Qwen4MoeTextAttention.forward, Qwen4MoeTextQSAIndexer.forward and select_compression_indices run it", () => {
  const qwen4 = { arch: archOf("Qwen__Qwen4-35B-A3B"), config: sourceOf("Qwen__Qwen4-35B-A3B").config };
  const line = (o) => `${o.label}: ${o.from} → ${o.to}`;
  const at = (position) => journey(qwen4, 3, position);
  it("steps through the indexer before the projections, with its own weights, scores and cache", () => {
    const indexer = byId(at(4096), "indexer");
    assert.deepEqual(indexer.ops.map(line), [
      "index_qk_proj: x [2048] → q [4 × 128], k [128]",
      "q_layernorm, RoPE: q [4 × 128] → RMS-normalised, rotated by position 4,096",
      "block keys: k [128], held until its block of 4 is full → mean, k_layernorm, RoPE at the block's start, cached",
      "score blocks: q · K [1,024 × 128] → 1,024 scores = ReLU, sum over 4 heads, / √128",
      "pick: 1,024 block scores → top 512 blocks + 0 newest tokens = 2,048 keys",
    ]);
    const own = 640 * 2048 + 2 * 128; // index_qk_proj, q_layernorm, k_layernorm
    assert.equal(indexer.bytesRead, 2 * own + 1024 * 128 * 2, "its weights and the cached block keys");
    assert.equal(indexer.flops, 2 * own + 2 * 4 * 128 * 1024);
    assert.equal(indexer.kvBytes, 64, "one 128-wide bf16 key per 4 tokens");
    assert.ok(indexer.approx);
    assert.match(indexer.note, /^The attention code calls the indexer after it writes k and v to the cache, but the indexer reads only the layer input and its own cache, so it is shown first\./);
    assert.deepEqual(ids(at(4096)).slice(2, 5), ["indexer", "qkv", "rope"]);
  });
  it("leaves the indexer's weights and the QK-Norm weights out of the projections, and runs QK-Norm before RoPE", () => {
    const qkv = byId(at(4096), "qkv");
    assert.equal(qkv.bytesRead, 2 * 2048 * (8192 + 512 + 512));
    assert.deepEqual(qkv.ops.map((o) => o.label), ["q_proj", "k_proj", "v_proj"]);
    const rope = byId(at(4096), "rope");
    assert.equal(rope.title, "QK-Norm and rotary position embedding");
    assert.deepEqual(rope.ops.map(line), ["q_norm, k_norm: q [16 × 256], k [2 × 256] → same shapes, RMS-normalised per head", "rope: q [16 × 64], k [2 × 64] → same shapes, rotated by position 4,096"]);
    assert.equal(rope.bytesRead, 2 * 2 * 256);
    assert.match(rope.note, /Only 64 of 256 dimensions per head rotate \(partial RoPE\)\. M-RoPE: the 32 rotated pairs follow the time, height and width positions, 11\/11\/10 interleaved; for a text token all three are its position\.$/);
    const qwen3 = { arch: archOf("Qwen__Qwen3-0.6B"), config: sourceOf("Qwen__Qwen3-0.6B").config };
    assert.deepEqual(byId(journey(qwen3, 0), "rope").ops.map((o) => o.label), ["q_norm, k_norm", "rope"], "Qwen3Attention: q_norm, k_norm, then RoPE");
    const qwen25 = { arch: archOf("Qwen__Qwen2.5-0.5B-Instruct"), config: sourceOf("Qwen__Qwen2.5-0.5B-Instruct").config };
    assert.equal(byId(journey(qwen25, 0), "rope").title, "Rotary position embedding");
  });
  it("masks every key the indexer did not pick, and says the counted scan is the dense one", () => {
    const attend = (position) => byId(at(position), "attend");
    assert.deepEqual(attend(4096).ops.map((o) => o.label), ["scores", "indexer mask", "softmax, weighted sum"]);
    assert.equal(attend(4096).ops[1].to, "2,048 kept, the rest set to −∞");
    assert.equal(attend(4099).ops[1].to, "2,051 kept, the rest set to −∞", "top 512 blocks and the 3 tokens of the unfinished block");
    assert.equal(attend(10).ops[1].to, "10 kept, the rest set to −∞", "below the budget every key is kept");
    assert.equal(attend(4096).flops, 4 * 16 * 256 * 4096);
    assert.match(attend(4096).note, /scores all 4,096 keys and then masks them: 8 MiB read from the cache and no weights\. A kernel that reads only the kept keys would do 50% of this\.$/);
  });
  it("counts the indexer's block keys in the cache and marks the KV figures as averages", () => {
    const totals = modelTotals(qwen4.arch, qwen4.config, { position: 4096 });
    assert.equal(totals.kvPerToken, 10 * (2 * 2 * 256 * 2 + 64));
    assert.equal(totals.kvApprox, true);
    assert.equal(modelTotals(archOf("Qwen__Qwen3-0.6B"), sourceOf("Qwen__Qwen3-0.6B").config).kvApprox, false);
    assert.doesNotMatch(byId(at(4096), "kv_write").note, /does not model/);
  });
});

describe("a Gated DeltaNet layer, as Qwen4MoeTextGatedDeltaNet.forward and torch_recurrent_gated_delta_rule run it", () => {
  const qwen4 = { arch: archOf("Qwen__Qwen4-35B-A3B"), config: sourceOf("Qwen__Qwen4-35B-A3B").config };
  const next = { arch: archOf("Qwen__Qwen3-Next-80B-A3B-Instruct"), config: sourceOf("Qwen__Qwen3-Next-80B-A3B-Instruct").config };
  const line = (o) => `${o.label}: ${o.from} → ${o.to}`;
  it("lists the conv with SiLU, the norms on q and k, the decay and write rate, then the delta rule", () => {
    for (const model of [qwen4, next]) {
      const state = byId(journey(model, 0), "state");
      assert.deepEqual(state.ops.map(line), [
        "conv + SiLU: q, k, v [8192] → same, each channel convolved over its last 4 inputs",
        "L2 norm, 1/√128: q, k [16 × 128] → unit length, q × 1/√128, each serving 2 v heads",
        "decay, write rate: a, b [32] → g = −exp(A_log)·softplus(a + dt_bias), β = sigmoid(b)",
        "delta rule: S [32 × 128 × 128] + k, v, q → S' [32 × 128 × 128], o [4096]",
      ], model.arch.repo);
    }
  });
  it("counts 7 FLOPs per state value (decay, read, write, output) and the conv, as an estimate", () => {
    const state = byId(journey(qwen4, 0), "state");
    assert.equal(state.flops, 7 * 32 * 128 * 128 + 2 * 8192 * 4);
    assert.equal(state.approx, true);
    assert.match(state.note, /7 FLOPs per state value\. The conv keeps the last 3 inputs of each of its 8,192 channels, 24,576 values\./);
  });
  it("reads and writes the state at 4 bytes per value, as the delta rule keeps it in float32 in Qwen4 and Qwen3-Next alike", () => {
    const state = byId(journey(qwen4, 0), "state");
    assert.equal(state.bytesRead, 32 * 128 * 128 * 4);
    assert.match(state.note, /Keeps a fixed 2 MiB state per layer at 4 bytes per value \(the delta rule keeps it in float32\)/);
    assert.equal(byId(journey(next, 0), "state").bytesRead, 32 * 128 * 128 * 4, "torch_recurrent_gated_delta_rule casts to float32 without a config key");
  });
  it("runs the gated RMSNorm before the output matrix, and names that matrix out_proj", () => {
    const qOut = byId(journey(qwen4, 0), "o_proj");
    assert.equal(qOut.title, "Gated output norm and projection");
    assert.deepEqual(qOut.ops.map(line), ["gated RMSNorm: o [32 × 128], z [4096] → o [4096] = RMSNorm(o) per head × sigmoid(z)", "out_proj: o [4096] → x [2048]"]);
    assert.match(qOut.note, /^First each 128-wide head of o is RMS-normalised, scaled by the norm's weights and multiplied by sigmoid\(z\)\. Then out_proj reads 16 MiB/);
    assert.equal(byId(journey(next, 0), "o_proj").ops[0].to, "o [4096] = RMSNorm(o) per head × SiLU(z)", "Qwen3NextRMSNormGated gates with SiLU");
  });
  it("leaves the softmax layers' output step and a linear attention whose code was not read as they were", () => {
    assert.deepEqual(byId(journey(qwen4, 3), "o_proj").ops.map((o) => o.label), ["output gate", "o_proj"]);
    assert.equal(byId(journey(qwen4, 3), "o_proj").title, "Output projection");
    const solar = { arch: archOf("upstage__Solar-Open2-250B"), config: sourceOf("upstage__Solar-Open2-250B").config };
    assert.deepEqual(byId(journey(solar, 1), "state").ops.map((o) => o.label), ["state"], "Kimi Delta Attention");
    assert.deepEqual(byId(journey(solar, 1), "o_proj").ops.map((o) => o.label), ["o_proj"]);
    assert.equal(byId(journey(solar, 1), "state").flops, 4 * 64 * 128 * 128);
  });
});

describe("n-gram embedding at the start of a layer (Qwen4 layer 1)", () => {
  const qwen4 = { arch: archOf("Qwen__Qwen4-35B-A3B"), config: sourceOf("Qwen__Qwen4-35B-A3B").config };
  const steps = journey(qwen4, 1);
  const ngram = byId(steps, "ngram");
  it("comes right after the embedding and before the first mix of the streams, on the layer that holds the module only", () => {
    assert.deepEqual(ids(steps).slice(0, 3), ["embed", "ngram", "gr_mix1"]);
    assert.equal(ngram.part, "ngram");
    for (const layer of [0, 2, 3, 39]) assert.ok(!ids(journey(qwen4, layer)).includes("ngram"), `layer ${layer}`);
  });
  it("lists every operation of Qwen4MoeTextPLELayer.forward in order, with the config's numbers, and the add on every stream", () => {
    assert.deepEqual(ngram.ops.map((o) => o.label), ["hash and look up", "value_proj, key_proj", "gate: norm, dot, signed √, sigmoid", "norm_conv, conv, add back", "add to the streams"]);
    assert.deepEqual(ngram.ops[0], { label: "hash and look up", from: "token ids t back to t−2", to: "e [2048] = 16 rows × 128" });
    assert.equal(ngram.ops[1].to, "value [2048], keys [4 × 2048]");
    assert.deepEqual(ngram.ops[2], { label: "gate: norm, dot, signed √, sigmoid", from: "g [4] = RMSNorm(keys) · RMSNorm(x) / √2048", to: "v [4 × 2048] = sigmoid(sign(g)·√|g|) × value" });
    assert.deepEqual(ngram.ops[3], { label: "norm_conv, conv, add back", from: "v [4 × 2048]", to: "out [4 × 2048] = v + SiLU(conv(RMSNorm(v)))" });
    assert.deepEqual(ngram.ops[4], { label: "add to the streams", from: "x [4 × 2048] + out [4 × 2048]", to: "x [4 × 2048]" });
  });
  it("prices the module's own weights at 2 FLOPs each, and the table by the rows it reads, not by its size", () => {
    const own = 8192 * 2048 + 2048 * 2048 + 8192 * 4 + 3 * 8192; // key_proj, value_proj, conv1d, the three norms
    assert.equal(ngram.flops, 2 * own);
    assert.equal(ngram.bytesRead - ngram.flops, 16 * 128 * 2, "16 rows of 128 bf16 values");
    assert.ok(ngram.bytesRead < 1e8 && !ngram.approx);
    assert.equal(ngram.kvBytes, 0);
    assert.match(ngram.note, /16 table rows \(4 KiB\)/);
    assert.match(ngram.note, /20\.48B values of the table/);
    assert.match(ngram.note, /all 4 streams before the layer's first norm\. Across an end-of-sequence token, or before the text starts, the earlier ids read as EOS\./);
    assert.match(ngram.note, / The conv keeps the last 9 gated values of each of its 8,192 channels, 73,728 values, and the module the last 2 token ids, the same at any length\.$/, "short_conv_state_len = (4 − 1) × 3");
  });
  it("adds the step to the model's totals once, and leaves the other layers' steps alone", () => {
    const all = qwen4.arch.layers.map((layer) => journey(qwen4, layer.index));
    const flops = (list) => list.reduce((s, x) => s + x.flops, 0);
    const edge = flops([all[0][0], all[0].at(-2), all[0].at(-1)]);
    const sum = all.reduce((s, list) => s + flops(list), 0) - (all.length - 1) * edge;
    assert.equal(modelTotals(qwen4.arch, qwen4.config, { position: 10 }).flopsPerToken, sum);
    assert.deepEqual(ids(journey(qwen4, 0)).slice(0, 2), ["embed", "gr_mix1"]);
  });
  it("does not throw on the config alone, where the module is not detected", () => {
    const bare = { arch: archOf("Qwen__Qwen4-35B-A3B", { configOnly: true }), config: qwen4.config };
    assert.doesNotThrow(() => journey(bare, 1));
    assert.doesNotMatch(JSON.stringify(journey(bare, 1)), /undefined|NaN/);
  });
});

describe("modelTotals", () => {
  it("reproduces 192 KiB of KV per token for 48 layers, 8 KV heads and head dim 128", () => {
    const config = { ...BASE, num_hidden_layers: 48, num_attention_heads: 48, num_key_value_heads: 8, head_dim: 128, hidden_size: 3072 };
    const totals = modelTotals(buildArch({ repo: "org/M", baseOf: null, config, rawConfig: config, tensors: new Map() }), config);
    assert.equal(totals.kvPerToken, 196608);
    assert.equal(fmtBytes(totals.kvPerToken), "192 KiB");
  });
  it("sums every layer plus the embedding and head", () => {
    const m = dense();
    const [a, b] = [0, 1].map((i) => journey(m, i));
    const flops = (steps) => steps.reduce((s, x) => s + x.flops, 0);
    const edge = flops([a[0], a.at(-2), a.at(-1)]);
    assert.equal(modelTotals(m.arch, m.config, { position: 10 }).flopsPerToken, flops(a) + flops(b) - edge);
  });
  it("counts a looped model's layers once per loop", () => {
    const once = dense();
    const twice = dense({ ...BASE, num_loops: 2 });
    assert.equal(modelTotals(twice.arch, twice.config).kvPerToken, 2 * modelTotals(once.arch, once.config).kvPerToken);
  });
  it("grows the weight and cache traffic with position", () => {
    const m = dense();
    const at = (position) => modelTotals(m.arch, m.config, { position });
    assert.ok(at(1000).bytesPerToken > at(10).bytesPerToken);
    assert.equal(at(1000).kvAtPosition, 100 * at(10).kvAtPosition);
  });
});

describe("formatters", () => {
  it("picks B, KiB, MiB or GiB and drops trailing zeros", () => {
    assert.equal(fmtBytes(1023), "1023 B");
    assert.equal(fmtBytes(196608), "192 KiB");
    assert.equal(fmtBytes(1.5 * 1024 ** 2), "1.5 MiB");
    assert.equal(fmtBytes(2 * 1024 ** 3), "2 GiB");
  });
  it("picks FLOP, KFLOP, MFLOP or GFLOP", () => {
    assert.equal(fmtFlops(999), "999 FLOP");
    assert.equal(fmtFlops(15360), "15.36 KFLOP");
    assert.equal(fmtFlops(69.65e6), "69.65 MFLOP");
    assert.equal(fmtFlops(18.17e9), "18.17 GFLOP");
  });
});

describe("KV cache with a global-every-n sliding pattern", () => {
  const config = { ...BASE, num_hidden_layers: 8, global_attention_every_n_layers: 4, local_attention_window: 4 };
  const m = model(config, {});
  it("caps sliding layers at the window and lets global layers grow", () => {
    const totals = modelTotals(m.arch, m.config, { position: 10 });
    assert.equal(totals.kvPerToken, 8 * 128);
    assert.equal(totals.kvAtPosition, 2 * 10 * 128 + 6 * 4 * 128);
  });
});


describe("weight bytes follow the stored dtype", () => {
  const formats = {
    fp8: {
      quantization_config: { quant_method: "fp8", fmt: "e4m3" },
      store: (p, [out, inn]) => [[`${p}.weight`, { dtype: "F8_E4M3", shape: [out, inn] }], [`${p}.weight_scale_inv`, { dtype: "BF16", shape: [1, 1] }]],
    },
    awq: {
      quantization_config: { quant_method: "awq", bits: 4, group_size: 32 },
      store: (p, [out, inn]) => [
        [`${p}.qweight`, { dtype: "I32", shape: [inn, out / 8] }],
        [`${p}.qzeros`, { dtype: "I32", shape: [inn / 32, out / 8] }],
        [`${p}.scales`, { dtype: "F16", shape: [inn / 32, out] }],
      ],
    },
    bitsandbytes: {
      quantization_config: { quant_method: "bitsandbytes", load_in_4bit: true },
      store: (p, [out, inn]) => [[`${p}.weight`, { dtype: "U8", shape: [(out * inn) / 2, 1] }], [`${p}.weight.absmax`, { dtype: "F32", shape: [(out * inn) / 64] }]],
    },
  };
  const quantLayer = (i, store) => Object.fromEntries(Object.entries(denseLayer(i)).flatMap(([name, shape]) =>
    (/_proj\.weight$/.test(name) ? store(name.replace(/\.weight$/, ""), shape) : [[name, shape]])));
  const quantized = (format) => {
    const { quantization_config, store } = formats[format];
    return model({ ...BASE, quantization_config }, { ...GLOBALS, ...quantLayer(0, store), ...quantLayer(1, store) });
  };
  const bf16 = journey(dense(), 0);
  const WEIGHT_STEPS = { qkv: 3, o_proj: 1, ffn: 3 }; // projections per step

  it("FP8 reads one byte per weight plus its scales, with the same FLOPs as bf16", () => {
    const fp8 = journey(quantized("fp8"), 0);
    for (const [id, projections] of Object.entries(WEIGHT_STEPS)) {
      assert.equal(byId(fp8, id).flops, byId(bf16, id).flops, id);
      assert.equal(byId(fp8, id).bytesRead, byId(bf16, id).bytesRead / 2 + projections * 2, id);
    }
  });
  it("AWQ counts unpacked weights for FLOPs and reads under half the bf16 bytes", () => {
    const awq = journey(quantized("awq"), 0);
    for (const id of Object.keys(WEIGHT_STEPS)) {
      assert.equal(byId(awq, id).flops, byId(bf16, id).flops, id);
      assert.ok(byId(awq, id).bytesRead < byId(bf16, id).bytesRead / 2, id);
    }
  });
  it("packed storage shapes, such as a bitsandbytes q_proj of [n, 1], do not change heads or widths", () => {
    for (const format of Object.keys(formats)) {
      const steps = journey(quantized(format), 0);
      assert.equal(byId(steps, "qkv").ops[0].to, "q [64] = 4 heads × 16", format);
      for (const id of ["qkv", "attend", "o_proj", "ffn"]) assert.deepEqual(byId(steps, id).ops, byId(bf16, id).ops, `${format} ${id}`);
    }
  });
});
