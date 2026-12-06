import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf } from "../fixtures/models.js";
import { PANEL_W, panelsOf } from "./panels.js";
import { THEMES } from "./svg.js";

const T = THEMES.day;
const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
const draw = (arch, layer, id) => {
  const panel = panelsOf(arch, layer, T).find((p) => p.id === id);
  return panel ? panel.draw(0, 0, PANEL_W) : null;
};
const words = (svg) => [...svg.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1].replace(/<[^>]+>/g, "")).join(" | ");
/** The same text with the line breaks of a wrapped sentence taken out. */
const flat = (svg) => words(svg).replace(/ \| /g, " ").replaceAll("\u00a0", " ");

describe("the attention panel", () => {
  it("names each projection of a grouped-query layer with its real shape", () => {
    const text = words(draw(qwen4, 3, "attn"));
    assert.match(text, /k_proj \| 2,048 → 512 \| 2 heads × 256/);
    assert.match(text, /q_proj \| gate \| 2,048 → 8,192/);
    assert.match(text, /o_proj \| 4,096 → 2,048/);
  });

  it("draws the sparse-attention mask on a QSA layer and the fixed state on a linear layer, and not the other's", () => {
    const full = words(draw(qwen4, 3, "attn"));
    assert.match(full, /KEYS →/);
    assert.match(full, /Rows are queries/);
    assert.doesNotMatch(full, /STATE PER HEAD/);
    const linear = words(draw(qwen4, 0, "attn"));
    assert.match(linear, /STATE PER HEAD/);
    assert.match(linear, /A KV CACHE WOULD/);
    assert.doesNotMatch(linear, /KEYS →/);
  });

  it("shows the cache bars for a layer that keeps a cache and none for one that keeps a state", () => {
    assert.match(flat(draw(qwen4, 3, "attn")), /1,024 values per token.*8,192 with one per query head \(8× more\)/);
    assert.doesNotMatch(words(draw(qwen4, 0, "attn")), /KV CACHE \|/);
  });

  it("explains a latent-attention cache next to what multi-head attention would hold", () => {
    const text = flat(draw(archOf("deepseek-ai__DeepSeek-V3"), 3, "attn"));
    assert.match(text, /kv_a_proj 7,168 → 576/);
    assert.match(text, /576 values per token: 512 latent \+ 64 RoPE key/);
    assert.match(text, /40,960 with k and v per head/);
  });

  it("states the square-root scale in the note when the matrices span a wide range", () => {
    assert.match(words(draw(archOf("deepseek-ai__DeepSeek-V3"), 3, "attn")), /√ scale/);
    assert.match(words(draw(qwen4, 3, "attn")), /drawn to scale · 1 grid cell = /);
  });
});

describe("the feed-forward panel", () => {
  it("draws one cell per expert, the example picks in amber and the shared expert boxed, in words that say it is an example", () => {
    const svg = draw(qwen4, 3, "ffn");
    const text = flat(svg);
    assert.match(text, /8 amber cells: the experts one example token picked/);
    assert.match(text, /The boxed cell is the shared expert/);
    assert.match(text, /router 2,048 → 256/);
    assert.equal((svg.match(new RegExp(`<rect[^>]* fill="${T.amber}"`, "g")) ?? []).length, 8 + 1);
  });

  it("labels packed expert weights with their logical shape", () => {
    const text = words(draw(archOf("openai__gpt-oss-20b"), 0, "ffn"));
    assert.match(text, /gate_up_proj \| 2,880 → 5,760 · packed \| MXFP4 · logical shape/);
  });

  it("shows a dense block's gate, up and down on one scale", () => {
    const text = words(draw(archOf("Qwen__Qwen3-0.6B"), 0, "ffn"));
    assert.match(text, /gate_proj.*up_proj.*down_proj/);
    assert.match(text, /SwiGLU 1,024 → 3,072 → 1,024/);
  });
});

describe("the residual panel", () => {
  it("appears only where the model has parallel residual streams, and draws their read and write steps", () => {
    assert.deepEqual(panelsOf(qwen4, 3, T).map((p) => p.id), ["ffn", "attn", "norm1"]);
    assert.deepEqual(panelsOf(archOf("Qwen__Qwen3-0.6B"), 0, T).map((p) => p.id), ["ffn", "attn"]);
    const text = words(draw(qwen4, 3, "norm1"));
    assert.match(text, /Gated residual · 4 streams/);
    assert.match(text, /mix \| block \| inject/);
  });
});

describe("the attention panel's matrices", () => {
  it("puts the output projection named dense under OUT (Phi-2, Pythia) and the fused query_key_value under IN (Pythia)", () => {
    assert.match(words(draw(archOf("microsoft__phi-2"), 0, "attn")), /IN \| q_proj .* v_proj \| 2,560 → 2,560 \| 32 heads × 80 \| OUT \| dense \| 2,560 → 2,560 \| back to the stream/);
    assert.match(words(draw(archOf("EleutherAI__pythia-160m"), 0, "attn")), /IN \| query_key_value \| 768 → 2,304 \| q, k, v for every head \| OUT \| dense \| 768 → 768 \| back to the stream/);
  });
});

describe("the feed-forward panel", () => {
  it("names a plain MLP by its activation, with an up and a down matrix and no gate (Phi-2 fc1, fc2)", () => {
    const text = words(draw(archOf("microsoft__phi-2"), 0, "ffn"));
    assert.match(text, /Feed-forward · gelu_new/);
    assert.match(text, /gelu_new 2,560 → 10,240 → 2,560/);
    assert.match(text, /UP · DOWN/);
    assert.doesNotMatch(text, /gated|SwiGLU|GATE/);
  });

  it("puts the matrix that expands first and gives its width, whatever the names (Pythia dense_h_to_4h, dense_4h_to_h)", () => {
    const text = words(draw(archOf("EleutherAI__pythia-160m"), 0, "ffn"));
    assert.match(text, /gelu 768 → 3,072 → 768/);
    assert.match(text, /UP · DOWN \| dense_h_to_4h \| 768 → 3,072 \| dense_4h_to_h \| 3,072 → 768/);
  });

  it("keeps SwiGLU for a gated silu block (Qwen3)", () => {
    const text = words(draw(archOf("Qwen__Qwen3-0.6B"), 0, "ffn"));
    assert.match(text, /Feed-forward · SwiGLU/);
    assert.match(text, /GATE · UP · DOWN/);
  });

  it("draws Granite's stacked experts as one routed expert, and a quarter of them per token", () => {
    const text = flat(draw(archOf("ibm-granite__granite-3.1-1b-a400m-instruct"), 0, "ffn"));
    assert.match(text, /ONE ROUTED EXPERT · ×32/);
    assert.match(text, /12\.6M of the 50\.4M weights in this block run for one token/);
  });

  it("names the experts by the model's own gated activation (Motif-3 experts use PolyNorm)", () => {
    const text = words(draw(archOf("Motif-Technologies__Motif-3"), 2, "ffn"));
    assert.match(text, /each gated poly_norm 4,096 → 1,280 → 4,096/);
    assert.doesNotMatch(text, /SwiGLU/);
  });
});

describe("every panel", () => {
  for (const id of MODEL_IDS) {
    for (const configOnly of [false, true]) {
      it(`builds without throwing and fits its width: ${id}${configOnly ? " (config only)" : ""}`, () => {
        const arch = configOnly ? archOf(id, { configOnly }) : archOf(id);
        for (const layer of new Set([0, arch.layers.length >> 1, arch.layers.length - 1])) {
          for (const p of panelsOf(arch, layer, T)) {
            const svg = p.draw(0, 0, PANEL_W);
            assert.doesNotMatch(svg, /undefined|NaN|\[object|Infinity/);
            assert.ok(p.needs <= PANEL_W - 40, `${id} layer ${layer} ${p.id} needs ${p.needs}`);
            assert.ok(p.h > 100 && p.h < 700, `${p.id} height ${p.h}`);
          }
        }
      });
    }
  }

  it("says the weight shapes are not available when only the config is known", () => {
    const arch = archOf("Qwen__Qwen3-0.6B", { configOnly: true });
    for (const id of ["attn", "ffn"]) assert.match(words(draw(arch, 0, id)), /weight shapes not available \(config only\)/);
    assert.doesNotMatch(words(draw(qwen4, 3, "attn")), /weight shapes not available/);
  });

  it("is drawn in the theme it is given", () => {
    const night = panelsOf(qwen4, 3, THEMES.night)[1].draw(0, 0, PANEL_W);
    const day = panelsOf(qwen4, 3, T)[1].draw(0, 0, PANEL_W);
    assert.ok(night.includes(THEMES.night.panel) && night.includes(THEMES.night.ink));
    assert.ok(!day.includes(THEMES.night.panel) && !day.includes(THEMES.night.ink) && !day.includes(THEMES.night.amber));
  });
});
