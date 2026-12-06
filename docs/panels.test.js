import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf } from "../fixtures/models.js";
import { blockMask } from "./maskgen.js";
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
    assert.match(text, /q_proj \| 2,048 → 8,192 \| 16 × 512: q then gate/, "each head's query and gate side by side, not a matrix split in two");
    assert.match(flat(draw(qwen4, 3, "attn")), /GATE The attention output is gated: sigmoid, per channel, 4,096 wide\. The gate comes from the second half of each head&#39;s 512 q_proj outputs\./);
    assert.match(text, /o_proj \| 4,096 → 2,048/);
  });

  it("says what a Gated DeltaNet does to q and k, to the state and to its output, beside the state", () => {
    const qwen4Gdn = flat(draw(qwen4, 0, "attn"));
    assert.match(qwen4Gdn, /STATE No KV cache\. A fixed state of 32 heads × 128 × 128 = 524,288 values, and 24,576 more in the conv, the same at any length\./);
    assert.match(qwen4Gdn, /Q, K L2-normalised, q scaled by 1\/√128; each q\/k head serves 2 v heads\./);
    assert.match(qwen4Gdn, /DECAY Each token the state decays by exp\(−exp\(A_log\)·softplus\(a \+ dt_bias\)\), and sigmoid\(b\) sets how much of v − Sᵀk is written\./);
    assert.match(qwen4Gdn, /NORM The output is RMS-normed per head, times sigmoid\(z\), before out_proj\./);
    assert.match(flat(draw(archOf("Qwen__Qwen3-Next-80B-A3B-Instruct"), 0, "attn")), /NORM The output is RMS-normed per head, times SiLU\(z\), before out_proj\./);
    assert.doesNotMatch(flat(draw(archOf("upstage__Solar-Open2-250B"), 1, "attn")), /DECAY|NORM/, "Kimi Delta Attention's code was not read for these");
  });

  it("says the rotation is M-RoPE with the config's sections, where the config has them", () => {
    assert.match(flat(draw(qwen4, 3, "attn")), /ROPE Rotary positions turn only 64 of each head&#39;s 256 dims: M-RoPE, 11\/11\/10 pairs for time, height, width\./);
    assert.doesNotMatch(flat(draw(archOf("Qwen__Qwen3-Next-80B-A3B-Instruct"), 3, "attn")), /M-RoPE/);
  });

  it("adds the indexer's block keys to a QSA layer's cache bars (cache.update_compressed_states)", () => {
    assert.match(flat(draw(qwen4, 3, "attn")), /KV CACHE 1,024 values per token: k and v, 2 heads × 256 \+32 for the indexer: one 128-wide key per block of 4 8,192 with one per query head/);
    assert.doesNotMatch(flat(draw(archOf("Qwen__Qwen3-Next-80B-A3B-Instruct"), 3, "attn")), /indexer/);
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

  it("captions the QSA mask with the rule it draws: complete blocks compete, the unfinished block's tokens are added", () => {
    assert.match(flat(draw(qwen4, 3, "attn")), /Each query reads its best complete blocks, plus the tokens of its unfinished block\. Drawn small: 12 tokens, blocks of 4, a budget of 1 block\./);
  });

  it("draws a QSA query reading its budget of complete blocks, its own block competing once complete, plus its unfinished block's tokens", () => {
    const { block, keep, rows } = blockMask(4);
    rows.forEach((row, q) => {
      const complete = Math.floor((q + 1) / block);
      const read = row.flatMap((hit, k) => (hit ? [k] : []));
      const tail = read.filter((k) => k >= complete * block);
      const blocks = new Set(read.filter((k) => k < complete * block).map((k) => Math.floor(k / block)));
      assert.ok(read.every((k) => k <= q), `query ${q} reads only earlier keys`);
      assert.equal(blocks.size, Math.min(keep, complete), `query ${q} reads its budget of complete blocks`);
      for (const b of blocks) assert.ok([0, 1, 2, 3].every((i) => row[b * block + i]), `query ${q} reads all of block ${b}`);
      assert.deepEqual(tail, Array.from({ length: (q + 1) % block }, (_, i) => complete * block + i), `query ${q} reads its unfinished block's tokens`);
    });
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

  it("says the shared expert is gated by sigmoid(shared_expert_gate(x)) where the checkpoint has that tensor, and not on DeepSeek-V3", () => {
    const qwen4Panel = draw(qwen4, 3, "ffn");
    assert.match(flat(qwen4Panel), /SHARED The boxed cell is the shared expert: every token runs it, on top of its 8, scaled by sigmoid\(shared_expert_gate\(x\)\)\./);
    assert.match(words(qwen4Panel), /\+ \| shared \| × σ\(gate\)/, "the gate is drawn where the panel draws the combine");
    assert.match(flat(draw(archOf("Qwen__Qwen3-Next-80B-A3B-Instruct"), 3, "ffn")), /scaled by sigmoid\(shared_expert_gate\(x\)\)/);
    const deepseek = draw(archOf("deepseek-ai__DeepSeek-V3"), 3, "ffn");
    assert.match(flat(deepseek), /every token runs it, on top of its 8\./);
    assert.doesNotMatch(words(deepseek), /shared_expert_gate|σ\(gate\)/);
  });

  it("says under the router matrix how the router picks, for each family whose code was read, and nothing for the others", () => {
    const router = (id, layer) => {
      const lines = words(draw(archOf(id), layer, "ffn")).split(" | ");
      const role = lines[lines.indexOf("router") + 2];
      return /^[A-Z ]+$/.test(role) ? null : role;
    };
    assert.equal(router("Qwen__Qwen4-35B-A3B", 3), "softmax → top 8 → sum to 1");
    assert.equal(router("Qwen__Qwen3-Next-80B-A3B-Instruct", 3), "softmax → top 10 → sum to 1");
    assert.equal(router("Qwen__Qwen3-30B-A3B", 0), "softmax → top 8 → sum to 1");
    assert.equal(router("deepseek-ai__DeepSeek-V3", 3), "σ + bias → 4 of 8 groups → top 8");
    assert.equal(router("openai__gpt-oss-20b", 0), "top 4 → softmax");
    for (const id of ["poolside__Laguna-S-2.1", "upstage__Solar-Open2-250B"]) assert.equal(router(id, 2), null, id);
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
  it("says the gated residual's streams start as copies of the embedding, and that its gate and scale are computed per token", () => {
    const text = flat(draw(qwen4, 3, "norm1"));
    assert.match(text, /The token&#39;s embedding is copied into 4 parallel streams\./, "hidden_states.repeat(1, 1, hc_count)");
    assert.match(text, /MIX Before each sub-block, the 4 streams are RMS-normalised, gated per channel from all of them, and averaged\./);
    assert.match(text, /INJECT After it, the output is added to every stream, times a scale from 0 to 2 that the mix computed for this token\./);
    assert.doesNotMatch(text, /learned scale|split into/);
    assert.match(flat(draw(archOf("Motif-Technologies__Motif-3"), 0, "norm1")), /The residual path is split into/, "mHC keeps its words");
  });
});

describe("the n-gram embedding panel", () => {
  const ids = (arch, layer) => panelsOf(arch, layer, T).map((p) => p.id);
  const withFacts = (facts) => ({ ...qwen4, mechanisms: qwen4.mechanisms.map((m) => (m.id === "ngram_embedding" ? { ...m, facts: { ...m.facts, ...facts } } : m)) });
  it("comes last, on the layer that holds the module and on no other", () => {
    assert.deepEqual(ids(qwen4, 1), ["ffn", "attn", "norm1", "ngram"]);
    for (const layer of [0, 2, 3, 39]) assert.ok(!ids(qwen4, layer).includes("ngram"));
    assert.ok(!ids(archOf("Qwen__Qwen3-0.6B"), 0).includes("ngram"));
  });
  it("says what is looked up, from the config's n-gram size, heads and width", () => {
    const text = flat(draw(qwen4, 1, "ngram"));
    assert.match(text, /Embedding added in layer 1/);
    assert.match(text, /Each token and the 1–2 before it are hashed and looked up; a projection of the vector, gated per stream, is added to every residual stream as this layer starts\./, "value_proj(e) is gated, not e");
    assert.doesNotMatch(text, /the vector found is added/);
    assert.match(text, /2–3-grams × 8 heads = 16 lookups · 2,048-wide vector/);
    assert.match(text, /Each head picks one row of 128 values from the table/);
  });
  it("draws the key, value and conv shapes of the tensors, with the per-stream key", () => {
    const text = words(draw(qwen4, 1, "ngram"));
    assert.match(text, /key_proj \| 2,048 → 8,192 \| one key per stream: 4 × 2,048/);
    assert.match(text, /value_proj \| 2,048 → 2,048 \| one value, shared by the streams/);
    assert.match(text, /conv1d \| 8,192 channels × 4 \| depthwise, per channel/);
    assert.match(text, /20\.50B params/);
  });
  it("says how the gate and the conv work, and where the tables are counted", () => {
    const text = flat(draw(qwen4, 1, "ngram"));
    assert.match(text, /Each of the 4 streams has its own key/);
    assert.match(text, /GATE Each of the 4 streams has its own key, made from the looked-up vector\. The key and the stream are RMS-normed, and their dot product over √2,048, g, becomes sign\(g\)·√\|g\| and then a sigmoid, which scales the one shared value\. The module reads the stream only here\./);
    assert.match(text, /CONV The gated value is RMS-normed \(norm_conv\) and goes through a causal depthwise conv, kernel 4 with dilation 3, and SiLU; the result is added to the gated value as it was before the norm, so neighbouring tokens/);
    assert.match(text, /20\.48B values in 128 shards, 36% of the model\. They count under the token embedding/);
  });
  it("draws one lane per n-gram order, the current token in each, and the joined vector", () => {
    const svg = draw(qwen4, 1, "ngram");
    const text = words(svg);
    assert.match(text, /TOKENS \| HASH \| 8 HEADS \| JOINED/);
    assert.match(text, /t−1 \| t \| 2-gram.*t−2 \| t−1 \| t \| 3-gram/);
    assert.match(text, /2,048 values/);
    assert.equal((svg.match(new RegExp(`stroke="${T.amber}" stroke-width="1.4"`, "g")) ?? []).length, 2);
    const four = words(draw(withFacts({ ngramSize: 4 }), 1, "ngram"));
    assert.match(four, /4-gram/);
    assert.match(four, /t−3 \| t−2 \| t−1 \| t \| 4-gram/);
  });
  it("writes ? for a number the checkpoint does not give, and leaves the picture out without the n-gram size", () => {
    const bare = withFacts({ ngramSize: undefined, hashHeadsPerOrder: undefined, embedDim: undefined, convKernel: undefined });
    const text = flat(draw(bare, 1, "ngram"));
    assert.match(text, /n-grams × \? heads · \?-wide vector/);
    assert.doesNotMatch(text, /TOKENS|undefined|NaN/);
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
