import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf } from "../fixtures/models.js";
import { BLOCKS } from "./arch.js";
import { designsOf } from "./designs.js";
import { blockAt } from "./looks.js";
import { waypointsOf } from "./scene.js";
import { COLUMN_W, STACK_W, blockRuns, columnGeometry, stackOf } from "./stack.js";
import { THEMES, tint } from "./svg.js";

const T = THEMES.day;
const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
const plain = archOf("Qwen__Qwen3-0.6B");
const count = (svg, re) => (svg.match(re) ?? []).length;

describe("blockRuns", () => {
  it("reads a hybrid model as one repeating run list", () => {
    const { repeat, period, runs } = blockRuns(qwen4);
    assert.deepEqual([repeat, period], [10, 4]);
    assert.deepEqual(runs.map((r) => [r.start, r.count, r.attnType]), [[0, 3, "linear_attention"], [3, 1, "full_attention"]]);
  });

  it("splits a dense-then-MoE model into two runs that do not repeat", () => {
    const { repeat, runs } = blockRuns(archOf("deepseek-ai__DeepSeek-V3"));
    assert.equal(repeat, 1);
    assert.deepEqual(runs.map((r) => [r.start, r.count, r.mlpType]), [[0, 3, "dense"], [3, 58, "moe"]]);
  });
});

describe("the stack", () => {
  it("draws the selected run in full and the others as short blocks that name the layer a click draws", () => {
    const { svg } = stackOf(qwen4, 3, T);
    assert.match(svg, /× 10/);
    assert.match(svg, /drawn: /);
    assert.equal(count(svg, /data-layer="0"/g), 1);
    assert.equal(count(svg, /data-layer="3"/g), 0);
    assert.match(svg, /role="button" tabindex="0" aria-label="layers 0–2: Gated DeltaNet, mixture of experts\. Draw layer 0\."/);
    assert.equal(count(stackOf(qwen4, 0, T).svg, /data-layer="3"/g), 1);
  });

  it("keeps every part clickable, and leaves the short blocks and parts unwired when it is not interactive", () => {
    const { svg } = stackOf(qwen4, 3, T);
    for (const part of ["embed", "norm1", "attn", "norm2", "ffn", "final_norm", "head", "mtp", "vision"]) assert.equal(count(svg, new RegExp(`data-part="${part}"`, "g")), 1, part);
    assert.doesNotMatch(stackOf(qwen4, 3, T, { interactive: false }).svg, /data-part|data-layer|tabindex/);
  });

  it("rings the selected part in the mark colour, and only that one", () => {
    const ring = `stroke="${T.mark}" stroke-width="2.5"`;
    assert.equal(count(stackOf(qwen4, 3, T, { selected: "attn" }).svg, new RegExp(ring, "g")), 1);
    assert.equal(count(stackOf(qwen4, 3, T).svg, new RegExp(ring, "g")), 0);
  });

  it("draws the ring as an outline, so the box under it keeps its own tint", () => {
    const { svg } = stackOf(qwen4, 3, T, { selected: "attn" });
    assert.match(svg, new RegExp(`<rect [^>]*fill="none" stroke="${T.mark}" stroke-width="2.5"`));
    assert.doesNotMatch(svg, /fill-opacity/);
  });

  it("draws the MTP head and the vision tower only when the checkpoint has them, and inside the column's width", () => {
    assert.equal(stackOf(plain, 0, T).w, COLUMN_W);
    assert.doesNotMatch(stackOf(plain, 0, T).svg, /data-part="(mtp|vision)"/);
    assert.equal(stackOf(qwen4, 3, T).w, STACK_W);
    assert.ok(STACK_W <= 410);
  });

  it("draws the vision tower beside the token embedding, with a dashed arrow into it and its path from the config", () => {
    for (const glosses of [true, false]) {
      const { svg, geometry: g } = stackOf(qwen4, 3, T, { glosses });
      const [ex, ey, ew] = g.blocks.embed;
      const [vx, vy, vw, vh] = g.blocks.vision;
      assert.equal(vy, ey, "level with the embedding");
      assert.ok(vx - vw / 2 >= ex + ew / 2 + 12, "right of the embedding, with room for the arrow");
      assert.ok(vx + vw / 2 <= STACK_W);
      assert.ok(g.blocks.final_norm[1] < vy - vh, "far from the final norm");
      const group = svg.match(/<g data-part="vision".*?<\/g>/s)[0];
      assert.deepEqual([...group.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1]), ["Vision tower", "patch 16", "→ 27 blocks", "→ merge 2×2"]);
      assert.match(group, new RegExp(`<line x1="${vx - vw / 2}" y1="${vy}" x2="${ex + ew / 2 + 6}" y2="${vy}"[^>]*stroke-dasharray`), "a dashed line from the tower to the embedding");
      assert.match(group, new RegExp(`<path d="M${ex + ew / 2 + 6} ${vy - 3.5} L${ex + ew / 2} ${vy} `), "its arrow points into the embedding");
    }
  });

  it("draws the MTP head for DeepSeek-V3, whose MTP module is stored as layer 61", () => {
    const deepseek = archOf("deepseek-ai__DeepSeek-V3");
    assert.match(stackOf(deepseek, 3, T).svg, /data-part="mtp"/);
    assert.ok(deepseek.globals.mtp.some((g) => g.pattern === "model.layers.N.eh_proj.weight"));
  });

  it("writes a gloss inside the boxes, and none for a thumbnail", () => {
    assert.match(stackOf(qwen4, 3, T).svg, /looks up one vector per token/);
    assert.match(stackOf(qwen4, 3, T).svg, /scores every vocabulary token/);
    assert.doesNotMatch(stackOf(qwen4, 3, T, { glosses: false }).svg, /looks up one vector/);
    assert.ok(stackOf(qwen4, 3, T, { glosses: false }).h < stackOf(qwen4, 3, T).h);
  });

  it("draws hyper-connections as parallel residual lines with a stream count and the inject labels", () => {
    const { svg } = stackOf(qwen4, 3, T);
    assert.match(svg, />4 streams</);
    assert.equal(count(svg, />inject</g), 2);
    assert.match(svg, />GR mix · RMSNorm</);
    assert.ok(count(svg, /stroke-width="0\.85"/g) > 20);
    assert.doesNotMatch(stackOf(plain, 0, T).svg, /streams|inject/);
  });

  it("adds the post-norms of a sandwich norm inside the full block", () => {
    const bare = { ...plain, mechanisms: [] };
    const sandwich = { ...bare, mechanisms: [{ id: "sandwich_norm", name: "Sandwich norm", short: "Sandwich", layers: null, facts: {} }] };
    const { svg, h } = stackOf(sandwich, 0, T);
    assert.match(svg, />Post-attention RMSNorm</);
    assert.match(svg, />Post-feed-forward RMSNorm</);
    assert.equal(h, stackOf(bare, 0, T).h + 96);
  });

  it("says how many layers a looped model runs", () => {
    const { svg } = stackOf({ ...plain, loops: 2 }, 0, T);
    assert.match(svg, /28 distinct layers/);
    assert.match(svg, /run 2× = 56/);
  });

  it("shows the selected run with its neighbours and folds the rest when the runs are many", () => {
    const motif = archOf("Motif-Technologies__Motif-3");
    assert.ok(blockRuns(motif).runs.length > 6);
    const { svg, h } = stackOf(motif, 20, T);
    assert.ok(count(svg, /data-layer=/g) <= 2);
    assert.match(svg, /\+ \d+ more blocks? · see the layer ruler/);
    assert.ok(h < 1100, `${h}`);
  });
});

describe("the n-gram input at the start of a layer (Qwen4 layer 1)", () => {
  const holder = stackOf(qwen4, 1, T);
  const g = holder.geometry;
  const y = (path) => Number(path.match(/^M[\d.]+ ([\d.]+)/)[1]);
  it("draws one solid, clickable box on that layer and none on the others, and nothing on the token embedding", () => {
    assert.equal(count(holder.svg, /data-part="ngram"/g), 1);
    for (const layer of [0, 2, 3, 39]) assert.doesNotMatch(stackOf(qwen4, layer, T).svg, /data-part="ngram"|N-gram embedding/);
    for (const layer of [0, 1, 3]) assert.doesNotMatch(stackOf(qwen4, layer, T).svg, /n-gram 20/);
    const group = holder.svg.match(/<g data-part="ngram".*?<\/g>/s)[0];
    assert.match(group, />N-gram embedding</);
    assert.match(group, />only <\/tspan><tspan [^>]*>layer 1</, "the run of layers it is drawn in does not all have it");
    assert.match(group, /20\.48B table/);
    assert.match(group, /2–3-grams × 8 heads/);
    assert.match(group, /hashes each token/);
    assert.ok(group.includes(`stroke="${tint(T.op.embed, 0.85)}"`), "in the embedding colour");
    assert.doesNotMatch(group, /stroke-dasharray/);
  });
  it("feeds the box from a token-ids stub and joins its output to the streams with an add", () => {
    assert.equal(count(holder.svg, />token ids</g), 2);
    assert.equal(count(holder.svg, /<circle [^>]*r="8"/g), 3);
    assert.equal(count(stackOf(qwen4, 0, T).svg, /<circle [^>]*r="8"/g), 2);
    assert.match(holder.svg, />adds to all 4 streams</);
    assert.equal(count(stackOf(qwen4, 0, T).svg, />token ids</g), 1);
  });
  it("puts the add below the skip's tap, so the skip carries the sum, and the box beside the streams", () => {
    const [bx, by, bw, bh] = g.blocks.ngram;
    assert.ok(bx - bw / 2 > g.cx + 8 && bx + bw / 2 < g.cx + 170, "the box stands right of the streams, inside the block");
    assert.ok(y(g.skips.add1) < by, "the skip leaves the streams above the add");
    assert.ok(by > g.blocks.norm1[1], "below the first norm");
    const [stubTop, boxBottom, route] = g.hops.ngram;
    assert.ok(stubTop > boxBottom && boxBottom > by, "the hop runs up from the stub to the box");
    assert.equal(route.match(/M/g).length, 2);
    assert.match(route, new RegExp(`H${g.cx + 8}$`), "and ends on the add");
  });
  it("makes the block taller by the room the input needs and moves nothing above it relative to itself", () => {
    const bare = stackOf(qwen4, 0, T).geometry;
    const room = holder.h - stackOf(qwen4, 0, T).h;
    assert.ok(room > 100 && room < 200, `${room}`);
    for (const wp of ["norm1", "attn", "ffn", "add2"]) assert.equal(g.blocks[wp][1] - g.blocks.attn[1], bare.blocks[wp][1] - bare.blocks.attn[1], wp);
  });
  it("anchors the box's connector on its right edge, and leaves a thumbnail's gloss out", () => {
    const { anchors } = holder;
    assert.ok(anchors.ngram.x > g.blocks.ngram[0] && anchors.ngram.h > 40);
    assert.ok(stackOf(qwen4, 1, T, { glosses: false }).h < holder.h);
    assert.doesNotMatch(stackOf(qwen4, 1, T, { glosses: false }).svg, /hashes each token/);
  });
  it("gives the step view the box and the hop its waypoint needs, in the step view's frame", () => {
    const col = columnGeometry(qwen4, 1);
    for (const wp of waypointsOf(blockAt(qwen4, 1))) {
      assert.equal(col.blocks[wp].length, 4, wp);
      assert.ok(col.hops[wp][0] > col.hops[wp][1], wp);
    }
    assert.equal(col.blocks.ngram[0], stackOf(qwen4, 1, T, { glosses: false }).geometry.blocks.ngram[0] + 40);
    assert.match(col.hops.ngram[2], /^M[\d.]+ [\d.]+V[\d.]+M[\d.]+ [\d.]+H[\d.]+$/);
    assert.equal(columnGeometry(qwen4, 0).blocks.ngram, undefined);
  });
  it("draws the same input in a parallel block, beside its lanes", () => {
    const phi = archOf("microsoft__phi-2");
    const withInput = { ...phi, mechanisms: [...phi.mechanisms, { id: "ngram_embedding", name: "N-gram embedding", short: "N-gram", layers: [0], facts: { tableParams: 1e9, ngramSize: 3, hashHeadsPerOrder: 4, embedDim: 64 } }] };
    const { svg, geometry } = stackOf(withInput, 0, T);
    assert.equal(count(svg, /data-part="ngram"/g), 1);
    const [, by] = geometry.blocks.ngram;
    assert.ok(by > geometry.blocks.norm1[1], "below the norm");
    for (const wp of waypointsOf(blockAt(withInput, 0))) assert.ok(geometry.blocks[wp] && geometry.hops[wp], wp);
    assert.equal(blockAt(withInput, 0).kind, BLOCKS.parallel.kind);
    assert.doesNotMatch(svg, /undefined|NaN/);
  });
});

describe("a parallel block", () => {
  const phi = archOf("microsoft__phi-2");
  const pythia = archOf("EleutherAI__pythia-160m");
  const norms = (svg) => count(svg, />LayerNorm<\/text>/g); // the block's norms; the final one reads "Final LayerNorm"
  it("draws one norm, attention and the feed-forward block side by side, and one add (Phi-2)", () => {
    const { svg, geometry: g } = stackOf(phi, 0, T);
    assert.equal(norms(svg), 1);
    assert.doesNotMatch(svg, /data-part="norm2"/);
    assert.equal(count(svg, /<circle [^>]*r="8"/g), 1);
    assert.equal(g.blocks.attn[1], g.blocks.ffn[1], "the two boxes are level");
    assert.ok(g.blocks.attn[0] < g.blocks.norm1[0] && g.blocks.norm1[0] < g.blocks.ffn[0], "attention left of the norm, the feed-forward block right of it");
    assert.deepEqual(Object.keys(g.skips), ["add2"]);
    assert.equal(count(stackOf(plain, 0, T).svg, /<circle [^>]*r="8"/g), 2);
  });
  it("puts a norm under each box when the checkpoint stores two (Pythia)", () => {
    const { svg, geometry: g } = stackOf(pythia, 0, T);
    assert.equal(norms(svg), 2);
    assert.equal(g.blocks.norm1[1], g.blocks.norm2[1]);
    assert.deepEqual([g.blocks.norm1[0], g.blocks.norm2[0]], [g.blocks.attn[0], g.blocks.ffn[0]]);
  });
  it("routes the token from the norm into each lane and from both lanes into the add", () => {
    const g = columnGeometry(phi, 0);
    for (const id of ["attn", "ffn"]) assert.match(g.hops[id][2], new RegExp(`H${g.blocks[id][0]} ?V`), id);
    assert.equal(g.hops.add2[2].match(/M/g).length, 2);
  });
  it("turns the attention connector below the feed-forward box, so it does not cut through it", () => {
    const { anchors, geometry: g } = stackOf(phi, 0, T);
    const [, cy, , h] = g.blocks.ffn;
    assert.ok(anchors.attn.lead > cy + h / 2);
  });
});

describe("column geometry", () => {
  for (const id of MODEL_IDS) {
    for (const configOnly of [false, true]) {
      it(`gives every waypoint a block and a hop inside the column: ${id}${configOnly ? " (config only)" : ""}`, () => {
        const arch = archOf(id, { configOnly });
        for (const layer of designsOf(arch).map((d) => d.layers[0])) {
          for (const glosses of [true, false]) {
            const { geometry: g, w, h, svg } = stackOf(arch, layer, T, { glosses });
            assert.doesNotMatch(svg, /undefined|NaN|\[object/);
            for (const wp of waypointsOf(blockAt(arch, layer))) {
              const [cx, cy, bw, bh] = g.blocks[wp];
              assert.ok(cx - bw / 2 >= 0 && cx + bw / 2 <= w && cy - bh / 2 >= 0 && cy + bh / 2 <= h, `${wp} of layer ${layer} lies inside the column`);
              const [from, to] = g.hops[wp];
              assert.ok(from > to, `${wp} hop runs upward`);
            }
            assert.deepEqual(Object.keys(g.skips), Object.keys(arch.block.skips));
          }
        }
      });
    }
  }

  it("is the stack's geometry moved into the step view's frame, with the canvas size", () => {
    const g = columnGeometry(qwen4, 3);
    const s = stackOf(qwen4, 3, T, { glosses: false });
    assert.equal(g.width, 1180);
    assert.equal(g.cx, s.geometry.cx + 40);
    assert.equal(g.blocks.attn[1], s.geometry.blocks.attn[1] + 95);
    assert.match(g.skips.add1, /^M\d/);
    assert.ok(g.height >= s.h + 95);
    // The first arrow starts below the token ids label and well inside the canvas.
    const [from, to] = g.hops.tok;
    assert.ok(from > to && from <= g.height - 16, `the arrow starts at ${from} in a canvas ${g.height} tall`);
    assert.equal(to, s.h + 95);
    for (const wp of waypointsOf(qwen4.block)) assert.equal(g.blocks[wp].length, 4);
  });
});
