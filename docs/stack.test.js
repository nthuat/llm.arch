import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf } from "../fixtures/models.js";
import { designsOf } from "./designs.js";
import { WAYPOINTS } from "./scene.js";
import { COLUMN_W, STACK_W, blockRuns, columnGeometry, stackOf } from "./stack.js";
import { THEMES } from "./svg.js";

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

describe("column geometry", () => {
  for (const id of MODEL_IDS) {
    for (const configOnly of [false, true]) {
      it(`gives every waypoint a block and a hop inside the column: ${id}${configOnly ? " (config only)" : ""}`, () => {
        const arch = archOf(id, { configOnly });
        for (const layer of designsOf(arch).map((d) => d.layers[0])) {
          for (const glosses of [true, false]) {
            const { geometry: g, w, h, svg } = stackOf(arch, layer, T, { glosses });
            assert.doesNotMatch(svg, /undefined|NaN|\[object/);
            for (const wp of WAYPOINTS) {
              const [cx, cy, bw, bh] = g.blocks[wp];
              assert.ok(cx - bw / 2 >= 0 && cx + bw / 2 <= w && cy - bh / 2 >= 0 && cy + bh / 2 <= h, `${wp} of layer ${layer} lies inside the column`);
              const [from, to] = g.hops[wp];
              assert.ok(from > to, `${wp} hop runs upward`);
            }
            assert.deepEqual(Object.keys(g.skips), ["add1", "add2"]);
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
    for (const wp of WAYPOINTS) assert.equal(g.blocks[wp].length, 4);
  });
});
