import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildArch } from "./arch.js";
import { columnGeometry, layoutOf, place } from "./layout.js";
import { WAYPOINTS } from "./scene.js";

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

const rowAt = (p, id) => p.rows.find((r) => r.id === id);
const extraRow = (id) => ({ id, kind: "box", label: "Post-norm", part: null, waypoint: null, w: 110, h: 22, look: "plain", repeated: true, gap: 20 });
const withRowAfter = (layout, afterId, row) => {
  const i = layout.rows.findIndex((r) => r.id === afterId);
  return { ...layout, rows: [...layout.rows.slice(0, i + 1), row, ...layout.rows.slice(i + 1)] };
};

describe("layout", () => {
  const base = layoutOf(arch, 0);
  const placed = place(base);

  it("lists the model column bottom to top, ending at the output", () => {
    assert.equal(placed.rows[0].id, "sample");
    assert.equal(placed.rows.at(-1).id, "out");
    for (let i = 1; i < placed.rows.length; i++) assert.ok(placed.rows[i].y < placed.rows[i - 1].y);
  });

  it("inserting a row inside the block pushes every row below it down and grows the canvas", () => {
    const more = place(withRowAfter(base, "attn", extraRow("post_attn")));
    const shift = more.rows.find((r) => r.id === "post_attn").h + 20;
    for (const id of ["add1", "norm2", "ffn", "add2", "final_norm", "head", "out"]) assert.equal(rowAt(more, id).y, rowAt(placed, id).y);
    for (const id of ["sample", "tok", "embed", "norm1", "attn"]) assert.equal(rowAt(more, id).y, rowAt(placed, id).y + shift);
    assert.equal(more.height, placed.height + shift);
    assert.equal(more.block.h, placed.block.h + shift);
    assert.equal(more.shell.h, placed.shell.h + shift);
  });

  it("stacks an extra inset below the others", () => {
    const inset = { id: "extra", anchor: null, w: 300, h: 100, draw: () => "" };
    const more = place({ ...base, insets: [...base.insets, inset] });
    const last = more.insets.at(-1);
    const prev = more.insets.at(-2);
    assert.equal(last.id, "extra");
    assert.ok(last.y >= prev.y + prev.h);
    assert.ok(more.height >= last.y + last.h);
  });

  it("keeps the first inset level with the top of the shell", () => {
    assert.equal(placed.insets[0].y, placed.shell.y);
  });

  it("gives every waypoint a block and a hop, and the two skips a path", () => {
    const geo = columnGeometry(arch, 0);
    for (const id of WAYPOINTS) {
      assert.equal(geo.blocks[id].length, 4, id);
      const [from, to] = geo.hops[id];
      assert.ok(from > to, `${id} hop runs upward`);
    }
    assert.deepEqual(Object.keys(geo.skips), ["add1", "add2"]);
  });

  it("moves a block down when a row is inserted above it", () => {
    const geo = columnGeometry(arch, 0);
    const moved = place(withRowAfter(base, "attn", extraRow("extra")));
    assert.ok(moved.blocks.attn[1] > geo.blocks.attn[1]);
  });

  it("draws the model's MTP head only when the checkpoint has one", () => {
    assert.deepEqual(base.modules, []);
  });
});
