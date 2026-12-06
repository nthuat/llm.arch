import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { BLOCKS } from "./arch.js";
import { sceneFor, signature, trailFor, waypointOf } from "./scene.js";

// Journeys written from the step-id contract, so these tests do not move when steps.js changes its numbers.
const PART = {
  embed: "embed", norm1: "norm1", norm2: "norm2", final_norm: "final_norm", lm_head: "head",
  ffn: "ffn", router: "ffn", experts: "ffn", residual2: "ffn",
};
const journey = (...ids) => ids.map((id) => ({ id, part: PART[id] ?? "attn", ops: [] }));
const SOFTMAX = ["norm1", "qkv", "rope", "kv_write", "attend", "o_proj", "residual1"];
const DENSE = journey("embed", ...SOFTMAX, "norm2", "ffn", "residual2", "final_norm", "lm_head");
const MOE = journey("embed", ...SOFTMAX, "norm2", "router", "experts", "residual2", "final_norm", "lm_head");
const LINEAR = journey("embed", "norm1", "lin_proj", "state", "o_proj", "residual1", "norm2", "ffn", "residual2", "final_norm", "lm_head");
const at = (steps, id) => steps.findIndex((s) => s.id === id);
const states = (scene) => Object.fromEntries(scene.stations.map((s) => [s.id, s.state]));

describe("column trail", () => {
  it("puts every attention step on the attention block and each residual add on its own node", () => {
    for (const id of ["qkv", "rope", "kv_write", "attend", "o_proj"]) assert.equal(waypointOf(DENSE[at(DENSE, id)]), "attn", id);
    assert.equal(waypointOf(DENSE[at(DENSE, "residual1")]), "add1");
    assert.equal(waypointOf(DENSE[at(DENSE, "residual2")]), "add2");
    assert.equal(waypointOf(MOE[at(MOE, "router")]), "ffn");
  });
  it("marks what the token has passed, where it is, and what is still ahead", () => {
    const { at: where, waypoints } = trailFor(DENSE[at(DENSE, "norm2")], BLOCKS.sequential);
    assert.equal(where, "norm2");
    assert.deepEqual([waypoints.tok, waypoints.attn, waypoints.add1, waypoints.norm2, waypoints.ffn, waypoints.out], ["done", "done", "done", "active", "pending", "pending"]);
  });
  it("lights a skip from the moment the token passes its branch until the add that joins it", () => {
    assert.deepEqual(trailFor(DENSE[0], BLOCKS.sequential).skips, { add1: "pending", add2: "pending" });
    assert.deepEqual(trailFor(DENSE[at(DENSE, "attend")], BLOCKS.sequential).skips, { add1: "done", add2: "pending" });
    assert.deepEqual(trailFor(DENSE[at(DENSE, "residual1")], BLOCKS.sequential).skips, { add1: "active", add2: "pending" });
    assert.deepEqual(trailFor(DENSE[at(DENSE, "ffn")], BLOCKS.sequential).skips, { add1: "done", add2: "done" });
    assert.deepEqual(trailFor(DENSE[at(DENSE, "residual2")], BLOCKS.sequential).skips, { add1: "done", add2: "active" });
  });
  it("places a step id it has never seen by its part, and lights nothing for an unknown part", () => {
    assert.equal(trailFor({ id: "brand_new", part: "ffn" }, BLOCKS.sequential).at, "ffn");
    const lost = trailFor({ id: "brand_new", part: "nowhere" }, BLOCKS.sequential);
    assert.equal(lost.at, null);
    assert.ok(Object.values(lost.waypoints).every((s) => s === "pending"));
  });
});

describe("column trail through a parallel layer", () => {
  const PARALLEL = journey("embed", "norm1", "qkv", "rope", "kv_write", "attend", "o_proj", "ffn", "residual2", "final_norm", "lm_head");
  it("crosses the shared norm, attention, the feed-forward block and one add, with one skip from below the norm", () => {
    const trail = trailFor(PARALLEL[at(PARALLEL, "ffn")], BLOCKS.parallel);
    assert.deepEqual(Object.keys(trail.waypoints), ["tok", "embed", "norm1", "attn", "ffn", "add2", "final_norm", "head", "out"]);
    assert.deepEqual([trail.waypoints.attn, trail.waypoints.ffn, trail.waypoints.add2], ["done", "active", "pending"]);
    assert.deepEqual(trail.skips, { add2: "done" });
    assert.deepEqual(trailFor(PARALLEL[at(PARALLEL, "residual2")], BLOCKS.parallel).skips, { add2: "active" });
  });
});

describe("column trail through a layer that begins with a side input", () => {
  const WITH = { ...BLOCKS.sequential, stations: ["ngram", ...BLOCKS.sequential.stations] };
  const START = [{ id: "embed", part: "embed", ops: [] }, { id: "ngram", part: "ngram", ops: [] }, ...DENSE.slice(1)];
  it("crosses the input after the embedding and before the first norm", () => {
    const order = Object.keys(trailFor(START[1], WITH).waypoints);
    assert.deepEqual(order.slice(0, 4), ["tok", "embed", "ngram", "norm1"]);
    assert.equal(order.length, Object.keys(trailFor(START[1], BLOCKS.sequential).waypoints).length + 1);
  });
  it("lights the input while its step runs, with the token behind it done and everything after pending", () => {
    const { at: where, waypoints, skips } = trailFor(START[1], WITH);
    assert.equal(where, "ngram");
    assert.deepEqual([waypoints.tok, waypoints.embed, waypoints.ngram, waypoints.norm1, waypoints.attn], ["done", "done", "active", "pending", "pending"]);
    assert.deepEqual(skips, { add1: "pending", add2: "pending" });
    assert.equal(trailFor(START[at(START, "norm1")], WITH).waypoints.ngram, "done");
  });
  it("draws it as a one-step chain of its operations, not as part of a circuit", () => {
    const scene = sceneFor(START, 1);
    assert.equal(scene.kind, "ops");
    assert.deepEqual(states(scene), { ngram: "active" });
  });
  it("lights nothing for it on a layer without the input", () => {
    assert.equal(trailFor(START[1], BLOCKS.sequential).at, null);
  });
});

describe("scene", () => {
  it("draws all softmax attention steps as one circuit that fills in step by step", () => {
    const scene = sceneFor(DENSE, at(DENSE, "kv_write"));
    assert.equal(scene.kind, "attn");
    assert.deepEqual(states(scene), { qkv: "done", rope: "done", kv_write: "active", attend: "pending", o_proj: "pending", residual1: "pending" });
    assert.equal(scene.active.id, "kv_write");
  });
  it("keeps norms out of the circuits around them", () => {
    assert.deepEqual(states(sceneFor(DENSE, at(DENSE, "norm1"))), { norm1: "active" });
    assert.deepEqual(states(sceneFor(DENSE, at(DENSE, "final_norm"))), { final_norm: "active" });
    assert.deepEqual(states(sceneFor(DENSE, at(DENSE, "ffn"))), { ffn: "active", residual2: "pending" });
  });
  it("groups the router, the experts and the residual add for an MoE layer", () => {
    assert.deepEqual(states(sceneFor(MOE, at(MOE, "experts"))), { router: "done", experts: "active", residual2: "pending" });
  });
  it("reports no state for a station the layer does not have", () => {
    const scene = sceneFor(LINEAR, at(LINEAR, "state"));
    assert.deepEqual(states(scene), { lin_proj: "done", state: "active", o_proj: "pending", residual1: "pending" });
    assert.equal(scene.state("rope"), undefined);
    assert.equal(scene.step("state").id, "state");
  });
  it("falls back to a chain of operations for a step id it has never seen", () => {
    const steps = [...journey("embed"), { id: "brand_new", part: "attn", ops: [] }, ...journey("lm_head")];
    assert.equal(sceneFor(steps, 1).kind, "ops");
    assert.deepEqual(states(sceneFor(steps, 1)), { brand_new: "active" });
  });
  it("gives every step of a journey a different picture", () => {
    for (const steps of [DENSE, MOE, LINEAR]) {
      const seen = new Set(steps.map((_, i) => signature(steps, i)));
      assert.equal(seen.size, steps.length);
    }
  });
});
