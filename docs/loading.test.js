import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { announcement, barFraction, countLabel, stepStates } from "./loading.js";

const headers = (done, total) => ({ phase: "headers", repo: "a/b", adapter: null, done, total });
const states = (p) => stepStates(p).map((s) => s.state);

describe("loading card steps", () => {
  it("marks the steps before the current phase done and the ones after waiting", () => {
    assert.deepEqual(states({ phase: "lookup", repo: "a/b", adapter: null }), ["active", "waiting", "waiting", "waiting"]);
    assert.deepEqual(states({ phase: "config", repo: "a/b", adapter: null }), ["done", "active", "waiting", "waiting"]);
    assert.deepEqual(states(headers(40, 163)), ["done", "done", "active", "waiting"]);
    assert.deepEqual(states({ phase: "draw" }), ["done", "done", "done", "active"]);
  });
  it("fills the bar from the shards read and says the count only when there are several shards", () => {
    assert.equal(barFraction(headers(40, 160)), 0.25);
    assert.equal(barFraction({ phase: "config", repo: "a/b", adapter: null }), 0);
    assert.equal(barFraction({ phase: "draw" }), 1);
    assert.equal(countLabel(headers(40, 163)), "40 of 163");
    assert.equal(countLabel(headers(0, 1)), "");
  });
});

describe("loading announcements", () => {
  it("announces each step once", () => {
    const lookup = { phase: "lookup", repo: "a/b", adapter: null };
    assert.equal(announcement(null, lookup), "Looking up a/b");
    assert.equal(announcement(lookup, lookup), null);
    assert.equal(announcement(lookup, { phase: "config", repo: "a/b", adapter: null }), "Reading config.json");
    assert.equal(announcement(headers(163, 163), { phase: "draw" }), "Drawing the diagram");
  });
  it("says when a LoRA adapter sends the load to its base", () => {
    const text = announcement({ phase: "lookup", repo: "x/lora", adapter: null }, { phase: "lookup", repo: "a/base", adapter: "x/lora" });
    assert.match(text, /x\/lora is a LoRA adapter.*a\/base/);
  });
  it("announces shard progress about every 10%, not every shard", () => {
    const spoken = [];
    let prev = { phase: "config", repo: "a/b", adapter: null };
    for (let done = 0; done <= 163; done++) {
      const next = headers(done, 163);
      const said = announcement(prev, next);
      if (said) spoken.push(said);
      prev = next;
    }
    assert.equal(spoken[0], "Reading 163 shard headers");
    assert.ok(spoken.length >= 10 && spoken.length <= 12, String(spoken.length));
    assert.equal(spoken.at(-1), "163 of 163 shard headers read");
  });
  it("stays quiet on the progress of a single header", () => {
    assert.equal(announcement({ phase: "config", repo: "a/b", adapter: null }, headers(0, 1)), "Reading the safetensors header");
    assert.equal(announcement(headers(0, 1), headers(1, 1)), null);
  });
});
