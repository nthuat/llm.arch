import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { clampPosition, parsePosition } from "./stepper.js";

describe("token position input", () => {
  it("accepts whole numbers within 1..max", () => {
    assert.deepEqual(parsePosition("4096", 8192), { value: 4096 });
    assert.deepEqual(parsePosition(" 1 ", 8192), { value: 1 });
  });
  it("rejects blanks, decimals, negatives, text and values above the context", () => {
    for (const bad of ["", "0", "-5", "1.5", "abc", "1e3", "8193"]) assert.ok(parsePosition(bad, 8192).error, bad);
  });
  it("falls back to the default, capped by the context, for a bad URL value", () => {
    assert.equal(clampPosition(null, 1_000_000), 4096);
    assert.equal(clampPosition("junk", 2048), 2048);
    assert.equal(clampPosition("500", 2048), 500);
  });
});
