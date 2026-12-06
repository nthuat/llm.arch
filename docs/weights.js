// Pure: what the checkpoint says about the shape of each weight matrix, and one scale to draw several of them on.
import { fmtInt } from "./arch.js";

/**
 * One weight matrix in its logical (unpacked) shape. HF stores Linear weights as [out, in].
 * `count` is how many of them the group holds (one per expert for a fused expert tensor).
 * @typedef {{ pattern: string, name: string, out: number, in: number, count: number, packed: boolean, params: number }} Matrix
 */

// Scales, biases, zero points and the like are not matrices. A conv kernel is not a Linear weight.
const SKIP = /(_scales|_bias|\.bias|weight_scale_inv|e_score_correction_bias|A_log|dt_bias|sinks|\.(scales|qzeros|g_idx))$|conv1d|(^|\.)act_fn\./;
const DTYPE_BITS = { U8: 8, I8: 8, I16: 16, U16: 16, I32: 32, U32: 32, I64: 64, U64: 64 };
// Which side of the logical matrix an integer-packed 2-D weight packs along. AWQ packs the output side, GPTQ the input side.
const PACKS_ALONG = { awq: "out", gptq: "in" };
const GATE_UP = /^(gate|up|gate_up|w1|w3)(_proj)?$/;
const DOWN = /^(down|w2)(_proj)?$/;

const nameOf = (pattern) => pattern.replace(/\.(weight|qweight)$/, "").replace(/_blocks$/, "").split(".").pop();

/** Values packed into one stored element, or 1 when the stored dtype holds one value. */
const packFactor = (dtype, quant) => Math.max(1, (DTYPE_BITS[dtype] ?? 0) / (quant?.bits || Infinity));

/**
 * A fused expert tensor is [E, out, in] in most checkpoints, but some store [E, in, out].
 * The gate and up matrices read the hidden size and the down matrix writes it, which settles the order when `hidden` is known.
 */
function expertOrder(name, [a, b], hidden) {
  const swapped = (GATE_UP.test(name) && a === hidden && b !== hidden) || (DOWN.test(name) && b === hidden && a !== hidden);
  return swapped ? { out: b, in: a } : { out: a, in: b };
}

function shapeOf(group, quant, hidden) {
  const { shape: s, dtype } = group.shapes[0];
  const name = nameOf(group.pattern);
  const factor = group.packed ? packFactor(dtype, quant) : 1;
  if (s.length === 4 && group.packed) return { ...expertOrder(name, [s[1], s[2] * s[3] * factor], hidden), count: s[0], packed: true }; // MXFP4 [E, out, blocks, bytes]
  if (s.length === 3) return { ...expertOrder(name, [s[1], s[2]], hidden), count: s[0], packed: false };
  if (s.length !== 2) return null;
  const along = group.packed ? PACKS_ALONG[quant?.method] : null;
  if (along === "out") return { out: s[1] * factor, in: s[0], count: 1, packed: true }; // AWQ qweight [in, out / pack]
  if (along === "in") return { out: s[1], in: s[0] * factor, count: 1, packed: true }; // GPTQ qweight [in / pack, out]
  return { out: s[0], in: s[1], count: group.shapes[0].count, packed: group.packed }; // plain, or packed in a way the shape does not reveal
}

/**
 * Every weight matrix of a list of tensor groups. A packed tensor whose logical shape can be derived (MXFP4, AWQ, GPTQ)
 * comes back unpacked with `packed: true`. One that cannot comes back as stored, with `packed: true`.
 * @returns {Matrix[]}
 */
export function matricesOf(groups, quant, { hidden = null } = {}) {
  const matrices = [];
  for (const g of groups) {
    if (SKIP.test(g.pattern)) continue;
    const shape = shapeOf(g, quant, hidden);
    if (shape) matrices.push({ pattern: g.pattern, name: nameOf(g.pattern), ...shape, params: g.params });
  }
  return matrices;
}

const UNITS = [256, 512, 1024, 2048, 4096, 8192];

/**
 * One scale for several matrices, so their sizes compare. Linear (side ∝ dimension) unless the big dimensions span more than 40x,
 * then side ∝ √dimension. `f` maps a dimension to pixels, `unit` is a grid step that reads at that scale, `note` says which scale it is.
 */
export function scaleOf(matrices, maxPx) {
  const dims = matrices.flatMap((m) => [m.out, m.in]);
  if (!dims.length) return { f: () => 0, sqrt: false, unit: null, note: "" };
  const big = dims.filter((d) => d >= 128);
  const sqrt = big.length > 0 && Math.max(...big) / Math.min(...big) > 40;
  const max = Math.max(...dims);
  const f = sqrt ? (v) => (Math.sqrt(v) * maxPx) / Math.sqrt(max) : (v) => (v * maxPx) / max;
  const unit = sqrt ? null : UNITS.find((u) => f(u) >= 9) ?? null;
  const note = sqrt ? "√ scale: each side ∝ √dim, the range is too wide for linear" : unit ? `drawn to scale · 1 grid cell = ${fmtInt(unit)} × ${fmtInt(unit)} values` : "drawn to scale";
  return { f, sqrt, unit, note };
}
