// Pure: the step-through view. One token's step -> SVG string: the model column with the token's trail on it,
// and a stage that zooms into the block the token is in and shows the operation of this step.
// Page only. The downloads use renderSvg in diagram.js, which knows nothing about steps.
import { addInputs, fmtBytes, fmtInt, gatedFfn } from "./arch.js";
import { columnParts } from "./diagram.js";
import { blockAt } from "./looks.js";
import { sceneFor, trailFor } from "./scene.js";
import { columnGeometry } from "./stack.js";
import { esc, f1 } from "./svg.js";

// The stage is drawn in its own 400 x 530 space with text sized for a phone, then scaled up beside the column on a wide screen.
const SW = 400;
const SH = 530;
const WIDE = { x: 590, y: 20, scale: 1.42 }; // beside the column and level with the title, so the whole stage fits a laptop screen
// The column's own frame starts at x = 40, so the compact view moves it back 34 to fit its widest part (the MTP head) in the 420.
const COMPACT = { width: 420, pad: 10, columnDx: -34, columnDy: SH + 20 - 95 };
const WIDE_BOTTOM = WIDE.y + SH * WIDE.scale + 24; // the stage's bottom edge, which a short column must still leave room for
const SPINE = 200;
const MONO_CHAR = 0.6; // advance of a monospace glyph, in ems

// The inks of the render in progress, set at the top of renderStepSvg and read by the primitives below.
// HUE is the ink of everything the token has already passed. It is one fixed colour, not the model's hue,
// because a model drawn in orange would make "passed" and "now" look the same.
let T;
let HUE;

// ---------- primitives ----------

const clip = (s, max) => (s.length > max ? `${s.slice(0, Math.max(1, max - 1))}…` : s);
const fits = (width, size = 9.5) => Math.floor(width / (size * MONO_CHAR));

function wrap(s, max) {
  const lines = [""];
  for (const word of s.split(" ")) {
    const last = lines[lines.length - 1];
    if (last && last.length + 1 + word.length > max) lines.push(word);
    else lines[lines.length - 1] = last ? `${last} ${word}` : word;
  }
  return lines;
}

const tone = (state) => ({
  active: { stroke: T.hot, ink: T.onHot, fill: T.hotSoft, label: T.hot, width: 2 },
  done: { stroke: HUE, ink: T.ink, fill: T.box, label: T.sub, width: 1.6 },
  pending: { stroke: T.dim, ink: T.faint, fill: "none", label: T.faint, width: 1.2 },
})[state];

function text(x, y, s, { size = 9.5, anchor = "start", color = T.ink, weight = "normal", mono = true, spacing = 0 } = {}) {
  const track = spacing ? ` letter-spacing="${spacing}"` : "";
  return `<text x="${f1(x)}" y="${f1(y)}" font-family="${mono ? T.mono : T.sans}" font-size="${size}" fill="${color}" font-weight="${weight}" text-anchor="${anchor}"${track}>${esc(s)}</text>`;
}

/** A tensor shape or a figure on a wire. Nothing is known about a wire the token has not reached, so pending draws nothing. */
function label(x, y, s, state, { anchor = "start", max = 40, color } = {}) {
  if (!s || state === "pending" || state === undefined) return "";
  return text(x, y, clip(s, max), { anchor, color: color ?? tone(state).label, weight: state === "active" ? "bold" : "normal" });
}

function wire(d, state, { arrow = true, dash = false } = {}) {
  const t = tone(state);
  const marker = arrow ? ` marker-end="url(#ah-${state})"` : "";
  return `<path class="wire s-${state}" d="${d}" fill="none" stroke="${t.stroke}" stroke-width="${t.width}" stroke-linejoin="round"${dash ? ' stroke-dasharray="4,4"' : ""}${marker}/>`;
}

const glow = (inner) => `<g class="glow" filter="url(#glow)" opacity="0.55">${inner}</g>`;

function rect(x, y, w, h, state, { rx = 6, dash = false } = {}) {
  const t = tone(state);
  const shape = `x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(h)}" rx="${rx}"`;
  const halo = state === "active" ? glow(`<rect ${shape} fill="none" stroke="${T.hot}" stroke-width="5"/>`) : "";
  return `${halo}<rect class="s-${state}" ${shape} fill="${t.fill}" stroke="${t.stroke}" stroke-width="${t.width}"${dash ? ' stroke-dasharray="3,3"' : ""}/>`;
}

function sbox(cx, cy, w, h, name, state, { sub = "", mono = true, size = 10 } = {}) {
  const t = tone(state);
  const lines = sub
    ? text(cx, cy - 1, name, { size, anchor: "middle", color: t.ink, weight: "bold", mono }) + text(cx, cy + 11, sub, { size: 8.5, anchor: "middle", color: t.label })
    : text(cx, cy + size * 0.36, name, { size, anchor: "middle", color: t.ink, weight: "bold", mono });
  return rect(cx - w / 2, cy - h / 2, w, h, state) + lines;
}

/** A round node: ⊕, ⊗, Σ or a rotation dial. */
function ring(cx, cy, r, state, glyph, size = 15) {
  const t = tone(state);
  const halo = state === "active" ? glow(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${T.hot}" stroke-width="5"/>`) : "";
  return `${halo}<circle class="s-${state}" cx="${cx}" cy="${cy}" r="${r}" fill="${state === "pending" ? T.shell : t.fill}" stroke="${t.stroke}" stroke-width="${t.width}"/>`
    + text(cx, cy + size * 0.35, glyph, { size, anchor: "middle", color: t.ink, mono: false, weight: "bold" });
}

/** A row of `n` little cells, a vector seen end on. */
function cells(x, y, n, state, { w = 11, h = 14, gap = 2 } = {}) {
  const t = tone(state);
  const fill = state === "active" ? T.hot : state === "done" ? HUE : "none";
  return Array.from({ length: n }, (_, i) =>
    `<rect x="${f1(x + i * (w + gap))}" y="${y}" width="${w}" height="${h}" rx="2" fill="${fill}" fill-opacity="${0.25 + 0.6 * ((i * 7 + 3) % 5) / 4}" stroke="${t.stroke}" stroke-width="0.8"/>`).join("");
}

function bars(x, baseline, heights, color, { w = 7, pitch = 14, opacity = 0.9 } = {}) {
  return heights.map((h, i) => (h ? `<rect x="${f1(x + i * pitch)}" y="${f1(baseline - h)}" width="${w}" height="${f1(h)}" rx="1.5" fill="${color}" fill-opacity="${opacity}"/>` : "")).join("");
}

/** n box centres of width `w`, centred on the spine. */
function spread(n, w, gap = 8) {
  const start = SPINE - (n * w + (n - 1) * gap) / 2 + w / 2;
  return Array.from({ length: n }, (_, i) => start + i * (w + gap));
}

// ---------- shared pieces ----------

/**
 * The residual add at the top of a block scene: the skip comes up the left edge and meets the block output. In a parallel layer the
 * add also takes the attention output, computed beside this block, which comes in from the right.
 */
function residualTop(scene, id, { attention = false } = {}) {
  const state = scene.state(id) ?? "pending";
  const op = scene.step(id)?.ops[0];
  const beside = attention
    ? [wire(`M392,108 H${SPINE + 12}`, state === "pending" ? "done" : state, { dash: true }), text(388, 100, "attention out", { size: 8.5, anchor: "end", color: T.faint })]
    : [];
  return [
    wire("M14,522 V108 H188", state === "pending" ? "done" : state, { dash: true }),
    text(20, 518, "skip", { size: 8.5, color: T.faint }),
    ...beside,
    ring(SPINE, 108, 11, state, "+"),
    wire(`M${SPINE},97 V80`, state),
    label(218, attention ? 128 : 112, op?.from, state, { max: 30 }),
    label(208, 90, op?.to, state, { max: 30 }),
  ].join("");
}

/** The top of a feed-forward scene: the add, with the attention output as one more input when the layer is parallel. */
const ffnTop = (scene, arch) => residualTop(scene, "residual2", { attention: addInputs(arch.block, "add2").includes("attn") });

/** What comes after this scene, written at the top of a one-step scene. */
function nextHint(steps, idx) {
  const next = steps[idx + 1];
  return text(SPINE, 92, next ? `next: ${next.title}` : "the next token is sampled from these scores", { size: 9, anchor: "middle", color: T.faint, mono: false });
}

// ---------- attention ----------

const SCORE_HEIGHTS = [6, 11, 4, 15, 8, 5, 24, 0, 9, 13, 5, 31, 17, 9, 12];
const NEW_SCORE = 40;
const CACHE = { x: 150, y: 306, pitch: 14, w: 11, h: 30, newX: 372, gapAt: 7 };

function projections(step, state, direct) {
  const all = step.ops;
  const ops = all.length > 5 ? [...all.slice(0, 4), { label: `+${all.length - 4} more`, to: "" }] : all;
  const w = direct ? 84 : Math.min(104, (360 - (ops.length - 1) * 8) / ops.length);
  const xs = direct ? [60, 190, 300] : spread(ops.length, w);
  const parts = [
    wire(`M${SPINE},522 V486`, state, { arrow: false }),
    wire(`M${f1(xs[0])},486 H${f1(xs.at(-1))}`, state, { arrow: false }),
    label(SPINE + 8, 510, all[0]?.from, state, { max: 30 }),
  ];
  ops.forEach((op, i) => {
    const x = f1(xs[i]);
    const [shape, detail] = op.to.split(" = ");
    parts.push(
      wire(`M${x},486 V468`, state),
      sbox(xs[i], 455, w, 24, clip(op.label, fits(w - 8, 10)), state),
      label(xs[i] + 6, 434, shape, state, { max: direct ? 21 : Math.min(fits(w), fits(SW - 8 - (xs[i] + 6))) }),
      direct ? label(xs[i] + 6, 423, detail, state, { max: 20, color: T.faint }) : "",
    );
  });
  return { xs, body: parts.join("") };
}

function dial(x, state, shape, name = "RoPE") {
  return ring(x, 390, 13, state, "↻", 16) + label(x + 18, 387, name, state, { color: tone(state).ink }) + label(x + 18, 399, shape, state, { max: 15 });
}

function cache(scene, layerIndex) {
  const write = scene.state("kv_write");
  const read = scene.state("attend");
  const scanning = read === "active";
  const old = Array.from({ length: 15 }, (_, i) => {
    const x = CACHE.x + i * CACHE.pitch;
    if (i === CACHE.gapAt) return text(x + CACHE.w / 2, CACHE.y + 18, "···", { size: 9, anchor: "middle", color: T.faint });
    return `<rect class="cell${scanning ? " s-active" : ""}" x="${x}" y="${CACHE.y}" width="${CACHE.w}" height="${CACHE.h}" rx="2" fill="${scanning ? T.hot : HUE}" fill-opacity="${scanning ? 0.3 : 0.16}" stroke="${scanning ? T.hot : HUE}" stroke-opacity="${scanning ? 1 : 0.6}"/>`;
  }).join("");
  const fresh = write === "pending"
    ? `<rect x="${CACHE.newX}" y="${CACHE.y}" width="${CACHE.w}" height="${CACHE.h}" rx="2" fill="none" stroke="${T.dim}" stroke-dasharray="2,2"/>`
    : rect(CACHE.newX, CACHE.y, CACHE.w, CACHE.h, write === "active" || scanning ? "active" : "done", { rx: 2 })
      + `<rect x="${CACHE.newX + 2}" y="${CACHE.y + 2}" width="${CACHE.w - 4}" height="${CACHE.h - 4}" rx="1" fill="${write === "active" || scanning ? T.hot : HUE}" fill-opacity="0.85"/>`;
  const figure = write === "active" ? `+${fmtBytes(scene.step("kv_write").kvBytes)}`
    : scanning ? `read ${fmtBytes(scene.step("attend").bytesRead)}` : `layer ${layerIndex}`;
  return [
    old, fresh,
    text(142, 319, "KV cache", { size: 10, anchor: "end", weight: "bold", mono: false }),
    text(142, 331, figure, { size: 9, anchor: "end", color: write === "active" || scanning ? T.hot : T.faint, weight: write === "active" || scanning ? "bold" : "normal" }),
  ].join("");
}

function scan(scene, qFrom) {
  const state = scene.state("attend");
  const { ops } = scene.step("attend");
  const [scores, sum] = [ops[0], ops.at(-1)];
  // A sparse layer masks the keys its indexer did not pick, between the scores and the softmax.
  const mask = ops.length > 2 ? ops[1] : null;
  const color = state === "active" ? T.hot : HUE;
  const drawn = state === "pending" ? "" : bars(CACHE.x + 2, 300, SCORE_HEIGHTS, color) + bars(CACHE.newX + 2, 300, [NEW_SCORE], color);
  return [
    wire(`M60,${qFrom} V222 H180`, state),
    label(66, 244, scores?.from.split(" · ")[0], state, { max: 14 }),
    drawn,
    ...wrap(scores?.to ?? "", 12).slice(0, 2).map((line, i) => label(142, 276 + i * 11, line, state, { anchor: "end" })),
    mask ? label(142, 298, mask.to.split(", ")[0], state, { anchor: "end", max: 12 }) : "",
    wire("M267,254 V236", state),
    sbox(267, 222, 172, 26, "softmax(q·Kᵀ) → Σ·V", state),
    label(273, 200, sum?.to, state, { max: 20 }),
  ].join("");
}

/** The recurrent state, with the operations that prepare its inputs (a Gated DeltaNet's conv, norms and gates) written on the wire into it. */
function recurrentState(scene, from) {
  const state = scene.state("state");
  const { ops } = scene.step("state");
  const op = ops.at(-1);
  const t = tone(state);
  return [
    wire(`M${SPINE},${from} V338`, state),
    ...ops.slice(0, -1).map((o, i) => label(SPINE + 8, 366 + i * 13, o.label, state, { max: 30 })),
    rect(75, 264, 250, 72, state, { rx: 10 }),
    text(SPINE, 284, "recurrent state S", { size: 10.5, anchor: "middle", color: t.ink, weight: "bold", mono: false }),
    label(SPINE, 303, op?.from, state, { anchor: "middle", max: 42 }),
    label(SPINE, 319, op ? `→ ${op.to}` : "", state, { anchor: "middle", max: 42 }),
    wire("M325,284 H350 V318 H327", state),
    text(356, 304, "per", { size: 8.5, color: T.faint }), text(356, 314, "token", { size: 8.5, color: T.faint }),
  ].join("");
}

function attnScene(scene, { layerIndex, pos }) {
  const proj = scene.step("qkv") ?? scene.step("lin_proj");
  if (!proj) return opsScene(scene);
  const linear = scene.state("state") !== undefined;
  const cached = scene.state("attend") !== undefined && scene.state("kv_write") !== undefined;
  if (!linear && !cached) return opsScene(scene);
  const direct = cached && proj.ops.length === 3;
  const { xs, body } = projections(proj, scene.state(proj.id), direct);
  const top = direct ? 443 : 414;
  const parts = [body];
  // z (in_proj_z, or the z part of in_proj_qkvz) skips a linear layer's state: it goes around it to the gated norm before the output matrix.
  const zAt = linear && scene.step("o_proj")?.ops.some((o) => /\(z\)$/.test(o.to)) ? proj.ops.findIndex((o) => /_\w*z$/.test(o.label)) : -1;
  const onlyZ = zAt >= 0 && /_z$/.test(proj.ops[zAt].label);
  if (!direct) parts.push(...xs.map((x, i) => (onlyZ && i === zAt ? "" : wire(`M${f1(x)},443 V414`, scene.state(proj.id), { arrow: false }))));

  if (cached) {
    const [qx, kx] = direct ? [60, 190] : [60, 270];
    const rope = scene.state("rope");
    const write = scene.state("kv_write");
    if (!direct) parts.push(wire(`M${Math.min(qx, f1(xs[0]))},414 H${Math.max(kx, f1(xs.at(-1)))}`, scene.state(proj.id), { arrow: false }));
    const ropeOps = scene.step("rope")?.ops ?? [];
    const [qShape, kShape] = ropeOps.at(-1)?.from.split(", ") ?? [];
    // QK-Norm runs in the same step, just before the rotation.
    const normed = ropeOps.length > 1;
    if (rope) {
      parts.push(
        wire(`M${qx},${top} V404`, rope), wire(`M${kx},${top} V404`, rope),
        dial(qx, rope, qShape, normed ? "q_norm, RoPE" : "RoPE"), dial(kx, rope, kShape, normed ? "k_norm, RoPE" : "RoPE"),
        label(direct ? 392 : 208, 387, "rotated by", rope, { anchor: direct ? "end" : "middle", color: T.faint }),
        label(direct ? 392 : 208, 399, `position ${fmtInt(pos)}`, rope, { anchor: direct ? "end" : "middle" }),
      );
    }
    const laneTop = rope ? 377 : top;
    parts.push(
      wire(`M${kx},${laneTop} V356 H${CACHE.newX + CACHE.w / 2} V338`, write),
      direct ? wire(`M300,${top} V356`, write, { arrow: false }) : "",
      label(CACHE.newX - 6, 351, scene.step("kv_write").ops[0]?.from, write, { anchor: "end", max: 30 }),
      cache(scene, layerIndex),
      scan(scene, laneTop),
      wire(`M267,209 V186 H${SPINE} V174`, scene.state("o_proj") ?? "pending"),
    );
  } else {
    const bus = xs.filter((_, i) => !(onlyZ && i === zAt));
    if (bus.length > 1) parts.push(wire(`M${f1(bus[0])},414 H${f1(bus.at(-1))}`, scene.state(proj.id), { arrow: false }));
    parts.push(recurrentState(scene, bus.length > 1 ? 414 : 443), wire(`M${SPINE},264 V174`, scene.state("o_proj") ?? "pending"));
    if (zAt >= 0) {
      const z = scene.state("o_proj") === "active" ? "active" : scene.state(proj.id);
      const x = f1(xs[zAt]);
      parts.push(wire(`${onlyZ ? `M${x},443 V420` : `M${x},420`} H390 V160 H262`, z), label(384, 232, onlyZ ? `z ${proj.ops[zAt].to}` : "z", z, { anchor: "end", max: 12 }));
    }
  }

  const out = scene.step("o_proj");
  if (out) {
    const state = scene.state("o_proj");
    const last = out.ops.at(-1);
    parts.push(
      sbox(SPINE, 160, 120, 24, clip(last?.label ?? "o_proj", 18), state),
      out.ops.length > 1 ? label(SPINE - 68, 164, `${out.ops[0].label} ×`, state, { anchor: "end", max: 16 }) : "",
      label(SPINE + 8, 136, last?.to, state, { max: 30 }),
    );
  }
  if (scene.step("residual1")) parts.push(wire(`M${SPINE},148 V120`, scene.state("residual1")), residualTop(scene, "residual1"));
  else {
    // A parallel layer: the attention output waits for the feed-forward branch, and one add sums both.
    const state = scene.state("o_proj") ?? "pending";
    parts.push(wire(`M${SPINE},148 V100`, state), text(SPINE, 88, "to the add after the feed-forward block", { size: 9, anchor: "middle", color: T.faint, mono: false }));
  }
  return parts.join("");
}

// ---------- feed-forward ----------

/** A plain MLP: one projection up, the activation, one projection down. */
function plainScene(scene, { arch }) {
  const state = scene.state("ffn");
  const [up, act, down] = scene.step("ffn").ops;
  return [
    wire(`M${SPINE},522 V460`, state),
    label(SPINE + 8, 512, up?.from, state),
    sbox(SPINE, 446, 120, 26, clip(up?.label ?? "up", 18), state),
    wire(`M${SPINE},433 V381`, state),
    label(SPINE + 8, 414, up?.to, state),
    sbox(SPINE, 366, 120, 28, clip(act?.label.split("(")[0] || "act", 12), state, { sub: "activation" }),
    wire(`M${SPINE},352 V236`, state),
    label(SPINE + 8, 300, act?.to, state),
    sbox(SPINE, 222, 120, 26, clip(down?.label ?? "down", 18), state),
    label(SPINE + 8, 180, down?.to, state),
    wire(`M${SPINE},209 V120`, scene.state("residual2") ?? "pending"),
    ffnTop(scene, arch),
  ].join("");
}

/** A gated feed-forward block: gate and up side by side, the activated gate multiplied into up, then down. */
function denseScene(scene, { arch }) {
  const state = scene.state("ffn");
  const [split, gate, down] = scene.step("ffn").ops;
  const [gateName, upName] = split?.label.includes(", ") ? split.label.split(", ") : ["gate", "up"];
  const act = gate?.label.split("(")[0] || "act";
  return [
    wire(`M${SPINE},522 V490`, state, { arrow: false }), wire("M110,490 H290", state, { arrow: false }),
    label(SPINE + 8, 512, split?.from, state),
    wire("M110,490 V460", state), wire("M290,490 V460", state),
    sbox(110, 446, 104, 26, clip(gateName, 16), state), sbox(290, 446, 104, 26, clip(upName, 16), state),
    label(SPINE, 414, split?.to, state, { anchor: "middle", max: 34 }),
    wire("M110,433 V381", state),
    sbox(110, 366, 104, 28, clip(act, 12), state, { sub: "activation" }),
    wire("M110,352 V296 H187", state), wire("M290,433 V296 H213", state),
    ring(SPINE, 296, 12, state, "×"),
    text(SPINE, 322, "gate the wide vector", { size: 8.5, anchor: "middle", color: T.faint, mono: false }),
    wire(`M${SPINE},284 V236`, state),
    label(SPINE + 8, 262, gate?.to, state),
    sbox(SPINE, 222, 120, 26, clip(down?.label ?? "down_proj", 18), state),
    label(SPINE + 8, 180, down?.to, state),
    wire(`M${SPINE},209 V120`, scene.state("residual2") ?? "pending"),
    ffnTop(scene, arch),
  ].join("");
}

const GRID = { cols: 16, pitch: 11, rowPitch: 10, max: 128, bottom: 432 };

/** k distinct cells out of n, one per equal stride, so the picks look scattered and never repeat. */
export function scatter(k, n) {
  const count = Math.max(0, Math.min(k, n));
  const stride = Math.floor(n / (count || 1));
  return Array.from({ length: count }, (_, j) => j * stride + ((j * 7 + 3) % stride));
}

function expertGrid(arch, state) {
  const experts = arch.moe?.experts ?? 32;
  const shown = Math.min(experts, GRID.max);
  const picked = new Set(scatter(Math.min(arch.moe?.topK ?? 4, shown), shown));
  const rows = Math.ceil(shown / GRID.cols);
  const left = SPINE - ((GRID.cols - 1) * GRID.pitch) / 2;
  const top = GRID.bottom - (rows - 1) * GRID.rowPitch;
  const lit = state === "active" ? T.hot : HUE;
  const dots = Array.from({ length: shown }, (_, i) => {
    const on = picked.has(i) && state !== "pending";
    const cx = left + (i % GRID.cols) * GRID.pitch;
    const cy = top + Math.floor(i / GRID.cols) * GRID.rowPitch;
    return `<circle${on ? ' class="pick"' : ""} cx="${f1(cx)}" cy="${cy}" r="${on ? 4 : 2.6}" fill="${on ? lit : "none"}" stroke="${on ? lit : state === "pending" ? T.dim : T.faint}" stroke-width="1"/>`;
  }).join("");
  return { top, dots, more: experts > shown ? `${fmtInt(shown)} of ${fmtInt(experts)} drawn` : "" };
}

function moeScene(scene, { arch }) {
  const router = scene.state("router");
  const experts = scene.state("experts") ?? "pending";
  const [score, pick] = scene.step("router").ops;
  const ops = scene.step("experts")?.ops ?? [];
  const shared = ops.find((op) => /shared/.test(op.label));
  const gate = ops.find((op) => op.label === "shared_expert_gate");
  const [inner, each, combine] = ops;
  const grid = expertGrid(arch, router);
  const k = arch.moe?.topK ?? 2;
  const names = k > 4 ? ["expert", "expert", "expert", `+${k - 3} more`] : Array.from({ length: Math.max(k, 1) }, () => "expert");
  const slots = [...names.map((name) => ({ name })), ...(shared ? [{ name: "shared", always: true }] : [])];
  const xs = spread(slots.length, 66, 8);
  const right = SPINE + ((GRID.cols - 1) * GRID.pitch) / 2 + 12;
  return [
    wire(`M${SPINE},522 V476`, router), label(SPINE + 8, 506, score?.from, router),
    sbox(SPINE, 462, 110, 24, clip(score?.label ?? "router", 16), router),
    wire(`M${SPINE},450 V${GRID.bottom + 8}`, router, { arrow: false }),
    grid.dots,
    ...wrap(score?.to ?? "", 16).slice(0, 2).map((line, i) => label(right, grid.top + 6 + i * 11, line, router, { color: T.sub })),
    ...wrap(pick?.to ?? "", 16).slice(0, 2).map((line, i) => label(right, grid.top + 36 + i * 11, line, router)),
    text(right, GRID.bottom + 2, grid.more, { size: 8, color: T.faint }),
    wire(`M${SPINE},${grid.top - 8} V272`, experts, { arrow: false }),
    wire(`M${f1(xs[0])},272 H${f1(xs.at(-1))}`, experts, { arrow: false }),
    label(SPINE + 8, 292, inner?.to, experts, { max: 32 }),
    ...slots.flatMap((slot, i) => [
      wire(`M${f1(xs[i])},272 V254`, experts),
      sbox(xs[i], 240, 66, 26, slot.name, experts, { size: 9.5 }),
      wire(`M${f1(xs[i])},227 V214`, experts, { arrow: false }),
    ]),
    wire(`M${f1(xs[0])},214 H${f1(xs.at(-1))}`, experts, { arrow: false }),
    label(SPINE + 8, 207, each?.to, experts, { max: 30 }),
    wire(`M${SPINE},214 V192`, experts),
    ring(SPINE, 180, 12, experts, "Σ", 13),
    label(SPINE + 18, 176, combine?.to, experts, { max: 30 }),
    shared ? label(SPINE + 18, 188, `+ ${gate ? `sigmoid(g) × ${shared.to}` : shared.to}`, experts, { max: 30, color: T.faint }) : "",
    wire(`M${SPINE},168 V120`, scene.state("residual2") ?? "pending"),
    ffnTop(scene, arch),
  ].join("");
}

function mlpScene(scene, ctx) {
  if (scene.step("router")) return moeScene(scene, ctx);
  if (!scene.step("ffn")) return opsScene(scene);
  return gatedFfn(ctx.arch.layers[ctx.layerIndex]) ? denseScene(scene, ctx) : plainScene(scene, ctx);
}

// ---------- one-step scenes ----------

const VECTOR = { n: 16, x: SPINE - 103, w: 11, gap: 2 }; // 16 cells, 206 wide, centred on the spine

function embedScene(scene, { arch, steps, idx }) {
  const step = scene.active;
  const op = step.ops[0];
  const rows = 9;
  const hit = 5;
  const table = Array.from({ length: rows }, (_, r) => {
    const y = 252 + r * 20;
    if (r === 2 || r === 7) return text(SPINE, y + 11, "· · ·", { size: 9, anchor: "middle", color: T.faint });
    return cells(VECTOR.x, y, VECTOR.n, r === hit ? "active" : "pending") + (r === hit ? glow(`<rect x="${VECTOR.x - 3}" y="${y - 3}" width="212" height="20" rx="4" fill="none" stroke="${T.hot}" stroke-width="3"/>`) : "");
  }).join("");
  const rowY = 252 + hit * 20 + 7;
  return [
    nextHint(steps, idx),
    wire(`M${SPINE},230 V186`, "active"),
    cells(VECTOR.x, 166, VECTOR.n, "active"),
    wire(`M${SPINE},160 V108`, "active"),
    label(SPINE + 8, 140, op?.to, "active"),
    text(VECTOR.x, 242, "embedding table", { size: 10, weight: "bold", mono: false }),
    text(VECTOR.x + 206, 242, `${fmtInt(arch.dims.vocab)} × ${fmtInt(arch.dims.hidden)}`, { size: 9, anchor: "end", color: T.sub }),
    `<rect x="${VECTOR.x - 8}" y="230" width="222" height="210" rx="8" fill="none" stroke="${T.dim}"/>`,
    table,
    wire(`M${SPINE},478 V462 H66 V${rowY} H${VECTOR.x - 10}`, "active"),
    text(VECTOR.x + 216, rowY + 3, `${fmtBytes(step.bytesRead)}`, { size: 9, color: T.hot, weight: "bold" }),
    text(VECTOR.x + 216, rowY + 14, "one row", { size: 8.5, color: T.faint }),
    sbox(SPINE, 492, 96, 26, clip(op?.from ?? "token id", 14), "active"),
  ].join("");
}

const RAW = [34, 12, 52, 20, 8, 44, 26, 60, 14, 38, 22, 6, 48, 30, 16, 40];

function normScene(scene, { steps, idx }) {
  const step = scene.active;
  const op = step.ops[0];
  const rms = Math.sqrt(RAW.reduce((s, v) => s + v * v, 0) / RAW.length);
  const scaled = RAW.map((v) => (v / rms) * 26);
  return [
    nextHint(steps, idx),
    wire(`M${SPINE},176 V108`, "active"),
    label(SPINE + 8, 150, op?.to, "active"),
    bars(VECTOR.x + 2, 250, scaled, T.hot, { pitch: 13 }),
    `<path d="M${VECTOR.x - 6},${f1(250 - 26)} H${VECTOR.x + 214}" stroke="${T.faint}" stroke-dasharray="2,3"/>`,
    text(VECTOR.x + 218, 250 - 23, "rms = 1", { size: 8.5, color: T.faint }),
    wire(`M${SPINE},306 V262`, "active"),
    sbox(SPINE, 326, 170, 40, clip(op?.label ?? "norm", 20), "active", { sub: `scale by 1 / rms · reads ${fmtBytes(step.bytesRead)}`, size: 11 }),
    wire(`M${SPINE},400 V348`, "active"),
    bars(VECTOR.x + 2, 470, RAW, HUE, { pitch: 13 }),
    label(SPINE, 492, op?.from, "done", { anchor: "middle" }),
  ].join("");
}

function headScene(scene, { arch, steps, idx }) {
  const step = scene.active;
  const op = step.ops[0];
  const n = 48;
  const peak = 31;
  const logits = Array.from({ length: n }, (_, i) => (i === peak ? 0 : 6 + ((i * 37 + 11) % 29) + (Math.abs(i - peak) < 4 ? 14 : 0)));
  const x0 = 34;
  return [
    nextHint(steps, idx),
    bars(x0, 300, logits, HUE, { w: 5, pitch: 7, opacity: 0.75 }),
    glow(`<rect x="${x0 + peak * 7}" y="182" width="5" height="118" fill="${T.hot}"/>`),
    `<rect x="${x0 + peak * 7}" y="182" width="5" height="118" rx="1.5" fill="${T.hot}"/>`,
    text(x0 + peak * 7 + 2, 172, "highest score", { size: 9, anchor: "middle", color: T.hot, weight: "bold" }),
    `<path d="M${x0 - 4},300.5 H${x0 + n * 7 + 2}" stroke="${T.faint}"/>`,
    label(SPINE, 320, op?.to, "active", { anchor: "middle" }),
    text(SPINE, 333, "one score per vocabulary token", { size: 8.5, anchor: "middle", color: T.faint, mono: false }),
    `<path d="M75,382 L${x0},346 M325,382 L${x0 + n * 7},346" stroke="${T.hot}" stroke-opacity="0.6" stroke-dasharray="3,3" fill="none"/>`,
    wire(`M${SPINE},382 V346`, "active"),
    sbox(SPINE, 400, 250, 36, clip(op?.label ?? "lm_head", 20), "active", { sub: `${fmtInt(arch.dims.vocab)} × ${fmtInt(arch.dims.hidden)} · reads ${fmtBytes(step.bytesRead)}`, size: 11 }),
    wire(`M${SPINE},462 V420`, "active"),
    cells(VECTOR.x, 466, VECTOR.n, "done"),
    label(SPINE, 498, op?.from, "done", { anchor: "middle" }),
  ].join("");
}

/** The fallback for a step this file has no picture for: its operations as a chain, bottom to top. */
function opsScene(scene) {
  const ops = scene.active.ops.slice(0, 5);
  const pitch = Math.min(110, 400 / Math.max(ops.length, 1));
  return ops.map((op, i) => {
    const cy = 470 - i * pitch;
    return [
      i === 0 ? label(SPINE, cy + 36, op.from, "active", { anchor: "middle", max: 60 }) : "",
      wire(`M${SPINE},${cy + 26} V${cy + 15}`, "active"),
      sbox(SPINE, cy, 220, 28, clip(op.label, 34), "active"),
      wire(`M${SPINE},${cy - 14} V${cy - 34}`, "active", { arrow: false }),
      label(SPINE, cy - 40, op.to, "active", { anchor: "middle", max: 60 }),
    ].join("");
  }).join("");
}

const SCENES = {
  attn: { name: "Inside attention", draw: attnScene },
  mlp: { name: "Inside feed forward", draw: mlpScene },
  embed: { name: "Token embedding", draw: embedScene },
  norm: { name: "Normalisation", draw: normScene },
  head: { name: "Output head", draw: headScene },
  ops: { name: "Operations", draw: opsScene },
};

// ---------- stage and column ----------

function stage(scene, ctx) {
  const { steps, idx } = ctx;
  const { name, draw } = SCENES[scene.kind];
  const n = scene.stations.length;
  const pipW = (SW - 36 - (n - 1) * 4) / n;
  const pips = scene.stations.map((s, i) =>
    `<rect x="${f1(18 + i * (pipW + 4))}" y="38" width="${f1(pipW)}" height="3" rx="1.5" fill="${s.state === "active" ? T.hot : s.state === "done" ? HUE : T.dim}"/>`).join("");
  return [
    `<rect x="0.5" y="0.5" width="${SW - 1}" height="${SH - 1}" rx="14" fill="${T.shell}" stroke="${HUE}" stroke-opacity="0.45"/>`,
    text(18, 26, name.toUpperCase(), { size: 10, color: HUE, weight: "bold", mono: false, spacing: 1.2 }),
    text(SW - 18, 26, `STEP ${idx + 1} / ${steps.length}`, { size: 9.5, anchor: "end", color: T.sub }),
    pips,
    text(18, 62, clip(scene.active.title, 46), { size: 14, weight: "bold", mono: false }),
    draw(scene, ctx),
  ].join("");
}

const isNode = (id) => id === "add1" || id === "add2";

/** The token's trail on the model column: lit hops and blocks behind it, a ring and the token where it is now. */
function trailOverlay(trail, { cx, blocks, hops, skips }) {
  const ink = (state) => (state === "active" ? T.hot : HUE);
  const parts = [];
  for (const [id, state] of Object.entries(trail.skips)) {
    if (state !== "pending") parts.push(`<path class="wire s-${state}" d="${skips[id]}" fill="none" stroke="${ink(state)}" stroke-width="2.4" stroke-linejoin="round" marker-end="url(#ah-${state})"/>`);
  }
  for (const [id, state] of Object.entries(trail.waypoints)) {
    if (state === "pending") continue;
    const [from, to, route] = hops[id];
    const [bx, by, w, h] = blocks[id];
    parts.push(`<path class="wire s-${state}" d="${route ?? `M${cx},${from} V${to}`}" fill="none" stroke="${ink(state)}" stroke-width="2.6" marker-end="url(#ah-${state})"/>`);
    if (id === "out") continue;
    if (isNode(id)) {
      parts.push(`<circle cx="${bx}" cy="${by}" r="8" fill="${state === "active" ? T.hotWash : "none"}" stroke="${ink(state)}" stroke-width="2"/>`);
    } else if (state === "done") {
      parts.push(`<rect x="${bx - w / 2}" y="${by - h / 2}" width="${w}" height="${h}" rx="5" fill="${HUE}" fill-opacity="0.12" stroke="${HUE}" stroke-width="1.6"/>`);
    }
  }
  if (trail.at) {
    const [bx, by, w, h] = blocks[trail.at];
    const node = isNode(trail.at);
    const ring = node
      ? `<circle cx="${bx}" cy="${by}" r="14" fill="none" stroke="${T.hot}" stroke-width="2.5"/>`
      : `<rect x="${bx - w / 2 - 5}" y="${by - h / 2 - 5}" width="${w + 10}" height="${h + 10}" rx="9" fill="${T.hot}" fill-opacity="0.12" stroke="${T.hot}" stroke-width="2.5"/>`;
    const ty = node ? by : by + h / 2 + 5;
    parts.push(
      glow(ring), ring,
      `<circle class="halo" cx="${bx}" cy="${ty}" r="9" fill="${T.hot}" fill-opacity="0.25"/>`,
      `<circle class="token" cx="${bx}" cy="${ty}" r="4.5" fill="${T.hot}" stroke="${T.tokenRing}" stroke-width="1.2"/>`,
    );
  }
  return `<g class="trail" pointer-events="none">${parts.join("")}</g>`;
}

/**
 * The dotted line from where the token is to the stage. It leaves a box's right edge, or, when another box stands to its right,
 * its bottom edge, and runs under that box, and under its own box if that one is taller, before it turns to the stage.
 */
function leader(trail, { blocks }) {
  if (!trail.at) return "";
  const [bx, by, w, h] = blocks[trail.at];
  const y = Math.max(WIDE.y + 60, Math.min(WIDE.y + SH * WIDE.scale - 60, by));
  const beside = Object.values(blocks).filter(([cx, cy, bw, bh]) => cx - bw / 2 > bx + w / 2 && Math.abs(cy - by) < bh / 2);
  const past = Math.max(...beside.map(([cx, , bw]) => cx + bw / 2)) + 7;
  const under = Math.max(by + h / 2, ...beside.map(([, cy, , bh]) => cy + bh / 2)) + 9;
  const start = beside.length ? `M${f1(bx + w / 2 - 14)},${f1(by + h / 2)} V${f1(under)} H${f1(past)}` : `M${bx + Math.max(w / 2, 14) + 7},${by}`;
  return `<path class="leader" d="${start} L${WIDE.x},${f1(y)}" fill="none" stroke="${T.hot}" stroke-opacity="0.7" stroke-width="1.4" stroke-dasharray="2,4"/>`;
}

function stepDefs() {
  const head = (state, color) => `<marker id="ah-${state}" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0.5 L10,5 L0,9.5 z" fill="${color}"/></marker>`;
  return head("active", T.hot) + head("done", HUE) + head("pending", T.dim)
    + '<filter id="glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="5"/></filter>';
}

/**
 * The step-through picture for steps[idx] of a journey from steps.js.
 * `theme` is "night" or "day". `compact` stacks the stage above the column for a narrow screen. `pos` is the token position the journey was built for.
 */
export function renderStepSvg(arch, { layer = 0, title, steps, idx, pos, compact = false, theme = "night" }) {
  const base = columnParts(arch, { layer, title, theme });
  T = base.theme;
  HUE = T.trail;
  const scene = sceneFor(steps, idx);
  const layerIndex = arch.layers[layer] ? layer : 0;
  const trail = trailFor(steps[idx], blockAt(arch, layerIndex));
  const ctx = { arch, steps, idx, pos, layerIndex };
  const geo = columnGeometry(arch, layer);
  const column = `<g class="column" opacity="0.85">${base.column}</g>${trailOverlay(trail, geo)}`;
  const [w, h, body] = compact
    ? [COMPACT.width, geo.height - 25 + COMPACT.columnDy + 15, `<g transform="translate(${COMPACT.pad},${COMPACT.pad})">${stage(scene, ctx)}</g><g transform="translate(${COMPACT.columnDx},${COMPACT.columnDy})">${column}</g>`]
    : [geo.width, Math.max(geo.height, WIDE_BOTTOM), `${base.heading}${column}${leader(trail, geo)}<g transform="translate(${WIDE.x},${WIDE.y}) scale(${WIDE.scale})">${stage(scene, ctx)}</g>`];
  return `<svg xmlns="http://www.w3.org/2000/svg" class="step-view" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-scene="${scene.kind}" data-step="${esc(steps[idx].id)}">`
    + `<defs>${base.defs}${stepDefs()}</defs><rect width="${w}" height="${h}" fill="${T.paper}"/>${body}</svg>`;
}
