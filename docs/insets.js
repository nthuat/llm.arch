// Pure: the small illustrations inside a panel, one per mechanism that is easier to see than to say.
// Each takes (mechanism, arch, theme) and returns a row { w, h, draw(x, y), below? } that a panel places.
// A tall, narrow picture sits beside the panel's facts; one marked `below` is wide and short and goes under them.
import { fmtInt } from "./arch.js";
import { LOOKS } from "./looks.js";
import { MASK_TOKENS, blockMask } from "./maskgen.js";
import { FONT, arrowRight, arrowUp, kindColor, line, monoW, rect, rich, text, tint, wash, wrapRich } from "./svg.js";

const CAPTION_LINE = 17;
const label = (T, x, y, s, fill) => text(T, x, y, s, { size: FONT.label, mono: true, fill: fill ?? T.quiet, weight: 700, ls: 0.8 });

// ---------- sparse attention: which keys each query reads ----------

const CELL = 10;
const PITCH = 11;
const BLOCK_GAP = 4;
const MASK_W = 232;

/** The mask of QSA (blocks of keys) or DSA (single tokens): rows are queries, columns are keys, a filled cell is a key that query reads. */
export function maskRow(m, arch, T) {
  const color = kindColor(T, "full_attention");
  const { block, blocks, keep, rows } = blockMask(m.facts.blockSize);
  const gridW = MASK_TOKENS * PITCH + (blocks - 1) * (block > 1 ? BLOCK_GAP : 0);
  const gridH = MASK_TOKENS * PITCH;
  const drawn = block > 1
    ? `Each query reads its best complete blocks, plus the tokens of its unfinished block. Drawn small: ${MASK_TOKENS} tokens, blocks of ${block}, a budget of ${keep}\u00a0block${keep === 1 ? "" : "s"}.`
    : `Drawn small: ${MASK_TOKENS} tokens.`;
  const caption = wrapRich(`Rows are queries, columns are keys. A filled cell is a key that query reads; the amber row is one token's. ${drawn}`, FONT.sentence, MASK_W);
  const head = 18;
  return {
    w: MASK_W, h: head + gridH + 10 + caption.length * CAPTION_LINE,
    draw(x, y) {
      const colX = (c) => x + c * PITCH + (block > 1 ? Math.floor(c / block) * BLOCK_GAP : 0);
      const last = rows.length - 1;
      const cells = rows.flatMap((row, r) => row.map((hit, c) => rect(colX(c), y + head + r * PITCH, CELL, CELL, {
        fill: hit ? (r === last ? T.amber : tint(color, 0.55)) : T.hair, rx: 1.5,
      })));
      return [
        label(T, x, y + 10, "KEYS →"),
        ...cells,
        rect(colX(0) - 3, y + head + last * PITCH - 2, gridW + 6, CELL + 4, { stroke: T.amber, sw: 1.2, rx: 4 }),
        ...caption.map((l, i) => text(T, x, y + head + gridH + 24 + i * CAPTION_LINE, l, { size: FONT.sentence, fill: T.muted })),
      ].join("");
    },
  };
}

// ---------- linear attention: a fixed state instead of a cache that grows ----------

const stateOf = (m) => {
  const f = m.facts;
  return { dk: f.qkHeadDim ?? f.headDim, dv: f.vHeadDim ?? f.headDim };
};

/** A fixed d_k × d_v square per head, next to the key-value cache a softmax layer would keep, which grows with the text. */
export function stateRow(m, arch, T) {
  const { dk, dv } = stateOf(m);
  const color = kindColor(T, "linear_attention");
  const side = 56;
  const cacheX = 176;
  return {
    w: 340, h: 118, below: true,
    draw(x, y) {
      const grid = [1, 2, 3].flatMap((i) => [line(x + (side * i) / 4, y + 20, x + (side * i) / 4, y + 20 + side, tint(color, 0.3), 0.6), line(x, y + 20 + (side * i) / 4, x + side, y + 20 + (side * i) / 4, tint(color, 0.3), 0.6)]);
      const cache = Array.from({ length: 12 }, (_, i) => rect(x + cacheX + i * 11, y + 20 + side - 8 - i * 3.6, 8, 8 + i * 3.6, {
        fill: tint(T.muted, 0.18 - i * 0.008), stroke: tint(T.muted, 0.45), sw: 0.7, rx: 1.5,
      }));
      const shape = `${fmtInt(dk)} × ${fmtInt(dv)}`;
      return [
        label(T, x, y + 11, "STATE PER HEAD", color),
        rect(x, y + 20, side, side, { fill: wash(T, color, 0.2), stroke: tint(color, 0.85), rx: 3 }), ...grid,
        text(T, x, y + 20 + side + 17, shape, { size: FONT.label, mono: true }),
        text(T, x + 8 + monoW(shape, FONT.label), y + 20 + side + 17, "at any length", { size: FONT.sentence, fill: T.muted }),
        label(T, x + cacheX, y + 11, "A KV CACHE WOULD"),
        ...cache,
        arrowUp(x + cacheX + 12 * 11 + 6, y + 20 + side - 8 - 11 * 3.6 - 6, T.muted),
        text(T, x + cacheX, y + 20 + side + 17, "grow with every token", { size: FONT.sentence, fill: T.muted }),
      ].join("");
    },
  };
}

// ---------- hyper-connections: streams in, mix, block, inject, streams out ----------

const STREAMS_W = 280;

/** The residual path split into parallel streams: they are mixed into the block's input, and its output is added back to each. */
export function streamsRow(m, arch, T) {
  const color = T.op.resid;
  const { n = null, read, write } = LOOKS[m.id].streams(m);
  const count = n ?? 3;
  const note = n ? `${n} streams × ${fmtInt(arch.dims.hidden)}` : `parallel streams × ${fmtInt(arch.dims.hidden)}`;
  return {
    w: STREAMS_W, h: 118,
    draw(x, y) {
      const ly = y + 80;
      const off = (i) => (i - (count - 1) / 2) * 4;
      const curve = (x1, y1, x2, y2) => `<path d="M${x1} ${y1} C${x1 + 14} ${y1} ${x2} ${y1 - 10} ${x2} ${y2}" fill="none" stroke="${tint(color, 0.75)}" stroke-width="0.85"/>`;
      const curveDown = (x1, y1, x2, y2) => `<path d="M${x1} ${y1} C${x1} ${y2 - 10} ${x2 - 14} ${y2} ${x2} ${y2}" fill="none" stroke="${tint(color, 0.75)}" stroke-width="0.85"/>`;
      const box = (bx, word, c, w) => rect(bx, y + 26, w, 24, { fill: wash(T, c, 0.1), stroke: tint(c, 0.7), rx: 6 }) + text(T, bx + w / 2, y + 42, word, { size: FONT.label, mono: true, fill: c, anchor: "middle" });
      const wide = (word) => Math.max(52, monoW(word, FONT.label) + 14);
      const [rw, ww] = [wide(read), wide(write)];
      const blockX = x + 14 + rw + 18;
      const writeX = blockX + 56 + 18;
      const streams = Array.from({ length: count }, (_, i) => line(x, ly + off(i), x + STREAMS_W - 10, ly + off(i), tint(color, 0.9), 1));
      return [
        ...streams,
        ...Array.from({ length: count }, (_, i) => curve(x + 12 + i * 5, ly + off(i), x + 14 + rw / 2 + (i - (count - 1) / 2) * 4, y + 50)),
        box(x + 14, read, color, rw), line(x + 14 + rw, y + 38, blockX, y + 38, T.muted, 1),
        box(blockX, "block", T.muted, 56), line(blockX + 56, y + 38, writeX, y + 38, T.muted, 1),
        box(writeX, write, color, ww),
        ...Array.from({ length: count }, (_, i) => curveDown(writeX + ww / 2 + (i - (count - 1) / 2) * 4, y + 50, writeX + ww + 12 + i * 5, ly + off(i))),
        text(T, x, y + 110, note, { size: FONT.label, mono: true, fill: T.muted }),
      ].join("");
    },
  };
}

// ---------- n-gram embedding: the last tokens, hashed into table rows, joined into one vector ----------

const NGRAM_W = 560;
const MAX_CELLS = 8;
const HASH_W = 54;

/** The text of the chip for the token `back` places before the current one. */
const tokenName = (back) => (back === 0 ? "t" : `t−${back}`);

/**
 * One lane per n-gram order, from pairs up: the last k tokens go into a hash, the hash picks one 128-wide row per head, and all the rows are
 * joined into one vector. The current token t is in every lane, which is why a word's own vector always comes along.
 * Needs the n-gram size from the config; with none the picture is left out.
 */
export function ngramRow(m, arch, T) {
  const color = T.op.embed;
  const { ngramSize: size, hashHeadsPerOrder: heads, embedDim } = m.facts;
  if (!Number.isInteger(size) || size < 2 || !Number.isInteger(heads) || heads < 1) return null;
  const lanes = size - 1;
  const pitch = Math.min(44, Math.floor(150 / size));
  const chip = pitch - 6;
  const shown = Math.min(heads, MAX_CELLS);
  const tokensW = size * pitch - 6;
  const hashX = tokensW + 22;
  const headsX = hashX + HASH_W + 22;
  const headsW = shown * 16 - 3;
  const joinX = headsX + headsW + 14;
  const barX = joinX + 24;
  const barCells = lanes * shown;
  const cellPitch = Math.min(13, 190 / barCells);
  const laneY = (i) => 36 + i * 36;
  const bottom = laneY(lanes - 1) + 11;
  const dim = Number.isInteger(embedDim) ? embedDim / (lanes * heads) : null;
  const rowText = Number.isInteger(dim) ? `one row of [${fmtInt(dim)}] values from the table` : "one row from the table";
  return {
    w: NGRAM_W, h: bottom + 52, below: true,
    draw(x, y) {
      const out = [label(T, x, y + 10, "TOKENS"), label(T, x + hashX, y + 10, "HASH"), label(T, x + headsX, y + 10, `${fmtInt(heads)} HEADS`), label(T, x + barX, y + 10, "JOINED")];
      const wire = (x1, y1, x2, y2) => line(x + x1, y + y1, x + x2, y + y2, T.muted, 1);
      for (let i = 0; i < lanes; i++) {
        const cy = laneY(i);
        for (let c = size - (i + 2); c < size; c++) {
          const now = c === size - 1;
          out.push(rect(x + c * pitch, y + cy - 11, chip, 22, { fill: now ? wash(T, T.amber, 0.12) : T.paper, stroke: now ? T.amber : T.hair2, sw: now ? 1.4 : 1, rx: 6 }));
          out.push(text(T, x + c * pitch + chip / 2, y + cy + 4, tokenName(size - 1 - c), { size: FONT.label, mono: true, anchor: "middle", fill: now ? T.amber : T.ink, weight: now ? 700 : 400 }));
        }
        out.push(wire(tokensW, cy, hashX - 6, cy), arrowRight(x + hashX - 6, y + cy, T.muted));
        out.push(rect(x + hashX, y + cy - 11, HASH_W, 22, { fill: wash(T, color, 0.1), stroke: tint(color, 0.85), rx: 6 }), text(T, x + hashX + HASH_W / 2, y + cy + 4, `${i + 2}-gram`, { size: FONT.label, mono: true, anchor: "middle" }));
        out.push(wire(hashX + HASH_W, cy, headsX - 6, cy), arrowRight(x + headsX - 6, y + cy, T.muted));
        for (let k = 0; k < shown; k++) out.push(rect(x + headsX + k * 16, y + cy - 11, 13, 22, { fill: wash(T, color, 0.2), stroke: tint(color, 0.85), rx: 2.5 }));
        out.push(wire(headsX + headsW, cy, joinX, cy));
      }
      out.push(wire(joinX, laneY(0), joinX, laneY(lanes - 1)));
      const mid = (laneY(0) + laneY(lanes - 1)) / 2;
      out.push(wire(joinX, mid, barX - 6, mid), arrowRight(x + barX - 6, y + mid, T.muted));
      for (let k = 0; k < barCells; k++) out.push(rect(x + barX + k * cellPitch, y + mid - 11, cellPitch - 2, 22, { fill: wash(T, color, 0.2), stroke: tint(color, 0.85), sw: 0.8, rx: 1.5 }));
      out.push(text(T, x + barX, y + mid + 28, Number.isInteger(embedDim) ? `${fmtInt(embedDim)} values` : "one vector", { size: FONT.label, mono: true, fill: T.muted }));
      out.push(rich(T, x, y + bottom + 26, `Every n-gram holds the current token {t}. Each head picks ${rowText}.`, { size: FONT.sentence, fill: T.muted }));
      return out.join("");
    },
  };
}

/** The illustration rows by the id a look names. */
export const INSETS = { mask: maskRow, state: stateRow, streams: streamsRow, ngram: ngramRow };
