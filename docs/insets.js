// Pure: the small illustrations inside a panel, one per mechanism that is easier to see than to say.
// Each takes (mechanism, arch, theme) and returns a row { w, h, draw(x, y), below? } that a panel places.
// A tall, narrow picture sits beside the panel's facts; one marked `below` is wide and short and goes under them.
import { fmtInt } from "./arch.js";
import { LOOKS } from "./looks.js";
import { MASK_TOKENS, blockMask } from "./maskgen.js";
import { FONT, arrowUp, kindColor, line, monoW, rect, text, tint, wash, wrapRich } from "./svg.js";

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
  const { block, blocks, rows } = blockMask(m.facts.blockSize);
  const gridW = MASK_TOKENS * PITCH + (blocks - 1) * (block > 1 ? BLOCK_GAP : 0);
  const gridH = MASK_TOKENS * PITCH;
  const drawn = block > 1 ? `Drawn small: ${MASK_TOKENS} tokens, blocks of ${block}.` : `Drawn small: ${MASK_TOKENS} tokens.`;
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

/** The illustration rows by the id a look names. */
export const INSETS = { mask: maskRow, state: stateRow, streams: streamsRow };
