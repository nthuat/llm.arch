// Pure: the block-sparse attention mask the QSA / DSA inset draws, scaled down to a readable number of tokens.

/** Token positions drawn in the mask. The selection is illustrative, so the axes carry positions, not words. */
export const MASK_TOKENS = 12;

const hash = (a, b) => {
  let h = (a * 2654435761 + b * 40503) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0x5bd1e995) >>> 0;
  return (h ^ (h >>> 15)) >>> 0;
};

/**
 * The drawn block size and mask for a model whose real block size is `blockSize` (1 or absent: token-level top-k).
 * Query q sees the visible part of its own block, plus `keep` whole earlier blocks chosen by a fixed hash.
 * @returns {{ block: number, blocks: number, keep: number, rows: boolean[][] }}
 */
export function blockMask(blockSize, n = MASK_TOKENS) {
  const block = Math.max(1, Math.min(blockSize ?? 1, 4));
  const blocks = Math.ceil(n / block);
  const keep = Math.max(1, Math.floor(blocks / 3));
  const rows = Array.from({ length: n }, (_, q) => {
    const own = Math.floor(q / block);
    const earlier = Array.from({ length: own }, (_, b) => b).sort((a, b) => hash(q, a) - hash(q, b));
    const chosen = new Set(earlier.slice(0, keep));
    return Array.from({ length: n }, (_, k) => {
      const kb = Math.floor(k / block);
      return kb === own ? k <= q : chosen.has(kb);
    });
  });
  return { block, blocks, keep, rows };
}
