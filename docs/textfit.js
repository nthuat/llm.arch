// Pure: fit text into a width without measuring it. Helvetica-like text averages about half an em per character.
const EM = 0.52;

/** Greedy word wrap of `text` into lines no wider than `width` px at `size` px. */
export function wrap(text, size, width) {
  const limit = Math.max(8, Math.floor(width / (size * EM)));
  const lines = [];
  let line = "";
  for (const word of String(text).split(/\s+/).filter(Boolean)) {
    if (line && line.length + 1 + word.length > limit) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  return lines;
}

/** A box label from a long name: wrapped to `chars` per line and joined with newlines. */
export const wrapLabel = (name, chars = 18) => wrap(name, 1, chars * EM).join("\n");
