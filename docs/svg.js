// Pure: the theme tokens and the SVG primitives the figure is drawn with.
// Nothing here reads module state. A primitive that needs a colour takes the theme as its first argument.

/**
 * The type sizes of the figure, in canvas units. The page shows the 1180-wide canvas at about 0.75, so a sentence of 13 reads at about
 * 9.8 px and a label of 11 at about 8.3 px. No text in the figure is set smaller than `label`.
 * `number` is the mono number inside a sentence: that face runs wider, so it is set a little smaller.
 */
export const FONT = { sentence: 13, number: 12.7, label: 11 };

const SANS = "'Space Grotesk', Helvetica, Arial, sans-serif";
const MONO = "'JetBrains Mono', Menlo, Consolas, monospace";

/**
 * The inks of one page theme. The first group is the figure's own. The last group is what the step-through stage reads.
 * `gain` scales the opacity of a part's fill. `quiet` is the third text tone, readable on paper. `faint` is the stage's pending tone, which is dim on purpose.
 */
const day = {
  name: "day", sans: SANS, mono: MONO, gain: 1,
  paper: "#fff", ink: "#161a2b", muted: "#535a72", quiet: "#646a82",
  hair: "rgba(15,20,40,0.1)", hair2: "rgba(15,20,40,0.22)", panel: "#fff", container: "#fbfbfd",
  amber: "#a24a08", mark: "#a24a08",
  kind: { full_attention: "#2f6fb0", sliding_attention: "#7a7a10", linear_attention: "#2a7f55", chunked_attention: "#7a4aa8", other: "#5b6270" },
  op: { ffn: "#9b3b74", norm: "#646a82", embed: "#4f5bd5", resid: "#0b7a99" },
  hot: "#a24a08", trail: "#4352c8", dim: "#7d849c", faint: "#646a82",
  hotSoft: "rgba(217,119,6,0.12)", hotWash: "rgba(217,119,6,0.22)", onHot: "#111", tokenRing: "#fff",
  box: "#fff", sub: "#666", shell: "#eef0f7",
};
const night = {
  name: "night", sans: SANS, mono: MONO, gain: 1.7,
  paper: "#0b0d15", ink: "#e9ebf5", muted: "#a4abc4", quiet: "#8d93aa",
  hair: "rgba(233,235,245,0.11)", hair2: "rgba(233,235,245,0.24)", panel: "#10131e", container: "#0e111a",
  amber: "#ffc53d", mark: "#ffc53d",
  kind: { full_attention: "#6fa8e8", sliding_attention: "#b4b030", linear_attention: "#5cc08f", chunked_attention: "#b58ae0", other: "#9aa1b2" },
  op: { ffn: "#e07fb4", norm: "#9aa1b8", embed: "#8f98ff", resid: "#3fc0dd" },
  hot: "#ffc53d", trail: "#9fb0ff", dim: "#333a54", faint: "#5d6480",
  hotSoft: "rgba(255,197,61,0.16)", hotWash: "rgba(255,197,61,0.25)", onHot: "#fff", tokenRing: "#fff",
  box: "#161a28", sub: "#8d93aa", shell: "#10131e",
};
export const THEMES = { day, night };

/** The colour of an attention kind; a kind the page has no colour for reads as "other". */
export const kindColor = (T, type) => T.kind[type] ?? T.kind.other;

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
export const f1 = (n) => +Number(n).toFixed(1);

/** "#rrggbb" and an alpha to "rgba(...)". */
export function tint(hex, a) {
  const v = parseInt(hex.slice(1), 16);
  return `rgba(${v >> 16},${(v >> 8) & 255},${v & 255},${a})`;
}

/** A fill of `hex` that reads as the same weight on either paper: translucent ink needs more of it on a dark one. */
export const wash = (T, hex, a) => tint(hex, Math.min(0.6, a * T.gain));

// Text is measured by character count: a mono glyph is 0.6 em wide, a Space Grotesk glyph about 0.55 em at worst.
export const monoW = (s, size) => String(s).length * size * 0.6;
export const sansW = (s, size) => String(s).length * size * 0.55;

export function text(T, x, y, s, { size = FONT.label, mono = false, fill = T.ink, weight = 400, anchor = "start", ls = 0 } = {}) {
  return `<text x="${f1(x)}" y="${f1(y)}" font-family="${mono ? T.mono : T.sans}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}"${ls ? ` letter-spacing="${ls}"` : ""}>${esc(s)}</text>`;
}

/** The size of a mono number set inside a sentence of `size`. */
const numberSize = (size) => f1(size - (FONT.sentence - FONT.number));

const MARKED = /(\[[^\]]*\]|\{[^}]*\})/;

/** Sans text where [x] is a mono number in ink and {x} is a mono number in amber. */
export function rich(T, x, y, s, { size = FONT.sentence, fill = T.muted, anchor = "start" } = {}) {
  const num = numberSize(size);
  const spans = String(s).split(MARKED).filter(Boolean).map((p) => {
    if (p.startsWith("[")) return `<tspan font-family="${T.mono}" font-size="${num}" fill="${T.ink}">${esc(p.slice(1, -1))}</tspan>`;
    if (p.startsWith("{")) return `<tspan font-family="${T.mono}" font-size="${num}" fill="${T.amber}" font-weight="700">${esc(p.slice(1, -1))}</tspan>`;
    return esc(p);
  });
  return `<text x="${f1(x)}" y="${f1(y)}" font-family="${T.sans}" font-size="${size}" fill="${fill}" text-anchor="${anchor}">${spans.join("")}</text>`;
}

export const richW = (s, size = FONT.sentence) => String(s).split(MARKED).filter(Boolean)
  .reduce((w, p) => w + (/^[[{]/.test(p) ? monoW(p.slice(1, -1), numberSize(size)) : sansW(p, size)), 0);

/** Greedy word wrap of marked text into lines no wider than `width`. A marked number never breaks across lines. */
export function wrapRich(s, size, width) {
  const words = String(s).replace(/[[{][^\]}]*[\]}]/g, (m) => m.replace(/ /g, " ")).split(" ").filter(Boolean);
  const lines = [];
  for (const word of words) {
    const last = lines.at(-1);
    if (last && richW(`${last} ${word}`, size) <= width) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
  }
  return lines;
}

/** A mono string cut at its " · " joints into lines no wider than `width` at `size`, so a long one wraps instead of running past its box. */
export function wrapJoints(s, size, width) {
  const lines = [];
  for (const part of s.split(" · ")) {
    const last = lines.at(-1);
    if (last && monoW(`${last} · ${part}`, size) <= width) lines[lines.length - 1] = `${last} · ${part}`;
    else lines.push(part);
  }
  return lines;
}

export const line = (x1, y1, x2, y2, stroke, w = 1, extra = "") =>
  `<line x1="${f1(x1)}" y1="${f1(y1)}" x2="${f1(x2)}" y2="${f1(y2)}" stroke="${stroke}" stroke-width="${w}"${extra}/>`;

export const rect = (x, y, w, h, { fill = "none", stroke = "none", sw = 1, rx = 0, dash = "" } = {}) =>
  `<rect x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(h)}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;

export const arrowUp = (x, y, color) => `<path d="M${f1(x - 3.5)} ${f1(y + 6)} L${f1(x)} ${f1(y)} L${f1(x + 3.5)} ${f1(y + 6)} Z" fill="${color}"/>`;

export const arrowRight = (x, y, color) => `<path d="M${f1(x)} ${f1(y - 3.5)} L${f1(x + 6)} ${f1(y)} L${f1(x)} ${f1(y + 3.5)} Z" fill="${color}"/>`;

export const arrowLeft = (x, y, color) => `<path d="M${f1(x + 6)} ${f1(y - 3.5)} L${f1(x)} ${f1(y)} L${f1(x + 6)} ${f1(y + 3.5)} Z" fill="${color}"/>`;

/** A small outlined label. Returns its width so a row of them can be centred. */
export function pill(T, x, y, label, color, { size = FONT.label, anchor = "start" } = {}) {
  const w = monoW(label, size) + 12;
  const x0 = anchor === "middle" ? x - w / 2 : anchor === "end" ? x - w : x;
  return { w, svg: rect(x0, y, w, 17, { fill: T.paper, stroke: tint(color, 0.55), rx: 8.5 }) + text(T, x0 + 6, y + 12, label, { size, mono: true, fill: color }) };
}

/**
 * A clickable part of the figure: a `data-part` group the page wires up, named `name`, with a ring in the mark colour when it is selected.
 * `box` is { x, y, w, h } of the part's box.
 */
export function clickable(T, part, name, selected, { x, y, w, h }, inner) {
  const label = esc(name);
  const ring = selected === part
    ? `<rect x="${f1(x - 5)}" y="${f1(y - 5)}" width="${f1(w + 10)}" height="${f1(h + 10)}" rx="12" fill="none" stroke="${T.mark}" stroke-width="2.5"/>`
    : "";
  return `<g data-part="${part}" role="button" tabindex="0" aria-label="${label}" style="cursor:pointer"><title>${label}</title>${ring}${inner}</g>`;
}
