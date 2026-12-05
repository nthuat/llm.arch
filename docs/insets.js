// Inset panels that explain a detected mechanism, drawn from its facts and explain text.
// Each entry has size(mechanism, { arch, layer }) -> { w, h } (pure, used when the layout is built)
// and draw(kit, frame, ctx) -> SVG (kit = the drawing primitives and the current theme from diagram.js).
import { fmtInt } from "./arch.js";
import { MASK_TOKENS, blockMask } from "./maskgen.js";
import { wrap } from "./textfit.js";

const PAD = 14;
const BODY = 10.5;
const LEAD = 13.5;
const textRows = (text, w) => wrap(text, BODY, w - 2 * PAD);

/** The dotted leader from the anchor row to the left edge of the panel. */
const leader = (k, f, ctx, dy) => {
  const a = ctx.anchor;
  if (!a) return "";
  // Leave from the corner nearest the target, so the line clears the callout text that sits beside the row.
  const away = f.y + dy - a.y;
  const from = Math.abs(away) < 40 ? a.y : a.y + Math.sign(away) * a.h / 2;
  return k.dotted(a.x + a.w / 2, from, f.x, f.y + dy);
};

function panel(k, f, ctx, title) {
  const T = k.theme();
  return `<rect x="${f.x}" y="${f.y}" width="${f.w}" height="${f.h}" rx="12" fill="${T.panel}" stroke="${ctx.dark}" stroke-width="1.5" stroke-dasharray="3,3"/>`
    + k.txt(f.x + PAD, f.y + 24, title, 13.5, "start", T.ink, "bold");
}

const bodyText = (k, x, y, lines, color) => k.linesTxt(x, y, lines, BODY, LEAD / BODY, "start", color ?? k.theme().ink);

/** Arrowhead-free helpers for the little block diagrams. */
const dot = (k, x, y) => `<circle cx="${x}" cy="${y}" r="2.6" fill="${k.theme().wire}"/>`;

// ---------- gated residual / hyper-connections ----------

// Each variant's two steps, named as its modeling code names them.
// Qwen4TextGatedResidual: input_mix_weight_* gates and averages the branches, block_inject_weight scales y into each.
// Motif MHCLayer: h_pre collapses the branches, h_post spreads y back, h_res mixes the old branches.
const BRANCH_TEXT = {
  GR: { names: ["input mix", "inject"], read: ["per-branch RMSNorm,", "sigmoid-gated mean"], write: ["y added to every", "branch, own scale:", "R'ᵢ = Rᵢ + sᵢ·y"] },
  mHC: { names: ["h_pre", "h_post"], read: ["weighted sum", "of the branches"], write: ["h_post spreads y;", "H_res mixes the", "old branches"] },
};
const BRANCH_FALLBACK = { names: ["collapse", "expand"], read: ["collapse the branches", "to one input"], write: ["add the output", "back to every", "branch"] };
const branchText = (m) => BRANCH_TEXT[m.short] ?? BRANCH_FALLBACK;
/** What the variant's code calls the step before the sublayer and the step after it. */
export const branchSteps = (m) => branchText(m).names;

const GR_W = 450;
const GR_DIAGRAM = 80;
const gr = {
  size: (m) => ({ w: GR_W, h: 34 + GR_DIAGRAM + 30 + textRows(m.explain, GR_W).length * LEAD + 16 }),
  draw(k, f, ctx) {
    const T = k.theme();
    const m = ctx.mech;
    const words = branchText(m);
    const n = Math.min(m.facts.branches ?? 4, 4);
    const top = f.y + 40;
    const ys = Array.from({ length: n }, (_, i) => top + 10 + (n === 1 ? 30 : (i * 40) / (n - 1)));
    const readX = f.x + 36;
    const writeX = f.x + 286;
    const lines = (x0, x1) => ys.map((y) => k.path(`M${x0},${y} H${x1}`, { arrow: false }) + (x0 < x1 ? dot(k, x0, y) : dot(k, x1, y))).join("");
    const boxText = (x, w, head, rows) => k.txt(x + w / 2, top + 14, head, 10.5, "middle", ctx.dark, "bold") + k.linesTxt(x + w / 2, top + 30, rows, 9.5, 1.2, "middle");
    return [
      panel(k, f, ctx, m.name),
      lines(f.x + 16, readX), lines(writeX + 128, f.x + 430),
      `<rect x="${readX}" y="${top}" width="128" height="60" rx="6" fill="${T.box}" stroke="${T.boxStroke}"/>`, boxText(readX, 128, `${m.short} ${words.names[0]}`, words.read),
      `<rect x="${f.x + 196}" y="${top}" width="64" height="60" rx="6" fill="${T.soft}" stroke="${T.boxStroke}"/>`,
      k.linesTxt(f.x + 228, top + 28, ["Sub-", "layer"], 10, 1.2, "middle"),
      `<rect x="${writeX}" y="${top}" width="128" height="60" rx="6" fill="${T.box}" stroke="${T.boxStroke}"/>`, boxText(writeX, 128, `${m.short} ${words.names[1]}`, words.write),
      k.path(`M${readX + 128},${top + 30} H${f.x + 195}`), k.path(`M${f.x + 260},${top + 30} H${writeX - 1}`),
      k.rich(f.x + PAD, top + GR_DIAGRAM + 6, `residual stream split into [${m.facts.branches}] branches`, ctx.dark, 12),
      bodyText(k, f.x + PAD, top + GR_DIAGRAM + 26, textRows(m.explain, f.w)),
      leader(k, f, ctx, 40),
    ].join("");
  },
};

// ---------- sparse attention mask (QSA blocks, DSA top-k tokens) ----------

const CELL = 19;
const BLOCK_GAP = 7;
const HEAD = 36;
const LABEL_W = 34;
const MASK_W = 440;

function maskCaption(m) {
  const f = m.facts;
  if (f.blockSize > 1) {
    return `Per query: the best [${fmtInt(f.budgetBlocks ?? 0)}] blocks of [${f.blockSize}] tokens ([${fmtInt(f.tokenBudget)}] tokens), scored by [${f.indexerHeads}] indexer heads. Drawn: ${MASK_TOKENS} tokens, blocks of ${Math.min(f.blockSize, 4)}; each query keeps its own visible tokens and a few earlier whole blocks.`;
  }
  return `Per query: the top [${fmtInt(f.topK ?? 0)}] earlier tokens, scored by [${f.indexerHeads}] indexer heads of [${f.indexerHeadDim}] dims. Drawn: ${MASK_TOKENS} tokens; each query keeps a few earlier tokens and itself.`;
}

const sparseMask = {
  size: (m) => ({ w: MASK_W, h: 34 + HEAD + MASK_TOKENS * CELL + 16 + (wrap(maskCaption(m), BODY, MASK_W - 2 * PAD).length + wrap(m.explain, BODY, MASK_W - 2 * PAD).length) * LEAD + 22 }),
  draw(k, f, ctx) {
    const T = k.theme();
    const m = ctx.mech;
    const { block, blocks, rows } = blockMask(m.facts.blockSize);
    const gx = f.x + PAD + LABEL_W + 30;
    const gy = f.y + 34 + HEAD;
    const colX = (c) => gx + c * CELL + Math.floor(c / block) * (block > 1 ? BLOCK_GAP : 0);
    const rowY = (r) => gy + r * CELL;
    const on = T.night ? "#3f6199" : "#b9cce8";
    const off = T.night ? "#6b4331" : "#f6c9a5";
    const cells = rows.flatMap((row, r) => row.map((hit, c) =>
      `<rect x="${colX(c)}" y="${rowY(r)}" width="${CELL - 2}" height="${CELL - 2}" rx="2" fill="${hit ? on : off}"/>`
      + k.txt(colX(c) + (CELL - 2) / 2, rowY(r) + 13, hit ? "1" : "0", 9, "middle", T.ink)));
    const positions = Array.from({ length: MASK_TOKENS }, (_, i) => `${i + 1}`);
    const heads = [
      k.txt(gx - 6, gy - 6, "query \\ key", 9.5, "end", T.sub),
      ...positions.map((p, c) => k.txt(colX(c) + (CELL - 2) / 2, gy - 6, p, 9.5, "middle", T.ink)),
    ];
    const blockHeads = block > 1
      ? Array.from({ length: blocks }, (_, b) => k.txt(colX(b * block) + (block * CELL) / 2 - 1, f.y + 40, `Block ${b + 1}`, 9.5, "middle", T.sub))
      : [];
    const labels = positions.map((p, r) => k.txt(gx - 6, rowY(r) + 13, p, 10, "end", T.ink));
    const last = rows.length - 1;
    const ring = `<rect x="${gx - 3}" y="${rowY(last) - 2}" width="${colX(rows.length - 1) + CELL - gx + 2}" height="${CELL + 2}" rx="6" fill="none" stroke="${ctx.dark}" stroke-width="2"/>`;
    const capTop = gy + MASK_TOKENS * CELL + 18;
    const cap = wrap(maskCaption(m), BODY, f.w - 2 * PAD);
    return [
      panel(k, f, ctx, m.name),
      ...heads, ...blockHeads, ...labels, ...cells, ring,
      k.richLines(f.x + PAD, capTop, cap, ctx.dark, BODY, LEAD / BODY),
      bodyText(k, f.x + PAD, capTop + cap.length * LEAD + 6, wrap(m.explain, BODY, f.w - 2 * PAD), T.sub),
      leader(k, f, ctx, 40),
    ].join("");
  },
};

// ---------- multi-head latent attention ----------

const MLA_W = 450;
const mlaCache = (arch, f) => ({ latent: f.perTokenLatentWidth, full: arch.dims.heads * (arch.dims.headDim + arch.dims.vHeadDim) });
const mlaCaption = (arch, m) => {
  const { latent, full } = mlaCache(arch, m.facts);
  return `Cache per token and layer: [${fmtInt(latent)}] values (latent [${m.facts.kvLoraRank}] + k_rope [${m.facts.qkRopeHeadDim}]) instead of [${fmtInt(full)}] for full multi-head k and v, [${Math.round(full / latent)}]x smaller.`;
};
const mla = {
  size: (m, { arch }) => ({ w: MLA_W, h: 34 + 124 + 14 + (wrap(mlaCaption(arch, m), BODY, MLA_W - 2 * PAD).length + textRows(m.explain, MLA_W).length) * LEAD + 20 }),
  draw(k, f, ctx) {
    const T = k.theme();
    const { arch, mech: m } = ctx;
    const d = m.facts;
    const top = f.y + 40;
    const mid = top + 22;
    const low = top + 82;
    const b = (cx, cy, w, h, label, opts) => k.box(cx, cy, w, h, label, { size: 9.5, ...opts });
    const cacheBox = `<rect x="${f.x + 168}" y="${top - 6}" width="120" height="${low - top + 46}" rx="10" fill="none" stroke="${ctx.dark}" stroke-width="1.5" stroke-dasharray="4,3"/>`
      + k.txt(f.x + 228, top + 111, "kept in the KV cache", 9.5, "middle", ctx.dark, "bold");
    return [
      panel(k, f, ctx, m.name),
      b(f.x + 52, (mid + low) / 2, 76, 34, `hidden x\n${fmtInt(arch.dims.hidden)}`),
      b(f.x + 228, mid, 108, 30, `latent c_kv\n${d.kvLoraRank}`, { stroke: ctx.dark }),
      b(f.x + 228, low, 108, 30, `k_rope\n${d.qkRopeHeadDim} (shared)`, { stroke: ctx.dark }),
      b(f.x + 380, mid, 106, 34, `up-project to\nk ${d.qkNopeHeadDim}, v ${d.vHeadDim} per head`, { fill: T.soft }),
      k.path(`M${f.x + 90},${(mid + low) / 2 - 8} L${f.x + 172},${mid}`), k.path(`M${f.x + 90},${(mid + low) / 2 + 8} L${f.x + 172},${low}`),
      k.path(`M${f.x + 282},${mid} H${f.x + 326}`),
      k.path(`M${f.x + 282},${low} H${f.x + 400} V${mid + 20}`),
      cacheBox,
      k.richLines(f.x + PAD, top + 140, wrap(mlaCaption(arch, m), BODY, f.w - 2 * PAD), ctx.dark, BODY, LEAD / BODY),
      bodyText(k, f.x + PAD, top + 140 + wrap(mlaCaption(arch, m), BODY, f.w - 2 * PAD).length * LEAD + 6, textRows(m.explain, f.w), T.sub),
      leader(k, f, ctx, 50),
    ].join("");
  },
};

// ---------- gated delta rule (Gated DeltaNet, Kimi Delta Attention) ----------

const DN_W = 450;
const stateOf = (m) => {
  const f = m.facts;
  const heads = f.vHeads ?? f.heads;
  const dk = f.qkHeadDim ?? f.headDim;
  const dv = f.vHeadDim ?? f.headDim;
  return { heads, dk, dv, values: heads * dk * dv };
};
const deltaCaption = (m) => {
  const s = stateOf(m);
  return `State per layer: [${s.heads}] heads x [${s.dk}]x[${s.dv}] = [${fmtInt(s.values)}] values, the same at any context length. A causal conv of kernel [${m.facts.convKernel ?? "?"}] first mixes neighbouring tokens in q, k and v.`;
};
const deltanet = {
  size: (m) => ({ w: DN_W, h: 34 + 128 + 12 + (wrap(deltaCaption(m), BODY, DN_W - 2 * PAD).length + textRows(m.explain, DN_W).length) * LEAD + 20 }),
  draw(k, f, ctx) {
    const T = k.theme();
    const m = ctx.mech;
    const top = f.y + 40;
    const row = top + 24;
    const b = (cx, cy, w, h, label, opts) => k.box(cx, cy, w, h, label, { size: 9.5, ...opts });
    const decay = m.id === "kimi_delta_attention" ? "per-channel decay" : "decay a_t";
    const caption = wrap(deltaCaption(m), BODY, f.w - 2 * PAD);
    return [
      panel(k, f, ctx, `${m.name}: a gated recurrent state`),
      b(f.x + 56, row, 80, 34, "state\nS(t-1)", { fill: T.soft }),
      b(f.x + 168, row, 84, 34, `forget\n${decay}`),
      k.node(f.x + 262, row),
      b(f.x + 390, row, 80, 34, "state\nS(t)", { fill: T.soft }),
      k.path(`M${f.x + 96},${row} H${f.x + 126}`), k.path(`M${f.x + 210},${row} H${f.x + 253}`), k.path(`M${f.x + 271},${row} H${f.x + 349}`),
      b(f.x + 252, row + 62, 150, 34, "delta write\nb_t (v_t - S k_t) k_t^T"),
      k.path(`M${f.x + 262},${row + 45} V${row + 10}`),
      b(f.x + 96, row + 62, 100, 34, "k_t, v_t, q_t\nb_t from the input"),
      k.path(`M${f.x + 146},${row + 62} H${f.x + 176}`),
      b(f.x + 390, row + 62, 80, 34, "o_t = S(t) q_t"),
      k.path(`M${f.x + 390},${row + 18} V${row + 44}`),
      k.richLines(f.x + PAD, top + 128, caption, ctx.dark, BODY, LEAD / BODY),
      bodyText(k, f.x + PAD, top + 128 + caption.length * LEAD + 6, textRows(m.explain, f.w), T.sub),
      leader(k, f, ctx, 40),
    ].join("");
  },
};

export const INSETS = { gr, sparseMask, mla, deltanet };
