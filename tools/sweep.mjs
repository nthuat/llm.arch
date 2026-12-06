// Usage: node tools/sweep.mjs [--config-only] <source .json | dir>...
// A source is { repo, baseOf, config, rawConfig, tensors: [[name, { dtype, shape }], ...] }, as saved from the page's own fetch.
// For each model it prints what the page counts and what the figure calls each design, so a wrong count or label shows up
// next to the model card's numbers. --config-only drops the tensors, as the start page cards and repos without safetensors do.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { buildArch, fmtParams, totalParams } from "../docs/arch.js";
import { designsOf } from "../docs/designs.js";
import { renderSvg } from "../docs/diagram.js";
import { attnNames } from "../docs/names.js";

// Model card numbers, in billions: the gap to them is a lead to trace, not a bug by itself.
const CARDS = {
  "Qwen/Qwen3-0.6B": { total: 0.6, note: "0.44B non-embedding" },
  "Qwen/Qwen3-30B-A3B": { total: 30.5, active: 3.3 },
  "Qwen/Qwen3-Next-80B-A3B-Instruct": { total: 80, active: 3 },
  "openai/gpt-oss-20b": { total: 21, active: 3.6 },
  "deepseek-ai/DeepSeek-V3": { main: 671, mtp: 14, active: 37, note: "671B main + 14B MTP" },
  "zai-org/GLM-4.5-Air": { main: 106, active: 12, note: "106B total, MTP layer not counted" },
};

const args = process.argv.slice(2);
const configOnly = args.includes("--config-only");
const files = args.filter((a) => a !== "--config-only").flatMap((p) => (statSync(p).isDirectory() ? readdirSync(p).filter((f) => f.endsWith(".json")).map((f) => join(p, f)) : [p]));

const B = (n) => fmtParams(n);
const gap = (mine, card) => (card ? ` (card ${card}B, ${mine / 1e9 >= card ? "+" : ""}${((100 * (mine / 1e9 - card)) / card).toFixed(1)}%)` : "");
/** The text nodes of an SVG, in document order. */
const texts = (svg) => [...svg.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1].replace(/<[^>]+>/g, "").replace(/&amp;/g, "&"));

for (const file of files) {
  const raw = JSON.parse(readFileSync(file, "utf8"));
  const arch = buildArch({ ...raw, tensors: new Map(configOnly ? [] : raw.tensors) });
  const { byPart, activeCore } = arch.params;
  const card = CARDS[raw.repo] ?? {};
  const main = byPart.core + byPart.embedding;
  console.log(`\n== ${raw.repo}${configOnly ? " (config only)" : ""}`);
  console.log(`total ${B(totalParams(arch))}${gap(totalParams(arch), card.total)} = core ${B(byPart.core)} + embedding ${B(byPart.embedding)} + mtp ${B(byPart.mtp)} + vision ${B(byPart.vision)}`);
  if (card.main) console.log(`main (core + embedding) ${B(main)}${gap(main, card.main)}; mtp ${B(byPart.mtp)}${gap(byPart.mtp, card.mtp)}`);
  console.log(`active ${B(activeCore)} excl. embeddings${gap(activeCore, card.active)}; with embeddings ${B(activeCore + byPart.embedding)}${card.note ? `; card: ${card.note}` : ""}`);
  const kinds = arch.layers.map((l) => `${l.attnType.replace("_attention", "")}/${l.mlpType}`);
  const runs = kinds.reduce((out, k) => (out.at(-1)?.[0] === k ? (out.at(-1)[1]++, out) : [...out, [k, 1]]), []);
  console.log(`layers ${arch.layers.length} · attn ${arch.attn} · pos ${arch.pos} · act ${arch.dims.act} · experts ${arch.moe ? `${arch.moe.experts} top ${arch.moe.topK} + ${arch.moe.shared} shared` : "none"}`);
  console.log(`per layer: ${runs.map(([k, n]) => `${k}×${n}`).join(", ")}`);
  console.log(`mechanisms: ${arch.mechanisms.map((m) => m.short).join(", ") || "none"}`);
  for (const d of designsOf(arch)) {
    const layer = d.layers[0];
    const t = texts(renderSvg(arch, { layer }));
    const ffnBox = t.find((s) => /^(Feed-forward · |Mixture of experts$)/.test(s));
    const ffnSub = t.find((s) => /(^|· )each .+ [\d,]+ → [\d,]+ → [\d,]+|^(SwiGLU|gated \S+|\S+) [\d,]+ → [\d,]+ → [\d,]+$/.test(s));
    console.log(`  design "${d.label}" (${d.layers.length} layers from ${layer}): attention "${attnNames(arch, d.attnType).long}"; ffn box "${ffnBox}"; ffn panel "${ffnSub ?? "-"}"`);
  }
}
