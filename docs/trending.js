// Pure domain: the models API's list -> gallery cards. No DOM, no network.
import { short } from "./arch.js";
import { designsOf } from "./designs.js";

const PIPELINES = new Set(["text-generation", "image-text-to-text"]);
const DERIVATIVE_TAG = /^base_model:(?:finetune|quantized|adapter|merge):([^/]+)\/.+$/;

/** One kept entry from the models API, in trending order. */
/** @typedef {{ repo: string, params: number, trendingScore: number, likes: number, pipeline: string }} Candidate */

/** What a gallery card shows, from a candidate and its config-only arch. */
/** @typedef {{ repo: string, org: string, name: string, rank: number, params: number, modelType: string,
 *   designs: import("./designs.js").Design[], main: import("./designs.js").Design, layers: number,
 *   moe: { experts: number, active: number } | null, context: number | null, attn: string, pos: string }} Card */

const orgOf = (repo) => repo.split("/")[0];

/** A fine-tune, quantized copy, adapter or merge of a model from another organization. */
function isForeignDerivative(model) {
  const own = orgOf(model.id).toLowerCase();
  return (model.tags ?? []).some((tag) => {
    const base = DERIVATIVE_TAG.exec(tag)?.[1];
    return base !== undefined && base.toLowerCase() !== own;
  });
}

/** Open, non-derivative text models with known weights, in API order. */
export function candidatesOf(apiModels) {
  return apiModels
    .filter((m) => typeof m?.id === "string" && m.id.includes("/") && m.gated === false
      && PIPELINES.has(m.pipeline_tag) && Number.isFinite(m.safetensors?.total) && !isForeignDerivative(m))
    .map((m) => ({
      repo: m.id, params: m.safetensors.total, trendingScore: m.trendingScore ?? 0, likes: m.likes ?? 0, pipeline: m.pipeline_tag,
    }));
}

/** @returns {Card} `main` is the design with the most layers; the first one on a tie. */
/** `modelType` is config.json's model_type, which the arch does not keep. */
export function cardOf(candidate, arch, rank, modelType) {
  const designs = designsOf(arch);
  if (!designs.length) throw new Error(`${candidate.repo} has no decoder layers to draw.`);
  const main = designs.reduce((best, d) => (d.layers.length > best.layers.length ? d : best));
  const [org, name] = candidate.repo.split("/");
  return {
    repo: candidate.repo, org, name, rank, params: candidate.params, modelType,
    designs, main, layers: arch.layers.length,
    moe: arch.moe ? { experts: arch.moe.experts, active: arch.moe.topK } : null,
    context: arch.dims.context, attn: arch.attn, pos: arch.pos,
  };
}

/** Keeps the first card of each model type, so two models that draw the same diagram show once. */
export function dedupeByType(cards) {
  const seen = new Set();
  return cards.filter((c) => !seen.has(c.modelType) && seen.add(c.modelType));
}

/** What the model's layers are, as parts to join with " · ": the label of a single design, else each design with its layer count. `kind` is the part's attention type, for its colour swatch. */
export function summaryOf({ designs }) {
  if (designs.length === 1) return [{ text: designs[0].label, kind: designs[0].attnType }];
  const attention = designs.map((d) => d.label.split(/ [→+] /)[0]);
  const names = new Set(attention).size === designs.length ? attention : designs.map((d) => d.label);
  return designs.map((d, i) => ({ text: `${names[i]} ×${d.layers.length}`, kind: d.attnType }));
}

/** A parameter count in at most three digits: 56.8B, 1.1T, 275M. */
export function compactParams(n) {
  const [value, unit] = n >= 1e12 ? [n / 1e12, "T"] : n >= 1e9 ? [n / 1e9, "B"] : [n / 1e6, "M"];
  return `${value >= 100 ? Math.round(value) : +value.toFixed(1)}${unit}`;
}

/** What sets the main design apart; for a plain model, its basics instead, flagged so the page can show them quietly. */
export function specialOf(card) {
  if (card.main.traits.length) return { text: card.main.traits.join(" · "), plain: false };
  const basics = [card.attn, card.pos, card.context ? `${short(card.context)} context` : null].filter(Boolean);
  return { text: basics.join(" · "), plain: true };
}
