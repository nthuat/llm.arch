// Test support: the reduced model sources in fixtures/models (see reduce-model.mjs), as sources and as arches.
import { readFileSync, readdirSync } from "node:fs";
import { buildArch } from "../docs/arch.js";

const dir = new URL("./models/", import.meta.url);

/** File names without the extension, such as "Qwen__Qwen4-35B-A3B". */
export const MODEL_IDS = readdirSync(dir).filter((f) => f.endsWith(".json")).map((f) => f.replace(/\.json$/, ""));

/** The source of a saved model; `configOnly` drops the tensors, as a repo without safetensors would. */
export function sourceOf(id, { configOnly = false } = {}) {
  const raw = JSON.parse(readFileSync(new URL(`${id}.json`, dir), "utf8"));
  return { ...raw, tensors: new Map(configOnly ? [] : raw.tensors) };
}

export const archOf = (id, options) => buildArch(sourceOf(id, options));
