// Usage: node tools/snapshot.mjs [--docs <dir>] <out .json> <source .json | dir>...
//        node tools/snapshot.mjs --compare <before .json> <after .json>
// Renders every drawn output of every source, with its tensors and from its config alone, at the first layer of every design and
// in both themes, and saves a hash of each: the figure (renderSvg), the step view's column (columnParts) and geometry
// (columnGeometry), the thumbnail, the step list and the step view of every step. --docs points at another copy of docs/, such as
// the previous commit's, so a change can be checked to move only the models it means to. --compare lists what differs.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);

if (args[0] === "--compare") {
  const [before, after] = args.slice(1).map((f) => JSON.parse(readFileSync(f, "utf8")));
  const keys = [...new Set([...Object.keys(before), ...Object.keys(after)])];
  const changed = keys.filter((k) => before[k] !== after[k]);
  const byModel = new Map();
  for (const k of changed) {
    const [model, kind] = k.split(" | ");
    const kinds = byModel.get(model) ?? new Map();
    kinds.set(kind, (kinds.get(kind) ?? 0) + 1);
    byModel.set(model, kinds);
  }
  console.log(`${keys.length} outputs, ${changed.length} differ, in ${byModel.size} of ${new Set(keys.map((k) => k.split(" | ")[0])).size} model reads`);
  for (const [model, kinds] of byModel) console.log(`  ${model}: ${[...kinds].map(([k, n]) => `${k} ×${n}`).join(", ")}`);
  process.exit(0);
}

const docsAt = args[0] === "--docs" ? resolve(args[1]) : new URL("../docs/", import.meta.url).pathname;
const [out, ...paths] = args[0] === "--docs" ? args.slice(2) : args;
const load = (file) => import(pathToFileURL(join(docsAt, file)).href);
const { buildArch } = await load("arch.js");
const { designsOf } = await load("designs.js");
const { columnParts, renderSvg, thumbnailSvg } = await load("diagram.js");
const { columnGeometry } = await load("stack.js");
const { renderStepSvg } = await load("stage.js");
const { stepsFor } = await load("steps.js");

const files = paths.flatMap((p) => (statSync(p).isDirectory() ? readdirSync(p).filter((f) => f.endsWith(".json")).map((f) => join(p, f)) : [p]));
const hash = (s) => createHash("sha256").update(s).digest("hex").slice(0, 16);
const snapshot = {};
const seen = new Set();

for (const file of files) {
  const raw = JSON.parse(readFileSync(file, "utf8"));
  for (const configOnly of [false, true]) {
    // A model saved twice (a fixture and its full source) is read twice: the reduced copy keeps experts 0 and 1 only.
    const model = `${raw.repo}${file.includes("/fixtures/models/") ? " [fixture]" : ""}${configOnly ? " (config only)" : ""}`;
    if (seen.has(model)) continue;
    seen.add(model);
    const arch = buildArch({ ...raw, tensors: new Map(configOnly ? [] : raw.tensors) });
    const put = (kind, detail, value) => { snapshot[`${model} | ${kind} | ${detail}`] = hash(typeof value === "string" ? value : JSON.stringify(value)); };
    for (const layer of [...new Set(designsOf(arch).map((d) => d.layers[0]))]) {
      for (const theme of ["day", "night"]) {
        put("renderSvg", `layer ${layer} ${theme}`, renderSvg(arch, { layer, theme }));
        put("columnParts", `layer ${layer} ${theme}`, columnParts(arch, { layer, theme }));
        put("thumbnailSvg", `layer ${layer} ${theme}`, thumbnailSvg(arch, layer, theme));
      }
      put("columnGeometry", `layer ${layer}`, columnGeometry(arch, layer));
      const steps = stepsFor(arch, raw.config, layer);
      put("steps", `layer ${layer}`, steps);
      steps.forEach((_, idx) => {
        for (const compact of [false, true]) put("renderStepSvg", `layer ${layer} step ${idx}${compact ? " compact" : ""}`, renderStepSvg(arch, { layer, steps, idx, pos: 4096, compact }));
      });
    }
  }
}

writeFileSync(out, `${JSON.stringify(snapshot, null, 1)}\n`);
console.log(`${Object.keys(snapshot).length} outputs from ${seen.size} model reads -> ${out}`);
