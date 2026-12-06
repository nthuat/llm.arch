// Usage: node fixtures/reduce-model.mjs <saved source .json> <out .json>
// A saved source is { repo, baseOf, config, rawConfig, tensors: [[name, { dtype, shape }], ...] }.
// A reduced copy keeps the tensors of experts 0 and 1 only. The diagram tests need every layer and every tensor name, not 256 copies of each expert.
import { readFileSync, writeFileSync } from "node:fs";

const [input, output] = process.argv.slice(2);
const source = JSON.parse(readFileSync(input, "utf8"));
const expert = /experts\.(\d+)\./;
const tensors = source.tensors.filter(([name]) => Number(name.match(expert)?.[1] ?? 0) < 2);
writeFileSync(output, `${JSON.stringify({ ...source, tensors })}\n`);
console.log(`${source.repo}: ${source.tensors.length} -> ${tensors.length} tensors`);
