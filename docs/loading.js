// What the loading card shows for a progress event, and what a screen reader hears. Pure: app.js draws it.

/**
 * One event from fetchModel, then {phase: "draw"} from the page. `adapter` is the LoRA repo being followed, so `repo` is its base.
 * @typedef {{ phase: "lookup" | "config", repo: string, adapter: string | null }
 *   | { phase: "headers", repo: string, adapter: string | null, done: number, total: number }
 *   | { phase: "draw" }} Progress
 */

export const STEPS = [
  { id: "lookup", label: "Look up the repo" },
  { id: "config", label: "Read config.json" },
  { id: "headers", label: "Read the safetensors headers" },
  { id: "draw", label: "Draw the diagram" },
];
const ANNOUNCE_EVERY = 0.1; // of the shards, so a 163-shard model is announced about ten times

/** Each step is done, active or waiting, from where the load has got to. @param {Progress} progress */
export function stepStates(progress) {
  const active = STEPS.findIndex((s) => s.id === progress.phase);
  return STEPS.map((s, i) => ({ ...s, state: i < active ? "done" : i === active ? "active" : "waiting" }));
}

/** How full the shard bar is, 0 to 1. @param {Progress} progress */
export function barFraction(progress) {
  if (progress.phase === "draw") return 1;
  if (progress.phase !== "headers") return 0;
  return progress.total > 0 ? progress.done / progress.total : 0;
}

/** "40 of 163", or "" when the count says nothing yet. @param {Progress} progress */
export function countLabel(progress) {
  return progress.phase === "headers" && progress.total > 1 ? `${progress.done} of ${progress.total}` : "";
}

/** The sentence to announce when `next` follows `prev`, or null to stay quiet. @param {Progress | null} prev @param {Progress} next */
export function announcement(prev, next) {
  if (next.phase === "headers") {
    if (prev?.phase !== "headers") return next.total > 1 ? `Reading ${next.total} shard headers` : "Reading the safetensors header";
    const bucket = (p) => Math.floor(barFraction(p) / ANNOUNCE_EVERY);
    return next.total > 1 && bucket(next) > bucket(prev) ? `${countLabel(next)} shard headers read` : null;
  }
  if (prev?.phase === next.phase && prev.repo === next.repo) return null;
  if (next.phase === "draw") return "Drawing the diagram";
  if (next.phase === "config") return "Reading config.json";
  return next.adapter ? `${next.adapter} is a LoRA adapter. Looking up its base model ${next.repo}` : `Looking up ${next.repo}`;
}
