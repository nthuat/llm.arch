// Pure: (steps, index) -> what the diagram lights up for that step. No DOM, no SVG.
// A step sits at one waypoint of the model column and at one station of a scene, the zoomed circuit of its block.

/** The column's waypoints in the order a token crosses them, bottom to top: the stations of the layer's block (arch.js BLOCKS, looks.js blockAt) between the embedding and the head. */
export const waypointsOf = (block) => ["tok", "embed", ...block.stations, "final_norm", "head", "out"];

const WAYPOINT_OF_STEP = { residual1: "add1", residual2: "add2", lm_head: "head" };
const WAYPOINT_OF_PART = { embed: "embed", ngram: "ngram", norm1: "norm1", attn: "attn", norm2: "norm2", ffn: "ffn", final_norm: "final_norm", head: "head" };

/** Scene kinds by step id. A step id this table does not know falls back to "ops", a plain chain of its operations. */
const SCENE_OF_STEP = {
  embed: "embed", norm1: "norm", norm2: "norm", final_norm: "norm", lm_head: "head",
  qkv: "attn", lin_proj: "attn", rope: "attn", kv_write: "attn", attend: "attn", state: "attn", o_proj: "attn", residual1: "attn",
  ffn: "mlp", router: "mlp", experts: "mlp", residual2: "mlp",
};
// One step is the whole scene for these kinds, so neighbours of the same kind never merge into one circuit.
const SOLO = new Set(["embed", "norm", "head", "ops"]);

export const sceneKind = (step) => SCENE_OF_STEP[step.id] ?? "ops";
export const waypointOf = (step) => WAYPOINT_OF_STEP[step.id] ?? WAYPOINT_OF_PART[step.part] ?? null;

const stateAt = (i, at) => (i < at ? "done" : i === at ? "active" : "pending");

/**
 * The column trail through a layer of `block`: every waypoint is done, active or pending, in crossing order, and so is each residual skip.
 * A skip branches off below the station the block names for it, so it is live as soon as the token is past that branch.
 */
export function trailFor(step, block) {
  const order = waypointsOf(block);
  const at = order.indexOf(waypointOf(step));
  const waypoints = Object.fromEntries(order.map((id, i) => [id, at < 0 ? "pending" : stateAt(i, at)]));
  const skip = (add, branch) => (waypoints[add] !== "pending" ? waypoints[add] : waypoints[branch] === "pending" ? "pending" : "done");
  const skips = Object.fromEntries(Object.entries(block.skips).map(([add, branch]) => [add, skip(add, branch)]));
  return { at: at < 0 ? null : order[at], waypoints, skips };
}

/**
 * The scene for steps[idx]: the run of neighbouring steps drawn as one circuit, each with its state.
 * `stations` keeps journey order, and `state(id)` is undefined for a station this layer does not have (NoPE has no "rope").
 */
export function sceneFor(steps, idx) {
  const kind = sceneKind(steps[idx]);
  let from = idx;
  let to = idx;
  if (!SOLO.has(kind)) {
    while (from > 0 && sceneKind(steps[from - 1]) === kind) from--;
    while (to < steps.length - 1 && sceneKind(steps[to + 1]) === kind) to++;
  }
  const stations = steps.slice(from, to + 1).map((step, i) => ({ id: step.id, step, state: stateAt(from + i, idx) }));
  const byId = new Map(stations.map((s) => [s.id, s]));
  return { kind, stations, active: steps[idx], state: (id) => byId.get(id)?.state, step: (id) => byId.get(id)?.step };
}

/** What makes one step's picture differ from another's: its scene, its waypoint and the state of every station. */
export const signature = (steps, idx) => {
  const scene = sceneFor(steps, idx);
  return [scene.kind, waypointOf(steps[idx]), ...scene.stations.map((s) => `${s.id}:${s.state}`)].join("|");
};
