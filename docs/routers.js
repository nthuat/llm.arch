// Pure: how an MoE family's router turns a token into its experts and their weights, for the families whose modeling code was read.
// A family not listed gets no line: a wrong line is worse than none. The MoE panel, the router step and the side panel read it.

const TF = "transformers/src/transformers/models";

/**
 * @typedef {object} RouterRule
 * @property {string} text  one plain sentence, with the config's numbers
 * @property {string} short  the same rule in a few words, for the MoE panel's router matrix: "softmax → top 8 → sum to 1"
 * @property {string} scores  what the router's matmul gives, for the step: "256 softmax probs"
 * @property {{ label: string, from: string, to: string }} pick  the step's second op: how the experts and weights are chosen
 * @property {string} ref  the file and class the rule was read from
 */

/** Softmax over every expert, then the top k, then (with norm_topk_prob) the k weights rescaled to sum to 1. */
const softmaxTopK = (file, cls, norm) => ({
  ref: `${TF}/${file} (${cls})`,
  rule: (cfg, E, k) => {
    const renorm = norm(cfg);
    return {
      text: `Softmax over all ${E} experts' scores, then the top ${k}; ${renorm ? `their ${k} weights are rescaled to sum to 1` : "their weights are used as they are"}.`,
      short: `softmax → top ${k}${renorm ? " → sum to 1" : ""}`,
      scores: `${E} softmax probs`,
      pick: { label: "top-k", from: `${E} probs`, to: renorm ? `${k} experts, weights sum to 1` : `${k} experts + their probs` },
    };
  },
});

/** The top k of the router's logits, then a softmax over those k. */
const topKSoftmax = (file, cls) => ({
  ref: `${TF}/${file} (${cls})`,
  rule: (cfg, E, k) => ({
    text: `The top ${k} of the ${E} experts' scores, then a softmax over those ${k} gives their weights.`,
    short: `top ${k} → softmax`,
    scores: `${E} scores`,
    pick: { label: "top-k, softmax", from: `${E} scores`, to: `${k} experts, softmax weights` },
  }),
});

const normTopK = (fallback) => (cfg) => cfg.norm_topk_prob ?? fallback;

/** Keyed by model_type, with a text config's "_text" taken off. Defaults are each configuration file's. */
const ROUTERS = {
  qwen4_moe: softmaxTopK("qwen4_moe/modeling_qwen4_moe.py", "Qwen4MoeTextTopKRouter", normTopK(true)),
  qwen3_next: softmaxTopK("qwen3_next/modeling_qwen3_next.py", "Qwen3NextTopKRouter", normTopK(true)),
  qwen3_moe: softmaxTopK("qwen3_moe/modeling_qwen3_moe.py", "Qwen3MoeTopKRouter", normTopK(false)),
  qwen2_moe: softmaxTopK("qwen2_moe/modeling_qwen2_moe.py", "Qwen2MoeTopKRouter", normTopK(false)),
  // Qwen3VLMoeTextTopKRouter always rescales, whatever norm_topk_prob says.
  qwen3_vl_moe: softmaxTopK("qwen3_vl_moe/modeling_qwen3_vl_moe.py", "Qwen3VLMoeTextTopKRouter", () => true),
  gpt_oss: topKSoftmax("gpt_oss/modeling_gpt_oss.py", "GptOssTopKRouter"),
  granitemoe: topKSoftmax("granitemoe/modeling_granitemoe.py", "GraniteMoeTopKRouter"),
  deepseek_v3: {
    ref: `${TF}/deepseek_v3/modeling_deepseek_v3.py (DeepseekV3TopkRouter)`,
    rule: (cfg, E, k) => {
      const groups = cfg.n_group ?? 8;
      const keep = cfg.topk_group ?? 4;
      const scale = cfg.routed_scaling_factor ?? 2.5;
      const renorm = cfg.norm_topk_prob ?? true;
      return {
        text: `Sigmoid scores plus a bias choose ${keep} of ${groups} expert groups, then the top ${k} experts in them; their scores without the bias${renorm ? `, rescaled to sum to 1` : ""} and × ${scale}, are the weights.`,
        short: `σ + bias → ${keep} of ${groups} groups → top ${k}`,
        scores: `${E} sigmoid scores`,
        pick: { label: `top-k in ${keep} of ${groups} groups`, from: `${E} scores + bias`, to: `${k} experts, weights × ${scale}` },
      };
    },
  },
};

/** The router rule for a config, or null for a family whose code was not read. */
export function routerOf(cfg, experts, topK) {
  const family = ROUTERS[String(cfg.model_type ?? "").toLowerCase().replace(/_text$/, "")];
  return family ? { ...family.rule(cfg, experts, topK), ref: family.ref } : null;
}
