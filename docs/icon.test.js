import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { archOf } from "../fixtures/models.js";
import { ICON_W, iconOf } from "./icon.js";
import { THEMES, tint, wash } from "./svg.js";

const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
const plain = archOf("Qwen__Qwen3-0.6B");
const labels = (svg) => [...svg.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1]);
const count = (svg, re) => (svg.match(re) ?? []).length;

describe("the block icon", () => {
  it("writes the attention kind and the feed-forward kind and nothing else", () => {
    assert.deepEqual(labels(iconOf(qwen4, 0, THEMES.day).svg), ["GDN", "MoE"]);
    assert.deepEqual(labels(iconOf(qwen4, 3, THEMES.day).svg), ["QSA", "MoE"]);
    assert.deepEqual(labels(iconOf(plain, 0, THEMES.day).svg), ["GQA", "FFN"]);
    assert.deepEqual(labels(iconOf(archOf("openai__gpt-oss-20b"), 0, THEMES.day).svg), ["SWA", "MoE"]);
    assert.deepEqual(labels(iconOf(archOf("deepseek-ai__DeepSeek-V3"), 3, THEMES.day).svg), ["MLA", "MoE"]);
    assert.deepEqual(labels(iconOf(archOf("microsoft__phi-2"), 0, THEMES.day).svg), ["MHA", "FFN"]);
  });

  it("fills the attention box in its kind's colour and the feed-forward box in the feed-forward colour", () => {
    for (const theme of ["day", "night"]) {
      const T = THEMES[theme];
      const { svg } = iconOf(qwen4, 0, T);
      assert.ok(svg.includes(`stroke="${tint(T.kind.linear_attention, 0.9)}"`), "the GDN box is outlined in the linear colour");
      assert.ok(svg.includes(`stroke="${tint(T.op.ffn, 0.9)}"`), "the MoE box is outlined in the feed-forward colour");
      assert.ok(svg.includes(`fill="${wash(T, T.kind.linear_attention, 0.22)}"`), "and washed in it");
    }
    assert.ok(iconOf(qwen4, 0, THEMES.day).svg.includes("rgba(42,127,85,0.22)"), "0.22 alpha on the day paper");
    assert.ok(iconOf(qwen4, 0, THEMES.night).svg.includes("rgba(92,192,143,0.374)"), "the night wash is stronger");
  });

  it("writes each label in ink, at 4.5:1 or more on its box, in both themes", () => {
    const hex = (c) => (c.length === 4 ? `#${[...c.slice(1)].map((d) => d + d).join("")}` : c).slice(1).match(/../g).map((h) => parseInt(h, 16));
    const luminance = (rgb) => {
      const [r, g, b] = rgb.map((v) => v / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const contrast = (a, b) => { const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };
    for (const theme of ["day", "night"]) {
      const T = THEMES[theme];
      const alpha = Math.min(0.6, 0.22 * T.gain);
      for (const color of [...Object.values(T.kind), T.op.ffn]) {
        const box = hex(color).map((v, i) => Math.round(alpha * v + (1 - alpha) * hex(T.paper)[i]));
        assert.ok(contrast(hex(T.ink), box) >= 4.5, `${theme} ink on the wash of ${color}`);
      }
      assert.ok(iconOf(qwen4, 0, T).svg.includes(`fill="${T.ink}"`));
    }
  });

  it("draws the residual as parallel lines for hyper-connections and as one for the rest", () => {
    assert.equal(count(iconOf(qwen4, 3, THEMES.day).svg, /stroke-width="0\.9"/g), 4 + 0);
    assert.equal(count(iconOf(plain, 0, THEMES.day).svg, /stroke-width="0\.9"/g), 0);
  });

  it("adds the two post-norms of a sandwich norm", () => {
    const bare = { ...plain, mechanisms: [] };
    const sandwich = { ...bare, mechanisms: [{ id: "sandwich_norm", name: "Sandwich norm", short: "Sandwich", layers: null, facts: {} }] };
    const [a, b] = [bare, sandwich].map((arch) => iconOf(arch, 0, THEMES.day));
    assert.equal(count(b.svg, /rx="5"/g) - count(a.svg, /rx="5"/g), 4, "two more norm pills, each drawn as a fill and an outline");
    assert.ok(b.h > a.h + 28);
    assert.equal(b.w, ICON_W);
  });

  it("is narrow enough to read at a card's width and draws no sub-labels", () => {
    for (const arch of [qwen4, plain]) {
      const { w, h, svg } = iconOf(arch, 3, THEMES.night);
      assert.ok(w <= 160 && h / w < 1.7, `${w}×${h}`);
      assert.equal(count(svg, /<text /g), 2);
      assert.doesNotMatch(svg, /data-part|tabindex|undefined|NaN/);
    }
  });

  it("does not throw on a config-only model or a layer that does not exist", () => {
    const cfg = archOf("Qwen__Qwen4-35B-A3B", { configOnly: true });
    assert.deepEqual(labels(iconOf(cfg, 3, THEMES.day).svg), ["GQA", "MoE"]); // without tensors the sparse mechanism is not detected
    assert.doesNotThrow(() => iconOf(qwen4, 999, THEMES.day));
  });
});

describe("the icon of a layer that begins with a side input (Qwen4 layer 1)", () => {
  const T = THEMES.day;
  const plainIcon = iconOf(qwen4, 0, T);
  const holder = iconOf(qwen4, 1, T);
  it("adds a box in the embedding colour beside a third add, below the skip's tap, and no text", () => {
    assert.ok(holder.h > plainIcon.h + 20 && holder.h / holder.w < 1.7, `${holder.w}×${holder.h}`);
    assert.equal(count(holder.svg, /<circle /g), count(plainIcon.svg, /<circle /g) + 1);
    assert.ok(holder.svg.includes(`stroke="${tint(T.op.embed, 0.9)}"`));
    assert.ok(!plainIcon.svg.includes(`stroke="${tint(T.op.embed, 0.9)}"`));
    assert.deepEqual(labels(holder.svg), ["GDN", "MoE"]);
  });
  it("looks the same as its neighbours on every other layer", () => {
    assert.equal(iconOf(qwen4, 2, T).svg, plainIcon.svg);
    assert.notEqual(holder.svg, plainIcon.svg);
  });
  it("is drawn for a parallel layer too", () => {
    const phi = archOf("microsoft__phi-2");
    const withInput = { ...phi, mechanisms: [...phi.mechanisms, { id: "ngram_embedding", name: "N-gram embedding", short: "N-gram", layers: [0], facts: {} }] };
    assert.equal(iconOf(withInput, 0, T).h, iconOf(phi, 0, T).h + 28);
    assert.equal(count(iconOf(withInput, 0, T).svg, /<circle /g), 2);
  });
});

describe("the icon of a parallel layer", () => {
  const ys = (svg) => [...svg.matchAll(/<text [^>]*y="([\d.]+)"/g)].map((m) => Number(m[1]));
  const xs = (svg) => [...svg.matchAll(/<text x="([\d.]+)"/g)].map((m) => Number(m[1]));
  const norms = (svg) => (svg.match(/rgba\(100,106,130,0\.14\)/g) ?? []).length; // the day norm wash
  it("draws attention and the feed-forward block side by side over one norm, and one add (Phi-2)", () => {
    const { svg } = iconOf(archOf("microsoft__phi-2"), 0, THEMES.day);
    const [ya, yf] = ys(svg);
    const [xa, xf] = xs(svg);
    assert.equal(ya, yf);
    assert.ok(xa < ICON_W / 2 && xf > ICON_W / 2);
    assert.equal(norms(svg), 1);
    assert.equal(count(svg, /<circle /g), 1);
    assert.equal(count(iconOf(plain, 0, THEMES.day).svg, /<circle /g), 2);
  });
  it("draws a norm under each box when the checkpoint stores two (Pythia)", () => {
    assert.equal(norms(iconOf(archOf("EleutherAI__pythia-160m"), 0, THEMES.day).svg), 2);
  });
});
