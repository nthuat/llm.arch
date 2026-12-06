import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MODEL_IDS, archOf } from "../fixtures/models.js";
import { designsOf } from "./designs.js";
import { W, columnParts, figureOf, renderSvg, thumbnailSvg } from "./diagram.js";
import { ICON_W } from "./icon.js";
import { STEP_AT } from "./stack.js";
import { FONT, THEMES } from "./svg.js";

const overlap = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
const inside = (r, w, h) => r.x >= 0 && r.y >= 0 && r.x + r.w <= w && r.y + r.h <= h;

/** Every element opened is closed, in order: the string parses as XML. */
function wellFormed(svg) {
  const open = [];
  for (const [, close, name, rest] of svg.matchAll(/<(\/?)([a-zA-Z][\w-]*)([^>]*)>/g)) {
    if (close) assert.equal(open.pop(), name, `unbalanced </${name}>`);
    else if (!rest.endsWith("/")) open.push(name);
  }
  assert.deepEqual(open, []);
}

describe("the figure", () => {
  for (const id of MODEL_IDS) {
    for (const configOnly of [false, true]) {
      it(`keeps the stack, the panels, the header and the legend apart and inside the canvas: ${id}${configOnly ? " (config only)" : ""}`, () => {
        const arch = configOnly ? archOf(id, { configOnly }) : archOf(id);
        for (const layer of designsOf(arch).map((d) => d.layers[0])) {
          const { w, h, svg, rects } = figureOf(arch, layer, THEMES.day);
          const label = `${id} layer ${layer}`;
          wellFormed(svg);
          assert.doesNotMatch(svg, /undefined|NaN|\[object|Infinity/, label);
          const parts = [["header", rects.header], ["stack", rects.stack], ["legend", rects.legend], ...rects.panels.map((p) => [p.id, p])];
          for (const [name, r] of parts) assert.ok(inside(r, w, h), `${label}: ${name} lies inside the canvas`);
          for (let i = 0; i < parts.length; i++) {
            for (let j = i + 1; j < parts.length; j++) assert.ok(!overlap(parts[i][1], parts[j][1]), `${label}: ${parts[i][0]} overlaps ${parts[j][0]}`);
          }
          for (const p of rects.panels) assert.ok(p.needs <= p.w - 44, `${label}: ${p.id} needs ${p.needs}`);
          assert.ok(rects.stack.x + rects.stack.w <= rects.panels[0].x - 60, `${label}: room for the connectors`);
          // Qwen4's attention panels (1,648 px at most) spell out the Gated DeltaNet norms, decay, gated output norm and conv state, and QSA's
          // M-RoPE sections and indexer cache.
          assert.ok(h <= (rects.panels.length > 3 ? 2300 : 1650), `${label}: height ${h}`);
        }
      });
    }
  }

  it("is the same figure in either theme apart from its inks", () => {
    const arch = archOf("Qwen__Qwen4-35B-A3B");
    const [day, night] = ["day", "night"].map((theme) => figureOf(arch, 3, THEMES[theme]));
    assert.deepEqual([day.w, day.h], [night.w, night.h]);
    assert.deepEqual(day.rects, night.rects);
  });

  it("fits a very long title on the canvas", () => {
    const arch = archOf("Qwen__Qwen3-0.6B");
    const long = renderSvg(arch, { title: "A very long name for a model ".repeat(8) });
    const size = Number(long.match(/font-size="([\d.]+)" font-weight="700"[^>]*>A very long/)[1]);
    assert.ok(size >= 18 && size < 30, `${size}`);
    assert.match(long, /…<\/text>/);
    assert.match(renderSvg(arch, { title: "Short" }), /font-size="30" font-weight="700"[^>]*>Short</);
  });

  it("is as wide as the step-through view, so the page shows both at one scale, and says what is drawn in its header and legend", () => {
    const svg = renderSvg(archOf("Qwen__Qwen4-35B-A3B"), { layer: 3 });
    assert.equal(W, 1180);
    assert.match(svg, /width="1180"/);
    for (const k of ["LAYERS", "HIDDEN", "QSA HEADS", "EXPERTS", "VOCAB", "CONTEXT", "WEIGHTS"]) assert.match(svg, new RegExp(`>${k}<`));
    assert.match(svg, /COLOUR = OPERATION|used by one token/);
  });

  it("names the kind its head counts hold for when the layers mix linear and softmax attention", () => {
    const cell = (id) => /<text[^>]*>([^<]*HEADS)<\/text>\s*<text[^>]*>([^<]*)<\/text>/.exec(renderSvg(archOf(id), { layer: 0 })).slice(1).join(" ");
    assert.equal(cell("Qwen__Qwen4-35B-A3B"), "QSA HEADS 16 q · 2 kv × 256", "the 30 Gated DeltaNet layers have 16 q/k and 32 v heads of 128");
    assert.equal(cell("Qwen__Qwen3-Next-80B-A3B-Instruct"), "GQA HEADS 16 q · 2 kv × 256");
    assert.equal(cell("Qwen__Qwen3-0.6B"), "HEADS 16 q · 8 kv × 128");
  });

  it("says its active count leaves out the LM head as well as the embeddings, in the figure and in step-through", () => {
    const flat = (svg) => [...svg.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1].replace(/<[^>]+>/g, "")).find((s) => /parameters/.test(s));
    assert.match(flat(renderSvg(archOf("Qwen__Qwen4-35B-A3B"), { layer: 3 })), /^56\.82B parameters · 2\.81B active per token, excl\. embeddings and LM head · /, "the 508.6M LM head is in the embedding bucket");
    assert.equal(flat(columnParts(archOf("Qwen__Qwen3-0.6B")).heading), "596.0M parameters · 440.5M active per token, excl. embeddings and LM head");
  });

  it("says in its header that the vision tower feeds the token path and the MTP head is off it", () => {
    const header = [...renderSvg(archOf("Qwen__Qwen4-35B-A3B"), { layer: 3 }).matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1].replace(/<[^>]+>/g, "")).find((s) => /parameters/.test(s));
    assert.match(header, / · vision tower 446\.6M embeds the image tokens · off the token path: MTP head 858\.6M$/);
  });

  it("sets no text smaller than the label size, in any model", () => {
    for (const id of MODEL_IDS) {
      const arch = archOf(id);
      for (const layer of designsOf(arch).map((d) => d.layers[0])) {
        for (const theme of ["day", "night"]) {
          const sizes = [...renderSvg(arch, { layer, theme, part: "attn" }).matchAll(/font-size="([\d.]+)"/g)].map((m) => Number(m[1]));
          assert.ok(sizes.length > 30);
          assert.ok(Math.min(...sizes) >= FONT.label, `${id} layer ${layer}: the smallest text is ${Math.min(...sizes)}`);
        }
      }
    }
  });

  it("reads at the page's scale: the smallest label is at least 7.5 px and a sentence at least 9.5 px at 1440", () => {
    const scale = 886 / W; // the figure's width beside the layer ruler on a 1440 px page
    assert.ok(FONT.label * scale >= 7.5, `label ${FONT.label * scale}`);
    assert.ok(FONT.number * scale >= 9.5, `number in a sentence ${FONT.number * scale}`);
    assert.ok(FONT.sentence * scale >= 9.5, `sentence ${FONT.sentence * scale}`);
    const svg = renderSvg(archOf("Qwen__Qwen4-35B-A3B"), { layer: 3 });
    // Not assert.match: a failure would print the whole drawing.
    assert.ok(new RegExp(`font-size="${FONT.sentence}"[^>]*>Every <tspan[^>]*>8</tspan> query heads share`).test(svg), "the lead sentence is at the sentence size");
    assert.ok(new RegExp(`font-size="${FONT.sentence}"[^>]*>each token gets 8 experts`).test(svg), "the gloss is at the sentence size");
  });

  it("joins each panel to its part with a bracket and a hairline", () => {
    const svg = renderSvg(archOf("Qwen__Qwen4-35B-A3B"), { layer: 3 });
    assert.equal((svg.match(/<circle /g) ?? []).length >= 3, true);
    assert.equal((svg.match(/<path d="M\d+(\.\d)? \d+(\.\d)? H\d+/g) ?? []).length >= 6, true);
  });
});

describe("the step-through column", () => {
  const arch = archOf("Qwen__Qwen4-35B-A3B");
  it("returns the theme, a heading and the column drawn at the step view's offset", () => {
    const { theme, defs, heading, column } = columnParts(arch, { layer: 3, theme: "night" });
    assert.equal(theme, THEMES.night);
    assert.equal(defs, "");
    assert.match(heading, /Qwen4-35B-A3B/);
    assert.ok(column.startsWith(`<g transform="translate(${STEP_AT.x} ${STEP_AT.y})">`));
    assert.match(column, /data-part="attn"/);
    assert.doesNotMatch(column, /looks up one vector per token/);
  });
  it("defaults to the night skin and takes a title", () => {
    assert.equal(columnParts(arch).theme, THEMES.night);
    assert.match(columnParts(arch, { title: "My <title>" }).heading, /My &lt;title&gt;/);
  });
});

describe("the thumbnail", () => {
  for (const id of MODEL_IDS) {
    it(`is an icon of the block that stays readable at 72 px, with nothing clickable: ${id}`, () => {
      const arch = archOf(id);
      for (const layer of designsOf(arch).map((d) => d.layers[0])) {
        for (const theme of ["day", "night"]) {
          const svg = thumbnailSvg(arch, layer, theme);
          wellFormed(svg);
          assert.doesNotMatch(svg, /data-part|data-layer|tabindex|undefined|NaN/);
          const [, w, h] = svg.match(/width="([\d.]+)" height="([\d.]+)"/).map(Number);
          assert.equal(w, ICON_W);
          // A parallel layer has one row of boxes, so its icon is the short one.
          assert.ok(w >= 120 && w <= 160 && h > 90 && h < 260, `${id} layer ${layer} thumbnail ${w}×${h}`);
          // At the narrowest card (72 px wide) every label must still come out at 7 px or more.
          for (const [, size] of svg.matchAll(/font-size="([\d.]+)"/g)) assert.ok((Number(size) * 72) / w >= 7, `${id} layer ${layer}: label ${size}`);
        }
      }
    });
  }

  it("names the attention kind and the feed-forward kind of the layer on the two boxes", () => {
    const qwen4 = archOf("Qwen__Qwen4-35B-A3B");
    const words = (svg) => [...svg.matchAll(/<text[^>]*>(.*?)<\/text>/g)].map((m) => m[1]);
    assert.deepEqual(words(thumbnailSvg(qwen4, 0, "day")), ["GDN", "MoE"]);
    assert.deepEqual(words(thumbnailSvg(qwen4, 3, "day")), ["QSA", "MoE"]);
    assert.deepEqual(words(thumbnailSvg(archOf("Qwen__Qwen3-0.6B"), 0, "day")), ["GQA", "FFN"]);
  });
});
