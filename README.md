# llm.arch

See inside any Hugging Face model.

Interactive architecture diagrams for Hugging Face LLMs. Paste a model link and the page draws the model as a stack of decoder blocks, with zoom panels for attention, the MoE or FFN module and the residual path, from the repo's `config.json` and safetensors headers. No weights are downloaded.

Live: https://llm-arch-explorer.vercel.app/

Example: https://llm-arch-explorer.vercel.app/?model=Qwen/Qwen4-35B-A3B&layer=3&part=attn

![Qwen4-35B-A3B at layer 3: the layer ruler on the left, the two layer designs above the diagram, and the attention block explained on the right](assets/explore.png)

## What it shows

- **Trending models.** The start page shows the models trending on Hugging Face, one card per architecture. Click a card to draw it.
- **Weights to scale.** The zoom panels draw each weight matrix to its real shape, so GQA's thin key and value projections, MLA's low-rank bottleneck and the size of one expert show at a glance.
- **Blocks.** Click any block to see what it does in this model, the config keys behind it, and its tensors with shapes and parameter counts.
- **Mechanisms.** QK-Norm, Gated DeltaNet, MLA, sparse attention, partial RoPE, hyper-connections and more are detected from the config and tensor names, explained in a sentence, and drawn: the sparse-attention mask, the fixed-size DeltaNet state, the parallel residual streams, and Qwen4's n-gram embedding, a box fed by the token ids that adds to the streams where its layer starts.
- **Layers.** Pick any layer on the ruler and the diagram redraws for it, so a dense first layer or a full-attention layer among sliding-window ones shows as itself.
- **Parameters.** Totals split into core, embedding, MTP and vision, plus the parameters active per token for MoE models.
- **Step through.** Follow one token through a layer, block by block, with the tensor shapes, FLOPs, bytes read and KV cache of each step.
- **Export.** Download the diagram as SVG or PNG, or copy a link to the current view.
- **Themes.** Light by default, dark from the header button.

![Step through: one token in the attention block of Qwen4-35B-A3B's layer 3, scanning 4,096 cached keys, with the FLOPs and bytes read for that step](assets/step-through.png)

## How it works

The browser calls these Hugging Face endpoints, all of which allow cross-origin requests:

1. `/api/models/{repo}` for the file list. A repo with only `adapter_config.json` is followed to its base model.
2. `/{repo}/resolve/main/config.json`. Multimodal configs are unwrapped to `text_config`.
3. A `Range` request for the first 256 KB of each safetensors shard. A safetensors file starts with an 8-byte little-endian header length followed by a JSON table of tensor names, dtypes and shapes, which is all the diagram needs.
4. On the start page only, `/api/models?sort=trendingScore` for the trending list, cached for an hour. The cards read each model's `config.json` and no safetensors headers. `docs/trending.js` filters the list and builds the cards.

`docs/hf.js` is the only module that talks to the network and validates what comes back. `docs/arch.js` turns config and tensors into an architecture model, with `docs/mechanisms.js` detecting each mechanism. `docs/looks.js` is the one registry of how a mechanism shows in the figure. `docs/stack.js` draws the column of blocks on the left and `docs/panels.js` the zoom panels on the right (with `docs/weights.js` reading weight shapes and `docs/insets.js` drawing the mask, state, stream and n-gram hashing pictures), and `docs/diagram.js` places them on one canvas as SVG. `docs/icon.js` draws a design's block as the small icon on the design cards, the hover preview and the gallery. All of these are pure functions that take the theme from `docs/svg.js` as an argument. `docs/scene.js` maps a step to what the diagram lights up, and `docs/stage.js` draws that step-through picture for the page. The downloads always use the static diagram from `docs/diagram.js`.

## Run locally

```bash
python3 -m http.server 8000 --directory docs
# open http://localhost:8000/?model=Qwen/Qwen3-8B
```

Tests (Node 22, no dependencies):

```bash
cd docs && npm test
```

`fixtures/arch-cases.json` holds config and tensor cases that the JS tests and the Python self-check both run, so the two readers stay in agreement. Run the Python self-check with `python3 arch_svg.py` (needs `huggingface_hub`).

## Command-line tools

Two Python scripts do the same reading from a terminal. They need `huggingface_hub`.

```bash
python3 inspect_arch.py poolside/Laguna-S-2.1     # config, grouped tensors, parameter breakdown
python3 arch_svg.py poolside/Laguna-S-2.1 --title "Laguna S 2.1 (118B-A8B)"   # static SVG diagram, in the page's earlier style
```

`arch_svg.py` reads whether the feed-forward block is gated from the weight shapes, and assumes it is gated when given a local `config.json`. It draws every layer as sequential with RMSNorm labels, so a parallel block (Phi-2, Pythia) and LayerNorm models are drawn the way the page drew them before.

## Limits

- Step-through reads weight bytes from each tensor's stored dtype, so an FP8 or 4-bit checkpoint reads fewer bytes than bf16. Packed 4- and 8-bit formats (AWQ, GPTQ, compressed-tensors, bitsandbytes, MXFP4) count unpacked parameters, and their scales and zero points count as bytes read but not as parameters. The KV cache is assumed bf16. Step-through models one token at batch size 1 and leaves out sparse-attention indexer keys and activation traffic.
- Gated models cannot be read yet, because the page has no access-token input.
- Only the `main` revision is read.
- The start page cards read `config.json` alone, so they can name a layer more generally than the full page does, for example "full attention" where the full page, reading the tensors too, says "QSA". A repo without safetensors headers is drawn from its config too, without the weight matrices, and its feed-forward block is assumed to be gated (SwiGLU-style).
- A mechanism the page does not detect, such as differential attention, shows up in the tensor tables but is not drawn.
- Decoder layers are found by `layers.N.` in the tensor names. A checkpoint that names them `transformer.h.N.`, such as Falcon, has its layer tensors listed under "Other tensors", and its layers are drawn from the config alone. GPT-J's config gives its sizes as `n_embd` and `n_layer`, which the page does not read, so GPT-J is refused.

## License

Apache License 2.0. See [LICENSE](LICENSE).
