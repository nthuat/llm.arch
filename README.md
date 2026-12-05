# llm.arch

See inside any Hugging Face model.

Interactive architecture diagrams for Hugging Face LLMs, in the style of Sebastian Raschka's model comparisons. Paste a model link and the page draws the transformer block, the MoE or FFN module, and the layer pattern from the repo's `config.json` and safetensors headers. No weights are downloaded.

Live: https://llm-arch-explorer.vercel.app/

Example: https://llm-arch-explorer.vercel.app/?model=Qwen/Qwen4-35B-A3B&layer=3&part=attn

![Qwen4-35B-A3B at layer 3: the layer ruler on the left, the two layer designs above the diagram, and the attention block explained on the right](assets/explore.png)

## What it shows

- The start page lists the models trending on Hugging Face, one card per architecture. Each card shows the model's decoder block, its size and experts, its layer designs, and one coloured bar per layer. Gated models, fine-tunes and quantized copies of other repos' models are left out. Click a card to draw the model.
- Click a block (attention, feed forward, norms, embedding, LM head) to read what it does for this model, the config keys behind it, and the real tensors with their shapes and parameter counts.
- The overview lists the mechanisms the config and tensor names reveal, such as QK-Norm, Gated DeltaNet, sparse-attention indexers, hyper-connections, n-gram embeddings, output gates, sandwich norms, attention sinks, MLA and partial RoPE, each with the model's real numbers, the layers it sits on, and a short explanation tied to the modeling code it was read from (`docs/mechanisms.js`).
- Each detected mechanism also changes the diagram, the way Raschka's gallery figures do. Gated residuals relabel the norms and adds with the step names their modeling code uses (input mix and inject for Qwen4, h_pre and h_post for mHC), with the branch count along the residual path. QK-Norm and partial RoPE get side boxes beside attention. Gated DeltaNet, Kimi Delta Attention, sparse attention and MLA relabel the attention block and its head-count callout, and each gets an inset (the recurrent state update, the block mask drawn from the real block size and budget, the latent KV path with its cache size). N-gram embeddings, output gates, attention sinks and sandwich norms add a callout or extra rows. Picking a layer redraws only what applies to that layer. The effects table is `docs/effects.js` and the inset drawings are `docs/insets.js`.
- Pick any layer on the ruler beside the diagram. Layer 0 sits at the bottom, as in the diagram, and each bar is coloured by its attention type. The diagram follows the layer you pick, so a dense first layer or a full-attention layer between sliding-window layers shows as itself. Cards above the diagram group the layers that draw the same block, such as 30 Gated DeltaNet layers and 10 sparse-attention layers, and say what sets each group apart. Hovering a bar previews that layer and lists what changes from the layer on screen.
- Parameter totals split into core, embedding, MTP and vision, plus the core parameters active per token for MoE models.
- Switch to Step through to follow one token through the selected layer, block by block. The diagram follows each step: the model column lights the path the token has taken, and a stage beside it zooms into the current block and draws the operation of that step, such as the three projections, the RoPE rotation, the append to the KV cache, the scan over the cache, or the router picking experts. The step card shows the real tensor shapes, the FLOPs, the bytes of weights and KV cache read, and the KV bytes written. A token position input prices the attention scan, and a totals card sums FLOPs, memory traffic and KV cache for the whole model. Linear attention and MLA numbers are marked as estimates.
- Download the diagram as SVG or PNG, or copy a link that reopens the same model, layer and block. The downloads are always drawn on white paper.
- The page opens in a light theme. The button beside the GitHub link switches to dark and remembers the choice.

![Step through: one token in the attention block of Qwen4-35B-A3B's layer 3, scanning 4,096 cached keys, with the FLOPs and bytes read for that step](assets/step-through.png)

| The start page | The dark theme |
| --- | --- |
| ![The start page with eight models trending on Hugging Face](assets/start-page.png) | ![DeepSeek-V3 in the dark theme, with multi-head latent attention explained](assets/dark-theme.png) |

## How it works

The browser calls these Hugging Face endpoints, all of which allow cross-origin requests:

1. `/api/models/{repo}` for the file list. A repo with only `adapter_config.json` is followed to its base model.
2. `/{repo}/resolve/main/config.json`. Multimodal configs are unwrapped to `text_config`.
3. A `Range` request for the first 256 KB of each safetensors shard. A safetensors file starts with an 8-byte little-endian header length followed by a JSON table of tensor names, dtypes and shapes, which is all the diagram needs.
4. On the start page only, `/api/models?sort=trendingScore` for the trending list, cached for an hour. The cards read each model's `config.json` and no safetensors headers. `docs/trending.js` filters the list and builds the cards.

`docs/hf.js` is the only module that talks to the network and validates what comes back. `docs/arch.js` turns config and tensors into an architecture model, `docs/layout.js` turns it into a description of the diagram (with `docs/effects.js` applying each mechanism), and `docs/diagram.js` renders that to SVG. Both are pure functions. `docs/scene.js` maps a step to what the diagram lights up, and `docs/stage.js` draws that step-through picture for the page. The downloads always use the static diagram from `docs/diagram.js`.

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
python3 arch_svg.py poolside/Laguna-S-2.1 --title "Laguna S 2.1 (118B-A8B)"   # static SVG diagram
```

## Limits

- Step-through reads weight bytes from each tensor's stored dtype, so an FP8 or 4-bit checkpoint reads fewer bytes than bf16. Packed 4- and 8-bit formats (AWQ, GPTQ, compressed-tensors, bitsandbytes, MXFP4) count unpacked parameters, and their scales and zero points count as bytes read but not as parameters. The KV cache is assumed bf16. Step-through models one token at batch size 1 and leaves out sparse-attention indexer keys and activation traffic.
- Gated models cannot be read yet, because the page has no access-token input.
- Only the `main` revision is read.
- The start page cards read `config.json` alone, so they can name a layer more generally than the full page does, for example "Linear attention" where the full page, reading the tensors too, says "Gated DeltaNet".
- The diagram draws a standard pre-norm decoder block. Hyper-connections, n-gram embeddings, differential attention and sparse-attention indexers show up in the tensor tables but are not drawn.
- A feed-forward block is drawn as gated (SwiGLU-style) even for models with a plain GELU MLP.

## License

Apache License 2.0. See [LICENSE](LICENSE).
