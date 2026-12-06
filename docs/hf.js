// Boundary: everything that talks to huggingface.co. Validates what comes back, so arch.js can trust it.

const HF = "https://huggingface.co";
const HEADER_CHUNK = 262144;
const MAX_HEADER = 100 * 1024 * 1024;
const SHARD_CONCURRENCY = 8;
const MAX_ADAPTER_HOPS = 2;
const REPO_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9._-]+$/;
const REQUIRED_KEYS = ["hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size"];

/** kind: invalid_input | not_found | gated | no_config | unsupported | bad_data | network */
export class HfError extends Error {
  constructor(kind, message, options) {
    super(message, options);
    this.name = "HfError";
    this.kind = kind;
  }
}

export function parseRepoInput(input) {
  const text = typeof input === "string" ? input.trim() : "";
  if (!text) throw new HfError("invalid_input", "Paste a Hugging Face model link or org/name.");
  const url = text.match(/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/(.+)$/i);
  if (!url && /^https?:\/\//i.test(text)) {
    throw new HfError("invalid_input", "Only huggingface.co or hf.co links are supported.");
  }
  const parts = (url ? url[1].split(/[?#]/)[0] : text).split("/").filter(Boolean);
  const repo = parts.slice(0, 2).join("/");
  if (!REPO_RE.test(repo) || (!url && parts.length !== 2) || ["datasets", "spaces"].includes(parts[0])) {
    throw new HfError("invalid_input", `"${text}" is not a model: use a link like https://huggingface.co/org/name, or org/name.`);
  }
  return repo;
}

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

/** `gatedRepo`: a failed request there is most likely a CORS-less 401, so report it as gated. */
async function hfFetch(url, init, gatedRepo = null) {
  try {
    return await fetch(url, init);
  } catch (cause) {
    if (gatedRepo) throw gatedError(gatedRepo);
    throw new HfError("network", "Could not reach huggingface.co. Check your connection or any content blocker, then retry.", { cause });
  }
}

const gatedError = (repo) =>
  new HfError("gated", `${repo} is gated. Open https://huggingface.co/${repo} while signed in and accept its terms. Access tokens are not supported here yet, so gated repos cannot be read.`);

function statusError(res, repo, what, gated) {
  if (res.status === 404) return new HfError("not_found", `${what} was not found in ${repo}.`);
  if (gated && (res.status === 401 || res.status === 403)) return gatedError(repo);
  if (res.status === 401 || res.status === 403) return new HfError("not_found", `${repo} was not found. Check the spelling; private repos cannot be read.`);
  return new HfError("network", `Hugging Face answered ${res.status} for ${what} in ${repo}.`);
}

async function getJson(url, repo, what, gated = false) {
  const res = await hfFetch(url, { headers: { Accept: "application/json" } }, gated ? repo : null);
  if (!res.ok) throw statusError(res, repo, what, gated);
  try {
    return await res.json();
  } catch (cause) {
    throw new HfError("bad_data", `${what} in ${repo} is not valid JSON.`, { cause });
  }
}

const resolveUrl = (repo, file) => `${HF}/${repo}/resolve/main/${file.split("/").map(encodeURIComponent).join("/")}`;

async function getRepoJson(repo, file, gated) {
  const data = await getJson(resolveUrl(repo, file), repo, file, gated);
  if (!isObject(data)) throw new HfError("bad_data", `${file} in ${repo} is not a JSON object.`);
  return data;
}

async function getInfo(repo) {
  const info = await getJson(`${HF}/api/models/${repo}`, repo, "the model page");
  if (!isObject(info)) throw new HfError("bad_data", `Unexpected model info for ${repo}.`);
  if (!Array.isArray(info.siblings)) {
    throw info.gated ? gatedError(repo) : new HfError("bad_data", `${repo} did not list its files.`);
  }
  const files = new Set(info.siblings.map((s) => s?.rfilename).filter((f) => typeof f === "string"));
  return { files, gated: Boolean(info.gated) };
}

/** The config.json of `repo` and the text config inside it, checked to be a decoder-only transformer's. */
async function readConfig(repo, gated) {
  const rawConfig = await getRepoJson(repo, "config.json", gated);
  const config = isObject(rawConfig.text_config) ? rawConfig.text_config : rawConfig;
  validateConfig(repo, config);
  return { rawConfig, config };
}

function validateConfig(repo, config) {
  const missing = REQUIRED_KEYS.filter((k) => !Number.isInteger(config[k]) || config[k] <= 0);
  if (missing.length) {
    throw new HfError("unsupported", `${repo} does not look like a decoder-only transformer: config.json lacks ${missing.join(", ")}.`);
  }
}

// ---------- safetensors ----------

async function readRange(url, repo, range, gated) {
  const res = await hfFetch(url, { headers: { Range: `bytes=${range}` } }, gated ? repo : null);
  if (!res.ok) throw statusError(res, repo, "a safetensors shard", gated);
  if (res.status !== 206) {
    await res.body?.cancel();
    throw new HfError("bad_data", "Hugging Face ignored a partial-download request, so the header was not read.");
  }
  return new Uint8Array(await res.arrayBuffer());
}

function parseTensorTable(table, file) {
  const out = [];
  for (const [name, t] of Object.entries(table)) {
    if (name === "__metadata__") continue;
    const okShape = isObject(t) && Array.isArray(t.shape) && t.shape.every((d) => Number.isSafeInteger(d) && d >= 0);
    if (!okShape || typeof t.dtype !== "string") throw new HfError("bad_data", `Tensor ${name} in ${file} has a malformed header entry.`);
    out.push([name, { dtype: t.dtype, shape: t.shape }]);
  }
  return out;
}

async function readRemainder(url, repo, first, total, gated) {
  const rest = await readRange(url, repo, `${first.length}-${total - 1}`, gated);
  const bytes = new Uint8Array(first.length + rest.length);
  bytes.set(first);
  bytes.set(rest, first.length);
  return bytes;
}

async function readHeader(repo, file, gated) {
  const url = resolveUrl(repo, file);
  const first = await readRange(url, repo, `0-${HEADER_CHUNK - 1}`, gated);
  if (first.length < 8) throw new HfError("bad_data", `${file} is too short to be a safetensors file.`);
  const size = Number(new DataView(first.buffer, first.byteOffset, 8).getBigUint64(0, true));
  if (size > MAX_HEADER) throw new HfError("bad_data", `${file} declares an implausible header size.`);
  const total = 8 + size;
  const bytes = total <= first.length ? first : await readRemainder(url, repo, first, total, gated);
  try {
    const table = JSON.parse(new TextDecoder().decode(bytes.subarray(8, total)));
    if (!isObject(table)) throw new Error("header is not an object");
    return parseTensorTable(table, file);
  } catch (cause) {
    if (cause instanceof HfError) throw cause;
    throw new HfError("bad_data", `${file} has an unreadable safetensors header.`, { cause });
  }
}

async function mapLimit(items, limit, fn) {
  const out = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i]);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return out;
}

async function shardFilesOf(repo, files, gated) {
  if (files.has("model.safetensors.index.json")) {
    const index = await getRepoJson(repo, "model.safetensors.index.json", gated);
    if (!isObject(index.weight_map)) throw new HfError("bad_data", `${repo}: model.safetensors.index.json has no weight_map.`);
    const shards = [...new Set(Object.values(index.weight_map))];
    if (!shards.every((s) => typeof s === "string" && s.endsWith(".safetensors"))) {
      throw new HfError("bad_data", `${repo}: weight_map names a file that is not a .safetensors shard.`);
    }
    return shards;
  }
  return files.has("model.safetensors") ? ["model.safetensors"] : [];
}

async function readTensors(repo, files, gated, adapter, onProgress) {
  const shards = await shardFilesOf(repo, files, gated);
  let done = 0;
  const report = () => onProgress({ phase: "headers", repo, adapter, done, total: shards.length });
  report();
  const tables = await mapLimit(shards, SHARD_CONCURRENCY, async (file) => {
    const table = await readHeader(repo, file, gated);
    done++;
    report();
    return table;
  });
  return new Map(tables.flat());
}

// ---------- entry ----------

async function loadModel(repo, baseOf, onProgress, hops) {
  const adapter = baseOf?.adapterRepo ?? null;
  onProgress({ phase: "lookup", repo, adapter });
  const { files, gated } = await getInfo(repo);
  if (!files.has("config.json")) {
    if (!files.has("adapter_config.json")) throw new HfError("no_config", `${repo} has no config.json, so there is no architecture to draw.`);
    return followAdapter(repo, baseOf, onProgress, hops);
  }
  onProgress({ phase: "config", repo, adapter });
  const { rawConfig, config } = await readConfig(repo, gated);
  const tensors = await readTensors(repo, files, gated, adapter, onProgress);
  return { repo, baseOf, config, rawConfig, tensors };
}

async function followAdapter(repo, baseOf, onProgress, hops) {
  const adapter = await getRepoJson(repo, "adapter_config.json", false);
  const base = adapter.base_model_name_or_path;
  if (baseOf || hops >= MAX_ADAPTER_HOPS || typeof base !== "string" || !REPO_RE.test(base)) {
    throw new HfError("no_config", `${repo} is a LoRA adapter whose base model is not a Hugging Face repo.`);
  }
  const rank = Number.isInteger(adapter.r) ? adapter.r : null;
  return loadModel(base, { adapterRepo: repo, rank }, onProgress, hops + 1);
}

/** `onProgress` gets a structured event per step and per shard header read; see Progress in loading.js. */
export function fetchModel(repo, onProgress = () => {}) {
  return loadModel(repo, null, onProgress, 0);
}

/** A model from its config.json alone: no file listing, no safetensors headers. Enough for buildArch to draw a card. */
export async function fetchConfigOnly(repo) {
  const { rawConfig, config } = await readConfig(repo, false);
  return { repo, baseOf: null, config, rawConfig, tensors: new Map() };
}

const TRENDING_URL = `${HF}/api/models?sort=trendingScore&direction=-1&limit=100&library=transformers`
  + ["gated", "safetensors", "trendingScore", "likes", "pipeline_tag", "tags"].map((f) => `&expand[]=${f}`).join("");

/** The top 100 transformers models by trending score, as the API lists them. */
export async function fetchTrending() {
  const list = await getJson(TRENDING_URL, "huggingface.co", "the trending list");
  if (!Array.isArray(list)) throw new HfError("bad_data", "The trending list is not an array.");
  return list;
}
