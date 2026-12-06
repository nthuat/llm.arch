"""Đọc kiến trúc model trên Hugging Face mà không tải weight.

Usage: python inspect_arch.py <repo_id>   (không arg = chạy self-check)
Nguồn: config.json + header safetensors (HTTP range request, vài KB mỗi file).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download
from huggingface_hub.errors import GatedRepoError

EXPERT_COUNT_KEYS = ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts")
EXPERT_TOPK_KEYS = ("num_experts_per_tok", "experts_top_k", "num_experts_per_token", "moe_topk", "moe_k")
# Phần không nằm trên đường compute chính mỗi token. Match đầu tiên thắng.
SIDE_PARTS = (
    ("mtp", re.compile(r"(^|\.)mtp")),
    ("vision", re.compile(r"(^|\.)(visual|vision_tower|vision_model)\.")),
    ("embedding", re.compile(r"embed|lm_head")),
)
# Layer decoder của model chính, theo các prefix mà get_spec_layer_idx_from_weight_name của vLLM nhận.
MAIN_LAYER = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.")
LONG_LIST = 8
LONG_DICT = 200
DTYPE_BITS = {
    **dict.fromkeys(("BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0"), 8),
    **dict.fromkeys(("I16", "U16", "F16", "BF16"), 16),
    **dict.fromkeys(("I32", "U32", "F32"), 32),
    **dict.fromkeys(("I64", "U64", "F64"), 64),
}
# Tensor phụ của quantization (zero point, scale, index), không phải parameter.
QUANT_META = re.compile(
    r"(^|[._])(qzeros|scales|g_idx|zero_point|weight_scale|weight_scale_inv|weight_scale_2|input_scale"
    r"|weight_shape|absmax|nested_absmax|quant_map|nested_quant_map|SCB)$|\.quant_state\."
)
OUTPUT_HEAD = re.compile(r"(^|\.)lm_head\.(weight|bias)")
# Expert được route: experts.N.* hoặc stack experts.* gộp, và stack một-tensor-mỗi-layer của Granite. Shared expert không tính.
ROUTED = re.compile(r"\.experts\.|(^|\.)block_sparse_moe\.(input|output)_linear\.")
Tensors = dict[str, tuple[str, list[int]]]
Quant = tuple[str, int]


def load_json(repo: str, name: str) -> dict:
    return json.loads(Path(hf_hub_download(repo, name)).read_text())


def resolve_repo(repo: str) -> tuple[str, set[str]]:
    """Trả (repo có config.json, danh sách file). Repo chỉ có LoRA adapter thì nhảy sang base."""
    files = {s.rfilename for s in HfApi().model_info(repo).siblings}
    if "config.json" in files:
        return repo, files
    if "adapter_config.json" in files:
        adapter = load_json(repo, "adapter_config.json")
        base = adapter["base_model_name_or_path"]
        print(f"{repo} = LoRA adapter r={adapter.get('r')} targets={adapter.get('target_modules')}")
        print(f"  -> kiến trúc nằm ở base: {base}\n")
        return resolve_repo(base)
    sys.exit(f"{repo}: không có config.json lẫn adapter_config.json")


def summarize(value: object) -> object:
    if isinstance(value, list) and len(value) > LONG_LIST:
        return f"len={len(value)} {dict(Counter(map(str, value)))} first4={value[:4]}"
    if isinstance(value, dict):
        text = json.dumps(value)
        return text if len(text) < LONG_DICT else text[:LONG_DICT] + "…"
    return value


def tensor_shapes(repo: str) -> Tensors:
    """name -> (dtype, shape)."""
    meta = get_safetensors_metadata(repo)
    return {n: (t.dtype, t.shape) for fm in meta.files_metadata.values() for n, t in fm.tensors.items()}


def quant_of(cfg: dict) -> Quant | None:
    """(quant_method, bits) từ config gốc; None khi model không quantize."""
    q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    if not q:
        return None
    method = str(q.get("quant_method") or "unknown")
    group_bits = [(g.get("weights") or {}).get("num_bits") for g in (q.get("config_groups") or {}).values()]
    fallback = 8 if q.get("load_in_8bit") or "fp8" in method.lower() else 4  # MXFP4, NVFP4, bitsandbytes 4-bit
    return method, q.get("bits") or next((b for b in group_bits if type(b) is int), None) or fallback


def param_count(name: str, dtype: str, shape: list[int], quant: Quant | None) -> int:
    """Số parameter thật: int packed thì bung ra theo bits, metadata quantization = 0."""
    n = prod(shape)
    if quant is None:
        return n
    if QUANT_META.search(name):
        return 0
    bits = DTYPE_BITS.get(dtype, 16)
    return n * bits // quant[1] if dtype.startswith(("I", "U")) and bits > quant[1] else n


def param_counts(tensors: Tensors, cfg: dict, quant: Quant | None) -> dict[str, int]:
    """name -> params tính vào tổng. tie_word_embeddings: true mà vẫn lưu lm_head thì head = 0."""
    embedding = [name for name in tensors if part_of(name, cfg) == "embedding"]
    heads = {name for name in embedding if OUTPUT_HEAD.search(name)}
    tied = cfg.get("tie_word_embeddings") is True and any(name not in heads for name in embedding)
    return {
        name: 0 if tied and name in heads else param_count(name, dtype, shape, quant)
        for name, (dtype, shape) in tensors.items()
    }


def first_int(cfg: dict, keys: tuple[str, ...]) -> int | None:
    return next((cfg[k] for k in keys if isinstance(cfg.get(k), int)), None)


def part_of(name: str, cfg: dict) -> str:
    """DeepSeek-V3, GLM-4.5 lưu num_nextn_predict_layers module MTP ngay sau các layer chính, kèm bản embedding và head riêng."""
    first, count = cfg.get("num_hidden_layers") or 0, cfg.get("num_nextn_predict_layers") or 0
    layer = MAIN_LAYER.match(name)
    if layer and first <= int(layer[1]) < first + count:
        return "mtp"
    return next((part for part, rx in SIDE_PARTS if rx.search(name)), "core")


def param_breakdown(tensors: Tensors, cfg: dict, quant: Quant | None) -> tuple[dict[str, int], int]:
    """(params khác 0 theo phần, active/token của core). Active = core - routed + routed * top_k / E."""
    parts, routed = Counter(), 0
    for name, n in param_counts(tensors, cfg, quant).items():
        part = part_of(name, cfg)
        parts[part] += n
        if part == "core" and ROUTED.search(name) and "shared" not in name:
            routed += n
    n_experts, top_k = first_int(cfg, EXPERT_COUNT_KEYS), first_int(cfg, EXPERT_TOPK_KEYS)
    core = parts["core"]
    active = core - routed + routed * top_k // n_experts if n_experts and top_k else core
    return {part: n for part, n in parts.items() if n}, active


def collapse(name: str) -> str:
    """layers.3.mlp.experts.7.w -> layers.N.mlp.experts.N.w; shard_12.weight -> shard_N.weight."""
    return re.sub(r"(?<=[._])\d+(?=\.)", "N", name)


def human(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def print_tensor_groups(tensors: Tensors, cfg: dict, quant: Quant | None) -> None:
    counts = param_counts(tensors, cfg, quant)
    groups, sizes = defaultdict(Counter), Counter()
    for name, (dtype, shape) in tensors.items():
        pattern = collapse(name)
        groups[pattern][dtype, tuple(shape)] += 1
        sizes[pattern] += counts[name]
    for pattern in sorted(groups):
        dims = "  ".join(f"{dtype}{list(s)}×{c}" for (dtype, s), c in groups[pattern].items())
        print(f"  {pattern:64s} {dims}  = {human(sizes[pattern])}")


def main(repo: str) -> None:
    try:
        repo, files = resolve_repo(repo)
        cfg = load_json(repo, "config.json")
        tensors = tensor_shapes(repo)
    except GatedRepoError:
        sys.exit(f"{repo} gated: mở trang model trên HF bấm accept, rồi chạy `hf auth login`.")
    text_cfg = cfg.get("text_config") or cfg
    quant = quant_of(cfg)

    print(f"== {repo}  architectures={cfg.get('architectures')}\n-- config")
    for key, value in text_cfg.items():
        print(f"  {key}: {summarize(value)}")

    print("-- tensors (N = index layer/expert/shard)")
    print_tensor_groups(tensors, text_cfg, quant)

    parts, active = param_breakdown(tensors, text_cfg, quant)
    detail = " + ".join(f"{p} {human(n)}" for p, n in sorted(parts.items(), key=lambda kv: -kv[1]))
    unpacked = f"  ({quant[0]} {quant[1]}-bit, đếm sau khi bung weight packed)" if quant else ""
    print(f"-- params: total {human(sum(parts.values()))} = {detail}{unpacked}")
    print(f"-- active/token (chỉ core): {human(active)}  vendor thường cộng thêm embed_tokens+lm_head")

    code = sorted(f for f in files if f.startswith("modeling_"))
    model_type = cfg.get("model_type")
    print(f"-- forward(): {code or f'transformers/models/{model_type}/modeling_{model_type}.py'}")


def self_check() -> None:
    tensors = {
        "model.embed_tokens.weight": ("BF16", [10, 4]),
        "model.layers.0.mlp.experts.0.w": ("BF16", [2, 4]),
        "model.layers.0.mlp.experts.1.w": ("BF16", [2, 4]),
        "model.layers.0.mlp.shared_expert.w": ("BF16", [2, 4]),
        "mtp.layers.0.mlp.experts.0.w": ("BF16", [1, 4]),
        "model.visual.blocks.0.w": ("BF16", [1, 4]),
    }
    parts = {"embedding": 40, "core": 24, "mtp": 4, "vision": 4}
    assert param_breakdown(tensors, {"num_experts": 2, "num_experts_per_tok": 1}, None) == (parts, 16)
    assert param_breakdown(tensors, {}, None)[1] == 24
    bnb8 = {"quant_method": "bitsandbytes", "load_in_8bit": True}
    assert quant_of({"text_config": {"quantization_config": bnb8}}) == ("bitsandbytes", 8)
    assert quant_of({"quantization_config": {"quant_method": "fp8"}}) == ("fp8", 8)
    assert collapse("layers.3.mlp.experts.17.w") == "layers.N.mlp.experts.N.w"
    assert collapse("ngram_embedding.shard_10.weight") == "ngram_embedding.shard_N.weight"
    assert collapse("blocks.0.conv1d.weight") == "blocks.N.conv1d.weight"
    print("self-check ok. Usage: python inspect_arch.py <repo_id>")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else self_check()
