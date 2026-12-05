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
LONG_LIST = 8
LONG_DICT = 200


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


def tensor_shapes(repo: str) -> dict[str, list[int]]:
    meta = get_safetensors_metadata(repo)
    return {n: t.shape for fm in meta.files_metadata.values() for n, t in fm.tensors.items()}


def first_int(cfg: dict, keys: tuple[str, ...]) -> int | None:
    return next((cfg[k] for k in keys if isinstance(cfg.get(k), int)), None)


def part_of(name: str) -> str:
    return next((part for part, rx in SIDE_PARTS if rx.search(name)), "core")


def param_breakdown(shapes: dict[str, list[int]], cfg: dict) -> tuple[dict[str, int], int]:
    """(params theo phần, active/token của core). Active = core - routed + routed * top_k / E."""
    # ponytail: đếm theo shape, sai với weight packed int4/fp4; dùng repo bf16 gốc.
    parts, routed = Counter(), 0
    for name, shape in shapes.items():
        part = part_of(name)
        parts[part] += prod(shape)
        if part == "core" and ".experts." in name and "shared" not in name:
            routed += prod(shape)
    n_experts, top_k = first_int(cfg, EXPERT_COUNT_KEYS), first_int(cfg, EXPERT_TOPK_KEYS)
    core = parts["core"]
    active = core - routed + routed * top_k // n_experts if n_experts and top_k else core
    return dict(parts), active


def collapse(name: str) -> str:
    """layers.3.mlp.experts.7.w -> layers.N.mlp.experts.N.w; shard_12.weight -> shard_N.weight."""
    return re.sub(r"(?<=[._])\d+(?=\.)", "N", name)


def human(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def print_tensor_groups(shapes: dict[str, list[int]]) -> None:
    groups = defaultdict(Counter)
    for name, shape in shapes.items():
        groups[collapse(name)][tuple(shape)] += 1
    for pattern in sorted(groups):
        dims = "  ".join(f"{list(s)}×{c}" for s, c in groups[pattern].items())
        size = sum(prod(s) * c for s, c in groups[pattern].items())
        print(f"  {pattern:64s} {dims}  = {human(size)}")


def main(repo: str) -> None:
    try:
        repo, files = resolve_repo(repo)
        cfg = load_json(repo, "config.json")
        shapes = tensor_shapes(repo)
    except GatedRepoError:
        sys.exit(f"{repo} gated: mở trang model trên HF bấm accept, rồi chạy `hf auth login`.")
    text_cfg = cfg.get("text_config") or cfg

    print(f"== {repo}  architectures={cfg.get('architectures')}\n-- config")
    for key, value in text_cfg.items():
        print(f"  {key}: {summarize(value)}")

    print("-- tensors (N = index layer/expert/shard)")
    print_tensor_groups(shapes)

    parts, active = param_breakdown(shapes, text_cfg)
    detail = " + ".join(f"{p} {human(n)}" for p, n in sorted(parts.items(), key=lambda kv: -kv[1]))
    print(f"-- params: total {human(sum(parts.values()))} = {detail}")
    print(f"-- active/token (chỉ core): {human(active)}  vendor thường cộng thêm embed_tokens+lm_head")

    code = sorted(f for f in files if f.startswith("modeling_"))
    model_type = cfg.get("model_type")
    print(f"-- forward(): {code or f'transformers/models/{model_type}/modeling_{model_type}.py'}")


def self_check() -> None:
    shapes = {
        "model.embed_tokens.weight": [10, 4],
        "model.layers.0.mlp.experts.0.w": [2, 4],
        "model.layers.0.mlp.experts.1.w": [2, 4],
        "model.layers.0.mlp.shared_expert.w": [2, 4],
        "mtp.layers.0.mlp.experts.0.w": [1, 4],
        "model.visual.blocks.0.w": [1, 4],
    }
    parts = {"embedding": 40, "core": 24, "mtp": 4, "vision": 4}
    assert param_breakdown(shapes, {"num_experts": 2, "num_experts_per_tok": 1}) == (parts, 16)
    assert param_breakdown(shapes, {})[1] == 24
    assert collapse("layers.3.mlp.experts.17.w") == "layers.N.mlp.experts.N.w"
    assert collapse("ngram_embedding.shard_10.weight") == "ngram_embedding.shard_N.weight"
    assert collapse("blocks.0.conv1d.weight") == "blocks.N.conv1d.weight"
    print("self-check ok. Usage: python inspect_arch.py <repo_id>")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else self_check()
