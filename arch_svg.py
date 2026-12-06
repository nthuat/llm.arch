"""Vẽ sơ đồ kiến trúc LLM (kiểu Raschka) từ config Hugging Face ra SVG.

Usage:
  python arch_svg.py <repo_id | path/config.json> [-o out.svg] [--title "Laguna S 2.1 (118B-A8B)"]
  python arch_svg.py                      # self-check offline
Số liệu tự điền. Phần lạ (mHC, n-gram, attention custom) mở SVG trong Figma/Inkscape vẽ thêm.
"""
import argparse
import json
import re
import sys
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from math import gcd, prod
from pathlib import Path
from xml.etree import ElementTree

from huggingface_hub.errors import GatedRepoError

from inspect_arch import (
    EXPERT_COUNT_KEYS,
    EXPERT_TOPK_KEYS,
    QUANT_META,
    Quant,
    Tensors,
    first_int,
    human,
    load_json,
    param_breakdown,
    quant_of,
    resolve_repo,
    tensor_shapes,
)

PALETTE = (
    ("#1b5e20", "#a5d6a7"),
    ("#0d47a1", "#90caf9"),
    ("#4a148c", "#ce93d8"),
    ("#006064", "#80deea"),
    ("#bf360c", "#ffcc80"),
)
SANS = "Helvetica, Arial, sans-serif"
MONO = "Menlo, Consolas, monospace"
INK = "#111"
W, H = 1180, 920
CX = 270  # tâm cột model
RES_X = CX + 90  # đường residual
PANEL_X = 650
MAX_ROWS = 8
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "arch-cases.json"
# Tâm (trục y) từng khối, từ trên xuống.
Y = {
    "out": 95, "linear": 150, "final": 200, "block_top": 240, "add2": 275, "ffn": 345,
    "norm2": 410, "add1": 470, "attn": 545, "norm1": 630, "res1": 670, "block_bot": 700,
    "embed": 740, "outer_bot": 780, "tok": 830, "sample": 885,
}
ATTN_LONG = {
    "GQA": "Grouped-query\nattention",
    "MHA": "Multi-head\nattention",
    "MQA": "Multi-query\nattention",
    "MLA": "Multi-head latent\nattention",
}
# Tensor của FFN trong layer 0, như PARTS.ffn bên docs/arch.js; hyper-connection không tính.
FFN_TENSOR = re.compile(r"(^|\.)layers\.0\..*(mlp|moe|ffn|feed_forward|expert|router|gate_proj|up_proj|down_proj)")
HYPER = re.compile(r"hyper_connection|(^|\.)hc_|mhc")
ATTN_TYPE = {
    "sliding_attention": "Sliding window",
    "linear_attention": "Linear attention",
    "chunked_attention": "Chunked attention",
}


@dataclass(frozen=True)
class Moe:
    experts: int
    top_k: int
    shared: int
    expert_dim: int | None


@dataclass(frozen=True)
class Arch:
    title: str
    total: str | None
    active: str | None
    vocab: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int  # MLA: q/k head dim = nope + rope
    v_head_dim: int
    kv_latent: int | None  # MLA kv_lora_rank
    context: int | None
    ffn_dim: int | None
    act: str
    attn: str
    pos: str
    layer_types: tuple[str, ...]
    sliding_window: int | None
    moe: Moe | None
    dense_first: int
    loops: int
    gated: bool  # FFN có gate (SwiGLU-style); False = MLP thường, một linear lên một linear xuống


# ---------- config -> Arch ----------


def layer_types_of(cfg: dict) -> tuple[str, ...]:
    """Đúng num_hidden_layers phần tử, cùng luật với layerTypesOf trong docs/arch.js."""
    n = cfg["num_hidden_layers"]
    if isinstance(cfg.get("layer_types"), list):
        padded = cfg["layer_types"][:n] + [None] * (n - len(cfg["layer_types"]))
        return tuple("full_attention" if t is None else str(t) for t in padded)
    if isinstance(cfg.get("gqa_layers"), list):  # Solar Open2: layer còn lại là linear attention
        full = set(cfg["gqa_layers"])
        return tuple("full_attention" if i in full else "linear_attention" for i in range(n))
    kda = (cfg.get("linear_attn_config") or {}).get("kda_layers")
    if isinstance(kda, list):  # Kimi-Linear: đánh số từ 1, layer còn lại là full attention
        linear = {layer - 1 for layer in kda}
        return tuple("linear_attention" if i in linear else "full_attention" for i in range(n))
    interval = cfg.get("full_attention_interval")
    if positive_int(interval):  # Qwen3-Next: mỗi layer thứ n là full, đếm từ 1, còn lại linear
        return tuple("full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n))
    is_full = global_layer_rule(cfg)
    return tuple("full_attention" if is_full(i) else "sliding_attention" for i in range(n))


# transformers áp sliding_window thế nào khi config không có layer_types. Các model này truyền nó cho attention của mọi layer:
SLIDING_EVERY_LAYER = {"mistral", "mixtral", "starcoder2", "phi3"}
# Các model này cho mỗi layer thứ period là full, period đọc từ sliding_window_pattern (Gemma 2 bỏ qua key này):
SLIDING_PERIOD = {"gemma2": 2, "gemma3_text": 6, "cohere2": 4}


def positive_int(v: object) -> bool:
    return type(v) is int and v > 0


def global_layer_rule(cfg: dict) -> Callable[[int], bool]:
    """Config ghi luật trộn sliding/global thay vì list layer_types."""
    every = cfg.get("global_attention_every_n_layers")
    if positive_int(every):  # Ergo: mỗi layer thứ n là global, đếm từ 1
        return lambda i: (i + 1) % every == 0
    p = cfg.get("sliding_window_period")
    interleaved = cfg.get("use_sliding_window") and cfg.get("sliding_window_pattern") == "interleave"
    if interleaved and positive_int(p):  # Motif: layer ở bội số của period là global
        return lambda i: i % p == 0
    # Window dài bằng context trở lên thì không trượt (Phi-3.5 ghi 262144 trên 131072 vị trí).
    window, context = cfg.get("sliding_window"), cfg.get("max_position_embeddings")
    if not (positive_int(window) and (type(context) is not int or window < context)):
        return lambda i: True
    kind = cfg.get("model_type")
    if kind in SLIDING_PERIOD:
        keyed = kind != "gemma2" and positive_int(cfg.get("sliding_window_pattern"))
        period = cfg["sliding_window_pattern"] if keyed else SLIDING_PERIOD[kind]
        return lambda i: (i + 1) % period == 0
    if kind in SLIDING_EVERY_LAYER:
        return lambda i: False
    return lambda i: True


def head_dims_of(cfg: dict, heads: int) -> tuple[int, int]:
    """(q/k head dim, v head dim). MLA bỏ qua head_dim: transformers mới ghi rope dim vào đó."""
    nope, rope = cfg.get("qk_nope_head_dim"), cfg.get("qk_rope_head_dim")
    if cfg.get("kv_lora_rank") and type(nope) is int and type(rope) is int:
        qk = nope + rope
    else:
        qk = cfg.get("head_dim") or cfg["hidden_size"] // heads
    return qk, cfg.get("v_head_dim") or qk


def sliding_window_of(cfg: dict) -> int | None:
    if cfg.get("use_sliding_window") is False:
        return None
    return next((cfg[k] for k in ("sliding_window", "local_attention_window") if cfg.get(k) is not None), None)


def moe_of(cfg: dict) -> Moe | None:
    experts, top_k = first_int(cfg, EXPERT_COUNT_KEYS), first_int(cfg, EXPERT_TOPK_KEYS)
    if not (experts and top_k):
        return None
    shared = first_int(cfg, ("n_shared_experts", "num_shared_experts"))
    if shared is None:
        shared = 1 if cfg.get("shared_expert_intermediate_size") else 0
    return Moe(experts, top_k, shared, cfg.get("moe_intermediate_size"))


def dense_first_of(cfg: dict) -> int:
    if isinstance(cfg.get("mlp_layer_types"), list):
        return cfg["mlp_layer_types"].count("dense")
    if isinstance(cfg.get("mlp_only_layers"), list):
        return len(cfg["mlp_only_layers"])
    return first_int(cfg, ("first_k_dense_replace", "n_dense_first_layers")) or 0


def attn_kind(cfg: dict, heads: int, kv: int) -> str:
    if cfg.get("kv_lora_rank"):
        return "MLA"
    return "MHA" if kv == heads else "MQA" if kv == 1 else "GQA"


def pos_of(cfg: dict) -> str:
    if cfg.get("use_rope") is False:
        return "NoPE"
    partial = re.search(r'"partial_rotary_factor": 0\.', json.dumps(cfg))
    return "Partial RoPE" if partial else "RoPE"


def gated_ffn(tensors: Tensors, quant: Quant | None = None) -> bool:
    """Như gatedFfn bên docs/arch.js: hai ma trận FFN cùng cỡ ở layer 0 là MLP thường. Không có tensor thì coi là có gate."""
    mats = [
        prod(shape) for name, (_, shape) in tensors.items()
        if FFN_TENSOR.search(name) and not HYPER.search(name) and len(shape) >= 2
        and not name.endswith("bias") and not (quant and QUANT_META.search(name))
    ]
    return not (len(mats) == 2 and mats[0] == mats[1])


def build_arch(
    cfg: dict, title: str, total: str | None = None, active: str | None = None, gated: bool = True,
) -> Arch:
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads") or heads
    head_dim, v_head_dim = head_dims_of(cfg, heads)
    return Arch(
        title=title, total=total, active=active,
        vocab=cfg["vocab_size"], hidden=cfg["hidden_size"], layers=cfg["num_hidden_layers"],
        heads=heads, kv_heads=kv, head_dim=head_dim, v_head_dim=v_head_dim,
        kv_latent=cfg.get("kv_lora_rank") or None,
        context=cfg.get("max_position_embeddings"), ffn_dim=cfg.get("intermediate_size"),
        act=str(cfg.get("hidden_act", "silu")), attn=attn_kind(cfg, heads, kv), pos=pos_of(cfg),
        layer_types=layer_types_of(cfg), sliding_window=sliding_window_of(cfg), moe=moe_of(cfg),
        dense_first=dense_first_of(cfg), loops=cfg.get("num_loops") or 1, gated=gated,
    )


def period(types: tuple[str, ...]) -> int:
    n = len(types)
    return next(p for p in range(1, n + 1) if n % p == 0 and types == types[:p] * (n // p))


def type_label(layer_type: str, attn: str) -> str:
    return attn if layer_type == "full_attention" else ATTN_TYPE.get(layer_type, layer_type)


def short(n: int) -> str:
    """262144 -> 262k, 1048576 -> 1M."""
    return f"{round(n / 1e6)}M" if n >= 1e6 else f"{round(n / 1e3)}k"


# ---------- SVG primitives ----------


def txt(x, y, s, size=11, anchor="middle", color=INK, weight="normal", family=SANS) -> str:
    return (
        f'<text x="{x}" y="{y:.1f}" font-family="{family}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def lines_txt(x, y, rows, size=11, lead=1.25, **kw) -> str:
    return "".join(txt(x, y + i * size * lead, s, size, **kw) for i, s in enumerate(rows))


def rich(x, y, s, accent, size=12) -> str:
    """Đoạn trong [..] tô màu accent."""
    spans = "".join(
        f'<tspan fill="{accent}">{escape(p)}</tspan>' if i % 2 else escape(p)
        for i, p in enumerate(re.split(r"\[([^\]]*)\]", s))
    )
    return (
        f'<text x="{x}" y="{y:.1f}" font-family="{SANS}" font-size="{size}" fill="{INK}" '
        f'font-weight="bold">{spans}</text>'
    )


def rich_lines(x, y, rows, accent, size=12, lead=1.3) -> str:
    return "".join(rich(x, y + i * size * lead, s, accent, size) for i, s in enumerate(rows))


def box(cx, cy, w, h, label, fill="#fff", stroke="#555", color=INK, size=10.5, rx=5) -> str:
    rows = label.split("\n")
    first = cy - (len(rows) - 1) * size * 0.6 + size * 0.35
    rect = (
        f'<rect x="{cx - w / 2}" y="{cy - h / 2}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}"/>'
    )
    return rect + lines_txt(cx, first, rows, size, lead=1.2, color=color)


def path(d, dotted=False, arrow=True, color="#333", width=1.2) -> str:
    dash = ' stroke-dasharray="2,3"' if dotted else ""
    end = ' marker-end="url(#arrow)"' if arrow else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}{end}/>'


def up(x, y_from, y_to) -> str:
    return path(f"M{x},{y_from} V{y_to}")


def dotted(x1, y1, x2, y2) -> str:
    return path(f"M{x1},{y1} L{x2},{y2}", dotted=True, arrow=False)


def node(cx, cy, times=False, r=8) -> str:
    """⊕ (residual add) hoặc ⊗ (nhân element-wise)."""
    k = r * 0.7
    cross = (
        f"M{cx - k},{cy - k} L{cx + k},{cy + k} M{cx - k},{cy + k} L{cx + k},{cy - k}"
        if times
        else f"M{cx - r},{cy} H{cx + r} M{cx},{cy - r} V{cy + r}"
    )
    circle = f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="#333"/>'
    return circle + path(cross, arrow=False)


def badge(x, y, label, fill) -> str:
    w = 8 + 7 * len(label)
    rect = f'<rect x="{x - w / 2}" y="{y - 8}" width="{w}" height="16" rx="3" fill="{fill}"/>'
    return rect + txt(x, y + 4, label, 10, color="#fff", weight="bold")


# ---------- diagram parts ----------


def attention_label(a: Arch) -> str:
    kinds = list(dict.fromkeys(a.layer_types))
    if len(kinds) < 2:
        return ATTN_LONG[a.attn]
    return "\nor ".join(type_label(t, a.attn) for t in kinds)


def model_column(a: Arch, dark: str) -> str:
    c, y = CX, Y
    hops = [
        (y["sample"] - 12, y["tok"] + 11), (y["tok"] - 11, y["embed"] + 11),
        (y["embed"] - 11, y["norm1"] + 11), (y["norm1"] - 11, y["attn"] + 29),
        (y["attn"] - 29, y["add1"] + 8), (y["add1"] - 8, y["norm2"] + 11),
        (y["norm2"] - 11, y["ffn"] + 13), (y["ffn"] - 13, y["add2"] + 8),
        (y["add2"] - 8, y["final"] + 11), (y["final"] - 11, y["linear"] + 11),
        (y["linear"] - 11, y["out"]),
    ]
    block_h = y["block_bot"] - y["block_top"]
    return "".join([
        f'<rect x="{c - 140}" y="110" width="280" height="{y["outer_bot"] - 110}" rx="16" '
        'fill="#dedede" stroke="#999"/>',
        f'<rect x="{c - 100}" y="{y["block_top"]}" width="200" height="{block_h}" rx="14" '
        f'fill="url(#block)" stroke="{dark}"/>',
        box(c, y["linear"], 130, 22, "Linear output layer"),
        box(c, y["final"], 130, 22, "Final RMSNorm"),
        node(c, y["add2"]),
        box(c, y["ffn"], 120, 26, "MoE" if a.moe else "Feed forward", fill="#e8e8e8"),
        box(c, y["norm2"], 110, 22, "RMSNorm 2"),
        node(c, y["add1"]),
        box(c, y["attn"], 160, 58, attention_label(a), fill="#555", stroke="#333", color="#fff"),
        box(c, y["norm1"], 110, 22, "RMSNorm 1"),
        box(c, y["embed"], 150, 22, "Token embedding layer"),
        box(c, y["tok"], 110, 22, "Tokenized text"),
        txt(c, y["sample"], "Sample input text", 12, family=MONO),
        box(c - 185, y["attn"], 76, 22, a.pos),
        path(f"M{c - 147},{y['attn']} H{c - 81}"),
        txt(c - 120, y["block_top"] + block_h / 2, f"{a.layers}×", 15, color=dark, weight="bold"),
        path(f"M{c},{y['res1']} H{RES_X} V{y['add1']} H{c + 9}"),
        path(f"M{c},{y['add1'] - 30} H{RES_X} V{y['add2']} H{c + 9}"),
        *(up(c, f, t) for f, t in hops),
    ])


def callouts(a: Arch, dark: str) -> str:
    c, y, x = CX, Y, CX + 160
    if a.attn == "MLA":
        heads = [f"[{a.heads}] heads, KV latent [{a.kv_latent}]",
                 f"q/k head dim [{a.head_dim}], v [{a.v_head_dim}]"]
    else:
        heads = [f"[{a.heads}] Q heads, [{a.kv_heads}] KV heads", f"head dim [{a.head_dim}]"]
    kinds = set(a.layer_types)
    if a.sliding_window and ("sliding_attention" in kinds or len(kinds) == 1):
        heads.append(f"sliding window [{a.sliding_window}]")
    parts = [
        dotted(c + 65, y["linear"], x - 5, y["linear"] - 20),
        rich(x, y["linear"] - 16, f"Vocabulary size of [{short(a.vocab)}]", dark),
        dotted(c + 80, y["attn"], x - 5, y["attn"]),
        rich_lines(x, y["attn"] - 4, heads, dark),
        dotted(c + 75, y["embed"], x - 5, y["embed"] + 20),
        rich_lines(x, y["embed"] + 24, ["Embedding dimension", f"of [{a.hidden:,}]"], dark),
    ]
    if a.context:
        rows = ["Supported", "context length", f"of [{short(a.context)}] tokens"]
        parts += [rich_lines(20, 640, rows, dark), dotted(60, 627, c - 185, y["attn"] + 11)]
    notes = []
    if a.loops > 1:
        notes.append([f"[{a.layers}]× distinct layers;", f"[{a.layers * a.loops}]× total layers"])
    if a.moe and a.dense_first:
        notes.append([f"First [{a.dense_first}] layer(s)", "use dense FFN,", f"hidden [{a.ffn_dim:,}]"])
    top = 715
    for rows in notes:
        parts.append(rich_lines(20, top, rows, dark, size=11))
        top += len(rows) * 15 + 12
    return "".join(parts)


def ffn_panel(a: Arch, dark: str) -> str:
    """FFN dense: SwiGLU/gated (hai linear song song nhân nhau, rồi linear xuống) hoặc MLP thường (linear lên, activation, linear xuống)."""
    x, t = PANEL_X, 110
    act_name = "SiLU" if a.act == "silu" else a.act
    module = a.act if not a.gated else "SwiGLU" if a.act == "silu" else f"gated {a.act}"
    if a.gated:
        circuit = [
            box(x + 150, t + 40, 110, 22, "Linear layer"),
            node(x + 150, t + 85, times=True),
            box(x + 90, t + 130, 110, 22, f"{act_name} activation"),
            box(x + 210, t + 130, 100, 22, "Linear layer"),
            box(x + 90, t + 180, 100, 22, "Linear layer"),
            path(f"M{x + 150},{t + 225} V{t + 205} M{x + 90},{t + 205} H{x + 210}", arrow=False),
            up(x + 90, t + 205, t + 191), up(x + 210, t + 205, t + 141), up(x + 90, t + 169, t + 141),
            path(f"M{x + 90},{t + 119} V{t + 85} H{x + 142}"),
            path(f"M{x + 210},{t + 119} V{t + 85} H{x + 158}"),
            up(x + 150, t + 77, t + 51), up(x + 150, t + 29, t + 8),
        ]
    else:
        circuit = [
            box(x + 150, t + 40, 110, 22, "Linear layer"),
            box(x + 150, t + 110, 130, 22, f"{act_name} activation"),
            box(x + 150, t + 180, 110, 22, "Linear layer"),
            up(x + 150, t + 225, t + 191), up(x + 150, t + 169, t + 121),
            up(x + 150, t + 99, t + 51), up(x + 150, t + 29, t + 8),
        ]
    return "".join([
        txt(x, t - 10, f"FeedForward ({module}) module", 12, "start", weight="bold"),
        f'<rect x="{x}" y="{t}" width="300" height="230" rx="10" fill="#efefef" '
        'stroke="#333" stroke-dasharray="3,3"/>',
        *circuit,
        rich(x, t + 260, f"Intermediate projection size of [{a.ffn_dim:,}]", dark) if a.ffn_dim else "",
        dotted(CX + 60, Y["ffn"], x, t + 115),
    ])


def resource_text(a: Arch, dark: str, x: int, y: int) -> str:
    m = a.moe
    rows = [f"• [{m.experts}] experts, [{m.top_k}] routed", f"  + [{m.shared}] shared active per token"]
    if m.expert_dim:
        rows.append(f"• expert hidden size [{m.expert_dim:,}]")
    if a.total and a.active:
        rows += [f"• model size [{a.total}]", f"• only [{a.active}] active per token", "  (excl. embeddings)"]
    return txt(x, y, "Resource savings:", 12, "start", dark, "bold") + rich_lines(x, y + 18, rows, dark, 11)


def moe_panel(a: Arch, dark: str) -> str:
    x, t = PANEL_X, 110
    mid = x + 150
    return "".join([
        f'<rect x="{x}" y="{t}" width="300" height="260" rx="12" fill="#fff" stroke="{dark}" '
        'stroke-width="1.5" stroke-dasharray="3,3"/>',
        txt(x + 285, t + 28, "MoE layer", 14, "end", weight="bold"),
        node(mid, t + 60), up(mid, t + 52, t + 12),
        box(x + 70, t + 140, 105, 24, "Feed forward", fill="#e8e8e8"),
        txt(mid, t + 144, "• • •", 14),
        box(x + 230, t + 140, 105, 24, "Feed forward", fill="#e8e8e8"),
        badge(x + 112, t + 156, "1", "#222"),
        badge(x + 272, t + 156, str(a.moe.experts), dark),
        path(f"M{x + 70},{t + 128} L{mid - 6},{t + 66}"),
        path(f"M{x + 230},{t + 128} L{mid + 6},{t + 66}"),
        box(mid, t + 215, 80, 24, "Router", stroke=dark),
        path(f"M{mid},{t + 203} L{x + 70},{t + 152}"),
        path(f"M{mid},{t + 203} L{x + 230},{t + 152}"),
        up(mid, t + 255, t + 227),
        dotted(CX + 60, Y["ffn"], x, t + 140),
        resource_text(a, dark, x + 315, t + 20),
    ])


def pattern_panel(a: Arch, dark: str) -> str:
    kinds = list(dict.fromkeys(a.layer_types))
    if len(kinds) < 2:
        return ""
    p = period(a.layer_types)
    cycle = a.layer_types[:p]
    counts = [a.layer_types.count(t) for t in kinds]
    ratio = ":".join(str(n // gcd(*counts)) for n in sorted(counts, reverse=True))
    mlp = "MoE" if a.moe else "FFN"
    rows = [f"Layer {i + 1}: {type_label(t, a.attn)} → {mlp}" for i, t in enumerate(cycle[:MAX_ROWS])]
    rows += ["…"] if p > MAX_ROWS else []
    rows.append(f"Repeat ×{len(a.layer_types) // p}")
    total = "   ".join(f"{n}× {type_label(t, a.attn)}" for t, n in zip(kinds, counts))
    return "".join([
        txt(PANEL_X, 440, f"{ratio} ratio", 13, "start", family=MONO, weight="bold"),
        path(f"M{PANEL_X},448 H{PANEL_X + 280}", arrow=False, color="#999"),
        lines_txt(PANEL_X, 468, rows, 12, anchor="start", family=MONO),
        txt(PANEL_X, 468 + (len(rows) + 1) * 15, total, 12, "start", dark, "bold"),
    ])


def render(a: Arch) -> str:
    dark, light = PALETTE[zlib.crc32(a.title.encode()) % len(PALETTE)]
    subtitle = f"{a.total} params total · {a.active} active per token (excl. embeddings)" if a.total else ""
    body = "".join([
        txt(40, 52, a.title, 30, "start", dark, "bold"),
        txt(40, 78, subtitle, 13, "start", "#666"),
        model_column(a, dark),
        callouts(a, dark),
        moe_panel(a, dark) if a.moe else ffn_panel(a, dark),
        pattern_panel(a, dark),
    ])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker>'
        f'<linearGradient id="block" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{dark}"/>'
        f'<stop offset="1" stop-color="{light}"/></linearGradient></defs>'
        f'<rect width="{W}" height="{H}" fill="#fff"/>{body}</svg>'
    )


# ---------- CLI ----------


def load_arch(src: str, title: str | None) -> Arch:
    if Path(src).is_file():
        cfg = json.loads(Path(src).read_text())
        return build_arch(cfg.get("text_config") or cfg, title or Path(src).resolve().parent.name)
    repo, _ = resolve_repo(src)
    cfg = load_json(repo, "config.json")
    text_cfg = cfg.get("text_config") or cfg
    tensors, quant = tensor_shapes(repo), quant_of(cfg)
    parts, active = param_breakdown(tensors, text_cfg, quant)
    total = human(sum(parts.values()))
    return build_arch(text_cfg, title or src.split("/")[-1], total, human(active), gated_ffn(tensors, quant))


def self_check() -> None:
    cfg = {
        "vocab_size": 100352, "hidden_size": 3072, "num_hidden_layers": 8,
        "num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128,
        "max_position_embeddings": 1048576, "intermediate_size": 12288,
        "num_experts": 256, "num_experts_per_tok": 10, "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024, "sliding_window": 512, "mlp_only_layers": [0],
        "layer_types": (["full_attention"] + ["sliding_attention"] * 3) * 2,
    }
    a = build_arch(cfg, "Test")
    assert (a.attn, a.dense_first, a.moe.shared, period(a.layer_types)) == ("GQA", 1, 1, 4)
    svg = render(a)
    ElementTree.fromstring(svg)  # XML hợp lệ
    for s in ("Repeat ×2", "3:1 ratio", "100k", "1M", ">256<", "sliding window"):
        assert s in svg, s
    solar = layer_types_of({"num_hidden_layers": 8, "gqa_layers": [0, 4]})
    assert solar.count("linear_attention") == 6 and period(solar) == 4
    assert attn_kind({"kv_lora_rank": 512}, 80, 16) == "MLA" and short(262144) == "262k"
    ffn_check()
    fixture_check()
    print("self-check ok. Usage: python arch_svg.py <repo_id | config.json> [-o out.svg]")


def ffn_check() -> None:
    """Gate đọc từ shape tensor: fc1/fc2 cùng cỡ (Phi-2) là MLP thường, gate/up/down hay gate_up gộp là có gate."""
    def mats(*names_shapes):
        return {f"model.layers.0.mlp.{n}.weight": ("BF16", s) for n, s in names_shapes}
    plain = {**mats(("fc1", [256, 64]), ("fc2", [64, 256])), "model.layers.0.mlp.fc1.bias": ("BF16", [256])}
    assert not gated_ffn(plain)
    assert gated_ffn(mats(("gate_proj", [256, 64]), ("up_proj", [256, 64]), ("down_proj", [64, 256])))
    assert gated_ffn(mats(("gate_up_proj", [512, 64]), ("down_proj", [64, 256])))
    assert gated_ffn({})
    cfg = {
        "vocab_size": 51200, "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "intermediate_size": 256, "hidden_act": "gelu_new",
    }
    svg = render(build_arch(cfg, "Plain", gated=False))
    ElementTree.fromstring(svg)
    assert "FeedForward (gelu_new) module" in svg and "gelu_new activation" in svg, "MLP thường"
    # Hai node ⊕ của cột model; nút ⊗ và linear thứ ba chỉ có khi có gate.
    assert svg.count(">Linear layer<") == 2 and svg.count("<circle") == 2, "MLP thường không có ⊗ và linear thứ ba"
    gated = render(build_arch(cfg, "Gated"))
    assert "FeedForward (gated gelu_new) module" in gated
    assert gated.count(">Linear layer<") == 3 and gated.count("<circle") == 3


def fixture_check() -> None:
    """fixtures/arch-cases.json: docs/arch.test.js chạy cùng các case này, lệch là fail."""
    fixture = json.loads(FIXTURE.read_text())
    failures = []
    for case in fixture["cases"]:
        cfg = {**fixture["base"], **case["config"]}
        a = build_arch(cfg, case["name"])
        parts, active = param_breakdown(case.get("tensors", {}), cfg, quant_of(cfg))
        got = {
            "layerTypes": list(a.layer_types), "attn": a.attn, "headDim": a.head_dim,
            "vHeadDim": a.v_head_dim, "kvLatent": a.kv_latent, "params": parts, "activeCore": active,
        }
        failures += [
            f"{case['name']}: {key} = {got[key]!r}, want {want!r}"
            for key, want in case["expect"].items() if got[key] != want
        ]
    if failures:
        sys.exit("fixture mismatch:\n  " + "\n  ".join(failures))


def main() -> None:
    if len(sys.argv) == 1:
        return self_check()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="HF repo id hoặc đường dẫn config.json")
    ap.add_argument("-o", "--out", help="file SVG output (mặc định <tên model>.svg)")
    ap.add_argument("--title", help='tiêu đề, vd "Laguna S 2.1 (118B-A8B)"')
    args = ap.parse_args()
    try:
        arch = load_arch(args.src, args.title)
    except GatedRepoError:
        sys.exit(f"{args.src} gated: mở trang model trên HF bấm accept, rồi `hf auth login` trong terminal.")
    except KeyError as e:
        sys.exit(f"config thiếu key {e}, không vẽ được.")
    out = Path(args.out or re.sub(r"[^\w.-]+", "_", arch.title) + ".svg")
    out.write_text(render(arch))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
