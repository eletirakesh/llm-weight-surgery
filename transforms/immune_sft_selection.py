"""Theory 8: Adaptive Immune Clonal Selection SFT-delta amplification + optional retinal ZCA."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_ROOT = Path(__file__).resolve().parent.parent
_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "secondary_dir": "models/secondary/base_pretrain",
    "mask_path": "diagnostics/immune_masks.pt",
    "layer_start": 4,
    "layer_end": 23,
    "zero_below_q": 0.60,
    "top_frac": 0.25,
    "alpha_hi": 1.80,
    "attn_alpha_hi": 0.60,
    "qkv_alpha": 0.25,
    "norm_alpha": 0.0,
    "bias_alpha": 0.0,
    "embed_alpha": 0.0,
    "retinal_beta": 0.0,
    "retinal_eps": 1e-4,
    "max_rel_norm": 0.25,
}


def _resolve_workspace_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (_ROOT / p)


def _index_secondary_shards(sec_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    key_map: dict[str, Path] = {}
    for shard_path in list_weight_files(sec_dir):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard_path
    return key_map


def _build_clonal_gain(
    ratio: Any,
    zero_below_q: float,
    top_frac: float,
    alpha_hi: float,
) -> Any:
    import torch

    if not math.isfinite(zero_below_q) or not (0.0 <= zero_below_q <= 1.0):
        raise ValueError(f"zero_below_q must be finite and in [0, 1], got {zero_below_q!r}")
    if not math.isfinite(top_frac) or not (0.0 <= top_frac <= 1.0):
        raise ValueError(f"top_frac must be finite and in [0, 1], got {top_frac!r}")
    if not math.isfinite(alpha_hi):
        raise ValueError(f"alpha_hi must be finite, got {alpha_hi!r}")
    if (1.0 - top_frac) < zero_below_q - 1e-9:
        raise ValueError(
            f"Incompatible quantile bounds: 1 - top_frac ({1.0 - top_frac:.4f}) < zero_below_q ({zero_below_q:.4f})"
        )

    r = ratio.to(torch.float32)
    if r.numel() == 0:
        raise ValueError("Immune mask ratio tensor cannot be empty.")
    if not bool(torch.isfinite(r).all().item()):
        raise ValueError("Immune mask ratio tensor contains NaN or Inf values.")

    hi_q = max(zero_below_q, min(1.0, 1.0 - top_frac))
    lo_val = torch.quantile(r, zero_below_q)
    hi_val = torch.quantile(r, hi_q)
    span = hi_val - lo_val
    if float(span.item()) <= 1e-12:
        return ((r >= hi_val).to(torch.float32)) * float(alpha_hi)
    t = ((r - lo_val) / span).clamp(0.0, 1.0)
    return t * float(alpha_hi)


def _apply_retinal_zca(w_fp32: Any, beta: float, eps: float) -> Any:
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch.linalg.vector_norm(s)
    s_new = s * (s * s + eps).pow(-beta)
    new_norm = torch.linalg.vector_norm(s_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        s_new = s_new * (orig_norm / new_norm)
    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm, new_norm
    return out


def _chunked_embed_delta(
    w_curr: Any,
    w_sec: Any,
    alpha: float,
    max_rel_norm: float,
    orig_dtype: Any,
) -> tuple[Any, float, bool]:
    import torch

    rows = w_curr.shape[0]
    chunk_size = 16384
    w_norm_sq = 0.0
    dw_norm_sq = 0.0
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        wc = w_curr[start:end].to(torch.float32)
        ws = w_sec[start:end].to(torch.float32)
        w_norm_sq += float((wc * wc).sum().item())
        dw = alpha * (wc - ws)
        dw_norm_sq += float((dw * dw).sum().item())
        del wc, ws, dw

    w_norm = w_norm_sq ** 0.5
    dw_norm = dw_norm_sq ** 0.5
    scale = 1.0
    clipped = False
    if w_norm > 0.0 and dw_norm > max_rel_norm * w_norm:
        scale = (max_rel_norm * w_norm) / dw_norm
        dw_norm = max_rel_norm * w_norm
        clipped = True

    out = torch.empty_like(w_curr, dtype=orig_dtype)
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        wc = w_curr[start:end].to(torch.float32)
        ws = w_sec[start:end].to(torch.float32)
        out[start:end] = (wc + (alpha * scale) * (wc - ws)).to(dtype=orig_dtype)
        del wc, ws

    rel_norm = dw_norm / w_norm if w_norm > 0.0 else 0.0
    return out, rel_norm, clipped


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Selectively amplify dev-relevant SFT neurons in ``W_curr - W_pretrain``."""
    import torch
    from safetensors import safe_open

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    sec_dir = _resolve_workspace_path(str(p["secondary_dir"]))
    mask_path = _resolve_workspace_path(str(p["mask_path"]))
    if not mask_path.is_file():
        raise FileNotFoundError(f"Immune masks artifact not found: {mask_path}")

    masks = torch.load(str(mask_path), map_location="cpu", weights_only=False)
    ratio_mlp_map = {int(k): v for k, v in masks["ratio_mlp"].items()}
    ratio_attn_map = {int(k): v for k, v in masks["ratio_attn"].items()}

    layer_start = int(p["layer_start"])
    layer_end = int(p["layer_end"])
    zero_below_q = float(p["zero_below_q"])
    top_frac = float(p["top_frac"])
    alpha_hi = float(p["alpha_hi"])
    attn_alpha_hi = float(p["attn_alpha_hi"])
    qkv_alpha = float(p["qkv_alpha"])
    norm_alpha = float(p["norm_alpha"])
    bias_alpha = float(p["bias_alpha"])
    embed_alpha = float(p["embed_alpha"])
    retinal_beta = float(p["retinal_beta"])
    retinal_eps = float(p["retinal_eps"])
    max_rel_norm = float(p["max_rel_norm"])

    g_mlp: dict[int, Any] = {}
    g_attn: dict[int, Any] = {}
    for l_idx in range(layer_start, layer_end + 1):
        if l_idx in ratio_mlp_map:
            g_mlp[l_idx] = _build_clonal_gain(ratio_mlp_map[l_idx], zero_below_q, top_frac, alpha_hi)
        if l_idx in ratio_attn_map:
            g_attn[l_idx] = _build_clonal_gain(ratio_attn_map[l_idx], zero_below_q, top_frac, attn_alpha_hi)

    sec_shards = _index_secondary_shards(sec_dir)
    stats = {
        "edited_tensors": 0,
        "retinal_zca_tensors": 0,
        "clipped_tensors": 0,
        "skipped_tensors": 0,
    }
    rel_norms: list[float] = []

    def _read_sec(key: str) -> Any:
        shard_path = sec_shards.get(key)
        if shard_path is None:
            return None
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            return sf.get_tensor(key)

    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        if "embed_tokens" in key or "lm_head" in key:
            if embed_alpha == 0.0:
                stats["skipped_tensors"] += 1
                return tensor
            w_sec = _read_sec(key)
            if w_sec is None or w_sec.shape != tensor.shape:
                stats["skipped_tensors"] += 1
                return tensor
            out, rel_n, clipped = _chunked_embed_delta(tensor, w_sec, embed_alpha, max_rel_norm, orig_dtype)
            del w_sec
            stats["edited_tensors"] += 1
            if clipped:
                stats["clipped_tensors"] += 1
            rel_norms.append(rel_n)
            return out, True

        m = _LAYER_KEY_RE.match(key)
        if m is None:
            stats["skipped_tensors"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)
        if not (layer_start <= layer_idx <= layer_end):
            stats["skipped_tensors"] += 1
            return tensor

        needs_delta = (
            (rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight") and layer_idx in g_mlp)
            or (rest == "self_attn.o_proj.weight" and layer_idx in g_attn)
            or (
                rest in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
                and qkv_alpha != 0.0
            )
            or (rest in ("input_layernorm.weight", "post_attention_layernorm.weight") and norm_alpha != 0.0)
            or (rest.endswith(".bias") and bias_alpha != 0.0)
        )
        needs_retinal = retinal_beta > 0.0 and rest in ("self_attn.o_proj.weight", "mlp.up_proj.weight")

        if not needs_delta and not needs_retinal:
            stats["skipped_tensors"] += 1
            return tensor

        wc: Any = None
        edited = False
        if needs_delta:
            w_sec = _read_sec(key)
            if w_sec is None or w_sec.shape != tensor.shape:
                if not needs_retinal:
                    stats["skipped_tensors"] += 1
                    return tensor
            else:
                wc = tensor.to(torch.float32)
                ws = w_sec.to(torch.float32)
                del w_sec
                dw = wc - ws
                del ws

                dw_eff: Any = None
                if rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight") and layer_idx in g_mlp:
                    dw_eff = g_mlp[layer_idx].unsqueeze(1) * dw
                elif rest == "mlp.down_proj.weight" and layer_idx in g_mlp:
                    dw_eff = dw * g_mlp[layer_idx].unsqueeze(0)
                elif rest == "self_attn.o_proj.weight" and layer_idx in g_attn:
                    dw_eff = dw * g_attn[layer_idx].unsqueeze(0)
                elif rest in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
                    dw_eff = qkv_alpha * dw
                elif rest in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                    dw_eff = norm_alpha * dw
                elif rest.endswith(".bias"):
                    dw_eff = bias_alpha * dw

                del dw
                if dw_eff is not None:
                    w_norm = float(torch.linalg.vector_norm(wc).item())
                    dw_norm = float(torch.linalg.vector_norm(dw_eff).item())
                    if w_norm > 0.0 and dw_norm > max_rel_norm * w_norm:
                        dw_eff = dw_eff * ((max_rel_norm * w_norm) / dw_norm)
                        dw_norm = max_rel_norm * w_norm
                        stats["clipped_tensors"] += 1
                    wc = wc + dw_eff
                    rel_norms.append(dw_norm / w_norm if w_norm > 0.0 else 0.0)
                    stats["edited_tensors"] += 1
                    edited = True
                    del dw_eff

        if needs_retinal:
            if wc is None:
                wc = tensor.to(torch.float32)
            wc = _apply_retinal_zca(wc, retinal_beta, retinal_eps)
            stats["retinal_zca_tensors"] += 1
            edited = True

        if edited:
            return wc
        if wc is not None:
            del wc
        stats["skipped_tensors"] += 1
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "immune_sft_selection"
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["immune_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
