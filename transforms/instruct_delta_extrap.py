"""Theory 6: Mode-connected Instruct - Base_Pretrain spectral extrapolation.

Streams ``base_dir`` (Instruct or an Instruct-derived checkpoint) alongside
``secondary_dir`` (``Qwen2.5-0.5B`` base pretrain) one tensor pair at a time,
extracts the instruction-tuning delta ``dW = W_instruct - W_base``, applies
optional SVD filtering (top-k damping, rank truncation, singular power shaping),
and extrapolates ``W_new = W_instruct + eff_alpha * dW_filtered`` with relative
Frobenius norm clipping. Large 2D matrices (e.g. ``embed_tokens``/``lm_head``) use
a 2-pass 16384-row chunked ``float32`` path to stay well under the RAM cap.
"""

from __future__ import annotations

import gc
import math
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from config import ROOT
from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_CHUNK_ROWS = 16384
_LARGE_NUMEL_THRESHOLD = 16_777_216

DEFAULTS: dict[str, Any] = {
    "secondary_dir": "models/secondary/base_pretrain",
    "layer_start": 0,
    "layer_end": 23,
    "outside_scale": 0.0,
    "attn_alpha": 0.25,
    "mlp_alpha": 0.25,
    "norm_alpha": 0.0,
    "embed_alpha": 0.0,
    "bias_alpha": 0.0,
    "skip_top_k": 0,
    "top_damp": 1.0,
    "svd_rank_frac": 1.0,
    "delta_gamma": 1.0,
    "max_rel_norm": 0.25,
}


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return p


def _build_key_map(model_dir: Path) -> dict[str, Path]:
    key_map: dict[str, Path] = {}
    for shard in list_weight_files(model_dir):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard
    return key_map


def _get_tensor(shard: Path, key: str) -> torch.Tensor:
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def _as_finite_float(value: Any, name: str, min_val: float | None = None, strict_gt: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"param {name!r} must be finite, got {value!r}")
    if min_val is not None:
        if v < min_val or (strict_gt and v == min_val):
            op = ">" if strict_gt else ">="
            raise ValueError(f"param {name!r} must be {op} {min_val}, got {value!r}")
    return v


@torch.no_grad()
def _chunked_extrap_2d(
    w_inst: torch.Tensor,
    w_sec: torch.Tensor,
    eff_alpha: float,
    max_rel_norm: float,
    orig_dtype: torch.dtype,
    chunk_rows: int = _CHUNK_ROWS,
) -> tuple[torch.Tensor, float, bool]:
    rows = w_inst.shape[0]
    base_norm_sq = 0.0
    delta_norm_sq = 0.0

    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        c_inst = w_inst[start:end].to(torch.float32)
        c_sec = w_sec[start:end].to(torch.float32)
        c_delta = (c_inst - c_sec) * eff_alpha
        base_norm_sq += float(torch.sum(c_inst * c_inst))
        delta_norm_sq += float(torch.sum(c_delta * c_delta))
        del c_inst, c_sec, c_delta

    base_norm = math.sqrt(max(0.0, base_norm_sq))
    delta_norm = math.sqrt(max(0.0, delta_norm_sq))
    limit = max_rel_norm * base_norm
    clipped = False
    scale = 1.0
    if base_norm > 0.0 and delta_norm > limit:
        scale = limit / delta_norm
        delta_norm = limit
        clipped = True

    eff_scale = eff_alpha * scale
    out = torch.empty(w_inst.shape, dtype=orig_dtype, device="cpu")
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        c_inst = w_inst[start:end].to(torch.float32)
        c_sec = w_sec[start:end].to(torch.float32)
        c_out = c_inst + eff_scale * (c_inst - c_sec)
        out[start:end] = c_out.to(dtype=orig_dtype)
        del c_inst, c_sec, c_out

    rel_norm = (delta_norm / base_norm) if base_norm > 0.0 else 0.0
    return out, rel_norm, clipped


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = dict(DEFAULTS)
    p.update(params or {})

    secondary_dir = _resolve_dir(str(p["secondary_dir"]))
    if not secondary_dir.is_dir():
        raise FileNotFoundError(f"secondary_dir not found: {secondary_dir}")

    layer_start = int(p["layer_start"])
    layer_end = int(p["layer_end"])
    if layer_end < layer_start:
        raise ValueError("layer_end must be >= layer_start")

    outside_scale = _as_finite_float(p["outside_scale"], "outside_scale")
    attn_alpha = _as_finite_float(p["attn_alpha"], "attn_alpha")
    mlp_alpha = _as_finite_float(p["mlp_alpha"], "mlp_alpha")
    norm_alpha = _as_finite_float(p["norm_alpha"], "norm_alpha")
    embed_alpha = _as_finite_float(p["embed_alpha"], "embed_alpha")
    bias_alpha = _as_finite_float(p["bias_alpha"], "bias_alpha")

    skip_top_k = int(p["skip_top_k"])
    if skip_top_k < 0:
        raise ValueError(f"skip_top_k must be >= 0, got {skip_top_k!r}")
    top_damp = _as_finite_float(p["top_damp"], "top_damp", min_val=0.0, strict_gt=False)
    svd_rank_frac = _as_finite_float(p["svd_rank_frac"], "svd_rank_frac", min_val=0.0, strict_gt=True)
    if svd_rank_frac > 1.0:
        raise ValueError(f"svd_rank_frac must be in (0, 1], got {svd_rank_frac!r}")
    delta_gamma = _as_finite_float(p["delta_gamma"], "delta_gamma", min_val=0.0, strict_gt=True)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0, strict_gt=True)

    sec_map = _build_key_map(secondary_dir)

    stats = {
        "extrapolated": 0,
        "chunked_large_tensors": 0,
        "svd_filtered_tensors": 0,
        "skipped_zero_alpha": 0,
        "skipped_no_match": 0,
        "skipped_shape_mismatch": 0,
        "clipped": 0,
    }
    rel_norms: list[float] = []

    def alpha_for(key: str) -> float:
        m = _LAYER_RE.match(key)
        if m is None:
            if "embed_tokens" in key or key.startswith("lm_head"):
                return embed_alpha
            if key.endswith(".bias"):
                return bias_alpha
            if key.endswith("norm.weight"):
                return norm_alpha
            return 0.0
        layer = int(m.group(1))
        rest = m.group(2)
        scale = 1.0 if layer_start <= layer <= layer_end else outside_scale
        if rest.endswith(".bias"):
            base_alpha = bias_alpha
        elif "layernorm" in rest or rest.endswith("norm.weight"):
            base_alpha = norm_alpha
        elif rest.startswith("self_attn.") and rest.endswith(".weight"):
            base_alpha = attn_alpha
        elif rest.startswith("mlp.") and rest.endswith(".weight"):
            base_alpha = mlp_alpha
        else:
            base_alpha = 0.0
        return base_alpha * scale

    use_svd_filter = (skip_top_k > 0 and top_damp != 1.0) or svd_rank_frac < 1.0 or delta_gamma != 1.0

    @torch.no_grad()
    def tensor_fn(key: str, tensor: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        eff_alpha = alpha_for(key)
        if eff_alpha == 0.0:
            stats["skipped_zero_alpha"] += 1
            return tensor

        shard = sec_map.get(key)
        if shard is None:
            stats["skipped_no_match"] += 1
            return tensor

        sec = _get_tensor(shard, key)
        if sec.shape != tensor.shape:
            stats["skipped_shape_mismatch"] += 1
            del sec
            return tensor

        is_huge_embed = (
            tensor.ndim == 2
            and ("embed_tokens" in key or key.startswith("lm_head") or tensor.numel() > _LARGE_NUMEL_THRESHOLD)
        )
        if is_huge_embed:
            gc.collect()
            out, rel_norm, clipped = _chunked_extrap_2d(
                tensor, sec, eff_alpha, max_rel_norm, orig_dtype, chunk_rows=_CHUNK_ROWS
            )
            del sec
            gc.collect()
            stats["chunked_large_tensors"] += 1
            stats["extrapolated"] += 1
            if clipped:
                stats["clipped"] += 1
            if rel_norm > 0.0:
                rel_norms.append(rel_norm)
            return out

        w_inst = tensor.to(torch.float32)
        dw = w_inst - sec.to(torch.float32)
        del sec

        is_matrix = dw.ndim == 2 and "embed_tokens" not in key and not key.startswith("lm_head")
        if is_matrix and use_svd_filter:
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            del dw
            if skip_top_k > 0 and top_damp != 1.0:
                k_top = min(skip_top_k, s.numel())
                s[:k_top] = s[:k_top] * top_damp
            if svd_rank_frac < 1.0:
                r = max(1, int(s.numel() * svd_rank_frac))
                u = u[:, :r]
                s = s[:r]
                vh = vh[:r, :]
            if delta_gamma != 1.0:
                norm_kept = torch.linalg.vector_norm(s)
                s_new = s.clamp_min(0.0).pow(delta_gamma)
                norm_new = torch.linalg.vector_norm(s_new)
                if float(norm_new) > 0.0:
                    s = s_new * (norm_kept / norm_new)
                else:
                    s = s_new
            dw = (u * s.unsqueeze(0)) @ vh
            del u, s, vh
            stats["svd_filtered_tensors"] += 1

        delta = dw * eff_alpha
        del dw

        base_norm = float(torch.linalg.vector_norm(w_inst))
        delta_norm = float(torch.linalg.vector_norm(delta))
        limit = max_rel_norm * base_norm
        if base_norm > 0.0 and delta_norm > limit:
            delta = delta * (limit / delta_norm)
            delta_norm = limit
            stats["clipped"] += 1
        if base_norm > 0.0:
            rel_norms.append(delta_norm / base_norm)

        stats["extrapolated"] += 1
        out = w_inst + delta
        del w_inst, delta
        return out

    summary = stream_transform_checkpoint(base_dir, out_dir, tensor_fn, context)
    summary["transform"] = "instruct_delta_extrap"
    summary["secondary_dir"] = str(secondary_dir)
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["extrap_stats"] = stats
    summary["rel_delta_norm"] = (
        {"mean": round(sum(rel_norms) / len(rel_norms), 6), "max": round(max(rel_norms), 6)}
        if rel_norms
        else {"mean": 0.0, "max": 0.0}
    )
    return summary
