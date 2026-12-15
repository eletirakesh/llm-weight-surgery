"""Theory 5: Residual-aligned full-model SLERP fusion with optional spectral denoising.

Interpolates every matched tensor between ``base_dir`` and ``secondary_dir`` via
spherical linear interpolation (SLERP) with linear fallback for nearly collinear or
zero-norm tensors. Large 2D matrices (e.g. ``embed_tokens`` / ``lm_head``) are
processed in row chunks of 16384 in ``float32`` to keep peak RAM well below 1.8 GB.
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
    "secondary_dir": "models/secondary/coder",
    "t_embed": 0.15,
    "t_attn": 0.25,
    "t_mlp": 0.25,
    "t_norm": 0.20,
    "t_bias": 0.25,
    "mlp_gamma": 1.0,
    "mlp_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "late_layers": [22, 23],
    "late_down_gain": 1.0,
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


def _as_unit_float(value: Any, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise ValueError(f"param {name!r} must be in [0, 1], got {value!r}")
    return v


def _as_int_set(value: Any, name: str) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    if isinstance(value, (list, tuple, set)):
        return {int(v) for v in value}
    raise ValueError(f"param {name!r} must be a list of ints, got {type(value).__name__}")


def _slerp_coeffs(dot: float, norm0_sq: float, norm1_sq: float, t: float) -> tuple[float, float, bool]:
    """Compute scalar SLERP weights ``(c0, c1, used_lerp)`` from global inner products."""
    norm0 = math.sqrt(max(0.0, norm0_sq))
    norm1 = math.sqrt(max(0.0, norm1_sq))
    if norm0 <= 1e-12 or norm1 <= 1e-12:
        return 1.0 - t, t, True

    cos_theta = max(-1.0, min(1.0, dot / (norm0 * norm1)))
    if cos_theta > 0.9995:
        return 1.0 - t, t, True

    theta = math.acos(cos_theta)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-6:
        return 1.0 - t, t, True

    target_norm = (1.0 - t) * norm0 + t * norm1
    c0 = (math.sin((1.0 - t) * theta) / sin_theta) * (target_norm / norm0)
    c1 = (math.sin(t * theta) / sin_theta) * (target_norm / norm1)
    return c0, c1, False


@torch.no_grad()
def _slerp_chunked_2d(
    base_tensor: torch.Tensor,
    sec_tensor: torch.Tensor,
    t: float,
    orig_dtype: torch.dtype,
    chunk_rows: int = _CHUNK_ROWS,
) -> tuple[torch.Tensor, bool]:
    rows = base_tensor.shape[0]
    dot = 0.0
    norm0_sq = 0.0
    norm1_sq = 0.0
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        c0 = base_tensor[start:end].to(torch.float32)
        c1 = sec_tensor[start:end].to(torch.float32)
        dot += float(torch.sum(c0 * c1))
        norm0_sq += float(torch.sum(c0 * c0))
        norm1_sq += float(torch.sum(c1 * c1))
        del c0, c1

    coeff0, coeff1, used_lerp = _slerp_coeffs(dot, norm0_sq, norm1_sq, t)
    out = torch.empty(base_tensor.shape, dtype=orig_dtype, device="cpu")
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        c0 = base_tensor[start:end].to(torch.float32)
        c1 = sec_tensor[start:end].to(torch.float32)
        blended = coeff0 * c0 + coeff1 * c1
        out[start:end] = blended.to(dtype=orig_dtype)
        del c0, c1, blended
    return out, used_lerp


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

    t_embed = _as_unit_float(p["t_embed"], "t_embed")
    t_attn = _as_unit_float(p["t_attn"], "t_attn")
    t_mlp = _as_unit_float(p["t_mlp"], "t_mlp")
    t_norm = _as_unit_float(p["t_norm"], "t_norm")
    t_bias = _as_unit_float(p["t_bias"], "t_bias")
    mlp_gamma = float(p["mlp_gamma"])
    if not math.isfinite(mlp_gamma) or mlp_gamma <= 0.0:
        raise ValueError(f"mlp_gamma must be finite and > 0, got {p['mlp_gamma']!r}")
    mlp_layers = _as_int_set(p["mlp_layers"], "mlp_layers")
    late_layers = _as_int_set(p["late_layers"], "late_layers")
    late_down_gain = float(p["late_down_gain"])
    if not math.isfinite(late_down_gain) or late_down_gain < 0.0:
        raise ValueError(f"late_down_gain must be finite and >= 0, got {p['late_down_gain']!r}")

    sec_map = _build_key_map(secondary_dir)

    stats = {
        "slerp_tensors": 0,
        "lerp_fallback_tensors": 0,
        "chunked_large_tensors": 0,
        "mlp_reshaped": 0,
        "late_down_scaled": 0,
        "skipped_no_match": 0,
        "skipped_shape_mismatch": 0,
        "skipped_zero_t": 0,
    }

    def interp_t_for(key: str) -> tuple[float, int | None, str]:
        m = _LAYER_RE.match(key)
        if m is None:
            if "embed_tokens" in key or key.startswith("lm_head"):
                return t_embed, None, key
            if key.endswith(".bias"):
                return t_bias, None, key
            if key.endswith("norm.weight"):
                return t_norm, None, key
            return 0.0, None, key
        layer = int(m.group(1))
        rest = m.group(2)
        if rest.endswith(".bias"):
            return t_bias, layer, rest
        if "layernorm" in rest or rest.endswith("norm.weight"):
            return t_norm, layer, rest
        if rest.startswith("self_attn."):
            return t_attn, layer, rest
        if rest.startswith("mlp."):
            return t_mlp, layer, rest
        return 0.0, layer, rest

    @torch.no_grad()
    def tensor_fn(key: str, tensor: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        t_val, layer, rest = interp_t_for(key)
        shard = sec_map.get(key)

        out = tensor
        if t_val == 0.0:
            stats["skipped_zero_t"] += 1
        elif shard is None:
            stats["skipped_no_match"] += 1
        else:
            sec = _get_tensor(shard, key)
            if sec.shape != tensor.shape:
                stats["skipped_shape_mismatch"] += 1
                del sec
            elif t_val == 1.0:
                out = sec
                del sec
                stats["slerp_tensors"] += 1
            elif tensor.ndim == 2 and tensor.numel() > _LARGE_NUMEL_THRESHOLD:
                gc.collect()
                out, used_lerp = _slerp_chunked_2d(tensor, sec, t_val, orig_dtype, chunk_rows=_CHUNK_ROWS)
                del sec
                gc.collect()
                stats["chunked_large_tensors"] += 1
                if used_lerp:
                    stats["lerp_fallback_tensors"] += 1
                else:
                    stats["slerp_tensors"] += 1
            else:
                v0 = tensor.to(torch.float32)
                v1 = sec.to(torch.float32)
                del sec
                dot = float(torch.sum(v0 * v1))
                norm0_sq = float(torch.sum(v0 * v0))
                norm1_sq = float(torch.sum(v1 * v1))
                c0, c1, used_lerp = _slerp_coeffs(dot, norm0_sq, norm1_sq, t_val)
                out = c0 * v0 + c1 * v1
                del v0, v1
                if used_lerp:
                    stats["lerp_fallback_tensors"] += 1
                else:
                    stats["slerp_tensors"] += 1

        # Optional post-SLERP spectral reshaping on target MLP weights.
        if (
            layer is not None
            and layer in mlp_layers
            and mlp_gamma != 1.0
            and rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
            and out.ndim == 2
        ):
            w = out.to(torch.float32)
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            norm_old = torch.linalg.vector_norm(s)
            s_new = s.clamp_min(0.0).pow(mlp_gamma)
            norm_new = torch.linalg.vector_norm(s_new)
            if float(norm_new) > 0.0:
                s_new = s_new * (norm_old / norm_new)
            out = (u * s_new.unsqueeze(0)) @ vh
            del w, u, s, s_new, vh
            stats["mlp_reshaped"] += 1

        if (
            layer is not None
            and layer in late_layers
            and late_down_gain != 1.0
            and rest == "mlp.down_proj.weight"
        ):
            out = out.to(torch.float32) * late_down_gain
            stats["late_down_scaled"] += 1

        return out

    summary = stream_transform_checkpoint(base_dir, out_dir, tensor_fn, context)
    summary["transform"] = "slerp_spectral_fusion"
    summary["secondary_dir"] = str(secondary_dir)
    summary["params"] = {
        "secondary_dir": str(p["secondary_dir"]),
        "t_embed": t_embed,
        "t_attn": t_attn,
        "t_mlp": t_mlp,
        "t_norm": t_norm,
        "t_bias": t_bias,
        "mlp_gamma": mlp_gamma,
        "mlp_layers": sorted(mlp_layers),
        "late_layers": sorted(late_layers),
        "late_down_gain": late_down_gain,
    }
    summary["fusion_stats"] = stats
    return summary
