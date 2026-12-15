"""Theory 2: spectral-filtered, orthogonal task-vector injection from a secondary model.

For each matching tensor pair (base, secondary) the delta dW = W_sec - W_base is
(1) projected off the top-k left singular subspace of W_base, (2) optionally
SVD-denoised to a fraction of its rank, (3) scaled by alpha, and (4) norm-clipped to
``max_rel_norm * ||W_base||_F``.  Only one tensor pair is held in RAM at a time
(secondary tensors are read through short-lived ``safe_open`` handles).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from config import ROOT
from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "secondary_dir": "models/secondary/coder",
    "layer_start": 6,
    "layer_end": 21,
    "outside_scale": 0.0,
    "attn_alpha": 0.35,
    "mlp_alpha": 0.35,
    "norm_alpha": 0.0,
    "embed_alpha": 0.0,
    "bias_alpha": 0.0,
    "ortho_proj_k": 32,
    "svd_rank_frac": 0.5,
    "max_rel_norm": 0.35,
}


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return p


def _build_key_map(model_dir: Path) -> dict[str, Path]:
    """Map tensor key -> shard path, opening each shard only to read its key list."""
    key_map: dict[str, Path] = {}
    for shard in list_weight_files(model_dir):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard
    return key_map


def _get_tensor(shard: Path, key: str) -> torch.Tensor:
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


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
    outside_scale = float(p["outside_scale"])
    attn_alpha = float(p["attn_alpha"])
    mlp_alpha = float(p["mlp_alpha"])
    norm_alpha = float(p["norm_alpha"])
    embed_alpha = float(p["embed_alpha"])
    bias_alpha = float(p["bias_alpha"])
    ortho_k = int(p["ortho_proj_k"])
    rank_frac = float(p["svd_rank_frac"])
    max_rel = float(p["max_rel_norm"])
    if not (0.0 < rank_frac <= 1.0):
        raise ValueError("svd_rank_frac must be in (0, 1]")
    if max_rel <= 0 or not math.isfinite(max_rel):
        raise ValueError("max_rel_norm must be a positive finite number")
    if layer_end < layer_start:
        raise ValueError("layer_end must be >= layer_start")

    sec_map = _build_key_map(secondary_dir)

    stats = {
        "injected": 0,
        "skipped_no_match": 0,
        "skipped_shape_mismatch": 0,
        "skipped_zero_alpha": 0,
        "clipped": 0,
    }
    rel_norms: list[float] = []

    def alpha_for(key: str, tensor: torch.Tensor) -> float:
        m = _LAYER_RE.match(key)
        if m is None:
            if "embed_tokens" in key or key.startswith("lm_head"):
                return embed_alpha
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

    @torch.no_grad()
    def tensor_fn(key: str, tensor: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        alpha = alpha_for(key, tensor)
        if alpha == 0.0:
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

        w_base = tensor.to(torch.float32)
        dw = sec.to(torch.float32) - w_base
        del sec

        is_matrix = dw.ndim == 2 and "embed_tokens" not in key and not key.startswith("lm_head")
        if is_matrix:
            if ortho_k > 0:
                u, _, _ = torch.linalg.svd(w_base, full_matrices=False)
                k = min(ortho_k, u.shape[1])
                uk = u[:, :k].contiguous()
                del u
                dw = dw - uk @ (uk.T @ dw)
                del uk
            if rank_frac < 1.0:
                ud, sd, vhd = torch.linalg.svd(dw, full_matrices=False)
                r = max(1, int(min(dw.shape) * rank_frac))
                dw = (ud[:, :r] * sd[:r].unsqueeze(0)) @ vhd[:r, :]
                del ud, sd, vhd

        delta = dw * alpha
        del dw
        base_norm = float(torch.linalg.vector_norm(w_base))
        delta_norm = float(torch.linalg.vector_norm(delta))
        limit = max_rel * base_norm
        if base_norm > 0 and delta_norm > limit:
            delta = delta * (limit / delta_norm)
            delta_norm = limit
            stats["clipped"] += 1
        if base_norm > 0:
            rel_norms.append(delta_norm / base_norm)
        stats["injected"] += 1
        out = w_base + delta
        del delta, w_base
        return out

    summary = stream_transform_checkpoint(base_dir, out_dir, tensor_fn, context)
    summary["transform"] = "orthogonal_coder_inject"
    summary["secondary_dir"] = str(secondary_dir)
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["inject_stats"] = stats
    if rel_norms:
        summary["rel_delta_norm"] = {
            "mean": sum(rel_norms) / len(rel_norms),
            "max": max(rel_norms),
        }
    return summary
