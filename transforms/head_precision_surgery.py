"""Theory 7: Weight-intrinsic head-adaptive spectral attention surgery.

Splits ``q_proj.weight`` and ``o_proj.weight`` per attention head using
``num_attention_heads`` and ``hidden_size`` from ``base_dir/config.json``,
classifies each head's SVD spectrum by ``top1_energy`` and ``norm_eff_rank``,
damps rank-1 collapsed heads, and sharpens overly diffuse heads while
preserving Frobenius norm (times ``diffuse_gain``).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q_proj|o_proj)\.weight$")

DEFAULTS: dict[str, Any] = {
    "layer_start": 0,
    "layer_end": 23,
    "target_modules": ["q_proj", "o_proj"],
    "collapse_thresh": 0.12,
    "collapse_damp": 0.75,
    "diffuse_thresh": 0.78,
    "diffuse_gamma": 1.12,
    "diffuse_gain": 1.05,
}


def _as_finite_float(value: Any, name: str, min_val: float = 0.0, strict_gt: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < min_val or (strict_gt and v == min_val):
        op = ">" if strict_gt else ">="
        raise ValueError(f"param {name!r} must be finite and {op} {min_val}, got {value!r}")
    return v


def _head_spectral_metrics(s: torch.Tensor) -> tuple[float, float]:
    """Return ``(top1_energy, norm_eff_rank)`` matching diagnostics/probe.py."""
    s_pos = torch.clamp(s, min=0.0)
    k = int(s_pos.numel())
    if k == 0:
        return 0.0, 0.0

    s2 = s_pos * s_pos
    total_energy = float(s2.sum().item())
    top1_energy = float(s2[0].item() / total_energy) if total_energy > 1e-24 else 0.0

    s_sum = float(s_pos.sum().item())
    if s_sum > 1e-12:
        p = s_pos / s_sum
        valid = p > 1e-12
        entropy = float(-(p[valid] * torch.log(p[valid])).sum().item())
        eff_rank = math.exp(entropy)
        norm_eff_rank = eff_rank / k
    else:
        norm_eff_rank = 0.0

    return top1_energy, norm_eff_rank


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = dict(DEFAULTS)
    p.update(params or {})

    cfg_path = Path(base_dir) / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {base_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    num_q_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_q_heads))
    hidden_size = int(cfg["hidden_size"])
    if num_q_heads <= 0 or num_kv_heads <= 0 or hidden_size <= 0:
        raise ValueError(f"Invalid attention dimensions in {cfg_path}")
    if hidden_size % num_q_heads != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) not divisible by num_attention_heads ({num_q_heads})"
        )
    head_dim = int(cfg.get("head_dim", hidden_size // num_q_heads))

    layer_start = int(p["layer_start"])
    layer_end = int(p["layer_end"])
    if layer_end < layer_start:
        raise ValueError("layer_end must be >= layer_start")

    target_modules = {str(m) for m in p["target_modules"]}
    unknown = target_modules - {"q_proj", "o_proj"}
    if unknown:
        raise ValueError(f"Unsupported target_modules {sorted(unknown)}; allowed: ['q_proj', 'o_proj']")

    collapse_thresh = _as_finite_float(p["collapse_thresh"], "collapse_thresh", min_val=0.0)
    collapse_damp = _as_finite_float(p["collapse_damp"], "collapse_damp", min_val=0.0)
    diffuse_thresh = _as_finite_float(p["diffuse_thresh"], "diffuse_thresh", min_val=0.0)
    diffuse_gamma = _as_finite_float(p["diffuse_gamma"], "diffuse_gamma", min_val=0.0, strict_gt=True)
    diffuse_gain = _as_finite_float(p["diffuse_gain"], "diffuse_gain", min_val=0.0)

    stats: dict[str, Any] = {
        "total_heads_inspected": 0,
        "collapsed_heads": 0,
        "diffuse_heads": 0,
        "untouched_heads": 0,
        "by_module": {
            "q_proj": {"collapsed": 0, "diffuse": 0, "untouched": 0},
            "o_proj": {"collapsed": 0, "diffuse": 0, "untouched": 0},
        },
    }

    @torch.no_grad()
    def _edit_head(w_h: torch.Tensor, mod_name: str) -> tuple[torch.Tensor, bool]:
        stats["total_heads_inspected"] += 1
        u, s, vh = torch.linalg.svd(w_h, full_matrices=False)
        top1_energy, norm_eff_rank = _head_spectral_metrics(s)
        changed = False

        if top1_energy > collapse_thresh:
            stats["collapsed_heads"] += 1
            stats["by_module"][mod_name]["collapsed"] += 1
            if collapse_damp != 1.0 and s.numel() > 0:
                w_out = w_h + (collapse_damp - 1.0) * s[0] * torch.outer(u[:, 0], vh[0, :])
                changed = True
            else:
                w_out = w_h
        elif norm_eff_rank > diffuse_thresh:
            stats["diffuse_heads"] += 1
            stats["by_module"][mod_name]["diffuse"] += 1
            if diffuse_gamma != 1.0 or diffuse_gain != 1.0:
                norm_orig = torch.linalg.vector_norm(s)
                s_new = s.clamp_min(0.0).pow(diffuse_gamma)
                norm_new = torch.linalg.vector_norm(s_new)
                if float(norm_new) > 0.0:
                    s_new = s_new * (norm_orig / norm_new)
                if diffuse_gain != 1.0:
                    s_new = s_new * diffuse_gain
                w_out = (u * s_new.unsqueeze(0)) @ vh
                changed = True
            else:
                w_out = w_h
        else:
            stats["untouched_heads"] += 1
            stats["by_module"][mod_name]["untouched"] += 1
            w_out = w_h

        del u, s, vh
        return w_out, changed

    @torch.no_grad()
    def tensor_fn(key: str, tensor: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        del orig_dtype
        m = _LAYER_RE.match(key)
        if m is None:
            return tensor
        layer = int(m.group(1))
        mod_name = m.group(2)
        if not (layer_start <= layer <= layer_end) or mod_name not in target_modules:
            return tensor

        any_changed = False
        if mod_name == "q_proj":
            expected_shape = (num_q_heads * head_dim, hidden_size)
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"{key} shape {tuple(tensor.shape)} != expected {expected_shape}")
            w_heads = tensor.to(torch.float32).reshape(num_q_heads, head_dim, hidden_size).clone()
            for h in range(num_q_heads):
                w_new, changed = _edit_head(w_heads[h], "q_proj")
                if changed:
                    w_heads[h] = w_new
                    any_changed = True
            return w_heads.reshape(num_q_heads * head_dim, hidden_size) if any_changed else tensor

        expected_shape = (hidden_size, num_q_heads * head_dim)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"{key} shape {tuple(tensor.shape)} != expected {expected_shape}")
        w_heads = tensor.to(torch.float32).reshape(hidden_size, num_q_heads, head_dim).clone()
        for h in range(num_q_heads):
            w_new, changed = _edit_head(w_heads[:, h, :], "o_proj")
            if changed:
                w_heads[:, h, :] = w_new
                any_changed = True
        return w_heads.reshape(hidden_size, num_q_heads * head_dim) if any_changed else tensor

    summary = stream_transform_checkpoint(base_dir, out_dir, tensor_fn, context)
    summary["transform"] = "head_precision_surgery"
    summary["architecture"] = {
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "hidden_size": hidden_size,
        "head_dim": head_dim,
    }
    summary["params"] = {
        "layer_start": layer_start,
        "layer_end": layer_end,
        "target_modules": sorted(target_modules),
        "collapse_thresh": collapse_thresh,
        "collapse_damp": collapse_damp,
        "diffuse_thresh": diffuse_thresh,
        "diffuse_gamma": diffuse_gamma,
        "diffuse_gain": diffuse_gain,
    }
    summary["head_stats"] = stats
    return summary
