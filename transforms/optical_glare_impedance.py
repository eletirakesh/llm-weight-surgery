"""Optics/Waveguide-inspired HDR Glare Compression + Depth Impedance Matching transform."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LN_RE = re.compile(
    r"^model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight$"
)

DEFAULTS: dict[str, Any] = {
    "sigma_thresh": 0.0,
    "knee": 1.0,
    "smooth_alpha": 0.0,
    "include_final_norm": False,
}


def _collect_layer_norm_means(base_dir: Path) -> dict[str, dict[int, float]]:
    """Pass 1: read only 1D RMSNorm vectors across shards to compute per-layer means."""
    import torch
    from safetensors import safe_open

    means: dict[str, dict[int, float]] = {
        "input_layernorm": {},
        "post_attention_layernorm": {},
    }
    for shard_path in list_weight_files(base_dir):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = _LN_RE.match(key)
                if m is None:
                    continue
                layer_idx = int(m.group(1))
                norm_name = m.group(2)
                t = f.get_tensor(key)
                means[norm_name][layer_idx] = float(t.to(torch.float32).mean().item())
                del t
        gc.collect()
    return means


def _compute_binomial_targets(
    raw_means: dict[str, dict[int, float]],
    smooth_alpha: float,
) -> dict[str, dict[int, float]]:
    targets: dict[str, dict[int, float]] = {
        "input_layernorm": {},
        "post_attention_layernorm": {},
    }
    if smooth_alpha == 0.0:
        return targets

    for norm_name, layer_map in raw_means.items():
        if len(layer_map) < 3:
            continue
        max_idx = max(layer_map.keys())
        for l_idx in range(1, max_idx):
            if (l_idx - 1) in layer_map and l_idx in layer_map and (l_idx + 1) in layer_map:
                smoothed = (
                    0.25 * layer_map[l_idx - 1]
                    + 0.50 * layer_map[l_idx]
                    + 0.25 * layer_map[l_idx + 1]
                )
                targets[norm_name][l_idx] = (1.0 - smooth_alpha) * layer_map[l_idx] + smooth_alpha * smoothed
    return targets


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply HDR soft-knee glare compression and 3-point binomial depth impedance matching."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    sigma_thresh = float(p["sigma_thresh"])
    knee = float(p["knee"])
    smooth_alpha = float(p["smooth_alpha"])
    include_final_norm = bool(p["include_final_norm"])

    if sigma_thresh < 0.0:
        raise ValueError(f"sigma_thresh must be >= 0, got {sigma_thresh}")
    if knee <= 0.0:
        raise ValueError(f"knee must be > 0, got {knee}")

    base_path = Path(base_dir)
    raw_means = _collect_layer_norm_means(base_path)
    target_means = _compute_binomial_targets(raw_means, smooth_alpha)

    stats: dict[str, int] = {
        "norms_inspected": 0,
        "norms_modified": 0,
        "outliers_compressed": 0,
        "impedance_rescaled": 0,
    }

    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        m = _LN_RE.match(key)
        is_final = include_final_norm and key == "model.norm.weight"
        if m is None and not is_final:
            return tensor

        if sigma_thresh == 0.0 and smooth_alpha == 0.0:
            return tensor

        stats["norms_inspected"] += 1
        w = tensor.to(torch.float32).clone()
        modified = False

        if sigma_thresh > 0.0:
            abs_w = torch.abs(w)
            thresh = float(abs_w.mean().item()) + sigma_thresh * float(abs_w.std(unbiased=False).item())
            mask = abs_w > thresh
            n_out = int(mask.sum().item())
            if n_out > 0:
                excess = abs_w - thresh
                compressed = thresh + knee * torch.tanh(excess / knee)
                w = torch.where(mask, torch.sign(w) * compressed, w)
                stats["outliers_compressed"] += n_out
                modified = True
            del abs_w, mask

        if smooth_alpha != 0.0 and m is not None:
            layer_idx = int(m.group(1))
            norm_name = m.group(2)
            target = target_means.get(norm_name, {}).get(layer_idx)
            if target is not None:
                cur_mean = float(w.mean().item())
                if abs(cur_mean) > 1e-12:
                    w = w * (target / cur_mean)
                    stats["impedance_rescaled"] += 1
                    modified = True

        if modified:
            stats["norms_modified"] += 1
            return w
        del w
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "optical_glare_impedance"
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["glare_impedance_stats"] = stats
    return summary
