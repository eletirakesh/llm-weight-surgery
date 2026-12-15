"""Control-Theory Kalman Innovation Gain Scheduling + RG Inter-Layer Smoothing.

Addresses two pathologies observed in ``diagnostics/baseline_probe.json`` and
``diagnostics/best_dev_traces.json``:
1. State-tracking variable swaps and attention aliasing across entity tokens
   (Kalman observation damping on early ``q_proj``/``k_proj`` + innovation-subspace
   transport boosting on mid-layer ``v_proj``/``o_proj``).
2. Inter-layer variance/kurtosis shocks (3-layer Renormalization-Group binomial
   smoothing ``(1 - rg_eps) * W_l + 0.5 * rg_eps * (W_{l-1} + W_{l+1})`` across
   matching adjacent-layer weights with bounded on-demand shard reads).

Handles Qwen2.5 GQA tensor shapes safely (``q_proj``/``o_proj`` ``[896, 896]``,
``k_proj``/``v_proj`` ``[128, 896]``, ``down_proj`` ``[896, 4864]``,
``gate_proj``/``up_proj`` ``[4864, 896]``, 1D norms ``[896]``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_ALLOWED_INNOV_MODULES: frozenset[str] = frozenset({"v_proj", "o_proj", "q_proj", "k_proj"})
_ALLOWED_RG_MODULES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "input_layernorm",
        "post_attention_layernorm",
    }
)

DEFAULTS: dict[str, Any] = {
    # 1. Early Kalman observation-noise damping (q_proj, k_proj)
    "obs_layers": [0, 1, 2, 3, 4],
    "obs_top1_damp": 0.90,
    "obs_qk_gain": 1.0,
    # 2. Mid-layer Kalman innovation-subspace transport (v_proj, o_proj)
    "innov_layer_start": 8,
    "innov_layer_end": 17,
    "innov_modules": ["v_proj", "o_proj"],
    "innov_suppress_k": 1,
    "innov_dom_damp": 0.50,
    "innov_boost": 1.15,
    "innov_gamma": 1.0,
    "preserve_frobenius": True,
    "innov_total_gain": 1.0,
    # 3. RG inter-layer impedance smoothing
    "rg_layer_start": 1,
    "rg_layer_end": 22,
    "rg_modules": ["o_proj", "down_proj", "input_layernorm", "post_attention_layernorm"],
    "rg_eps": 0.06,
    # Per-tensor Frobenius trust-region cap
    "max_rel_norm": 0.25,
}


def _as_int_set(value: Any, name: str) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    if isinstance(value, (list, tuple, set)):
        return {int(v) for v in value}
    raise ValueError(f"param {name!r} must be a list of ints, got {type(value).__name__}")


def _as_finite_float(
    value: Any,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_gt: bool = False,
) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"param {name!r} must be finite, got {value!r}")
    if min_val is not None and (v < min_val or (strict_gt and v == min_val)):
        op = ">" if strict_gt else ">="
        raise ValueError(f"param {name!r} must be {op} {min_val}, got {value!r}")
    if max_val is not None and v > max_val:
        raise ValueError(f"param {name!r} must be <= {max_val}, got {value!r}")
    return v


def _module_name_for_weight(rest: str) -> str | None:
    if not rest.endswith(".weight"):
        return None
    if rest in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        return rest[:-len(".weight")]
    if rest.startswith("self_attn."):
        return rest[len("self_attn."):-len(".weight")]
    if rest.startswith("mlp."):
        return rest[len("mlp."):-len(".weight")]
    return None


def _index_shards(base_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    key_map: dict[str, Path] = {}
    for shard_path in list_weight_files(base_dir):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard_path
    return key_map


def _read_tensor(key_map: dict[str, Path], key: str) -> Any:
    from safetensors import safe_open

    shard = key_map.get(key)
    if shard is None:
        return None
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def _apply_innovation_transport(
    w_fp32: Any,
    suppress_k: int,
    dom_damp: float,
    boost: float,
    gamma: float,
    preserve_frobenius: bool,
    total_gain: float,
) -> Any:
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    n_sv = int(s.numel())
    if n_sv == 0:
        del u, s, vh
        return w_fp32

    k_dom = min(max(0, suppress_k), max(0, n_sv - 1))
    orig_norm = torch.linalg.vector_norm(s)
    s_new = s.clamp_min(0.0).clone()

    if k_dom > 0 and dom_damp != 1.0:
        s_new[:k_dom] = s_new[:k_dom] * dom_damp
    if k_dom < n_sv and (gamma != 1.0 or boost != 1.0):
        innov = s_new[k_dom:]
        if gamma != 1.0:
            innov = innov.pow(gamma)
        if boost != 1.0:
            innov = innov * boost
        s_new[k_dom:] = innov

    if preserve_frobenius:
        new_norm = torch.linalg.vector_norm(s_new)
        if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
            s_new = s_new * (orig_norm / new_norm)
    if total_gain != 1.0:
        s_new = s_new * total_gain

    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm
    return out


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply Kalman innovation gain scheduling and RG inter-layer impedance smoothing."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    obs_layers = _as_int_set(p["obs_layers"], "obs_layers")
    obs_top1_damp = _as_finite_float(p["obs_top1_damp"], "obs_top1_damp", min_val=0.0)
    obs_qk_gain = _as_finite_float(p["obs_qk_gain"], "obs_qk_gain", min_val=0.0, strict_gt=True)
    obs_qk_mult = math.sqrt(obs_qk_gain)

    innov_start = int(p["innov_layer_start"])
    innov_end = int(p["innov_layer_end"])
    if innov_end < innov_start:
        raise ValueError("innov_layer_end must be >= innov_layer_start")
    innov_modules = {str(m) for m in p["innov_modules"]}
    bad_innov = innov_modules - _ALLOWED_INNOV_MODULES
    if bad_innov:
        raise ValueError(f"Unsupported innov_modules {sorted(bad_innov)}; allowed: {sorted(_ALLOWED_INNOV_MODULES)}")

    innov_suppress_k = int(p["innov_suppress_k"])
    if innov_suppress_k < 0:
        raise ValueError(f"innov_suppress_k must be >= 0, got {innov_suppress_k!r}")
    innov_dom_damp = _as_finite_float(p["innov_dom_damp"], "innov_dom_damp", min_val=0.0)
    innov_boost = _as_finite_float(p["innov_boost"], "innov_boost", min_val=0.0)
    innov_gamma = _as_finite_float(p["innov_gamma"], "innov_gamma", min_val=0.0, strict_gt=True)
    preserve_frobenius = bool(p["preserve_frobenius"])
    innov_total_gain = _as_finite_float(p["innov_total_gain"], "innov_total_gain", min_val=0.0)

    rg_start = int(p["rg_layer_start"])
    rg_end = int(p["rg_layer_end"])
    if rg_end < rg_start:
        raise ValueError("rg_layer_end must be >= rg_layer_start")
    rg_modules = {str(m) for m in p["rg_modules"]}
    bad_rg = rg_modules - _ALLOWED_RG_MODULES
    if bad_rg:
        raise ValueError(f"Unsupported rg_modules {sorted(bad_rg)}; allowed: {sorted(_ALLOWED_RG_MODULES)}")
    rg_eps = _as_finite_float(p["rg_eps"], "rg_eps", min_val=0.0, max_val=1.0)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    key_map = _index_shards(base_path) if rg_eps > 0.0 and rg_modules else {}

    innov_active = bool(
        innov_modules
        and (
            (innov_suppress_k > 0 and innov_dom_damp != 1.0)
            or innov_boost != 1.0
            or innov_gamma != 1.0
            or innov_total_gain != 1.0
        )
    )

    stats: dict[str, int] = {
        "rg_smoothed": 0,
        "obs_top1_damped": 0,
        "obs_qk_scaled": 0,
        "innov_transported": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        m = _LAYER_RE.match(key)
        if m is None:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)
        mod_weight = _module_name_for_weight(rest)

        do_rg = (
            rg_eps > 0.0
            and mod_weight is not None
            and mod_weight in rg_modules
            and rg_start <= layer_idx <= rg_end
        )
        do_obs_weight = layer_idx in obs_layers and mod_weight in ("q_proj", "k_proj") and (
            obs_top1_damp != 1.0 or obs_qk_mult != 1.0
        )
        do_obs_bias = (
            layer_idx in obs_layers
            and obs_qk_mult != 1.0
            and rest in ("self_attn.q_proj.bias", "self_attn.k_proj.bias")
        )
        do_innov = (
            innov_active
            and mod_weight is not None
            and mod_weight in innov_modules
            and innov_start <= layer_idx <= innov_end
            and tensor.ndim == 2
        )

        if not (do_rg or do_obs_weight or do_obs_bias or do_innov):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w = w_orig.clone()
        modified = False

        # Stage 1: Renormalization-Group 3-layer binomial smoothing
        if do_rg:
            prev_key = f"model.layers.{layer_idx - 1}.{rest}"
            next_key = f"model.layers.{layer_idx + 1}.{rest}"
            w_prev = _read_tensor(key_map, prev_key)
            w_next = _read_tensor(key_map, next_key)
            if (
                w_prev is not None
                and w_next is not None
                and w_prev.shape == w.shape
                and w_next.shape == w.shape
            ):
                wp = w_prev.to(torch.float32)
                wn = w_next.to(torch.float32)
                w = (1.0 - rg_eps) * w + (0.5 * rg_eps) * (wp + wn)
                del wp, wn
                stats["rg_smoothed"] += 1
                modified = True
            del w_prev, w_next

        # Stage 2a: Early Kalman observation-noise damping (q_proj, k_proj)
        if do_obs_bias:
            w = w * obs_qk_mult
            stats["obs_qk_scaled"] += 1
            modified = True
        elif do_obs_weight:
            if obs_qk_mult != 1.0:
                w = w * obs_qk_mult
                stats["obs_qk_scaled"] += 1
                modified = True
            if obs_top1_damp != 1.0 and w.ndim == 2:
                u, s, vh = torch.linalg.svd(w, full_matrices=False)
                if s.numel() > 0:
                    w = w + (obs_top1_damp - 1.0) * s[0] * torch.outer(u[:, 0], vh[0, :])
                    stats["obs_top1_damped"] += 1
                    modified = True
                del u, s, vh

        # Stage 2b: Mid-layer Kalman innovation-subspace transport (v_proj, o_proj)
        if do_innov:
            w = _apply_innovation_transport(
                w,
                suppress_k=innov_suppress_k,
                dom_damp=innov_dom_damp,
                boost=innov_boost,
                gamma=innov_gamma,
                preserve_frobenius=preserve_frobenius,
                total_gain=innov_total_gain,
            )
            stats["innov_transported"] += 1
            modified = True

        if not modified:
            del w, w_orig
            stats["skipped"] += 1
            return tensor

        delta = w - w_orig
        w_norm = float(torch.linalg.vector_norm(w_orig).item())
        d_norm = float(torch.linalg.vector_norm(delta).item())
        if max_rel_norm > 0.0 and w_norm > 0.0 and d_norm > max_rel_norm * w_norm:
            scale = (max_rel_norm * w_norm) / d_norm
            w = w_orig + delta * scale
            d_norm = max_rel_norm * w_norm
            stats["clipped"] += 1
        if w_norm > 0.0:
            rel_norms.append(d_norm / w_norm)

        del delta, w_orig
        return w

    summary = stream_transform_checkpoint(
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "control_kalman_damping"
    summary["params"] = {
        "obs_layers": sorted(obs_layers),
        "obs_top1_damp": obs_top1_damp,
        "obs_qk_gain": obs_qk_gain,
        "innov_layer_start": innov_start,
        "innov_layer_end": innov_end,
        "innov_modules": sorted(innov_modules),
        "innov_suppress_k": innov_suppress_k,
        "innov_dom_damp": innov_dom_damp,
        "innov_boost": innov_boost,
        "innov_gamma": innov_gamma,
        "preserve_frobenius": preserve_frobenius,
        "innov_total_gain": innov_total_gain,
        "rg_layer_start": rg_start,
        "rg_layer_end": rg_end,
        "rg_modules": sorted(rg_modules),
        "rg_eps": rg_eps,
        "max_rel_norm": max_rel_norm,
    }
    summary["kalman_rg_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
