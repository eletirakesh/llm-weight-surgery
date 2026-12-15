"""Cross-Domain Transform N: Acoustic Standing-Wave DC-Mode Notch.

Inspired by Acoustic Physics (standing-wave DC-mode notch filtering):
For target modules in ``wave_layers`` (default ``14..22``) and ``wave_modules``
(default ``["o_proj", "down_proj"]``, protecting ``q_proj`` and
``input_layernorm``), computes the unweighted column-mean centroid
``m = mean(W, dim=1, keepdim=True)``, unit direction ``u = m / (||m||_2 + 1e-12)``,
and rank-1 DC standing-wave projection ``W_dc = u @ (u^T @ W)``. Subtracts
``alpha_dc * W_dc`` and rescales to conserve exact ``||W||_F``.

Enforces per-tensor ``max_rel_norm`` (default ``0.15``), preserves ``bfloat16``
via ``stream_transform_checkpoint``, and is an exact bit-for-bit identity at
defaults (``alpha_dc = 0.0``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_ALLOWED_WAVE_MODULES: frozenset[str] = frozenset(
    {"k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)

DEFAULTS: dict[str, Any] = {
    "wave_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22],
    "wave_modules": ["o_proj", "down_proj"],
    "alpha_dc": 0.0,
    "max_rel_norm": 0.15,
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
    if rest.startswith("self_attn."):
        return rest[len("self_attn."):-len(".weight")]
    if rest.startswith("mlp."):
        return rest[len("mlp."):-len(".weight")]
    return None


def _apply_dc_notch(w_fp32: Any, alpha_dc: float) -> tuple[Any, bool]:
    import torch

    m = w_fp32.mean(dim=1, keepdim=True)
    m_norm = torch.linalg.vector_norm(m)
    if float(m_norm.item()) <= 1e-12:
        del m, m_norm
        return w_fp32, False

    u = m / (m_norm + 1e-12)
    del m, m_norm
    w_dc = u @ (u.T @ w_fp32)
    del u

    orig_frob = torch.linalg.vector_norm(w_fp32)
    w_new = w_fp32 - alpha_dc * w_dc
    del w_dc

    new_frob = torch.linalg.vector_norm(w_new)
    if float(new_frob.item()) <= 1e-12 or float(orig_frob.item()) <= 0.0:
        del orig_frob, new_frob, w_new
        return w_fp32, False

    w_new = w_new * (orig_frob / new_frob)
    del orig_frob, new_frob
    return w_new, True


def _apply_trust_region(
    w_orig: Any,
    w_curr: Any,
    max_rel_norm: float,
) -> tuple[Any, float, bool]:
    import torch

    w_norm = float(torch.linalg.vector_norm(w_orig).item())
    delta = w_curr - w_orig
    d_norm = float(torch.linalg.vector_norm(delta).item())
    clipped = False
    if max_rel_norm > 0.0 and w_norm > 0.0 and d_norm > max_rel_norm * w_norm:
        scale = (max_rel_norm * w_norm) / d_norm
        w_curr = w_orig + delta * scale
        d_norm = max_rel_norm * w_norm
        clipped = True
    del delta
    rel_norm = (d_norm / w_norm) if w_norm > 0.0 else 0.0
    return w_curr, rel_norm, clipped


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply Acoustic Standing-Wave DC-Mode Notch filtering."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    wave_layers = _as_int_set(p["wave_layers"], "wave_layers")
    wave_modules = {str(m) for m in p["wave_modules"]}
    bad_mods = wave_modules - _ALLOWED_WAVE_MODULES
    if bad_mods:
        raise ValueError(
            f"Unsupported wave_modules {sorted(bad_mods)}; allowed: {sorted(_ALLOWED_WAVE_MODULES)}"
        )
    alpha_dc = _as_finite_float(p["alpha_dc"], "alpha_dc", min_val=0.0)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    do_wave_any = alpha_dc != 0.0 and bool(wave_layers) and bool(wave_modules)

    stats: dict[str, int] = {
        "dc_notched": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)
        mod_name = _module_name_for_weight(rest)
        if mod_name is None:
            stats["skipped"] += 1
            return tensor

        if not (do_wave_any and layer_idx in wave_layers and mod_name in wave_modules):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr, notched = _apply_dc_notch(w_orig, alpha_dc=alpha_dc)
        if not notched:
            del w_orig, w_curr
            stats["skipped"] += 1
            return tensor

        stats["dc_notched"] += 1
        w_curr, rel_norm, clipped = _apply_trust_region(
            w_orig, w_curr, max_rel_norm=max_rel_norm
        )
        if clipped:
            stats["clipped"] += 1
        rel_norms.append(rel_norm)

        del w_orig
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "acoustic_standing_wave"
    summary["params"] = {
        "wave_layers": sorted(wave_layers),
        "wave_modules": sorted(wave_modules),
        "alpha_dc": alpha_dc,
        "max_rel_norm": max_rel_norm,
    }
    summary["wave_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
