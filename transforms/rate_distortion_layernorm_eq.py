"""Cross-Domain Transform J: Rate-Distortion LayerNorm Equalization + GQA Symplectic Coupling.

Inspired by Rate-Distortion Theory (power-law compression of outlier LayerNorm
gain channels to suppress pre-MLP kurtosis spikes) and Hamiltonian Mechanics
(exact ``det=1`` 2x2 symplectic phase-space rotation across paired GQA head
output slices in ``o_proj``):

1. **Rate-Distortion Post-Attention LayerNorm Equalization** (``ln_layers``,
   default ``14..22`` on ``post_attention_layernorm.weight``):
   Applies power-law compression ``sign(g) * cutoff * (|g| / cutoff)^ln_power``
   for outlier dimensions above ``cutoff = ln_thresh * median(|g|)`` (default
   ``ln_thresh=1.2``), rescaled to conserve exact ``||g||_2``.
2. **GQA-Group Symplectic Phase-Space Coupling** (``symp_layers``, default
   ``16..22`` on ``self_attn.o_proj.weight``):
   Applies an exact ``det=1`` 2x2 symplectic rotation ``J(symp_theta)`` across
   paired head-output slices within each GQA KV group (protecting ``q_proj``),
   conserving exact Frobenius norm, singular values, and phase-space volume.
3. **Optional Refractory Temperature Margin**:
   Scales ``model.norm.weight`` by ``final_norm_scale`` (default ``1.0``),
   enforces per-tensor ``max_rel_norm`` (default ``0.20``), preserves
   ``bfloat16`` via ``stream_transform_checkpoint``, and is an exact identity
   at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Rate-Distortion Post-Attention LayerNorm Equalization
    "ln_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22],
    "ln_power": 1.0,
    "ln_thresh": 1.2,
    # 2. GQA-Group Symplectic Phase-Space Coupling on o_proj
    "symp_layers": [16, 17, 18, 19, 20, 21, 22],
    "symp_theta": 0.0,
    "num_heads": 14,
    "num_kv_heads": 2,
    # 3. Optional Refractory Temperature Margin
    "final_norm_scale": 1.0,
    # 4. Trust-region cap
    "max_rel_norm": 0.20,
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


def _apply_layernorm_equalization(
    g_fp32: Any,
    ln_power: float,
    ln_thresh: float,
) -> tuple[Any, bool]:
    import torch

    abs_g = g_fp32.abs()
    med = torch.median(abs_g)
    if float(med.item()) <= 1e-12:
        del abs_g, med
        return g_fp32, False

    cutoff = ln_thresh * med
    outlier_mask = abs_g > cutoff
    if not bool(torch.any(outlier_mask)):
        del abs_g, med, cutoff, outlier_mask
        return g_fp32, False

    orig_norm = torch.linalg.vector_norm(g_fp32)
    ratio = (abs_g / cutoff.clamp_min(1e-12)).clamp_min(1e-12)
    compressed = cutoff * ratio.pow(ln_power)
    mag_new = torch.where(outlier_mask, compressed, abs_g)
    g_new = torch.sign(g_fp32) * mag_new

    new_norm = torch.linalg.vector_norm(g_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        g_new = g_new * (orig_norm / new_norm)

    del abs_g, med, cutoff, outlier_mask, orig_norm, ratio, compressed, mag_new, new_norm
    return g_new, True


def _apply_gqa_symplectic_coupling(
    w_fp32: Any,
    symp_theta: float,
    num_heads: int,
    num_kv_heads: int,
) -> tuple[Any, bool]:
    rows, cols = w_fp32.shape
    if cols % num_heads != 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"o_proj cols ({cols}) must be divisible by num_heads ({num_heads}) "
            f"and num_heads by num_kv_heads ({num_kv_heads})"
        )

    head_dim = cols // num_heads
    heads_per_group = num_heads // num_kv_heads
    c = math.cos(symp_theta)
    s = math.sin(symp_theta)

    if heads_per_group >= 2:
        heads = w_fp32.reshape(rows, num_heads, head_dim).clone()
        for g in range(num_kv_heads):
            start = g * heads_per_group
            for offset in range(0, heads_per_group - 1, 2):
                a = start + offset
                b = a + 1
                h_a = heads[:, a, :].clone()
                h_b = heads[:, b, :].clone()
                heads[:, a, :] = c * h_a - s * h_b
                heads[:, b, :] = s * h_a + c * h_b
                del h_a, h_b
        out = heads.reshape(rows, cols).contiguous()
        del heads
        return out, True

    if head_dim >= 2 and head_dim % 2 == 0:
        pairs = w_fp32.reshape(rows, num_heads, head_dim // 2, 2).clone()
        x0 = pairs[..., 0].clone()
        x1 = pairs[..., 1].clone()
        pairs[..., 0] = c * x0 - s * x1
        pairs[..., 1] = s * x0 + c * x1
        del x0, x1
        out = pairs.reshape(rows, cols).contiguous()
        del pairs
        return out, True

    return w_fp32, False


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
    """Apply Rate-Distortion LayerNorm equalization and GQA symplectic o_proj coupling."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    ln_layers = _as_int_set(p["ln_layers"], "ln_layers")
    ln_power = _as_finite_float(p["ln_power"], "ln_power", min_val=0.0, strict_gt=True)
    ln_thresh = _as_finite_float(p["ln_thresh"], "ln_thresh", min_val=0.0, strict_gt=True)

    symp_layers = _as_int_set(p["symp_layers"], "symp_layers")
    symp_theta = _as_finite_float(p["symp_theta"], "symp_theta")
    num_heads = int(p["num_heads"])
    num_kv_heads = int(p["num_kv_heads"])
    if num_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(
            f"num_heads ({num_heads}) and num_kv_heads ({num_kv_heads}) must be positive"
        )

    final_norm_scale = _as_finite_float(
        p["final_norm_scale"], "final_norm_scale", min_val=0.0, strict_gt=True
    )
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    do_ln_any = ln_power != 1.0 and bool(ln_layers)
    do_symp_any = symp_theta != 0.0 and bool(symp_layers)

    stats: dict[str, int] = {
        "ln_equalized": 0,
        "symplectic_coupled": 0,
        "final_norm_scaled": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if key == "model.norm.weight":
            if final_norm_scale != 1.0:
                w_orig = tensor.to(torch.float32)
                w_curr = w_orig * final_norm_scale
                w_curr, rel_norm, clipped = _apply_trust_region(
                    w_orig, w_curr, max_rel_norm=max_rel_norm
                )
                if clipped:
                    stats["clipped"] += 1
                rel_norms.append(rel_norm)
                stats["final_norm_scaled"] += 1
                del w_orig
                return w_curr
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)

        do_ln = (
            do_ln_any
            and tensor.ndim == 1
            and layer_idx in ln_layers
            and rest == "post_attention_layernorm.weight"
        )
        do_symp = (
            do_symp_any
            and tensor.ndim == 2
            and layer_idx in symp_layers
            and rest == "self_attn.o_proj.weight"
        )

        if not (do_ln or do_symp):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        modified = False

        if do_ln:
            w_curr, eq_ok = _apply_layernorm_equalization(
                w_orig, ln_power=ln_power, ln_thresh=ln_thresh
            )
            if eq_ok:
                stats["ln_equalized"] += 1
                modified = True
        else:
            w_curr, symp_ok = _apply_gqa_symplectic_coupling(
                w_orig,
                symp_theta=symp_theta,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
            )
            if symp_ok:
                stats["symplectic_coupled"] += 1
                modified = True

        if not modified:
            del w_orig, w_curr
            stats["skipped"] += 1
            return tensor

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
    summary["transform"] = "rate_distortion_layernorm_eq"
    summary["params"] = {
        "ln_layers": sorted(ln_layers),
        "ln_power": ln_power,
        "ln_thresh": ln_thresh,
        "symp_layers": sorted(symp_layers),
        "symp_theta": symp_theta,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "final_norm_scale": final_norm_scale,
        "max_rel_norm": max_rel_norm,
    }
    summary["rd_symplectic_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
