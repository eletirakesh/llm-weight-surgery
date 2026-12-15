"""Cross-Domain Transform U: Huberized Kurtosis Tempering & Inverse-Myelination Late-MLP Control.

Designed from statistical-mechanics log-barrier energy equalization and
probe-guided late-layer homeostasis:

1. **Smooth Log-Barrier Kurtosis Tempering** (``kurt_layers``, default
   ``19..25`` on ``mlp.down_proj.weight`` ``[d_model, d_ff]``):
   Computes column L2 norms ``r_i = ||W_down[:, i]||_2`` and ``cutoff =
   kurt_thresh * median(r)``. Leaves normal neurons (``r_i <= cutoff``)
   untouched and smoothly compresses extreme outlier spike columns via the
   ``C^1`` logarithmic barrier
   ``r'_i = cutoff + (cutoff / kurt_beta) * log(1 + kurt_beta * (r_i / cutoff - 1))``,
   rescaled to conserve exact ``||W_down||_F``.
2. **Inverse-Myelination Late-MLP RMS Damping** (``damp_layers``, default
   ``24..26`` on ``mlp.down_proj.weight``):
   Multiplies ``mlp.down_proj.weight`` by ``damp_gain`` (e.g. ``0.985 < 1.0``)
   to curb late-layer MLP RMS inflation and premature logit lock-in.
3. **Mid-Late ``o_proj`` Top-k Shortcut Spectral Notch** (``notch_layers``,
   default ``20..25`` on ``self_attn.o_proj.weight``, strictly excluding final
   readout layers such as ``L26``):
   Damps the top-``notch_k`` singular value(s) of ``o_proj`` by ``top1_damp``
   and rescales the spectrum to conserve exact ``||W_o||_F``, relieving
   over-concentrated attention entropy without distorting orthogonal modes.

Architecture-agnostic (no hardcoded hidden/head/layer sizes), multi-shard safe
via ``stream_transform_checkpoint``, protects ``q_proj``, ``k_proj``, ``v_proj``,
and all LayerNorms, enforces per-tensor ``max_rel_norm`` (default ``0.15``),
preserves ``bfloat16``, and is an exact bit-for-bit identity at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Smooth log-barrier kurtosis tempering on mlp.down_proj.weight
    "kurt_layers": [19, 20, 21, 22, 23, 24, 25],
    "kurt_beta": 0.0,
    "kurt_thresh": 1.25,
    # 2. Inverse-myelination late-MLP RMS damping on mlp.down_proj.weight
    "damp_layers": [24, 25, 26],
    "damp_gain": 1.0,
    # 3. Mid-late o_proj top-k shortcut spectral notch (conserving ||W_o||_F)
    "notch_layers": [20, 21, 22, 23, 24, 25],
    "notch_k": 1,
    "top1_damp": 1.0,
    # 4. Per-tensor trust-region cap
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


def _as_int(value: Any, name: str, min_val: int = 1) -> int:
    v = int(value)
    if v < min_val:
        raise ValueError(f"param {name!r} must be >= {min_val}, got {value!r}")
    return v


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


def _apply_log_barrier_kurtosis(
    w_down_fp32: Any,
    kurt_beta: float,
    kurt_thresh: float,
) -> tuple[Any, bool]:
    """Compress outlier down_proj column norms smoothly while conserving ||W||_F."""
    import torch

    orig_frob = float(torch.linalg.vector_norm(w_down_fp32).item())
    col_norms = torch.linalg.vector_norm(w_down_fp32, dim=0)
    med = float(torch.median(col_norms).item())
    if orig_frob <= 1e-12 or med <= 1e-12:
        del col_norms
        return w_down_fp32, False

    cutoff = kurt_thresh * med
    above = col_norms > cutoff
    if not bool(torch.any(above)):
        del col_norms, above
        return w_down_fp32, False

    excess = torch.clamp(col_norms / cutoff - 1.0, min=0.0)
    r_new = torch.where(
        above,
        cutoff + (cutoff / kurt_beta) * torch.log1p(kurt_beta * excess),
        col_norms,
    )
    scale = torch.where(
        col_norms > 1e-12,
        r_new / col_norms.clamp_min(1e-12),
        torch.ones_like(col_norms),
    )
    w_new = w_down_fp32 * scale.unsqueeze(0)
    del col_norms, above, excess, r_new, scale

    new_frob = float(torch.linalg.vector_norm(w_new).item())
    if new_frob <= 1e-12:
        del w_new
        return w_down_fp32, False

    w_new = w_new * (orig_frob / new_frob)
    return w_new, True


def _apply_o_proj_top_notch(
    w_o_fp32: Any,
    notch_k: int,
    top1_damp: float,
) -> tuple[Any, bool]:
    """Damp top-k singular values of o_proj while conserving exact ||W_o||_F."""
    import torch

    u, s, vh = torch.linalg.svd(w_o_fp32, full_matrices=False)
    n_sv = int(s.numel())
    k_eff = min(notch_k, max(n_sv - 1, 0))
    orig_frob = torch.linalg.vector_norm(s)
    if k_eff < 1 or float(orig_frob.item()) <= 1e-12:
        del u, s, vh, orig_frob
        return w_o_fp32, False

    s_new = s.clone()
    s_new[:k_eff] = s_new[:k_eff] * top1_damp
    new_frob = torch.linalg.vector_norm(s_new)
    if float(new_frob.item()) <= 1e-12:
        del u, s, vh, orig_frob, s_new, new_frob
        return w_o_fp32, False

    s_new = s_new * (orig_frob / new_frob)
    w_new = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, orig_frob, s_new, new_frob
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
    """Apply log-barrier kurtosis tempering, late-MLP RMS damping, and o_proj top-k notch."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    kurt_layers = _as_int_set(p["kurt_layers"], "kurt_layers")
    kurt_beta = _as_finite_float(p["kurt_beta"], "kurt_beta", min_val=0.0)
    kurt_thresh = _as_finite_float(p["kurt_thresh"], "kurt_thresh", min_val=0.0, strict_gt=True)

    damp_layers = _as_int_set(p["damp_layers"], "damp_layers")
    damp_gain = _as_finite_float(p["damp_gain"], "damp_gain", min_val=0.0, strict_gt=True)

    notch_layers = _as_int_set(p["notch_layers"], "notch_layers")
    notch_k = _as_int(p["notch_k"], "notch_k", min_val=1)
    top1_damp = _as_finite_float(p["top1_damp"], "top1_damp", min_val=0.0, max_val=2.0)

    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    do_kurt_any = kurt_beta > 0.0 and bool(kurt_layers)
    do_damp_any = damp_gain != 1.0 and bool(damp_layers)
    do_notch_any = top1_damp != 1.0 and bool(notch_layers)

    stats: dict[str, int] = {
        "down_kurt_tempered": 0,
        "down_rms_damped": 0,
        "o_proj_notched": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if not (do_kurt_any or do_damp_any or do_notch_any):
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)

        if rest == "mlp.down_proj.weight":
            do_kurt = do_kurt_any and layer_idx in kurt_layers
            do_damp = do_damp_any and layer_idx in damp_layers
            if not (do_kurt or do_damp):
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            w_curr = w_orig
            edited = False

            if do_kurt:
                w_next, ok = _apply_log_barrier_kurtosis(
                    w_curr, kurt_beta=kurt_beta, kurt_thresh=kurt_thresh
                )
                if ok:
                    w_curr = w_next
                    stats["down_kurt_tempered"] += 1
                    edited = True

            if do_damp:
                w_curr = w_curr * damp_gain
                stats["down_rms_damped"] += 1
                edited = True

            if not edited:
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

        if rest == "self_attn.o_proj.weight":
            if not (do_notch_any and layer_idx in notch_layers):
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            w_curr, ok = _apply_o_proj_top_notch(
                w_orig, notch_k=notch_k, top1_damp=top1_damp
            )
            if not ok:
                del w_orig, w_curr
                stats["skipped"] += 1
                return tensor

            w_curr, rel_norm, clipped = _apply_trust_region(
                w_orig, w_curr, max_rel_norm=max_rel_norm
            )
            if clipped:
                stats["clipped"] += 1
            rel_norms.append(rel_norm)
            stats["o_proj_notched"] += 1
            del w_orig
            return w_curr

        stats["skipped"] += 1
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "spectral_kurtosis_damping"
    summary["params"] = {
        "kurt_layers": sorted(kurt_layers),
        "kurt_beta": kurt_beta,
        "kurt_thresh": kurt_thresh,
        "damp_layers": sorted(damp_layers),
        "damp_gain": damp_gain,
        "notch_layers": sorted(notch_layers),
        "notch_k": notch_k,
        "top1_damp": top1_damp,
        "max_rel_norm": max_rel_norm,
    }
    summary["kurtosis_damp_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
