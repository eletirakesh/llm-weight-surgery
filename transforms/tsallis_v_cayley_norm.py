"""Cross-Domain Transform K: Input-LN Rate-Distortion + Tsallis Down-Proj + Per-KV-Head SO(d_h) Cayley Value Flow.

Targets the Wave 13 pathologies identified in ``exp73_probe.json``:
1. **Input-LN Rate-Distortion Equalization** (``in_ln_layers``, default ``12..21``
   on ``input_layernorm.weight``):
   Applies continuous power-law compression
   ``sign(g) * thr * (|g| / thr)^in_ln_power`` for outlier dimensions above
   ``thr = in_ln_thresh * median(|g|)``, rescaled to conserve exact ``||g||_2``.
2. **Tsallis Spectral Entropy Tempering** (``tsallis_layers``, default ``15..21``
   on ``mlp.down_proj.weight``):
   Raises singular values to ``tsallis_alpha`` and rescales to conserve exact
   ``||W||_F``, tempering L16/L21 MLP kurtosis spikes without disturbing
   ``gate_proj``/``up_proj`` coupling.
3. **Per-KV-Head SO(head_dim) Cayley Value Flow** (``v_cayley_layers``, default
   ``14..21`` on ``self_attn.v_proj.weight``):
   For each KV head ``W_h`` of shape ``[head_dim, hidden_size]``, builds the
   intrinsic skew-symmetric generator ``A_skew = 0.5 * (A_raw - A_raw^T)`` from
   ``A_raw = W_h[:, :half] @ W_h[:, half:2*half].T``, normalizes by its spectral
   norm, solves the exact Cayley transform
   ``Q_h = (I - 0.5 * v_cayley_t * A)^{-1} (I + 0.5 * v_cayley_t * A)``, and
   applies ``Q_h @ W_h`` — conserving exact per-head singular values and
   Frobenius norm while leaving ``q_proj``/``k_proj``/``o_proj`` untouched.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Input-LN Rate-Distortion Equalization
    "in_ln_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "in_ln_power": 1.0,
    "in_ln_thresh": 1.2,
    # 2. down_proj Tsallis Spectral Entropy Tempering
    "tsallis_layers": [15, 16, 17, 18, 19, 20, 21],
    "tsallis_alpha": 1.0,
    # 3. Per-KV-Head SO(head_dim) Cayley Value Flow
    "v_cayley_layers": [14, 15, 16, 17, 18, 19, 20, 21],
    "v_cayley_t": 0.0,
    "num_kv_heads": 2,
    # 4. Trust-region cap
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


def _apply_input_ln_equalization(
    g_fp32: Any,
    in_ln_power: float,
    in_ln_thresh: float,
) -> tuple[Any, bool]:
    import torch

    abs_g = g_fp32.abs()
    med = torch.median(abs_g).clamp(min=1e-12)
    thr = in_ln_thresh * med
    outlier_mask = abs_g > thr
    if not bool(torch.any(outlier_mask)):
        del abs_g, med, thr, outlier_mask
        return g_fp32, False

    orig_norm = torch.linalg.vector_norm(g_fp32)
    ratio = (abs_g / thr.clamp(min=1e-12)).clamp(min=1e-12)
    compressed = torch.sign(g_fp32) * thr * ratio.pow(in_ln_power)
    g_new = torch.where(outlier_mask, compressed, g_fp32)

    new_norm = torch.linalg.vector_norm(g_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        g_new = g_new * (orig_norm / new_norm)

    del abs_g, med, thr, outlier_mask, orig_norm, ratio, compressed, new_norm
    return g_new, True


def _apply_tsallis_tempering(w_fp32: Any, tsallis_alpha: float) -> tuple[Any, bool]:
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    if s.numel() == 0:
        del u, s, vh
        return w_fp32, False

    orig_norm = torch.linalg.vector_norm(s)
    s_new = s.clamp(min=1e-12).pow(tsallis_alpha)
    new_norm = torch.linalg.vector_norm(s_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        s_new = s_new * (orig_norm / new_norm)

    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, orig_norm, s_new, new_norm
    return out, True


def _apply_v_cayley_flow(
    w_fp32: Any,
    v_cayley_t: float,
    num_kv_heads: int,
) -> tuple[Any, bool]:
    import torch

    out_dim, hidden_size = w_fp32.shape
    if out_dim % num_kv_heads != 0:
        raise ValueError(
            f"v_proj out_dim ({out_dim}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    half = hidden_size // 2
    if half == 0:
        return w_fp32, False

    head_dim = out_dim // num_kv_heads
    heads = w_fp32.reshape(num_kv_heads, head_dim, hidden_size)
    heads_out = heads.clone()
    eye = torch.eye(head_dim, dtype=torch.float32, device=w_fp32.device)
    any_modified = False

    for h in range(num_kv_heads):
        w_h = heads[h]
        a_raw = w_h[:, :half] @ w_h[:, half : 2 * half].T
        a_skew = 0.5 * (a_raw - a_raw.T)
        del a_raw

        s_max = torch.linalg.svdvals(a_skew)[0]
        if float(s_max.item()) <= 1e-12:
            del a_skew, s_max
            continue

        a = a_skew / s_max
        del a_skew, s_max

        half_t_a = (0.5 * v_cayley_t) * a
        del a
        q_h = torch.linalg.solve(eye - half_t_a, eye + half_t_a)
        del half_t_a

        heads_out[h] = q_h @ w_h
        del q_h
        any_modified = True

    del eye
    if not any_modified:
        del heads_out
        return w_fp32, False

    out = heads_out.reshape(out_dim, hidden_size).contiguous()
    del heads_out
    return out, True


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
    """Apply Input-LN equalization, down_proj Tsallis tempering, and per-KV-head Cayley flow."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    in_ln_layers = _as_int_set(p["in_ln_layers"], "in_ln_layers")
    in_ln_power = _as_finite_float(p["in_ln_power"], "in_ln_power", min_val=0.0, strict_gt=True)
    in_ln_thresh = _as_finite_float(p["in_ln_thresh"], "in_ln_thresh", min_val=0.0, strict_gt=True)

    tsallis_layers = _as_int_set(p["tsallis_layers"], "tsallis_layers")
    tsallis_alpha = _as_finite_float(
        p["tsallis_alpha"], "tsallis_alpha", min_val=0.0, strict_gt=True
    )

    v_cayley_layers = _as_int_set(p["v_cayley_layers"], "v_cayley_layers")
    v_cayley_t = _as_finite_float(p["v_cayley_t"], "v_cayley_t")
    num_kv_heads = int(p["num_kv_heads"])
    if num_kv_heads <= 0:
        raise ValueError(f"num_kv_heads ({num_kv_heads}) must be positive")

    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    do_in_ln_any = in_ln_power != 1.0 and bool(in_ln_layers)
    do_tsallis_any = tsallis_alpha != 1.0 and bool(tsallis_layers)
    do_v_cayley_any = v_cayley_t != 0.0 and bool(v_cayley_layers)

    stats: dict[str, int] = {
        "in_ln_equalized": 0,
        "tsallis_tempered": 0,
        "v_cayley_flowed": 0,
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

        do_in_ln = (
            do_in_ln_any
            and tensor.ndim == 1
            and layer_idx in in_ln_layers
            and rest == "input_layernorm.weight"
        )
        do_tsallis = (
            do_tsallis_any
            and tensor.ndim == 2
            and layer_idx in tsallis_layers
            and rest == "mlp.down_proj.weight"
        )
        do_v_cayley = (
            do_v_cayley_any
            and tensor.ndim == 2
            and layer_idx in v_cayley_layers
            and rest == "self_attn.v_proj.weight"
        )

        if not (do_in_ln or do_tsallis or do_v_cayley):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        modified = False

        if do_in_ln:
            w_curr, ok = _apply_input_ln_equalization(
                w_orig, in_ln_power=in_ln_power, in_ln_thresh=in_ln_thresh
            )
            if ok:
                stats["in_ln_equalized"] += 1
                modified = True
        elif do_tsallis:
            w_curr, ok = _apply_tsallis_tempering(w_orig, tsallis_alpha=tsallis_alpha)
            if ok:
                stats["tsallis_tempered"] += 1
                modified = True
        else:
            w_curr, ok = _apply_v_cayley_flow(
                w_orig, v_cayley_t=v_cayley_t, num_kv_heads=num_kv_heads
            )
            if ok:
                stats["v_cayley_flowed"] += 1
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
    summary["transform"] = "tsallis_v_cayley_norm"
    summary["params"] = {
        "in_ln_layers": sorted(in_ln_layers),
        "in_ln_power": in_ln_power,
        "in_ln_thresh": in_ln_thresh,
        "tsallis_layers": sorted(tsallis_layers),
        "tsallis_alpha": tsallis_alpha,
        "v_cayley_layers": sorted(v_cayley_layers),
        "v_cayley_t": v_cayley_t,
        "num_kv_heads": num_kv_heads,
        "max_rel_norm": max_rel_norm,
    }
    summary["tsallis_v_cayley_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
