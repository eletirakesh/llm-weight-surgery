"""Cross-Domain Transform I: SO(d) Cayley Lie-Group Flow + Lotka-Volterra SwiGLU Coupling.

Inspired by Differential Geometry (exact SO(d) Cayley transform on the skew-symmetric
Lie algebra ``so(d)``) and Theoretical Ecology (Lotka-Volterra competitive/mutualistic
coupling between paired SwiGLU gate and up projections):

1. **Exact SO(d) Cayley Lie-Group Flow** (``cayley_layers``, default ``8..21`` on
   square ``self_attn.o_proj.weight`` ``[896, 896]``):
   Computes the skew-symmetric Lie-algebra generator ``W_skew = 0.5 * (W - W^T)``
   in ``float32``, normalizes ``A = W_skew / max(sigma_max(W_skew), 1e-12)`` using
   the spectral norm, forms the exact Cayley orthogonal operator
   ``Q = (I - 0.5 * cayley_t * A)^{-1} (I + 0.5 * cayley_t * A)`` via
   ``torch.linalg.solve``, and returns ``Q @ W`` — conserving exact singular values
   and Frobenius norm ``||W||_F``.
2. **Lotka-Volterra SwiGLU Gate/Up Competitive Coupling** (``swiglu_layers``,
   default ``12..21`` on paired ``mlp.gate_proj.weight`` and ``mlp.up_proj.weight``
   ``[4864, 896]``):
   Reads the partner matrix via short-lived ``safe_open`` (``_index_shards`` /
   ``_read_tensor``). For each neuron row ``i`` with unit vectors ``v_hat``,
   ``p_hat`` and cosine ``c_i = <v_hat, p_hat>``:
   - When ``gu_align_alpha != 0.0``, for ``c_i > 0`` nudges ``v_hat`` toward
     ``p_hat`` via ``v_new = v_hat + gu_align_alpha * clamp(c_i, min=0.0) * (p_hat - c_i * v_hat)``,
     renormalizes to unit length, and restores the exact original row norm.
   - When ``gu_compete_beta != 0.0``, applies soft competitive norm equalization
     ``(r_i / median(r)) ** (-gu_compete_beta)`` on ``c_i > 0`` rows, rescaled to
     conserve total ``||W||_F``.
3. **Optional Refractory Temperature Margin & Late Down-Proj Gain**:
   Scales ``model.norm.weight`` by ``final_norm_scale`` (default ``1.0``) and
   ``mlp.down_proj.weight`` in ``late_layers`` (default ``18..22``) by
   ``late_down_gain`` (default ``1.0``), enforces per-tensor ``max_rel_norm``
   (default ``0.20``), preserves ``bfloat16`` via ``stream_transform_checkpoint``,
   and is an exact identity at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Exact SO(d) Cayley Lie-Group Flow
    "cayley_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "cayley_t": 0.0,
    # 2. Lotka-Volterra SwiGLU Gate/Up Competitive Coupling
    "swiglu_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "gu_align_alpha": 0.0,
    "gu_compete_beta": 0.0,
    # 3. Optional Refractory Temperature Margin & Late Down-Proj Gain
    "final_norm_scale": 1.0,
    "late_layers": [18, 19, 20, 21, 22],
    "late_down_gain": 1.0,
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


def _apply_cayley_flow(w_fp32: Any, cayley_t: float) -> tuple[Any, bool]:
    import torch

    w_skew = 0.5 * (w_fp32 - w_fp32.T)
    sigma_max = torch.linalg.matrix_norm(w_skew, ord=2)
    denom = max(float(sigma_max.item()), 1e-12)
    if denom <= 1e-12:
        del w_skew, sigma_max
        return w_fp32, False

    a = w_skew / denom
    del w_skew, sigma_max

    d = w_fp32.shape[0]
    eye = torch.eye(d, dtype=torch.float32, device=w_fp32.device)
    half_t_a = (0.5 * cayley_t) * a
    del a

    lhs = eye - half_t_a
    rhs = eye + half_t_a
    del eye, half_t_a

    q = torch.linalg.solve(lhs, rhs)
    del lhs, rhs

    w_out = q @ w_fp32
    del q
    return w_out, True


def _apply_swiglu_coupling(
    w_fp32: Any,
    partner_fp32: Any,
    gu_align_alpha: float,
    gu_compete_beta: float,
) -> tuple[Any, bool]:
    import torch

    r = torch.linalg.vector_norm(w_fp32, dim=1)
    p_norm = torch.linalg.vector_norm(partner_fp32, dim=1)
    valid = (r > 1e-12) & (p_norm > 1e-12)
    if not bool(torch.any(valid)):
        del r, p_norm, valid
        return w_fp32, False

    v_hat = w_fp32 / r.clamp_min(1e-12).unsqueeze(1)
    p_hat = partner_fp32 / p_norm.clamp_min(1e-12).unsqueeze(1)
    del p_norm

    c = torch.where(
        valid,
        (v_hat * p_hat).sum(dim=1).clamp(-1.0, 1.0),
        torch.zeros_like(r),
    )
    pos_mask = c > 0.0
    if not bool(torch.any(pos_mask)):
        del r, valid, v_hat, p_hat, c, pos_mask
        return w_fp32, False

    if gu_align_alpha != 0.0:
        c_pos = torch.clamp(c, min=0.0)
        v_new = v_hat + gu_align_alpha * c_pos.unsqueeze(1) * (p_hat - c.unsqueeze(1) * v_hat)
        v_new_norm = torch.linalg.vector_norm(v_new, dim=1).clamp_min(1e-12)
        v_hat = torch.where(pos_mask.unsqueeze(1), v_new / v_new_norm.unsqueeze(1), v_hat)
        del c_pos, v_new, v_new_norm

    del p_hat

    if gu_compete_beta != 0.0:
        orig_frob = torch.linalg.vector_norm(w_fp32)
        med_r = torch.median(r)
        if float(med_r.item()) > 1e-12:
            eq_mask = pos_mask & (r > 1e-12)
            ratio = (r / med_r).clamp_min(1e-12)
            r_scale = torch.where(eq_mask, ratio.pow(-gu_compete_beta), torch.ones_like(r))
            r_out = r * r_scale
            del eq_mask, ratio, r_scale
        else:
            r_out = r
        w_out = v_hat * r_out.unsqueeze(1)
        new_frob = torch.linalg.vector_norm(w_out)
        if float(new_frob.item()) > 1e-12 and float(orig_frob.item()) > 0.0:
            w_out = w_out * (orig_frob / new_frob)
        del orig_frob, med_r, r_out, new_frob
    else:
        w_out = v_hat * r.unsqueeze(1)

    del r, valid, v_hat, c, pos_mask
    return w_out, True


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
    """Apply SO(d) Cayley Lie-Group flow, SwiGLU gate/up coupling, and refractory margin."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    cayley_layers = _as_int_set(p["cayley_layers"], "cayley_layers")
    cayley_t = _as_finite_float(p["cayley_t"], "cayley_t")

    swiglu_layers = _as_int_set(p["swiglu_layers"], "swiglu_layers")
    gu_align_alpha = _as_finite_float(p["gu_align_alpha"], "gu_align_alpha")
    gu_compete_beta = _as_finite_float(p["gu_compete_beta"], "gu_compete_beta")

    final_norm_scale = _as_finite_float(
        p["final_norm_scale"], "final_norm_scale", min_val=0.0, strict_gt=True
    )
    late_layers = _as_int_set(p["late_layers"], "late_layers")
    late_down_gain = _as_finite_float(
        p["late_down_gain"], "late_down_gain", min_val=0.0, strict_gt=True
    )
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_cayley_any = cayley_t != 0.0 and bool(cayley_layers)
    do_swiglu_any = (
        (gu_align_alpha != 0.0 or gu_compete_beta != 0.0) and bool(swiglu_layers)
    )
    key_map = _index_shards(base_path) if do_swiglu_any else {}

    stats: dict[str, int] = {
        "cayley_flowed": 0,
        "swiglu_coupled": 0,
        "final_norm_scaled": 0,
        "late_down_scaled": 0,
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
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)

        do_cayley = (
            do_cayley_any
            and layer_idx in cayley_layers
            and rest == "self_attn.o_proj.weight"
            and tensor.shape[0] == tensor.shape[1]
        )
        do_swiglu = (
            do_swiglu_any
            and layer_idx in swiglu_layers
            and rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight")
        )
        do_late_down = (
            late_down_gain != 1.0
            and layer_idx in late_layers
            and rest == "mlp.down_proj.weight"
        )

        if not (do_cayley or do_swiglu or do_late_down):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = w_orig.clone()
        modified = False

        if do_cayley:
            w_curr, flowed = _apply_cayley_flow(w_curr, cayley_t=cayley_t)
            if flowed:
                stats["cayley_flowed"] += 1
                modified = True

        if do_swiglu:
            partner_rest = (
                "mlp.up_proj.weight"
                if rest == "mlp.gate_proj.weight"
                else "mlp.gate_proj.weight"
            )
            partner_key = f"model.layers.{layer_idx}.{partner_rest}"
            partner_raw = _read_tensor(key_map, partner_key)
            if partner_raw is not None and partner_raw.shape == w_curr.shape:
                partner_fp32 = partner_raw.to(torch.float32)
                del partner_raw
                w_curr, coupled = _apply_swiglu_coupling(
                    w_curr,
                    partner_fp32,
                    gu_align_alpha=gu_align_alpha,
                    gu_compete_beta=gu_compete_beta,
                )
                del partner_fp32
                if coupled:
                    stats["swiglu_coupled"] += 1
                    modified = True
            else:
                del partner_raw

        if do_late_down:
            w_curr = w_curr * late_down_gain
            stats["late_down_scaled"] += 1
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
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "cayley_swiglu_coupling"
    summary["params"] = {
        "cayley_layers": sorted(cayley_layers),
        "cayley_t": cayley_t,
        "swiglu_layers": sorted(swiglu_layers),
        "gu_align_alpha": gu_align_alpha,
        "gu_compete_beta": gu_compete_beta,
        "final_norm_scale": final_norm_scale,
        "late_layers": sorted(late_layers),
        "late_down_gain": late_down_gain,
        "max_rel_norm": max_rel_norm,
    }
    summary["cayley_swiglu_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
