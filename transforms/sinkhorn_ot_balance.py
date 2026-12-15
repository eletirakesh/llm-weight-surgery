"""Cross-Domain Transform G: Fractional Log-Domain Sinkhorn-Knopp Matrix Balancing.

Inspired by Optimal Transport (Sinkhorn-Knopp doubly-stochastic matrix
scaling): simultaneously equilibrates input and output channel energy across
weight matrices so asymmetric dominant channels do not drown out subtle
variable-binding distinctions.

1. **Fractional Log-Domain Sinkhorn-Knopp Scaling** on ``sinkhorn_modules``
   across ``sinkhorn_layer_start..sinkhorn_layer_end``:
   - Forms strictly positive energy matrix ``E = W^2 + eps`` (for
     ``energy_power == 2.0``) or ``|W|^energy_power + eps``.
   - Runs ``n_iters`` log-domain Sinkhorn-Knopp iterations toward uniform
     rectangular marginals ``a_i = 1/m``, ``b_j = 1/n`` via ``logsumexp``,
     producing centered weight-space log-scales
     ``log_r = (u - mean(u)) / energy_power`` and
     ``log_c = (v - mean(v)) / energy_power``.
   - Applies fractional transport
     ``W_bal = W * (exp(ot_alpha * log_r)[:, None] * exp(ot_alpha * log_c)[None, :])``
     (exact identity when ``ot_alpha == 0.0``) and rescales to conserve exact
     ``||W||_F``.
2. Enforces per-tensor ``max_rel_norm`` trust region, handles GQA/MLP shapes
   (``[896,896]``, ``[128,896]``, ``[4864,896]``, ``[896,4864]``), and preserves
   ``bfloat16``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "sinkhorn_layer_start": 12,
    "sinkhorn_layer_end": 21,
    "sinkhorn_modules": ["gate_proj", "up_proj", "down_proj", "o_proj"],
    "energy_power": 2.0,
    "eps": 1e-6,
    "n_iters": 8,
    "ot_alpha": 0.0,
    "max_rel_norm": 0.25,
}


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
    if min_val is not None:
        if v < min_val or (strict_gt and v == min_val):
            op = ">" if strict_gt else ">="
            raise ValueError(f"param {name!r} must be {op} {min_val}, got {value!r}")
    if max_val is not None and v > max_val:
        raise ValueError(f"param {name!r} must be <= {max_val}, got {value!r}")
    return v


def _sinkhorn_balance_2d(
    w_fp32: Any,
    energy_power: float,
    eps: float,
    n_iters: int,
    ot_alpha: float,
    torch_mod: Any,
) -> Any:
    """Apply fractional log-domain Sinkhorn-Knopp scaling while conserving ||W||_F."""
    orig_frob = torch_mod.linalg.vector_norm(w_fp32)
    if float(orig_frob.item()) <= 1e-12:
        return w_fp32

    m, n = int(w_fp32.shape[0]), int(w_fp32.shape[1])
    if energy_power == 2.0:
        energy = w_fp32 * w_fp32 + eps
    else:
        energy = w_fp32.abs().pow(energy_power) + eps
    log_e = torch_mod.log(energy)
    del energy

    target_row = -math.log(float(m))
    target_col = -math.log(float(n))
    u = torch_mod.zeros((m,), dtype=torch_mod.float32, device=w_fp32.device)
    v = torch_mod.zeros((n,), dtype=torch_mod.float32, device=w_fp32.device)

    for _ in range(n_iters):
        u = target_row - torch_mod.logsumexp(log_e + v.unsqueeze(0), dim=1)
        v = target_col - torch_mod.logsumexp(log_e + u.unsqueeze(1), dim=0)

    del log_e
    # Convert energy-space log scales to centered weight-space log scales.
    log_r = (u - u.mean()) / energy_power
    log_c = (v - v.mean()) / energy_power
    r_frac = torch_mod.exp((ot_alpha * log_r).clamp(-10.0, 10.0))
    c_frac = torch_mod.exp((ot_alpha * log_c).clamp(-10.0, 10.0))

    w_bal = w_fp32 * (r_frac.unsqueeze(1) * c_frac.unsqueeze(0))
    new_frob = torch_mod.linalg.vector_norm(w_bal)
    if float(new_frob.item()) > 1e-12:
        w_bal = w_bal * (orig_frob / new_frob)
    del u, v, log_r, log_c, r_frac, c_frac
    return w_bal


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply fractional log-domain Sinkhorn-Knopp matrix balancing."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    layer_start = int(p["sinkhorn_layer_start"])
    layer_end = int(p["sinkhorn_layer_end"])
    if layer_end < layer_start:
        raise ValueError("sinkhorn_layer_end must be >= sinkhorn_layer_start")
    sinkhorn_modules = {str(m) for m in p["sinkhorn_modules"]}
    energy_power = _as_finite_float(p["energy_power"], "energy_power", min_val=0.0, strict_gt=True)
    eps = _as_finite_float(p["eps"], "eps", min_val=0.0, strict_gt=True)
    n_iters = int(p["n_iters"])
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters!r}")
    ot_alpha = _as_finite_float(p["ot_alpha"], "ot_alpha", min_val=0.0, max_val=1.0)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0, strict_gt=True)

    active = ot_alpha > 0.0 and bool(sinkhorn_modules)
    stats = {
        "sinkhorn_balanced": 0,
        "clipped_tensors": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if not active or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None:
            stats["skipped"] += 1
            return tensor

        layer = int(m.group(1))
        rest = m.group(2)
        if not (layer_start <= layer <= layer_end) or not rest.endswith(".weight"):
            stats["skipped"] += 1
            return tensor

        mod_name = rest.rsplit(".", 2)[-2]
        if mod_name not in sinkhorn_modules:
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = _sinkhorn_balance_2d(
            w_orig,
            energy_power=energy_power,
            eps=eps,
            n_iters=n_iters,
            ot_alpha=ot_alpha,
            torch_mod=torch,
        )
        stats["sinkhorn_balanced"] += 1

        w_norm = float(torch.linalg.vector_norm(w_orig).item())
        delta = w_curr - w_orig
        delta_norm = float(torch.linalg.vector_norm(delta).item())
        if w_norm > 0.0 and delta_norm > max_rel_norm * w_norm:
            w_curr = w_orig + delta * ((max_rel_norm * w_norm) / delta_norm)
            delta_norm = max_rel_norm * w_norm
            stats["clipped_tensors"] += 1

        rel_norms.append(delta_norm / w_norm if w_norm > 0.0 else 0.0)
        del w_orig, delta
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "sinkhorn_ot_balance"
    summary["params"] = {
        "sinkhorn_layer_start": layer_start,
        "sinkhorn_layer_end": layer_end,
        "sinkhorn_modules": sorted(sinkhorn_modules),
        "energy_power": energy_power,
        "eps": eps,
        "n_iters": n_iters,
        "ot_alpha": ot_alpha,
        "max_rel_norm": max_rel_norm,
    }
    summary["sinkhorn_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
