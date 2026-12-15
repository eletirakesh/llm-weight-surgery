"""Cross-Domain Transform H: Helmholtz-Hodge Flow + Head Graph-Laplacian Heat Diffusion.

Inspired by Algebraic Topology (Helmholtz-Hodge symmetric/skew-symmetric matrix
decomposition) and Spectral Graph Theory (heat-kernel diffusion on the
attention-head similarity graph):

1. **Helmholtz-Hodge Symmetric/Skew Flow** (``hodge_layers`` ``8..21``,
   ``hodge_modules`` ``["o_proj"]`` on square ``[d, d]`` matrices):
   Decomposes ``W = W_sym + W_skew`` where ``W_sym = 0.5 * (W + W^T)``
   (gradient/potential component) and ``W_skew = 0.5 * (W - W^T)``
   (rotational/circulation curl component). Forms
   ``W_out = sym_scale * W_sym + skew_scale * W_skew``, optionally conserving
   exact Frobenius norm ``||W||_F`` to enhance rotational state-permutation
   transport (e.g., coordinate turns and variable swaps) without disturbing
   RoPE ``q_proj``.
2. **Spectral Graph-Laplacian Head Heat Diffusion** (``lap_layers`` ``8..21``,
   ``lap_modules`` ``["o_proj"]``, ``num_heads=14``):
   Builds cosine similarity graph ``S`` across the ``14`` attention heads,
   constructs non-negative adjacency ``A`` (``exp(S / tau)`` or ``relu(S)`` with
   zero diagonal, optionally restricted to GQA KV groups via ``group_graph``),
   normalized graph Laplacian ``L = I - D^{-1/2} A D^{-1/2}``, and exact heat
   kernel ``K_heat = matrix_exp(-heat_t * L)``. Diffuses head blocks via
   ``K_heat`` while optionally conserving each head's exact ``||W_a||_F``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_ALLOWED_HODGE_MODULES: frozenset[str] = frozenset({"o_proj", "q_proj"})
_ALLOWED_LAP_MODULES: frozenset[str] = frozenset({"o_proj", "q_proj"})
_ALLOWED_GRAPH_MODES: frozenset[str] = frozenset({"exp", "relu"})

DEFAULTS: dict[str, Any] = {
    # 1. Helmholtz-Hodge symmetric / skew-symmetric flow
    "hodge_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "hodge_modules": ["o_proj"],
    "sym_scale": 1.0,
    "skew_scale": 1.0,
    "hodge_conserve_frob": True,
    # 2. Spectral Graph-Laplacian head heat-kernel diffusion
    "lap_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "lap_modules": ["o_proj"],
    "num_heads": 14,
    "num_kv_heads": 2,
    "group_graph": False,
    "graph_mode": "exp",
    "tau": 0.30,
    "heat_t": 0.0,
    "lap_conserve_head_frob": True,
    # Trust-region cap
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


def _module_name_for_attn_weight(rest: str) -> str | None:
    if rest.startswith("self_attn.") and rest.endswith(".weight"):
        return rest[len("self_attn."):-len(".weight")]
    return None


def _apply_hodge_flow(
    w_fp32: Any,
    sym_scale: float,
    skew_scale: float,
    conserve_frob: bool,
) -> Any:
    import torch

    orig_norm = torch.linalg.vector_norm(w_fp32)
    w_sym = 0.5 * (w_fp32 + w_fp32.T)
    w_skew = 0.5 * (w_fp32 - w_fp32.T)
    w_out = sym_scale * w_sym + skew_scale * w_skew
    del w_sym, w_skew

    if conserve_frob:
        new_norm = torch.linalg.vector_norm(w_out)
        if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
            w_out = w_out * (orig_norm / new_norm)
        del new_norm
    del orig_norm
    return w_out


def _apply_laplacian_heat_diffusion(
    w_fp32: Any,
    mod_name: str,
    num_heads: int,
    num_kv_heads: int,
    group_graph: bool,
    graph_mode: str,
    tau: float,
    heat_t: float,
    conserve_head_frob: bool,
) -> Any:
    import torch

    rows, cols = w_fp32.shape
    if mod_name == "o_proj":
        if cols % num_heads != 0:
            raise ValueError(f"o_proj cols ({cols}) not divisible by num_heads ({num_heads})")
        head_dim = cols // num_heads
        # [rows, num_heads, head_dim] -> [num_heads, rows, head_dim]
        heads = w_fp32.reshape(rows, num_heads, head_dim).permute(1, 0, 2).contiguous()
    else:  # q_proj
        if rows % num_heads != 0:
            raise ValueError(f"q_proj rows ({rows}) not divisible by num_heads ({num_heads})")
        head_dim = rows // num_heads
        # [num_heads, head_dim, cols]
        heads = w_fp32.reshape(num_heads, head_dim, cols).contiguous()

    flat = heads.reshape(num_heads, -1)
    head_norms = torch.linalg.vector_norm(flat, dim=1)
    v = flat / head_norms.clamp_min(1e-12).unsqueeze(1)
    sim = (v @ v.T).clamp(-1.0, 1.0)
    del flat, v

    if graph_mode == "exp":
        adj = torch.exp((sim - sim.max()) / tau)
    else:
        adj = torch.clamp(sim, min=0.0)
    adj.fill_diagonal_(0.0)

    if group_graph and num_kv_heads > 1 and num_heads % num_kv_heads == 0:
        heads_per_group = num_heads // num_kv_heads
        group_ids = torch.arange(num_heads, device=adj.device) // heads_per_group
        mask = (group_ids.unsqueeze(1) == group_ids.unsqueeze(0)).to(adj.dtype)
        adj = adj * mask
        del group_ids, mask

    adj = 0.5 * (adj + adj.T)
    deg = adj.sum(dim=1)
    active = deg > 1e-12
    inv_sqrt_deg = torch.where(active, deg.clamp_min(1e-12).rsqrt(), torch.zeros_like(deg))
    norm_adj = inv_sqrt_deg.unsqueeze(1) * adj * inv_sqrt_deg.unsqueeze(0)
    lap = torch.diag(active.to(torch.float32)) - norm_adj
    k_heat = torch.linalg.matrix_exp(-heat_t * lap)
    del sim, adj, deg, active, inv_sqrt_deg, norm_adj, lap

    heads_diffused = torch.einsum("ij,jkl->ikl", k_heat, heads)
    del k_heat, heads

    if conserve_head_frob:
        new_norms = torch.linalg.vector_norm(heads_diffused.reshape(num_heads, -1), dim=1)
        scale = torch.where(
            (new_norms > 1e-12) & (head_norms > 0.0),
            head_norms / new_norms,
            torch.ones_like(head_norms),
        )
        heads_diffused = heads_diffused * scale.view(num_heads, 1, 1)
        del new_norms, scale
    del head_norms

    if mod_name == "o_proj":
        out = heads_diffused.permute(1, 0, 2).reshape(rows, cols).contiguous()
    else:
        out = heads_diffused.reshape(rows, cols).contiguous()
    del heads_diffused
    return out


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply Helmholtz-Hodge symmetric/skew flow and Graph-Laplacian head heat diffusion."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    hodge_layers = _as_int_set(p["hodge_layers"], "hodge_layers")
    hodge_modules = {str(m) for m in p["hodge_modules"]}
    bad_hodge = hodge_modules - _ALLOWED_HODGE_MODULES
    if bad_hodge:
        raise ValueError(
            f"Unsupported hodge_modules {sorted(bad_hodge)}; allowed: {sorted(_ALLOWED_HODGE_MODULES)}"
        )
    sym_scale = _as_finite_float(p["sym_scale"], "sym_scale", min_val=0.0)
    skew_scale = _as_finite_float(p["skew_scale"], "skew_scale", min_val=0.0)
    hodge_conserve_frob = bool(p["hodge_conserve_frob"])

    lap_layers = _as_int_set(p["lap_layers"], "lap_layers")
    lap_modules = {str(m) for m in p["lap_modules"]}
    bad_lap = lap_modules - _ALLOWED_LAP_MODULES
    if bad_lap:
        raise ValueError(
            f"Unsupported lap_modules {sorted(bad_lap)}; allowed: {sorted(_ALLOWED_LAP_MODULES)}"
        )
    num_heads = int(p["num_heads"])
    num_kv_heads = int(p["num_kv_heads"])
    if num_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(f"num_heads ({num_heads}) and num_kv_heads ({num_kv_heads}) must be positive")
    group_graph = bool(p["group_graph"])
    graph_mode = str(p["graph_mode"]).strip().lower()
    if graph_mode not in _ALLOWED_GRAPH_MODES:
        raise ValueError(f"Unsupported graph_mode={graph_mode!r}; allowed: {sorted(_ALLOWED_GRAPH_MODES)}")
    tau = _as_finite_float(p["tau"], "tau", min_val=0.0, strict_gt=True)
    heat_t = _as_finite_float(p["heat_t"], "heat_t", min_val=0.0)
    lap_conserve_head_frob = bool(p["lap_conserve_head_frob"])
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    hodge_active = (sym_scale != 1.0 or skew_scale != 1.0) and bool(hodge_layers) and bool(hodge_modules)
    lap_active = heat_t > 0.0 and bool(lap_layers) and bool(lap_modules)

    stats: dict[str, int] = {
        "hodge_flowed": 0,
        "laplacian_diffused": 0,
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
        mod_name = _module_name_for_attn_weight(rest)
        if mod_name is None:
            stats["skipped"] += 1
            return tensor

        do_hodge = (
            hodge_active
            and layer_idx in hodge_layers
            and mod_name in hodge_modules
            and tensor.shape[0] == tensor.shape[1]
        )
        do_lap = lap_active and layer_idx in lap_layers and mod_name in lap_modules

        if not (do_hodge or do_lap):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w = w_orig.clone()

        if do_hodge:
            w = _apply_hodge_flow(
                w,
                sym_scale=sym_scale,
                skew_scale=skew_scale,
                conserve_frob=hodge_conserve_frob,
            )
            stats["hodge_flowed"] += 1

        if do_lap:
            w = _apply_laplacian_heat_diffusion(
                w,
                mod_name=mod_name,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                group_graph=group_graph,
                graph_mode=graph_mode,
                tau=tau,
                heat_t=heat_t,
                conserve_head_frob=lap_conserve_head_frob,
            )
            stats["laplacian_diffused"] += 1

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
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "hodge_laplacian_head_flow"
    summary["params"] = {
        "hodge_layers": sorted(hodge_layers),
        "hodge_modules": sorted(hodge_modules),
        "sym_scale": sym_scale,
        "skew_scale": skew_scale,
        "hodge_conserve_frob": hodge_conserve_frob,
        "lap_layers": sorted(lap_layers),
        "lap_modules": sorted(lap_modules),
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "group_graph": group_graph,
        "graph_mode": graph_mode,
        "tau": tau,
        "heat_t": heat_t,
        "lap_conserve_head_frob": lap_conserve_head_frob,
        "max_rel_norm": max_rel_norm,
    }
    summary["hodge_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
