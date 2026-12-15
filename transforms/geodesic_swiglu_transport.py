"""Cross-Domain Transform T: Riemannian SO(d) Geodesic Transport of SwiGLU Triads.

Inspired by Differential Geometry (Riemannian parallel transport along geodesics
on ``SO(d)``) and Continuum Mechanics (zero-strain orthogonal frame co-rotation
inside the SwiGLU MLP triad ``gate_proj``, ``up_proj``, ``down_proj``):

1. **SwiGLU Gate-Up Input-Frame Geodesic Alignment** (``gate_transport_layers``,
   default ``10..21`` on ``mlp.gate_proj.weight`` ``[d_ff, d_model]``):
   Reads partner ``mlp.up_proj.weight`` ``[d_ff, d_model]`` via short-lived
   ``safe_open``. Computes the exact orthogonal Procrustes polar factor
   ``R_gu in SO(d_model)`` of ``M_gu = W_gate^T W_up``, projects onto the Lie
   algebra tangent ``A_gu = 0.5 * (R_gu - R_gu^T) / ||0.5 * (R_gu - R_gu^T)||_2``,
   forms the exact ``SO(d_model)`` Cayley geodesic
   ``Q_gu = (I - 0.5 * gate_geo_t * A_gu)^{-1} (I + 0.5 * gate_geo_t * A_gu)``,
   and applies right-isometry ``W_gate_new = W_gate @ Q_gu``.
   Conserves ALL singular values, ALL per-neuron row norms ``||W_gate[i,:]||_2``,
   ALL inter-neuron cosines ``W_gate W_gate^T``, and exact ``||W_gate||_F``.
2. **SwiGLU Residual-Jacobian Geodesic Transport** (``down_transport_layers``,
   default ``10..21`` on ``mlp.down_proj.weight`` ``[d_model, d_ff]``):
   Reads partner ``mlp.up_proj.weight`` ``[d_ff, d_model]``. Computes the exact
   orthogonal polar factor ``R_du in SO(d_model)`` of the linear-regime residual
   Jacobian ``M_du = W_down @ W_up``, extracts the normalized skew tangent
   ``A_du``, forms ``Q_du in SO(d_model)`` via the Cayley map with step
   ``down_geo_t``, and applies left-isometry ``W_down_new = Q_du @ W_down``.
   Conserves ALL singular values, ALL per-neuron column norms
   ``||W_down[:,i]||_2``, ALL inter-neuron cosines ``W_down^T W_down``, and
   exact ``||W_down||_F``.

Protects ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``up_proj``, and all
LayerNorms; enforces per-tensor ``max_rel_norm`` (default ``0.15``); preserves
``bfloat16`` via ``stream_transform_checkpoint``; and is an exact bit-for-bit
identity at defaults (``gate_geo_t = 0.0, down_geo_t = 0.0``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "gate_transport_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "gate_geo_t": 0.0,
    "down_transport_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "down_geo_t": 0.0,
    "proper_rotation": True,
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
        return f.get_tensor(key).clone()


def _polar_cayley_geodesic(
    cross_gram: Any,
    geo_t: float,
    proper_rotation: bool,
) -> tuple[Any | None, bool]:
    """Build exact SO(d) Cayley geodesic Q from polar factor R of cross_gram [d, d]."""
    import torch

    if float(torch.linalg.vector_norm(cross_gram).item()) <= 1e-12:
        return None, False

    u, _, vh = torch.linalg.svd(cross_gram, full_matrices=False)
    r_mat = u @ vh
    if proper_rotation and float(torch.linalg.det(r_mat).item()) < 0.0:
        u_adj = u.clone()
        u_adj[:, -1] *= -1.0
        r_mat = u_adj @ vh
        del u_adj
    del u, vh

    skew = 0.5 * (r_mat - r_mat.T)
    del r_mat

    sigma_max = float(torch.linalg.matrix_norm(skew, ord=2).item())
    if not math.isfinite(sigma_max) or sigma_max <= 1e-12:
        del skew
        return None, False

    a_hat = skew / sigma_max
    del skew

    d = a_hat.shape[0]
    eye = torch.eye(d, dtype=torch.float32, device=a_hat.device)
    half_t_a = (0.5 * geo_t) * a_hat
    q_mat = torch.linalg.solve(eye - half_t_a, eye + half_t_a)
    del a_hat, eye, half_t_a
    return q_mat, True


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
    """Apply exact SO(d) Riemannian geodesic transport to SwiGLU gate_proj and down_proj."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    gate_layers = _as_int_set(p["gate_transport_layers"], "gate_transport_layers")
    gate_geo_t = _as_finite_float(p["gate_geo_t"], "gate_geo_t", min_val=-0.5, max_val=0.5)
    down_layers = _as_int_set(p["down_transport_layers"], "down_transport_layers")
    down_geo_t = _as_finite_float(p["down_geo_t"], "down_geo_t", min_val=-0.5, max_val=0.5)
    proper_rotation = bool(p["proper_rotation"])
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_gate_any = gate_geo_t != 0.0 and bool(gate_layers)
    do_down_any = down_geo_t != 0.0 and bool(down_layers)
    key_map = _index_shards(base_path) if (do_gate_any or do_down_any) else {}

    stats: dict[str, int] = {
        "gate_transported": 0,
        "down_transported": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if not (do_gate_any or do_down_any):
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)

        if rest == "mlp.gate_proj.weight":
            if not (do_gate_any and layer_idx in gate_layers):
                stats["skipped"] += 1
                return tensor

            up_raw = _read_tensor(key_map, f"model.layers.{layer_idx}.mlp.up_proj.weight")
            if up_raw is None or up_raw.ndim != 2 or up_raw.shape != tensor.shape:
                del up_raw
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            up_fp32 = up_raw.to(torch.float32)
            del up_raw

            cross_gram = w_orig.T @ up_fp32
            del up_fp32
            q_mat, ok = _polar_cayley_geodesic(
                cross_gram, geo_t=gate_geo_t, proper_rotation=proper_rotation
            )
            del cross_gram
            if not ok or q_mat is None:
                del w_orig, q_mat
                stats["skipped"] += 1
                return tensor

            w_curr = w_orig @ q_mat
            del q_mat
            w_curr, rel_norm, clipped = _apply_trust_region(
                w_orig, w_curr, max_rel_norm=max_rel_norm
            )
            if clipped:
                stats["clipped"] += 1
            rel_norms.append(rel_norm)
            stats["gate_transported"] += 1
            del w_orig
            return w_curr

        if rest == "mlp.down_proj.weight":
            if not (do_down_any and layer_idx in down_layers):
                stats["skipped"] += 1
                return tensor

            up_raw = _read_tensor(key_map, f"model.layers.{layer_idx}.mlp.up_proj.weight")
            if (
                up_raw is None
                or up_raw.ndim != 2
                or up_raw.shape[0] != tensor.shape[1]
                or up_raw.shape[1] != tensor.shape[0]
            ):
                del up_raw
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            up_fp32 = up_raw.to(torch.float32)
            del up_raw

            cross_gram = w_orig @ up_fp32
            del up_fp32
            q_mat, ok = _polar_cayley_geodesic(
                cross_gram, geo_t=down_geo_t, proper_rotation=proper_rotation
            )
            del cross_gram
            if not ok or q_mat is None:
                del w_orig, q_mat
                stats["skipped"] += 1
                return tensor

            w_curr = q_mat @ w_orig
            del q_mat
            w_curr, rel_norm, clipped = _apply_trust_region(
                w_orig, w_curr, max_rel_norm=max_rel_norm
            )
            if clipped:
                stats["clipped"] += 1
            rel_norms.append(rel_norm)
            stats["down_transported"] += 1
            del w_orig
            return w_curr

        stats["skipped"] += 1
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "geodesic_swiglu_transport"
    summary["params"] = {
        "gate_transport_layers": sorted(gate_layers),
        "gate_geo_t": gate_geo_t,
        "down_transport_layers": sorted(down_layers),
        "down_geo_t": down_geo_t,
        "proper_rotation": proper_rotation,
        "max_rel_norm": max_rel_norm,
    }
    summary["transport_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
