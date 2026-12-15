"""Cross-Domain Transform R: Control-Theoretic Passivity Loop-Shaping & SwiGLU Homeostasis.

Inspired by Nonlinear Control Theory (passivity-based small-gain loop-shaping
across interconnected Attention and MLP subsystems) and Systems Biology
(Hill-function enzymatic saturation of hyper-active outlier channels):

1. **Intra-Layer Attention-to-MLP Loop-Shaping** (``loop_layers``, default
   ``14..17`` on ``mlp.gate_proj.weight`` ``[4864, 896]``):
   Reads partner ``self_attn.o_proj.weight`` ``[896, 896]`` via short-lived
   ``safe_open``, extracts the top-``attn_top_k`` left-singular output subspace
   ``U_k`` injected by Attention into the residual stream, projects out
   ``attn_mlp_damp`` fraction of ``W_gate``'s sensitivity along ``U_k``, and
   rescales to conserve exact ``||W_gate||_F``. Breaks premature ``L14..L17``
   Attention -> MLP heuristic lock-in while lifting ``gate_proj`` effective rank.
2. **SwiGLU Autocatalytic Directional Passivity** (``passive_layers``, default
   ``14..17`` on ``mlp.down_proj.weight`` ``[896, 4864]``):
   Reads partner ``mlp.up_proj.weight`` ``[4864, 896]``. For each neuron ``i``
   with positive residual alignment ``c_i = <d_hat_i, u_hat_i> > 0``, tilts
   ``d_hat_i`` away from ``u_hat_i`` via
   ``d_new = d_hat_i - du_passivity_beta * c_i * u_hat_i``, renormalizes to unit
   norm, and restores the **exact original column norm** ``||W_down[:, i]||_2``
   (conserving both per-neuron L2 norms and total ``||W_down||_F``).
3. **Smooth Hill-Function Outlier Saturation** (``hill_layers``, default
   ``[16, 20, 21, 22]`` on ``mlp.down_proj.weight`` ``[896, 4864]``):
   Applies ``C^1``-smooth Hill saturation ONLY to outlier columns exceeding
   ``hill_thresh * median(||W_down[:, i]||_2)``, leaving normal neurons untouched
   and rescaling to conserve exact ``||W_down||_F``.
4. **Optional Final RMSNorm Refractory Scale** (``final_norm_scale``, default
   ``1.0`` on ``model.norm.weight`` ``[896]``).

Protects ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``up_proj``, and
layer-level ``input_layernorm``/``post_attention_layernorm``; enforces per-tensor
``max_rel_norm`` (default ``0.15``); preserves ``bfloat16`` via
``stream_transform_checkpoint``; and is an exact bit-for-bit identity at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Attention-to-MLP cross-block passivity loop-shaping on gate_proj
    "loop_layers": [14, 15, 16, 17],
    "attn_mlp_damp": 0.0,
    "attn_top_k": 8,
    # 2. SwiGLU autocatalytic directional passivity on down_proj
    "passive_layers": [14, 15, 16, 17],
    "du_passivity_beta": 0.0,
    # 3. Hill-function outlier column saturation on down_proj
    "hill_layers": [16, 20, 21, 22],
    "hill_alpha": 0.0,
    "hill_thresh": 1.25,
    "hill_order": 2.0,
    # 4. Optional final norm refractory scale
    "final_norm_scale": 1.0,
    # 5. Per-tensor trust-region cap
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


def _apply_attn_mlp_loop_damping(
    w_gate_fp32: Any,
    w_o_fp32: Any,
    attn_mlp_damp: float,
    attn_top_k: int,
) -> tuple[Any, bool]:
    """Damp gate_proj sensitivity to top-k o_proj output modes while conserving ||W||_F."""
    import torch

    orig_frob = float(torch.linalg.vector_norm(w_gate_fp32).item())
    if orig_frob <= 1e-12:
        return w_gate_fp32, False

    u_o, _, _ = torch.linalg.svd(w_o_fp32, full_matrices=False)
    k = min(attn_top_k, u_o.shape[1])
    if k < 1:
        del u_o
        return w_gate_fp32, False

    u_k = u_o[:, :k]
    del u_o

    w_new = w_gate_fp32 - attn_mlp_damp * (w_gate_fp32 @ u_k) @ u_k.T
    del u_k

    new_frob = float(torch.linalg.vector_norm(w_new).item())
    if new_frob <= 1e-12:
        del w_new
        return w_gate_fp32, False

    w_new = w_new * (orig_frob / new_frob)
    return w_new, True


def _apply_du_passivity(
    w_down_fp32: Any,
    w_up_fp32: Any,
    du_passivity_beta: float,
) -> tuple[Any, bool]:
    """Tilt positively aligned down_proj columns away from up_proj rows, preserving col norms."""
    import torch

    d_norm = torch.linalg.vector_norm(w_down_fp32, dim=0)
    u_norm = torch.linalg.vector_norm(w_up_fp32, dim=1)
    valid = (d_norm > 1e-12) & (u_norm > 1e-12)
    if not bool(torch.any(valid)):
        del d_norm, u_norm, valid
        return w_down_fp32, False

    d_hat = w_down_fp32 / d_norm.clamp_min(1e-12).unsqueeze(0)
    u_hat_t = (w_up_fp32 / u_norm.clamp_min(1e-12).unsqueeze(1)).T
    del u_norm

    cos_du = torch.where(
        valid,
        (d_hat * u_hat_t).sum(dim=0).clamp(-1.0, 1.0),
        torch.zeros_like(d_norm),
    )
    pos_mask = cos_du > 0.0
    if not bool(torch.any(pos_mask)):
        del d_norm, valid, d_hat, u_hat_t, cos_du, pos_mask
        return w_down_fp32, False

    c_pos = torch.clamp(cos_du, min=0.0)
    d_tilted = d_hat - (du_passivity_beta * c_pos).unsqueeze(0) * u_hat_t
    d_tilted_norm = torch.linalg.vector_norm(d_tilted, dim=0)
    good = pos_mask & (d_tilted_norm > 1e-12)
    d_hat_new = torch.where(
        good.unsqueeze(0),
        d_tilted / d_tilted_norm.clamp_min(1e-12).unsqueeze(0),
        d_hat,
    )
    w_out = d_hat_new * d_norm.unsqueeze(0)

    del d_norm, valid, d_hat, u_hat_t, cos_du, pos_mask, c_pos, d_tilted, d_tilted_norm, good, d_hat_new
    return w_out, True


def _apply_hill_saturation(
    w_down_fp32: Any,
    hill_alpha: float,
    hill_thresh: float,
    hill_order: float,
) -> tuple[Any, bool]:
    """Smoothly saturate outlier down_proj column norms above hill_thresh*median, conserving ||W||_F."""
    import torch

    orig_frob = float(torch.linalg.vector_norm(w_down_fp32).item())
    col_norms = torch.linalg.vector_norm(w_down_fp32, dim=0)
    med = float(torch.median(col_norms).item())
    if orig_frob <= 1e-12 or med <= 1e-12:
        del col_norms
        return w_down_fp32, False

    cutoff = hill_thresh * med
    excess = torch.clamp(col_norms / cutoff - 1.0, min=0.0)
    if not bool(torch.any(excess > 0.0)):
        del col_norms, excess
        return w_down_fp32, False

    gain = torch.rsqrt(1.0 + hill_alpha * excess.pow(hill_order))
    w_new = w_down_fp32 * gain.unsqueeze(0)
    del col_norms, excess, gain

    new_frob = float(torch.linalg.vector_norm(w_new).item())
    if new_frob <= 1e-12:
        del w_new
        return w_down_fp32, False

    w_new = w_new * (orig_frob / new_frob)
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
    """Apply Attention-MLP passivity loop-shaping, SwiGLU directional damping, and Hill saturation."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    loop_layers = _as_int_set(p["loop_layers"], "loop_layers")
    attn_mlp_damp = _as_finite_float(
        p["attn_mlp_damp"], "attn_mlp_damp", min_val=0.0, max_val=1.0
    )
    attn_top_k = _as_int(p["attn_top_k"], "attn_top_k", min_val=1)

    passive_layers = _as_int_set(p["passive_layers"], "passive_layers")
    du_passivity_beta = _as_finite_float(
        p["du_passivity_beta"], "du_passivity_beta", min_val=0.0, max_val=1.0
    )

    hill_layers = _as_int_set(p["hill_layers"], "hill_layers")
    hill_alpha = _as_finite_float(p["hill_alpha"], "hill_alpha", min_val=0.0)
    hill_thresh = _as_finite_float(
        p["hill_thresh"], "hill_thresh", min_val=0.0, strict_gt=True
    )
    hill_order = _as_finite_float(
        p["hill_order"], "hill_order", min_val=0.0, strict_gt=True
    )

    final_norm_scale = _as_finite_float(
        p["final_norm_scale"], "final_norm_scale", min_val=0.0, strict_gt=True
    )
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_loop_any = attn_mlp_damp != 0.0 and bool(loop_layers)
    do_passive_any = du_passivity_beta != 0.0 and bool(passive_layers)
    do_hill_any = hill_alpha != 0.0 and bool(hill_layers)
    key_map = _index_shards(base_path) if (do_loop_any or do_passive_any) else {}

    stats: dict[str, int] = {
        "gate_loop_shaped": 0,
        "down_du_passivated": 0,
        "down_hill_saturated": 0,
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
                w_curr, rel_norm, clipped = _apply_trust_region(
                    w_orig, w_orig * final_norm_scale, max_rel_norm=max_rel_norm
                )
                if clipped:
                    stats["clipped"] += 1
                rel_norms.append(rel_norm)
                stats["final_norm_scaled"] += 1
                del w_orig
                return w_curr
            stats["skipped"] += 1
            return tensor

        if not (do_loop_any or do_passive_any or do_hill_any):
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)

        if rest == "mlp.gate_proj.weight":
            if not (do_loop_any and layer_idx in loop_layers):
                stats["skipped"] += 1
                return tensor

            o_raw = _read_tensor(key_map, f"model.layers.{layer_idx}.self_attn.o_proj.weight")
            if o_raw is None or o_raw.ndim != 2 or o_raw.shape[0] != tensor.shape[1]:
                del o_raw
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            o_fp32 = o_raw.to(torch.float32)
            del o_raw

            w_curr, ok = _apply_attn_mlp_loop_damping(
                w_orig, o_fp32, attn_mlp_damp=attn_mlp_damp, attn_top_k=attn_top_k
            )
            del o_fp32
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
            stats["gate_loop_shaped"] += 1
            del w_orig
            return w_curr

        if rest == "mlp.down_proj.weight":
            do_passive = do_passive_any and layer_idx in passive_layers
            do_hill = do_hill_any and layer_idx in hill_layers
            if not (do_passive or do_hill):
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            w_curr = w_orig
            edited = False

            if do_passive:
                up_raw = _read_tensor(key_map, f"model.layers.{layer_idx}.mlp.up_proj.weight")
                if (
                    up_raw is not None
                    and up_raw.ndim == 2
                    and up_raw.shape[0] == w_curr.shape[1]
                    and up_raw.shape[1] == w_curr.shape[0]
                ):
                    up_fp32 = up_raw.to(torch.float32)
                    del up_raw
                    w_next, ok = _apply_du_passivity(
                        w_curr, up_fp32, du_passivity_beta=du_passivity_beta
                    )
                    del up_fp32
                    if ok:
                        w_curr = w_next
                        stats["down_du_passivated"] += 1
                        edited = True
                else:
                    del up_raw

            if do_hill:
                w_next, ok = _apply_hill_saturation(
                    w_curr,
                    hill_alpha=hill_alpha,
                    hill_thresh=hill_thresh,
                    hill_order=hill_order,
                )
                if ok:
                    w_curr = w_next
                    stats["down_hill_saturated"] += 1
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

        stats["skipped"] += 1
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "passivity_loop_shaping"
    summary["params"] = {
        "loop_layers": sorted(loop_layers),
        "attn_mlp_damp": attn_mlp_damp,
        "attn_top_k": attn_top_k,
        "passive_layers": sorted(passive_layers),
        "du_passivity_beta": du_passivity_beta,
        "hill_layers": sorted(hill_layers),
        "hill_alpha": hill_alpha,
        "hill_thresh": hill_thresh,
        "hill_order": hill_order,
        "final_norm_scale": final_norm_scale,
        "max_rel_norm": max_rel_norm,
    }
    summary["passivity_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
