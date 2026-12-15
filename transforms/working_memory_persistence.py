"""Cross-Domain Transform F: Prefrontal Working-Memory Persistence & Refractory Margin.

Inspired by Neuroscience (prefrontal working-memory persistence and tonic
refractory gating) and Control Theory (integral persistence and output-head
temperature margin):

1. **Working-Memory Subspace Persistence** on ``v_proj`` (``[128, 896]``) and
   ``o_proj`` (``[896, 896]``) across ``wm_layers`` (default ``[10..19]``):
   - Via thin SVD ``U diag(s) V^T``, damps the top-``wm_suppress_k`` (1)
     direct-shortcut singular mode(s) by ``wm_top1_damp <= 1.0`` and boosts
     orthogonal working-memory modes ``s[k:] * wm_orth_gain`` (``>= 1.0``),
     optionally conserving ``||W||_F`` times ``wm_total_gain``.
2. **Output-Gate Refractory Margin / Final-Norm Temperature Scaling**:
   - Scales ``model.norm.weight`` by ``final_norm_scale`` (e.g. ``0.94..0.98``),
     lowering the pre-``lm_head`` inverse temperature uniformly across the
     vocabulary to soften premature ``####`` / ```` ```json ```` logit peaks
     without distorting relative directions.
3. **Optional Post-Attention / MLP Residual Balance & Retinal ZCA**:
   - Scales ``mlp.down_proj.weight`` (``late_down_gain``) and
     ``post_attention_layernorm.weight`` (``post_ln_scale``) in
     ``late_layers`` (default ``[18..22]``), and optionally applies
     Frobenius-preserving ZCA lateral inhibition (``retinal_beta > 0.0``) on
     ``o_proj`` / ``up_proj`` in ``retinal_layers``.
4. Enforces per-tensor ``max_rel_norm``, preserves ``bfloat16``, and is an
   exact identity at default parameters.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Working-Memory Subspace Persistence
    "wm_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    "wm_modules": ["v_proj", "o_proj"],
    "wm_suppress_k": 1,
    "wm_top1_damp": 1.0,
    "wm_orth_gain": 1.0,
    "wm_conserve_frob": True,
    "wm_total_gain": 1.0,
    # 2. Output-Gate Refractory Margin (Final-Norm Temperature Scaling)
    "final_norm_scale": 1.0,
    # 3. Optional Post-Attention / MLP Residual Balance + Retinal ZCA
    "late_layers": [18, 19, 20, 21, 22],
    "late_down_gain": 1.0,
    "post_ln_scale": 1.0,
    "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "retinal_beta": 0.0,
    "retinal_eps": 1e-4,
    # 4. Trust region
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
    if min_val is not None:
        if v < min_val or (strict_gt and v == min_val):
            op = ">" if strict_gt else ">="
            raise ValueError(f"param {name!r} must be {op} {min_val}, got {value!r}")
    if max_val is not None and v > max_val:
        raise ValueError(f"param {name!r} must be <= {max_val}, got {value!r}")
    return v


def _apply_wm_subspace_persistence(
    w_fp32: Any,
    suppress_k: int,
    top1_damp: float,
    orth_gain: float,
    conserve_frob: bool,
    total_gain: float,
    torch_mod: Any,
) -> Any:
    """Damp dominant shortcut singular mode(s) and boost orthogonal working-memory modes."""
    u, s, vh = torch_mod.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch_mod.linalg.vector_norm(s)
    n_sv = int(s.numel())
    k_eff = min(suppress_k, max(n_sv - 1, 0)) if suppress_k > 0 else 0

    s_new = s.clone()
    if k_eff > 0 and top1_damp != 1.0:
        s_new[:k_eff] = s_new[:k_eff] * top1_damp
    if k_eff < n_sv and orth_gain != 1.0:
        s_new[k_eff:] = s_new[k_eff:] * orth_gain

    if conserve_frob:
        new_norm = torch_mod.linalg.vector_norm(s_new)
        if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
            s_new = s_new * (orig_norm / new_norm)

    if total_gain != 1.0:
        s_new = s_new * total_gain

    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm
    return out


def _apply_retinal_zca(w_fp32: Any, beta: float, eps: float, torch_mod: Any) -> Any:
    """Apply Frobenius-preserving fractional ZCA decorrelation."""
    u, s, vh = torch_mod.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch_mod.linalg.vector_norm(s)
    s_new = s * (s * s + eps).pow(-beta)
    new_norm = torch_mod.linalg.vector_norm(s_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        s_new = s_new * (orig_norm / new_norm)
    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm, new_norm
    return out


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply prefrontal working-memory persistence and refractory temperature margin."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    wm_layers = _as_int_set(p["wm_layers"], "wm_layers")
    wm_modules = {str(m) for m in p["wm_modules"]}
    bad_wm = wm_modules - {"v_proj", "o_proj", "q_proj", "k_proj"}
    if bad_wm:
        raise ValueError(
            f"Unsupported wm_modules {sorted(bad_wm)}; expected subset of ['v_proj', 'o_proj', 'q_proj', 'k_proj']"
        )
    wm_suppress_k = int(p["wm_suppress_k"])
    if wm_suppress_k < 0:
        raise ValueError(f"wm_suppress_k must be >= 0, got {wm_suppress_k!r}")
    wm_top1_damp = _as_finite_float(p["wm_top1_damp"], "wm_top1_damp", min_val=0.0)
    wm_orth_gain = _as_finite_float(p["wm_orth_gain"], "wm_orth_gain", min_val=0.0, strict_gt=True)
    wm_conserve_frob = bool(p["wm_conserve_frob"])
    wm_total_gain = _as_finite_float(p["wm_total_gain"], "wm_total_gain", min_val=0.0, strict_gt=True)

    final_norm_scale = _as_finite_float(
        p["final_norm_scale"], "final_norm_scale", min_val=0.0, strict_gt=True
    )

    late_layers = _as_int_set(p["late_layers"], "late_layers")
    late_down_gain = _as_finite_float(
        p["late_down_gain"], "late_down_gain", min_val=0.0, strict_gt=True
    )
    post_ln_scale = _as_finite_float(
        p["post_ln_scale"], "post_ln_scale", min_val=0.0, strict_gt=True
    )
    retinal_layers = _as_int_set(p["retinal_layers"], "retinal_layers")
    retinal_beta = _as_finite_float(p["retinal_beta"], "retinal_beta", min_val=0.0)
    retinal_eps = _as_finite_float(p["retinal_eps"], "retinal_eps", min_val=0.0, strict_gt=True)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0, strict_gt=True)

    use_wm = bool(wm_layers) and bool(wm_modules) and (
        wm_top1_damp != 1.0 or wm_orth_gain != 1.0 or wm_total_gain != 1.0
    )

    stats = {
        "wm_persisted": 0,
        "final_norm_scaled": 0,
        "late_down_scaled": 0,
        "post_ln_scaled": 0,
        "retinal_zca": 0,
        "clipped_tensors": 0,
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
                w_norm = float(torch.linalg.vector_norm(w_orig).item())
                delta = w_curr - w_orig
                delta_norm = float(torch.linalg.vector_norm(delta).item())
                if w_norm > 0.0 and delta_norm > max_rel_norm * w_norm:
                    w_curr = w_orig + delta * ((max_rel_norm * w_norm) / delta_norm)
                    delta_norm = max_rel_norm * w_norm
                    stats["clipped_tensors"] += 1
                rel_norms.append(delta_norm / w_norm if w_norm > 0.0 else 0.0)
                stats["final_norm_scaled"] += 1
                del w_orig, delta
                return w_curr
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None:
            stats["skipped"] += 1
            return tensor

        layer = int(m.group(1))
        rest = m.group(2)

        do_wm = (
            use_wm
            and tensor.ndim == 2
            and (layer in wm_layers)
            and rest.startswith("self_attn.")
            and rest.endswith(".weight")
            and rest.rsplit(".", 2)[-2] in wm_modules
        )
        do_late_down = (
            (layer in late_layers)
            and rest == "mlp.down_proj.weight"
            and late_down_gain != 1.0
            and tensor.ndim == 2
        )
        do_post_ln = (
            (layer in late_layers)
            and rest == "post_attention_layernorm.weight"
            and post_ln_scale != 1.0
        )
        do_retinal = (
            retinal_beta > 0.0
            and tensor.ndim == 2
            and (layer in retinal_layers)
            and rest in ("self_attn.o_proj.weight", "mlp.up_proj.weight")
        )

        if not (do_wm or do_late_down or do_post_ln or do_retinal):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = w_orig

        if do_wm:
            w_curr = _apply_wm_subspace_persistence(
                w_curr,
                suppress_k=wm_suppress_k,
                top1_damp=wm_top1_damp,
                orth_gain=wm_orth_gain,
                conserve_frob=wm_conserve_frob,
                total_gain=wm_total_gain,
                torch_mod=torch,
            )
            stats["wm_persisted"] += 1

        if do_late_down:
            w_curr = w_curr * late_down_gain
            stats["late_down_scaled"] += 1

        if do_post_ln:
            w_curr = w_curr * post_ln_scale
            stats["post_ln_scaled"] += 1

        if do_retinal:
            w_curr = _apply_retinal_zca(w_curr, retinal_beta, retinal_eps, torch)
            stats["retinal_zca"] += 1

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
    summary["transform"] = "working_memory_persistence"
    summary["params"] = {
        "wm_layers": sorted(wm_layers),
        "wm_modules": sorted(wm_modules),
        "wm_suppress_k": wm_suppress_k,
        "wm_top1_damp": wm_top1_damp,
        "wm_orth_gain": wm_orth_gain,
        "wm_conserve_frob": wm_conserve_frob,
        "wm_total_gain": wm_total_gain,
        "final_norm_scale": final_norm_scale,
        "late_layers": sorted(late_layers),
        "late_down_gain": late_down_gain,
        "post_ln_scale": post_ln_scale,
        "retinal_layers": sorted(retinal_layers),
        "retinal_beta": retinal_beta,
        "retinal_eps": retinal_eps,
        "max_rel_norm": max_rel_norm,
    }
    summary["wm_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
