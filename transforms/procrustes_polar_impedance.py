"""Cross-Domain Transform E: Orthogonal Procrustes Waveguide Alignment + Hencky Log-Strain Equalization.

Inspired by Continuum Mechanics (Polar Decomposition & Hencky logarithmic strain
equalization) and Electromagnetics (Orthogonal Procrustes adjacent-layer
waveguide frame alignment):

1. **Orthogonal Procrustes Waveguide Alignment** (``procrustes_layers``,
   default ``8..21`` on ``o_proj`` ``[896, 896]`` and ``down_proj`` ``[896, 4864]``):
   Reads ``W_{l+1}`` via short-lived ``safe_open`` and solves
   ``max_{R in O(d)} tr(R^T W_{l+1} W_l^T)`` via SVD of ``M = W_{l+1} @ W_l^T``
   (enforcing ``det(R) = +1`` when ``proper_rotation=True``). Forms fractional
   step ``R_frac = (1 - align_alpha) * I + align_alpha * R``, re-orthogonalizes
   via polar SVD ``U_f V_f^T``, and applies ``W'_l = R_frac @ W_l`` — preserving
   exact singular values and Frobenius norm of ``W_l`` with zero spectral blurring.
2. **Hencky Log-Strain Equalization** (``strain_layers``, default ``12..21`` on
   ``gate_proj``, ``up_proj``, ``down_proj``): compresses extreme stretch
   anisotropy around ``s_ref = median(s)`` via
   ``s_new = exp(hencky_mu * log(s / s_ref)) * s_ref``, rescaled to conserve ``||W||_F``.
3. **Optional Anti-Spike Channel Equalization Synergy Hook** (``antispike_layers``,
   empty by default): Frobenius-conserving neuron row/col norm compression above
   ``spike_thresh * median`` via ``norm_power``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_ALLOWED_PROCRUSTES_MODULES: frozenset[str] = frozenset({"o_proj", "down_proj"})
_ALLOWED_STRAIN_MODULES: frozenset[str] = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
_ALLOWED_ANTISPIKE_MODULES: frozenset[str] = frozenset({"gate_proj", "up_proj", "down_proj"})

DEFAULTS: dict[str, Any] = {
    # 1. Orthogonal Procrustes waveguide alignment
    "procrustes_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "procrustes_modules": ["o_proj", "down_proj"],
    "align_alpha": 0.0,
    "proper_rotation": True,
    # 2. Hencky log-strain singular equalization
    "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "strain_modules": ["gate_proj", "up_proj", "down_proj"],
    "hencky_mu": 1.0,
    "strain_eps": 1e-6,
    # 3. Optional anti-spike channel equalization synergy hook
    "antispike_layers": [],
    "antispike_modules": ["gate_proj", "up_proj", "down_proj"],
    "norm_power": 1.0,
    "spike_thresh": 1.20,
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


def _module_name_for_weight(rest: str) -> str | None:
    if not rest.endswith(".weight"):
        return None
    if rest.startswith("self_attn."):
        return rest[len("self_attn."):-len(".weight")]
    if rest.startswith("mlp."):
        return rest[len("mlp."):-len(".weight")]
    return None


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


def _polar_orthogonal(mat: Any, proper_rotation: bool) -> Any:
    import torch

    u, _, vh = torch.linalg.svd(mat, full_matrices=False)
    r = u @ vh
    if proper_rotation and float(torch.linalg.det(r).item()) < 0.0:
        u_adj = u.clone()
        u_adj[:, -1] *= -1.0
        r = u_adj @ vh
        del u_adj
    del u, vh
    return r


def _apply_procrustes_align(
    w_curr: Any,
    w_next: Any,
    align_alpha: float,
    proper_rotation: bool,
) -> tuple[Any, bool]:
    import torch

    m = w_next @ w_curr.T
    if float(torch.linalg.vector_norm(m).item()) <= 1e-12:
        del m
        return w_curr, False

    r_full = _polar_orthogonal(m, proper_rotation=proper_rotation)
    del m
    eye = torch.eye(r_full.shape[0], dtype=torch.float32, device=r_full.device)
    r_blend = (1.0 - align_alpha) * eye + align_alpha * r_full
    del eye, r_full

    r_frac = _polar_orthogonal(r_blend, proper_rotation=proper_rotation)
    del r_blend
    w_aligned = r_frac @ w_curr
    del r_frac
    return w_aligned, True


def _apply_hencky_strain(w_fp32: Any, hencky_mu: float, strain_eps: float) -> Any:
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    if s.numel() == 0:
        del u, s, vh
        return w_fp32

    orig_norm = torch.linalg.vector_norm(s)
    s_safe = torch.clamp(s, min=strain_eps)
    s_ref = torch.median(s_safe)
    if float(s_ref.item()) <= strain_eps:
        del u, s, vh, s_safe, s_ref, orig_norm
        return w_fp32

    log_strain = torch.log(s_safe / s_ref)
    s_new = torch.exp(hencky_mu * log_strain) * s_ref
    new_norm = torch.linalg.vector_norm(s_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        s_new = s_new * (orig_norm / new_norm)

    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_safe, s_ref, log_strain, s_new, orig_norm, new_norm
    return out


def _apply_antispike_equalization(
    w_fp32: Any,
    mod_name: str,
    norm_power: float,
    spike_thresh: float,
) -> tuple[Any, bool]:
    import torch

    axis = 0 if mod_name == "down_proj" else 1
    norms = torch.linalg.vector_norm(w_fp32, dim=axis)
    med = torch.median(norms)
    if float(med.item()) <= 1e-12:
        del norms, med
        return w_fp32, False

    orig_frob = torch.linalg.vector_norm(w_fp32)
    u = norms / med
    if spike_thresh <= 1.0:
        u_eq = u.clamp_min(1e-12).pow(norm_power)
    else:
        u_eq = torch.where(
            u > spike_thresh,
            spike_thresh * (u / spike_thresh).pow(norm_power),
            u,
        )
    scale = torch.where(u > 1e-12, u_eq / u, torch.ones_like(u))
    w_eq = w_fp32 * (scale.unsqueeze(0) if axis == 0 else scale.unsqueeze(1))
    new_frob = torch.linalg.vector_norm(w_eq)
    if float(new_frob.item()) > 1e-12 and float(orig_frob.item()) > 0.0:
        w_eq = w_eq * (orig_frob / new_frob)

    del norms, med, orig_frob, u, u_eq, scale, new_frob
    return w_eq, True


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply Procrustes waveguide alignment, Hencky log-strain equalization, and optional anti-spike."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    procrustes_layers = _as_int_set(p["procrustes_layers"], "procrustes_layers")
    procrustes_modules = {str(m) for m in p["procrustes_modules"]}
    bad_proc = procrustes_modules - _ALLOWED_PROCRUSTES_MODULES
    if bad_proc:
        raise ValueError(
            f"Unsupported procrustes_modules {sorted(bad_proc)}; allowed: {sorted(_ALLOWED_PROCRUSTES_MODULES)}"
        )
    align_alpha = _as_finite_float(p["align_alpha"], "align_alpha", min_val=0.0, max_val=1.0)
    proper_rotation = bool(p["proper_rotation"])

    strain_layers = _as_int_set(p["strain_layers"], "strain_layers")
    strain_modules = {str(m) for m in p["strain_modules"]}
    bad_strain = strain_modules - _ALLOWED_STRAIN_MODULES
    if bad_strain:
        raise ValueError(
            f"Unsupported strain_modules {sorted(bad_strain)}; allowed: {sorted(_ALLOWED_STRAIN_MODULES)}"
        )
    hencky_mu = _as_finite_float(p["hencky_mu"], "hencky_mu", min_val=0.0, strict_gt=True)
    strain_eps = _as_finite_float(p["strain_eps"], "strain_eps", min_val=0.0, strict_gt=True)

    antispike_layers = _as_int_set(p["antispike_layers"], "antispike_layers")
    antispike_modules = {str(m) for m in p["antispike_modules"]}
    bad_anti = antispike_modules - _ALLOWED_ANTISPIKE_MODULES
    if bad_anti:
        raise ValueError(
            f"Unsupported antispike_modules {sorted(bad_anti)}; allowed: {sorted(_ALLOWED_ANTISPIKE_MODULES)}"
        )
    norm_power = _as_finite_float(p["norm_power"], "norm_power", min_val=0.0, strict_gt=True)
    spike_thresh = _as_finite_float(p["spike_thresh"], "spike_thresh", min_val=0.0, strict_gt=True)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_proc_any = align_alpha > 0.0 and bool(procrustes_layers) and bool(procrustes_modules)
    key_map = _index_shards(base_path) if do_proc_any else {}

    stats: dict[str, int] = {
        "procrustes_aligned": 0,
        "hencky_equalized": 0,
        "antispike_equalized": 0,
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

        do_proc = do_proc_any and layer_idx in procrustes_layers and mod_name in procrustes_modules
        do_strain = hencky_mu != 1.0 and layer_idx in strain_layers and mod_name in strain_modules
        do_anti = norm_power != 1.0 and layer_idx in antispike_layers and mod_name in antispike_modules

        if not (do_proc or do_strain or do_anti):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w = w_orig.clone()
        modified = False

        if do_proc:
            next_key = f"model.layers.{layer_idx + 1}.{rest}"
            w_next_raw = _read_tensor(key_map, next_key)
            if w_next_raw is not None and w_next_raw.shape == w.shape:
                w_next = w_next_raw.to(torch.float32)
                del w_next_raw
                w, aligned = _apply_procrustes_align(
                    w, w_next, align_alpha=align_alpha, proper_rotation=proper_rotation
                )
                del w_next
                if aligned:
                    stats["procrustes_aligned"] += 1
                    modified = True
            else:
                del w_next_raw

        if do_strain:
            w = _apply_hencky_strain(w, hencky_mu=hencky_mu, strain_eps=strain_eps)
            stats["hencky_equalized"] += 1
            modified = True

        if do_anti:
            w, eq_ok = _apply_antispike_equalization(
                w, mod_name=mod_name, norm_power=norm_power, spike_thresh=spike_thresh
            )
            if eq_ok:
                stats["antispike_equalized"] += 1
                modified = True

        if not modified:
            del w, w_orig
            stats["skipped"] += 1
            return tensor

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
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "procrustes_polar_impedance"
    summary["params"] = {
        "procrustes_layers": sorted(procrustes_layers),
        "procrustes_modules": sorted(procrustes_modules),
        "align_alpha": align_alpha,
        "proper_rotation": proper_rotation,
        "strain_layers": sorted(strain_layers),
        "strain_modules": sorted(strain_modules),
        "hencky_mu": hencky_mu,
        "strain_eps": strain_eps,
        "antispike_layers": sorted(antispike_layers),
        "antispike_modules": sorted(antispike_modules),
        "norm_power": norm_power,
        "spike_thresh": spike_thresh,
        "max_rel_norm": max_rel_norm,
    }
    summary["procrustes_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
