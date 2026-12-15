"""Cross-Domain Transform A: Gibbs Free-Energy Temperature Annealing + Helmholtz Acoustic Notch Filtering.

Inspired by Statistical Mechanics (Gibbs entropy / temperature annealing) and
Acoustics (Helmholtz anti-resonance notch filtering):

1. **Helmholtz Acoustic Notch Filter** on attention projections (``q_proj``,
   ``k_proj``, ``o_proj``): attenuates the top-``notch_k`` dominant singular
   modes via ``f_i = 1 - depth * exp(-i / notch_width)`` (with optional
   Frobenius energy conservation and optional ``qk_gain``), damping early
   ``L0..L4`` standing-wave rank-1 feedback and late-layer reflexive echo loops.
2. **Gibbs Temperature Annealing** on MLP weights (``gate_proj``, ``up_proj``,
   ``down_proj``): applies Frobenius-preserving power-law spectrum reshaping
   ``s_i -> s_i^(1 / T)`` with ``T_late > 1.0`` (``L15..L22``) to flatten
   heavy-tailed kurtosis spikes and lift premature logit-lens entropy collapse,
   and optional ``T_mid < 1.0`` (``L8..L14``) to sharpen mid-layer routing.
3. **Work-Conservation / Boltzmann Output Gain** on late ``down_proj``
   (``L20..L23``), optional ``post_attention_layernorm.weight``, and
   ``model.norm.weight`` (``final_norm_gain``) to counteract final-layer
   residual norm attenuation.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Helmholtz Acoustic Notch Filter
    "early_notch_layers": [0, 1, 2, 3, 4],
    "early_notch_depth": 0.0,
    "late_notch_layers": [18, 19, 20, 21, 22, 23],
    "late_notch_depth": 0.0,
    "notch_modules": ["q_proj", "k_proj", "o_proj"],
    "notch_k": 4,
    "notch_width": 1.5,
    "notch_conserve_energy": True,
    "qk_gain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "qk_gain": 1.0,
    # 2. Gibbs Free-Energy Temperature Annealing
    "mid_mlp_layers": [8, 9, 10, 11, 12, 13, 14],
    "T_mid": 1.0,
    "late_mlp_layers": [15, 16, 17, 18, 19, 20, 21, 22],
    "T_late": 1.0,
    "mlp_modules": ["gate_proj", "up_proj", "down_proj"],
    "anneal_cosine_taper": False,
    # 3. Work-Conservation / Boltzmann Output Gain
    "gain_layers": [20, 21, 22, 23],
    "late_down_gain": 1.0,
    "late_post_ln_gain": 1.0,
    "final_norm_gain": 1.0,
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


def _cosine_taper(layer: int, band: set[int]) -> float:
    if not band:
        return 0.0
    lo = min(band)
    hi = max(band)
    span = hi - lo + 1
    if span <= 1:
        return 1.0
    return float(math.sin(math.pi * (layer - lo + 0.5) / span))


def _helmholtz_notch_svd(
    w_fp32: Any,
    depth: float,
    notch_k: int,
    notch_width: float,
    conserve_energy: bool,
    torch_mod: Any,
) -> Any:
    """Attenuate leading rank modes via smooth Helmholtz exponential notch."""
    u, s, vh = torch_mod.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch_mod.linalg.vector_norm(s)
    k_eff = min(notch_k, int(s.numel()))
    if k_eff > 0 and depth != 0.0:
        idx = torch_mod.arange(k_eff, dtype=torch_mod.float32, device=s.device)
        notch = (1.0 - depth * torch_mod.exp(-idx / notch_width)).clamp_min(1e-6)
        s_new = s.clone()
        s_new[:k_eff] = s[:k_eff] * notch
        del idx, notch
    else:
        s_new = s

    if conserve_energy:
        new_norm = torch_mod.linalg.vector_norm(s_new)
        if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
            s_new = s_new * (orig_norm / new_norm)

    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm
    return out


def _gibbs_anneal_svd(w_fp32: Any, temp: float, torch_mod: Any) -> Any:
    """Apply Frobenius-preserving Gibbs temperature spectral scaling s^(1/T)."""
    u, s, vh = torch_mod.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch_mod.linalg.vector_norm(s)
    beta = 1.0 / temp
    s_new = s.clamp_min(1e-12).pow(beta)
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
    """Apply Helmholtz acoustic notch filtering and Gibbs temperature annealing."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    early_notch_layers = _as_int_set(p["early_notch_layers"], "early_notch_layers")
    late_notch_layers = _as_int_set(p["late_notch_layers"], "late_notch_layers")
    early_notch_depth = _as_finite_float(
        p["early_notch_depth"], "early_notch_depth", min_val=0.0, max_val=0.99
    )
    late_notch_depth = _as_finite_float(
        p["late_notch_depth"], "late_notch_depth", min_val=0.0, max_val=0.99
    )
    notch_modules = {str(m) for m in p["notch_modules"]}
    notch_k = int(p["notch_k"])
    if notch_k < 1:
        raise ValueError(f"param 'notch_k' must be >= 1, got {notch_k!r}")
    notch_width = _as_finite_float(p["notch_width"], "notch_width", min_val=0.0, strict_gt=True)
    notch_conserve_energy = bool(p["notch_conserve_energy"])
    qk_gain_layers = _as_int_set(p["qk_gain_layers"], "qk_gain_layers")
    qk_gain = _as_finite_float(p["qk_gain"], "qk_gain", min_val=0.0, strict_gt=True)

    mid_mlp_layers = _as_int_set(p["mid_mlp_layers"], "mid_mlp_layers")
    late_mlp_layers = _as_int_set(p["late_mlp_layers"], "late_mlp_layers")
    t_mid = _as_finite_float(p["T_mid"], "T_mid", min_val=0.0, strict_gt=True)
    t_late = _as_finite_float(p["T_late"], "T_late", min_val=0.0, strict_gt=True)
    mlp_modules = {str(m) for m in p["mlp_modules"]}
    anneal_cosine_taper = bool(p["anneal_cosine_taper"])

    gain_layers = _as_int_set(p["gain_layers"], "gain_layers")
    late_down_gain = _as_finite_float(p["late_down_gain"], "late_down_gain", min_val=0.0, strict_gt=True)
    late_post_ln_gain = _as_finite_float(
        p["late_post_ln_gain"], "late_post_ln_gain", min_val=0.0, strict_gt=True
    )
    final_norm_gain = _as_finite_float(p["final_norm_gain"], "final_norm_gain", min_val=0.0, strict_gt=True)

    stats = {
        "helmholtz_notched": 0,
        "qk_scaled": 0,
        "gibbs_annealed_mid": 0,
        "gibbs_annealed_late": 0,
        "late_down_scaled": 0,
        "late_post_ln_scaled": 0,
        "final_norm_scaled": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    def _notch_depth_for_layer(layer: int) -> float:
        d_early = early_notch_depth if layer in early_notch_layers else 0.0
        d_late = late_notch_depth if layer in late_notch_layers else 0.0
        if d_early > 0.0 and d_late > 0.0:
            return 1.0 - (1.0 - d_early) * (1.0 - d_late)
        return max(d_early, d_late)

    def _temp_for_layer(layer: int) -> tuple[float, str | None]:
        if layer in late_mlp_layers and t_late != 1.0:
            if anneal_cosine_taper:
                w = _cosine_taper(layer, late_mlp_layers)
                inv_t = 1.0 + w * ((1.0 / t_late) - 1.0)
                return 1.0 / inv_t, "late"
            return t_late, "late"
        if layer in mid_mlp_layers and t_mid != 1.0:
            if anneal_cosine_taper:
                w = _cosine_taper(layer, mid_mlp_layers)
                inv_t = 1.0 + w * ((1.0 / t_mid) - 1.0)
                return 1.0 / inv_t, "mid"
            return t_mid, "mid"
        return 1.0, None

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if key == "model.norm.weight":
            if final_norm_gain != 1.0:
                out = tensor.to(torch.float32) * final_norm_gain
                stats["final_norm_scaled"] += 1
                rel_norms.append(abs(final_norm_gain - 1.0))
                return out
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None:
            stats["skipped"] += 1
            return tensor

        layer = int(m.group(1))
        rest = m.group(2)

        w_orig: Any | None = None
        w_curr: Any | None = None

        # 1. Attention Helmholtz acoustic notch + optional QK gain
        for proj in ("q_proj", "k_proj", "o_proj"):
            if rest == f"self_attn.{proj}.weight" and tensor.ndim == 2:
                depth = _notch_depth_for_layer(layer) if proj in notch_modules else 0.0
                gain = qk_gain if (proj in ("q_proj", "k_proj") and layer in qk_gain_layers) else 1.0
                if depth > 0.0 or gain != 1.0:
                    w_orig = tensor.to(torch.float32)
                    w_curr = w_orig
                    if gain != 1.0:
                        w_curr = w_curr * math.sqrt(gain)
                        stats["qk_scaled"] += 1
                    if depth > 0.0:
                        w_curr = _helmholtz_notch_svd(
                            w_curr,
                            depth=depth,
                            notch_k=notch_k,
                            notch_width=notch_width,
                            conserve_energy=notch_conserve_energy,
                            torch_mod=torch,
                        )
                        stats["helmholtz_notched"] += 1
                break
            if rest == f"self_attn.{proj}.bias" and proj in ("q_proj", "k_proj"):
                if layer in qk_gain_layers and qk_gain != 1.0:
                    w_orig = tensor.to(torch.float32)
                    w_curr = w_orig * math.sqrt(qk_gain)
                    stats["qk_scaled"] += 1
                break

        # 2. MLP Gibbs temperature annealing
        if w_curr is None and tensor.ndim == 2:
            for mod in mlp_modules:
                if rest == f"mlp.{mod}.weight":
                    temp, regime = _temp_for_layer(layer)
                    if regime is not None and temp != 1.0:
                        w_orig = tensor.to(torch.float32)
                        w_curr = _gibbs_anneal_svd(w_orig, temp=temp, torch_mod=torch)
                        if regime == "late":
                            stats["gibbs_annealed_late"] += 1
                        else:
                            stats["gibbs_annealed_mid"] += 1
                    break

        # 3. Late work-conservation / Boltzmann output gain
        if layer in gain_layers:
            if rest == "mlp.down_proj.weight" and late_down_gain != 1.0:
                if w_curr is None:
                    w_orig = tensor.to(torch.float32)
                    w_curr = w_orig
                w_curr = w_curr * late_down_gain
                stats["late_down_scaled"] += 1
            elif rest == "post_attention_layernorm.weight" and late_post_ln_gain != 1.0:
                if w_curr is None:
                    w_orig = tensor.to(torch.float32)
                    w_curr = w_orig
                w_curr = w_curr * late_post_ln_gain
                stats["late_post_ln_scaled"] += 1

        if w_curr is None or w_orig is None:
            stats["skipped"] += 1
            return tensor

        w_norm = float(torch.linalg.vector_norm(w_orig).item())
        if w_norm > 0.0:
            delta_norm = float(torch.linalg.vector_norm(w_curr - w_orig).item())
            rel_norms.append(delta_norm / w_norm)
        del w_orig
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "thermo_gibbs_anneal"
    summary["params"] = {
        "early_notch_layers": sorted(early_notch_layers),
        "early_notch_depth": early_notch_depth,
        "late_notch_layers": sorted(late_notch_layers),
        "late_notch_depth": late_notch_depth,
        "notch_modules": sorted(notch_modules),
        "notch_k": notch_k,
        "notch_width": notch_width,
        "notch_conserve_energy": notch_conserve_energy,
        "qk_gain_layers": sorted(qk_gain_layers),
        "qk_gain": qk_gain,
        "mid_mlp_layers": sorted(mid_mlp_layers),
        "T_mid": t_mid,
        "late_mlp_layers": sorted(late_mlp_layers),
        "T_late": t_late,
        "mlp_modules": sorted(mlp_modules),
        "anneal_cosine_taper": anneal_cosine_taper,
        "gain_layers": sorted(gain_layers),
        "late_down_gain": late_down_gain,
        "late_post_ln_gain": late_post_ln_gain,
        "final_norm_gain": final_norm_gain,
    }
    summary["thermo_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
