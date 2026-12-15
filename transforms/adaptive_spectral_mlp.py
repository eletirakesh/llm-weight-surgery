"""Theory 4: Asymmetric SwiGLU spectral power reshaping and Marchenko-Pastur denoising.

Applies layer-tapered, Frobenius-norm-preserving singular value reshaping with
optional soft-thresholding on noisy tail modes across ``gate_proj``, ``up_proj``,
``down_proj``, and ``o_proj``, plus optional late-layer verification gains.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import torch

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "layer_start": 8,
    "layer_end": 21,
    "cosine_taper": True,
    "gamma_gate": 1.0,
    "gamma_up": 1.0,
    "gamma_down": 1.0,
    "gamma_o": 1.0,
    "mp_tau": 0.0,
    "late_layers": [22, 23],
    "late_down_gain": 1.0,
    "late_post_ln_gain": 1.0,
}


def _as_int_set(value: Any, name: str) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    if isinstance(value, (list, tuple, set)):
        return {int(v) for v in value}
    raise ValueError(f"param {name!r} must be a list of ints, got {type(value).__name__}")


def _as_finite_float(value: Any, name: str, min_val: float = 0.0, strict_gt: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < min_val or (strict_gt and v == min_val):
        op = ">" if strict_gt else ">="
        raise ValueError(f"param {name!r} must be finite and {op} {min_val}, got {value!r}")
    return v


def _layer_taper_weight(layer: int, layer_start: int, layer_end: int, cosine_taper: bool) -> float:
    if not cosine_taper:
        return 1.0
    span = layer_end - layer_start + 1
    idx = layer - layer_start
    return float(math.sin(math.pi * (idx + 0.5) / span))


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = dict(DEFAULTS)
    p.update(params or {})

    layer_start = int(p["layer_start"])
    layer_end = int(p["layer_end"])
    if layer_end < layer_start:
        raise ValueError("layer_end must be >= layer_start")

    cosine_taper = bool(p["cosine_taper"])
    gamma_gate = _as_finite_float(p["gamma_gate"], "gamma_gate", min_val=0.0, strict_gt=True)
    gamma_up = _as_finite_float(p["gamma_up"], "gamma_up", min_val=0.0, strict_gt=True)
    gamma_down = _as_finite_float(p["gamma_down"], "gamma_down", min_val=0.0, strict_gt=True)
    gamma_o = _as_finite_float(p["gamma_o"], "gamma_o", min_val=0.0, strict_gt=True)
    mp_tau = _as_finite_float(p["mp_tau"], "mp_tau", min_val=0.0, strict_gt=False)
    late_layers = _as_int_set(p["late_layers"], "late_layers")
    late_down_gain = _as_finite_float(p["late_down_gain"], "late_down_gain", min_val=0.0, strict_gt=False)
    late_post_ln_gain = _as_finite_float(
        p["late_post_ln_gain"], "late_post_ln_gain", min_val=0.0, strict_gt=False
    )

    module_gammas = {
        "mlp.gate_proj.weight": gamma_gate,
        "mlp.up_proj.weight": gamma_up,
        "mlp.down_proj.weight": gamma_down,
        "self_attn.o_proj.weight": gamma_o,
    }

    edits = {
        "spectral_reshaped": 0,
        "late_down_scaled": 0,
        "late_post_ln_scaled": 0,
    }

    @torch.no_grad()
    def tensor_fn(key: str, tensor: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        del orig_dtype
        m = _LAYER_RE.match(key)
        if m is None:
            return tensor
        layer = int(m.group(1))
        rest = m.group(2)

        out = tensor
        if layer_start <= layer <= layer_end and rest in module_gammas and tensor.ndim == 2:
            weight = _layer_taper_weight(layer, layer_start, layer_end, cosine_taper)
            eff_gamma = 1.0 + weight * (module_gammas[rest] - 1.0)
            eff_tau = weight * mp_tau if cosine_taper else mp_tau

            if eff_gamma != 1.0 or eff_tau > 0.0:
                w = out.to(torch.float32)
                u, s, vh = torch.linalg.svd(w, full_matrices=False)
                norm_orig = torch.linalg.vector_norm(s)

                if eff_tau > 0.0:
                    s_med = torch.median(s)
                    s_shrunk = torch.clamp(s - eff_tau * s_med, min=1e-6)
                else:
                    s_shrunk = torch.clamp(s, min=0.0)

                s_new = s_shrunk.pow(eff_gamma)
                norm_new = torch.linalg.vector_norm(s_new)
                if float(norm_new) > 0.0:
                    s_new = s_new * (norm_orig / norm_new)

                out = (u * s_new.unsqueeze(0)) @ vh
                del w, u, s, s_shrunk, s_new, vh
                edits["spectral_reshaped"] += 1

        if layer in late_layers:
            if rest == "mlp.down_proj.weight" and late_down_gain != 1.0:
                out = out.to(torch.float32) * late_down_gain
                edits["late_down_scaled"] += 1
            elif rest == "post_attention_layernorm.weight" and late_post_ln_gain != 1.0:
                out = out.to(torch.float32) * late_post_ln_gain
                edits["late_post_ln_scaled"] += 1

        return out

    summary = stream_transform_checkpoint(base_dir, out_dir, tensor_fn, context)
    summary["transform"] = "adaptive_spectral_mlp"
    summary["params"] = {
        "layer_start": layer_start,
        "layer_end": layer_end,
        "cosine_taper": cosine_taper,
        "gamma_gate": gamma_gate,
        "gamma_up": gamma_up,
        "gamma_down": gamma_down,
        "gamma_o": gamma_o,
        "mp_tau": mp_tau,
        "late_layers": sorted(late_layers),
        "late_down_gain": late_down_gain,
        "late_post_ln_gain": late_post_ln_gain,
    }
    summary["edit_counts"] = edits
    return summary
