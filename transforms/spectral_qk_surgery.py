"""Theory 1: Attention-sharpened spectral MLP surgery (streaming, tensor-by-tensor).

Edits (all optional, identity at default params):
  * mid/late attention sharpening: q_proj/k_proj weight+bias scaled by sqrt(gain) so
    attention logits scale by ``gain`` (v_proj / o_proj untouched).
  * layer-0 top-1 singular damping on q_proj/k_proj weights.
  * MLP spectral reshaping: S -> S**gamma rescaled to preserve ||S||_2.
  * late verification layers: down_proj and post_attention_layernorm gains.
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
    "mid_qk_layers": [12, 13, 14, 15, 16],
    "mid_qk_gain": 1.0,
    "late_qk_layers": [20, 21, 22, 23],
    "late_qk_gain": 1.0,
    "l0_top1_damp": 1.0,
    "mlp_layers": [14, 15, 16, 17, 18, 19, 20, 21],
    "mlp_gamma": 1.0,
    "mlp_modules": ["gate_proj", "up_proj", "down_proj"],
    "late_mlp_layers": [22, 23],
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


def _as_pos_float(value: Any, name: str, allow_zero: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ValueError(f"param {name!r} must be a finite positive number, got {value!r}")
    return v


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = dict(DEFAULTS)
    p.update(params or {})

    mid_layers = _as_int_set(p["mid_qk_layers"], "mid_qk_layers")
    late_layers = _as_int_set(p["late_qk_layers"], "late_qk_layers")
    mid_gain = _as_pos_float(p["mid_qk_gain"], "mid_qk_gain")
    late_gain = _as_pos_float(p["late_qk_gain"], "late_qk_gain")
    l0_damp = _as_pos_float(p["l0_top1_damp"], "l0_top1_damp", allow_zero=True)
    mlp_layers = _as_int_set(p["mlp_layers"], "mlp_layers")
    mlp_gamma = _as_pos_float(p["mlp_gamma"], "mlp_gamma")
    mlp_modules = {str(m) for m in p["mlp_modules"]}
    late_mlp_layers = _as_int_set(p["late_mlp_layers"], "late_mlp_layers")
    late_down_gain = _as_pos_float(p["late_down_gain"], "late_down_gain", allow_zero=True)
    late_post_ln_gain = _as_pos_float(p["late_post_ln_gain"], "late_post_ln_gain", allow_zero=True)

    edits = {
        "qk_scaled": [],
        "l0_damped": [],
        "mlp_reshaped": [],
        "late_down_scaled": [],
        "late_post_ln_scaled": [],
    }

    def qk_scale_for_layer(layer: int) -> float:
        gain = 1.0
        if layer in mid_layers:
            gain *= mid_gain
        if layer in late_layers:
            gain *= late_gain
        return gain

    @torch.no_grad()
    def tensor_fn(key: str, tensor: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        m = _LAYER_RE.match(key)
        if m is None:
            return tensor
        layer = int(m.group(1))
        rest = m.group(2)

        # --- attention q/k sharpening (weight and bias) ---
        for proj in ("q_proj", "k_proj"):
            if rest in (f"self_attn.{proj}.weight", f"self_attn.{proj}.bias"):
                gain = qk_scale_for_layer(layer)
                out = tensor
                if gain != 1.0:
                    out = tensor.to(torch.float32) * math.sqrt(gain)
                    edits["qk_scaled"].append(key)
                if rest.endswith(".weight") and layer == 0 and l0_damp != 1.0:
                    w = out.to(torch.float32)
                    u, s, vh = torch.linalg.svd(w, full_matrices=False)
                    # rank-1 correction: scale only S[0]
                    w = w + (l0_damp - 1.0) * s[0] * torch.outer(u[:, 0], vh[0, :])
                    out = w
                    del u, s, vh
                    edits["l0_damped"].append(key)
                return out

        # --- MLP spectral reshaping ---
        if layer in mlp_layers and mlp_gamma != 1.0:
            for mod in mlp_modules:
                if rest == f"mlp.{mod}.weight" and tensor.ndim == 2:
                    w = tensor.to(torch.float32)
                    u, s, vh = torch.linalg.svd(w, full_matrices=False)
                    norm_old = torch.linalg.vector_norm(s)
                    s_new = s.clamp_min(0).pow(mlp_gamma)
                    norm_new = torch.linalg.vector_norm(s_new)
                    if float(norm_new) > 0:
                        s_new = s_new * (norm_old / norm_new)
                    out = (u * s_new.unsqueeze(0)) @ vh
                    del u, s, vh, s_new, w
                    edits["mlp_reshaped"].append(key)
                    return out

        # --- late verification layers ---
        if layer in late_mlp_layers:
            if rest == "mlp.down_proj.weight" and late_down_gain != 1.0:
                edits["late_down_scaled"].append(key)
                return tensor.to(torch.float32) * late_down_gain
            if rest == "post_attention_layernorm.weight" and late_post_ln_gain != 1.0:
                edits["late_post_ln_scaled"].append(key)
                return tensor.to(torch.float32) * late_post_ln_gain

        return tensor

    summary = stream_transform_checkpoint(base_dir, out_dir, tensor_fn, context)
    summary["transform"] = "spectral_qk_surgery"
    summary["params"] = {
        "mid_qk_layers": sorted(mid_layers),
        "mid_qk_gain": mid_gain,
        "late_qk_layers": sorted(late_layers),
        "late_qk_gain": late_gain,
        "l0_top1_damp": l0_damp,
        "mlp_layers": sorted(mlp_layers),
        "mlp_gamma": mlp_gamma,
        "mlp_modules": sorted(mlp_modules),
        "late_mlp_layers": sorted(late_mlp_layers),
        "late_down_gain": late_down_gain,
        "late_post_ln_gain": late_post_ln_gain,
    }
    summary["edit_counts"] = {k: len(v) for k, v in edits.items()}
    return summary
