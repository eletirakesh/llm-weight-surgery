"""Neuroscience-inspired Retinal Lateral Inhibition & Spectral Sharpening transform."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_MOD_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(o_proj|up_proj|v_proj|gate_proj|down_proj)\.weight$"
)

DEFAULTS: dict[str, Any] = {
    "layer_start": 8,
    "layer_end": 22,
    "beta_o": 0.0,
    "beta_up": 0.0,
    "beta_v": 0.0,
    "eps": 1e-4,
    "gamma_gate": 1.0,
    "gamma_down": 1.0,
}


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply fractional ZCA lateral-inhibition whitening and SwiGLU spectral sharpening."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    layer_start = int(p["layer_start"])
    layer_end = int(p["layer_end"])
    eps = float(p["eps"])
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    zca_betas = {
        "o_proj": float(p["beta_o"]),
        "up_proj": float(p["beta_up"]),
        "v_proj": float(p["beta_v"]),
    }
    power_gammas = {
        "gate_proj": float(p["gamma_gate"]),
        "down_proj": float(p["gamma_down"]),
    }

    edit_counts: dict[str, int] = {
        "o_proj": 0,
        "up_proj": 0,
        "v_proj": 0,
        "gate_proj": 0,
        "down_proj": 0,
    }

    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        m = _MOD_RE.match(key)
        if m is None:
            return tensor
        layer_idx = int(m.group(1))
        if not (layer_start <= layer_idx <= layer_end):
            return tensor

        mod = m.group(2)
        beta = zca_betas.get(mod, 0.0)
        gamma = power_gammas.get(mod, 1.0)
        if mod in zca_betas and beta == 0.0:
            return tensor
        if mod in power_gammas and gamma == 1.0:
            return tensor

        w = tensor.to(torch.float32)
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        del w
        orig_norm = torch.linalg.vector_norm(s)

        if mod in zca_betas:
            s_new = s * (s * s + eps).pow(-beta)
        else:
            s_new = s.clamp_min(1e-12).pow(gamma)

        new_norm = torch.linalg.vector_norm(s_new)
        if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
            s_new = s_new * (orig_norm / new_norm)

        out = (u * s_new.unsqueeze(0)) @ vh
        del u, s, vh, s_new, orig_norm, new_norm
        edit_counts[mod] += 1
        return out

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "lateral_inhibition_surgery"
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["edit_counts"] = edit_counts
    return summary
