"""Cross-Domain Transform C: Block Walsh-Hadamard Subband Equalization & Channel Homeostasis.

Inspired by Signal Processing (Block Walsh-Hadamard multi-scale sequency
subband filtering) and Information/Coding Theory (channel equalization and
robust anti-spike homeostasis):

1. **Block Walsh-Hadamard (WHT) Subband Equalization**:
   Transforms weight matrices in orthonormal sequency-ordered Hadamard blocks
   (choosing power-of-2 block size via ``gcd(dim, block_size)`` so Qwen2.5
   ``896 = 7*128``, ``4864 = 19*256``, ``128 = 2*64`` decompose cleanly),
   damps lowest-sequency DC modes (``dc_scale <= 1.0``) to curb repetitive
   low-frequency habits, and boosts mid/high-sequency detail bands
   (``detail_gain >= 1.0``) with optional block Frobenius norm conservation.
2. **Coding-Theory Channel Equalization (Anti-Spike Homeostasis)** on late-mid
   MLPs (``L14..L22``): compresses extreme neuron L2 norms (rows of
   ``gate_proj``/``up_proj``, columns of ``down_proj``) above
   ``spike_thresh * median`` using ``norm_power < 1.0`` while preserving total
   layer Frobenius norm.
3. Enforces per-tensor ``max_rel_norm`` trust region and preserves ``bfloat16``.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. Block Walsh-Hadamard Subband Equalization
    "wht_layer_start": 4,
    "wht_layer_end": 22,
    "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"],
    "wht_mode": "2d",
    "block_size": 64,
    "dc_bands": 4,
    "dc_scale": 1.0,
    "detail_gain": 1.0,
    "conserve_norm": True,
    # 2. Coding-Theory Channel Equalization (Anti-Spike Homeostasis)
    "eq_layer_start": 14,
    "eq_layer_end": 22,
    "eq_modules": ["gate_proj", "up_proj", "down_proj"],
    "norm_power": 1.0,
    "spike_thresh": 1.25,
    # 3. Trust region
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


def _is_power_of_two(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


@lru_cache(maxsize=16)
def _sequency_hadamard(n: int) -> Any:
    """Return an orthonormal sequency-ordered Walsh-Hadamard matrix of size n x n."""
    import torch

    if not _is_power_of_two(n):
        raise ValueError(f"Hadamard block size must be a power of 2 >= 2, got {n}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    step = 1
    while step < n:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0) * (1.0 / math.sqrt(2.0))
        step *= 2

    # Sort rows by sequency (number of zero-crossings along each row) ascending.
    signs = torch.sign(h)
    flips = (signs[:, :-1] * signs[:, 1:] < 0).sum(dim=1)
    order = torch.argsort(flips, stable=True)
    return h[order].contiguous()


def _effective_block_size(dim: int, requested: int) -> int:
    b = math.gcd(dim, requested)
    if _is_power_of_two(b):
        return b
    return 1


def _build_1d_subband_mask(b: int, dc_bands: int, dc_scale: float, detail_gain: float, torch_mod: Any) -> Any:
    k_dc = max(1, min(dc_bands, b - 1)) if b > 1 else 1
    idx = torch_mod.arange(b, dtype=torch_mod.float32)
    gain = torch_mod.full((b,), float(detail_gain), dtype=torch_mod.float32)
    gain[:k_dc] = float(dc_scale)
    if b > k_dc + 1:
        # Smoothly ramp detail bands from 1.0 toward detail_gain if dc_bands > 0.
        t = (idx[k_dc:] - float(k_dc)) / float(max(b - 1 - k_dc, 1))
        gain[k_dc:] = 1.0 + t * (float(detail_gain) - 1.0)
    return gain


def _apply_wht_subband(
    w_fp32: Any,
    mod_name: str,
    wht_mode: str,
    block_size: int,
    dc_bands: int,
    dc_scale: float,
    detail_gain: float,
    conserve_norm: bool,
    torch_mod: Any,
) -> Any:
    m, n = int(w_fp32.shape[0]), int(w_fp32.shape[1])

    if wht_mode == "1d":
        # Transform neuron-feature axis: cols for down_proj/o_proj, rows for gate/up/k/v/q.
        use_cols = mod_name in ("down_proj", "o_proj")
        dim = n if use_cols else m
        b = _effective_block_size(dim, block_size)
        if b < 2:
            return w_fp32
        h = _sequency_hadamard(b)
        mask = _build_1d_subband_mask(b, dc_bands, dc_scale, detail_gain, torch_mod)
        if use_cols:
            blocks = w_fp32.reshape(m, dim // b, b)
            spec = blocks @ h.T
            if conserve_norm:
                orig_bn = torch_mod.linalg.vector_norm(spec, dim=-1, keepdim=True)
            spec = spec * mask.view(1, 1, b)
            if conserve_norm:
                new_bn = torch_mod.linalg.vector_norm(spec, dim=-1, keepdim=True).clamp_min(1e-12)
                spec = spec * (orig_bn / new_bn)
            out = (spec @ h).reshape(m, n)
        else:
            blocks = w_fp32.reshape(dim // b, b, n)
            spec = torch_mod.einsum("rb,kbn->krn", h, blocks)
            if conserve_norm:
                orig_bn = torch_mod.linalg.vector_norm(spec, dim=1, keepdim=True)
            spec = spec * mask.view(1, b, 1)
            if conserve_norm:
                new_bn = torch_mod.linalg.vector_norm(spec, dim=1, keepdim=True).clamp_min(1e-12)
                spec = spec * (orig_bn / new_bn)
            out = torch_mod.einsum("br,krn->kbn", h.T, spec).reshape(m, n)
        return out

    if wht_mode == "2d":
        br = _effective_block_size(m, block_size)
        bc = _effective_block_size(n, block_size)
        if br < 2 or bc < 2:
            return w_fp32
        hr = _sequency_hadamard(br)
        hc = _sequency_hadamard(bc)
        kr = max(1, min(dc_bands, br - 1))
        kc = max(1, min(dc_bands, bc - 1))

        ur = torch_mod.arange(br, dtype=torch_mod.float32).unsqueeze(1)
        vc = torch_mod.arange(bc, dtype=torch_mod.float32).unsqueeze(0)
        is_dc = (ur < float(kr)) & (vc < float(kc))
        seq_norm = 0.5 * (ur / float(max(br - 1, 1)) + vc / float(max(bc - 1, 1)))
        detail_ramp = 1.0 + seq_norm * (float(detail_gain) - 1.0)
        mask2d = torch_mod.where(
            is_dc,
            torch_mod.full_like(seq_norm, float(dc_scale)),
            detail_ramp,
        )

        # Reshape into [nr, br, nc, bc] -> [nr, nc, br, bc]
        nr, nc = m // br, n // bc
        blocks = w_fp32.reshape(nr, br, nc, bc).permute(0, 2, 1, 3)
        spec = hr @ blocks @ hc.T
        if conserve_norm:
            orig_bn = torch_mod.linalg.vector_norm(spec, dim=(-2, -1), keepdim=True)
        spec = spec * mask2d.view(1, 1, br, bc)
        if conserve_norm:
            new_bn = torch_mod.linalg.vector_norm(spec, dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            spec = spec * (orig_bn / new_bn)
        recon = hr.T @ spec @ hc
        return recon.permute(0, 2, 1, 3).reshape(m, n)

    raise ValueError(f"Unsupported wht_mode {wht_mode!r}; expected '2d' or '1d'.")


def _apply_channel_equalization(
    w_fp32: Any,
    mod_name: str,
    norm_power: float,
    spike_thresh: float,
    torch_mod: Any,
) -> Any:
    """Soft-compress outlier neuron row/column L2 norms toward median while conserving ||W||_F."""
    orig_frob = torch_mod.linalg.vector_norm(w_fp32)
    if float(orig_frob.item()) <= 1e-12:
        return w_fp32

    is_col_neurons = mod_name == "down_proj"
    reduce_dim = 0 if is_col_neurons else 1
    norms = torch_mod.linalg.vector_norm(w_fp32, dim=reduce_dim)
    med = float(torch_mod.median(norms).item())
    if med <= 1e-12:
        return w_fp32

    u = norms / med
    if spike_thresh <= 1.0:
        u_eq = u.clamp_min(1e-12).pow(norm_power)
    else:
        u_eq = torch_mod.where(
            u > spike_thresh,
            spike_thresh * (u / spike_thresh).pow(norm_power),
            u,
        )
    scale = (u_eq / u.clamp_min(1e-12)).clamp_min(0.0)
    out = w_fp32 * (scale.unsqueeze(0) if is_col_neurons else scale.unsqueeze(1))

    new_frob = torch_mod.linalg.vector_norm(out)
    if float(new_frob.item()) > 1e-12:
        out = out * (orig_frob / new_frob)
    return out


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply block Walsh-Hadamard subband equalization and anti-spike channel homeostasis."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    wht_layer_start = int(p["wht_layer_start"])
    wht_layer_end = int(p["wht_layer_end"])
    if wht_layer_end < wht_layer_start:
        raise ValueError("wht_layer_end must be >= wht_layer_start")
    wht_modules = {str(m) for m in p["wht_modules"]}
    wht_mode = str(p["wht_mode"]).strip().lower()
    if wht_mode not in ("2d", "1d"):
        raise ValueError(f"wht_mode must be '2d' or '1d', got {wht_mode!r}")

    block_size = int(p["block_size"])
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of 2 >= 2, got {block_size!r}")
    dc_bands = int(p["dc_bands"])
    if dc_bands < 1:
        raise ValueError(f"dc_bands must be >= 1, got {dc_bands!r}")
    dc_scale = _as_finite_float(p["dc_scale"], "dc_scale", min_val=0.0, strict_gt=True)
    detail_gain = _as_finite_float(p["detail_gain"], "detail_gain", min_val=0.0, strict_gt=True)
    conserve_norm = bool(p["conserve_norm"])

    eq_layer_start = int(p["eq_layer_start"])
    eq_layer_end = int(p["eq_layer_end"])
    if eq_layer_end < eq_layer_start:
        raise ValueError("eq_layer_end must be >= eq_layer_start")
    eq_modules = {str(m) for m in p["eq_modules"]}
    norm_power = _as_finite_float(p["norm_power"], "norm_power", min_val=0.0, max_val=2.0, strict_gt=True)
    spike_thresh = _as_finite_float(p["spike_thresh"], "spike_thresh", min_val=0.0, strict_gt=True)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0, strict_gt=True)

    use_wht = dc_scale != 1.0 or detail_gain != 1.0
    use_eq = norm_power != 1.0

    stats = {
        "wht_equalized": 0,
        "channel_equalized": 0,
        "clipped_tensors": 0,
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

        layer = int(m.group(1))
        rest = m.group(2)
        if not rest.endswith(".weight"):
            stats["skipped"] += 1
            return tensor

        mod_name = rest.rsplit(".", 2)[-2]
        do_wht = use_wht and (wht_layer_start <= layer <= wht_layer_end) and (mod_name in wht_modules)
        do_eq = use_eq and (eq_layer_start <= layer <= eq_layer_end) and (mod_name in eq_modules)

        if not do_wht and not do_eq:
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = w_orig

        if do_wht:
            w_curr = _apply_wht_subband(
                w_curr,
                mod_name=mod_name,
                wht_mode=wht_mode,
                block_size=block_size,
                dc_bands=dc_bands,
                dc_scale=dc_scale,
                detail_gain=detail_gain,
                conserve_norm=conserve_norm,
                torch_mod=torch,
            )
            stats["wht_equalized"] += 1

        if do_eq:
            w_curr = _apply_channel_equalization(
                w_curr,
                mod_name=mod_name,
                norm_power=norm_power,
                spike_thresh=spike_thresh,
                torch_mod=torch,
            )
            stats["channel_equalized"] += 1

        w_norm = float(torch.linalg.vector_norm(w_orig).item())
        delta = w_curr - w_orig
        delta_norm = float(torch.linalg.vector_norm(delta).item())
        if w_norm > 0.0 and delta_norm > max_rel_norm * w_norm:
            scale = (max_rel_norm * w_norm) / delta_norm
            w_curr = w_orig + delta * scale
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
    summary["transform"] = "wavelet_error_correction"
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["wavelet_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
