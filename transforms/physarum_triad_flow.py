"""Cross-Domain Transform O: Physarum Slime-Mold Triad Conductance Flow.

Inspired by Slime-Mold (*Physarum polycephalum*) Adaptive Transport Networks:
On ``mlp.down_proj.weight`` (``[896, 4864]``) in ``physarum_layers`` (default
``14..21``), loads paired ``mlp.gate_proj.weight`` and ``mlp.up_proj.weight``
via short-lived ``safe_open`` (``_index_shards`` / ``_read_tensor``).
For each neuron triad ``i``:
- ``g_i = ||gate[i, :]||_2``, ``u_i = ||up[i, :]||_2``, ``d_i = ||down[:, i]||_2``
- ``c_i = <gate[i, :], up[i, :]> / (g_i * u_i + 1e-12)``
- ``phi_i = (g_i * u_i * d_i)^{1/3} * clamp(1 + physarum_coh * c_i, min=0.1)``
- ``m_i = (phi_i / median(phi)) ** physarum_p``
Scales ``down[:, i] *= m_i`` and rescales ``down_proj`` to conserve exact ``||W||_F``.

Protects ``q_proj`` and ``input_layernorm``, enforces per-tensor ``max_rel_norm``
(default ``0.15``), preserves ``bfloat16`` via ``stream_transform_checkpoint``,
and is an exact bit-for-bit identity at defaults (``physarum_p = 0.0``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "physarum_layers": [14, 15, 16, 17, 18, 19, 20, 21],
    "physarum_p": 0.0,
    "physarum_coh": 0.2,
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
        return f.get_tensor(key)


def _apply_physarum_flow(
    down_fp32: Any,
    gate_fp32: Any,
    up_fp32: Any,
    physarum_p: float,
    physarum_coh: float,
) -> tuple[Any, bool]:
    import torch

    g_i = torch.linalg.vector_norm(gate_fp32, dim=1)
    u_i = torch.linalg.vector_norm(up_fp32, dim=1)
    d_i = torch.linalg.vector_norm(down_fp32, dim=0)
    c_i = (gate_fp32 * up_fp32).sum(dim=1) / (g_i * u_i + 1e-12)

    triad_geom = (g_i * u_i * d_i).clamp(min=1e-12).pow(1.0 / 3.0)
    coh_factor = torch.clamp(1.0 + physarum_coh * c_i, min=0.1)
    phi = triad_geom * coh_factor
    del g_i, u_i, d_i, c_i, triad_geom, coh_factor

    med_phi = torch.median(phi).clamp(min=1e-12)
    m_i = (phi / med_phi).clamp(min=1e-12).pow(physarum_p)
    del phi, med_phi

    orig_frob = torch.linalg.vector_norm(down_fp32)
    w_new = down_fp32 * m_i.unsqueeze(0)
    del m_i

    new_frob = torch.linalg.vector_norm(w_new)
    if float(new_frob.item()) <= 1e-12 or float(orig_frob.item()) <= 0.0:
        del orig_frob, new_frob, w_new
        return down_fp32, False

    w_new = w_new * (orig_frob / new_frob)
    del orig_frob, new_frob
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
    """Apply Physarum Slime-Mold Triad Conductance Flow on mlp.down_proj.weight."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    physarum_layers = _as_int_set(p["physarum_layers"], "physarum_layers")
    physarum_p = _as_finite_float(p["physarum_p"], "physarum_p")
    physarum_coh = _as_finite_float(p["physarum_coh"], "physarum_coh")
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_flow_any = physarum_p != 0.0 and bool(physarum_layers)
    key_map = _index_shards(base_path) if do_flow_any else {}

    stats: dict[str, int] = {
        "physarum_flowed": 0,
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
        if not (do_flow_any and layer_idx in physarum_layers and rest == "mlp.down_proj.weight"):
            stats["skipped"] += 1
            return tensor

        gate_raw = _read_tensor(key_map, f"model.layers.{layer_idx}.mlp.gate_proj.weight")
        up_raw = _read_tensor(key_map, f"model.layers.{layer_idx}.mlp.up_proj.weight")
        if (
            gate_raw is None
            or up_raw is None
            or gate_raw.ndim != 2
            or up_raw.ndim != 2
            or gate_raw.shape != up_raw.shape
            or gate_raw.shape[0] != tensor.shape[1]
            or gate_raw.shape[1] != tensor.shape[0]
        ):
            del gate_raw, up_raw
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        gate_fp32 = gate_raw.to(torch.float32)
        up_fp32 = up_raw.to(torch.float32)
        del gate_raw, up_raw

        w_curr, flowed = _apply_physarum_flow(
            w_orig,
            gate_fp32,
            up_fp32,
            physarum_p=physarum_p,
            physarum_coh=physarum_coh,
        )
        del gate_fp32, up_fp32

        if not flowed:
            del w_orig, w_curr
            stats["skipped"] += 1
            return tensor

        stats["physarum_flowed"] += 1
        w_curr, rel_norm, clipped = _apply_trust_region(
            w_orig, w_curr, max_rel_norm=max_rel_norm
        )
        if clipped:
            stats["clipped"] += 1
        rel_norms.append(rel_norm)

        del w_orig
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "physarum_triad_flow"
    summary["params"] = {
        "physarum_layers": sorted(physarum_layers),
        "physarum_p": physarum_p,
        "physarum_coh": physarum_coh,
        "max_rel_norm": max_rel_norm,
    }
    summary["physarum_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
