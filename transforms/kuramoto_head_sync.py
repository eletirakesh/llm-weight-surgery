"""Cross-Domain Transform D: GQA-Aware Kuramoto Coupled-Oscillator Head Synchronization.

Inspired by Dynamical Systems and Neuroscience (Kuramoto coupled-oscillator
phase synchronization across attention heads within GQA groups):

1. **GQA-Aware Kuramoto Head Synchronization** on ``q_proj`` and ``o_proj``
   weights across ``sync_layer_start..sync_layer_end`` (default ``8..21``):
   - Reshapes ``q_proj`` (``[14, 64, 896]``) and ``o_proj`` (``[896, 14, 64]``
     -> ``[14, 896, 64]``) by head index ``a in 0..num_heads-1``.
   - Within each GQA group (``num_kv_heads=2``, 7 heads/group when
     ``group_sync=True``; or all 14 heads when ``group_sync=False``), computes
     pairwise head cosine similarity ``S_{ab}``, zero-diagonal peer coupling
     weights ``A = softmax(S / tau)`` (``A_{aa} = 0``), and updates
     ``W'_a = (1 - K) * W_a + K * sum_{b != a} A_{ab} * W_b``.
   - Rescales every head ``a`` to preserve its exact original Frobenius norm
     ``||W_a||_F`` (phase synchronization without amplitude collapse).
2. **Optional Synergy Hook (Anti-Spike Homeostasis)**:
   - Optional ``antispike_layers`` (default ``[]``; e.g. ``[16..20]``) applies
     Frobenius-conserving coding-theory channel equalization (``norm_power``,
     ``spike_thresh``) on ``gate_proj``/``up_proj``/``down_proj``.
3. Enforces per-tensor ``max_rel_norm`` and preserves ``bfloat16`` (exact
   identity when ``coupling_k == 0.0`` and ``norm_power == 1.0``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # 1. GQA-Aware Kuramoto Head Synchronization
    "sync_layer_start": 8,
    "sync_layer_end": 21,
    "sync_modules": ["q_proj", "o_proj"],
    "num_heads": 14,
    "num_kv_heads": 2,
    "group_sync": True,
    "coupling_k": 0.0,
    "tau": 0.25,
    # 2. Optional Anti-Spike Channel Equalization Synergy Hook
    "antispike_layers": [],
    "antispike_modules": ["gate_proj", "up_proj", "down_proj"],
    "norm_power": 1.0,
    "spike_thresh": 1.20,
    # 3. Trust region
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


def _kuramoto_sync_heads(
    w_fp32: Any,
    mod_name: str,
    num_heads: int,
    num_kv_heads: int,
    group_sync: bool,
    coupling_k: float,
    tau: float,
    torch_mod: Any,
) -> Any:
    """Apply Frobenius-preserving Kuramoto phase synchronization across attention heads."""
    m, n = int(w_fp32.shape[0]), int(w_fp32.shape[1])
    if mod_name == "q_proj":
        if m % num_heads != 0:
            raise ValueError(f"q_proj rows ({m}) not divisible by num_heads ({num_heads})")
        head_dim = m // num_heads
        heads = w_fp32.reshape(num_heads, head_dim, n)
    elif mod_name == "o_proj":
        if n % num_heads != 0:
            raise ValueError(f"o_proj cols ({n}) not divisible by num_heads ({num_heads})")
        head_dim = n // num_heads
        heads = w_fp32.reshape(m, num_heads, head_dim).permute(1, 0, 2).contiguous()
    else:
        raise ValueError(f"Unsupported Kuramoto module {mod_name!r}; expected 'q_proj' or 'o_proj'.")

    n_groups = num_kv_heads if group_sync else 1
    if num_heads % n_groups != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by group count ({n_groups})"
        )
    group_size = num_heads // n_groups
    if group_size < 2:
        return w_fp32

    # Reshape into [n_groups, group_size, d_flat]
    d_flat = int(heads.shape[1] * heads.shape[2])
    grouped = heads.reshape(n_groups, group_size, d_flat)
    orig_norms = torch_mod.linalg.vector_norm(grouped, dim=-1, keepdim=True)
    unit = grouped / orig_norms.clamp_min(1e-12)

    # Pairwise cosine similarity S_{ab} within each group, zeroing self-coupling diagonal.
    sim = torch_mod.bmm(unit, unit.transpose(1, 2))
    diag_mask = torch_mod.eye(group_size, dtype=torch_mod.bool, device=sim.device).unsqueeze(0)
    logits = (sim / tau).masked_fill(diag_mask, float("-inf"))
    coupling_a = torch_mod.softmax(logits, dim=-1)

    peer_pull = torch_mod.bmm(coupling_a, grouped)
    updated = (1.0 - coupling_k) * grouped + coupling_k * peer_pull

    # Exact per-head Frobenius norm conservation (phase sync without amplitude collapse).
    new_norms = torch_mod.linalg.vector_norm(updated, dim=-1, keepdim=True)
    safe_scale = torch_mod.where(
        new_norms > 1e-12,
        orig_norms / new_norms.clamp_min(1e-12),
        torch_mod.ones_like(new_norms),
    )
    updated = (updated * safe_scale).reshape(num_heads, heads.shape[1], heads.shape[2])

    if mod_name == "q_proj":
        return updated.reshape(m, n)
    return updated.permute(1, 0, 2).contiguous().reshape(m, n)


def _apply_antispike_equalization(
    w_fp32: Any,
    mod_name: str,
    norm_power: float,
    spike_thresh: float,
    torch_mod: Any,
) -> Any:
    """Frobenius-conserving anti-spike channel equalization on MLP weights."""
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
    """Apply GQA-aware Kuramoto head synchronization and optional anti-spike equalization."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    sync_layer_start = int(p["sync_layer_start"])
    sync_layer_end = int(p["sync_layer_end"])
    if sync_layer_end < sync_layer_start:
        raise ValueError("sync_layer_end must be >= sync_layer_start")
    sync_modules = {str(m) for m in p["sync_modules"]}
    bad_mods = sync_modules - {"q_proj", "o_proj"}
    if bad_mods:
        raise ValueError(f"Unsupported sync_modules {sorted(bad_mods)}; expected subset of ['q_proj', 'o_proj']")

    num_heads = int(p["num_heads"])
    num_kv_heads = int(p["num_kv_heads"])
    if num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"Invalid GQA head configuration: num_heads={num_heads}, num_kv_heads={num_kv_heads}"
        )
    group_sync = bool(p["group_sync"])
    coupling_k = _as_finite_float(p["coupling_k"], "coupling_k", min_val=0.0, max_val=1.0)
    tau = _as_finite_float(p["tau"], "tau", min_val=0.0, strict_gt=True)

    antispike_layers = _as_int_set(p["antispike_layers"], "antispike_layers")
    antispike_modules = {str(m) for m in p["antispike_modules"]}
    norm_power = _as_finite_float(p["norm_power"], "norm_power", min_val=0.0, max_val=2.0, strict_gt=True)
    spike_thresh = _as_finite_float(p["spike_thresh"], "spike_thresh", min_val=0.0, strict_gt=True)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0, strict_gt=True)

    use_sync = coupling_k > 0.0 and bool(sync_modules)
    use_antispike = bool(antispike_layers) and norm_power != 1.0 and bool(antispike_modules)

    stats = {
        "kuramoto_synced": 0,
        "antispike_equalized": 0,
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
        do_sync = (
            use_sync
            and (sync_layer_start <= layer <= sync_layer_end)
            and rest.startswith("self_attn.")
            and (mod_name in sync_modules)
        )
        do_eq = (
            use_antispike
            and (layer in antispike_layers)
            and rest.startswith("mlp.")
            and (mod_name in antispike_modules)
        )

        if not do_sync and not do_eq:
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        if do_sync:
            w_curr = _kuramoto_sync_heads(
                w_orig,
                mod_name=mod_name,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                group_sync=group_sync,
                coupling_k=coupling_k,
                tau=tau,
                torch_mod=torch,
            )
            stats["kuramoto_synced"] += 1
        else:
            w_curr = _apply_antispike_equalization(
                w_orig,
                mod_name=mod_name,
                norm_power=norm_power,
                spike_thresh=spike_thresh,
                torch_mod=torch,
            )
            stats["antispike_equalized"] += 1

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
    summary["transform"] = "kuramoto_head_sync"
    summary["params"] = {
        "sync_layer_start": sync_layer_start,
        "sync_layer_end": sync_layer_end,
        "sync_modules": sorted(sync_modules),
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "group_sync": group_sync,
        "coupling_k": coupling_k,
        "tau": tau,
        "antispike_layers": sorted(antispike_layers),
        "antispike_modules": sorted(antispike_modules),
        "norm_power": norm_power,
        "spike_thresh": spike_thresh,
        "max_rel_norm": max_rel_norm,
    }
    summary["kuramoto_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
