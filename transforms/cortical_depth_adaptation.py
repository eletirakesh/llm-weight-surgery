"""Cross-Domain Transform M: Predictive-Coding Cortical Depth Adaptation.

Inspired by Sensory Adaptation & Predictive Coding in Cortical Microcircuits:
For layer ``l > 0`` in ``adapt_layers`` (default ``10..22``) and modules in
``adapt_modules`` (default ``["o_proj", "down_proj"]``), loads the preceding
layer's same-module weight ``W_{l-1}`` via short-lived ``safe_open`` and
attenuates redundant positive echoes (``<W_l, W_{l-1}> > 0``):

- ``"row"`` mode: for each row ``r`` with ``dot_r = <W_l[r], W_{l-1}[r]> > 0``,
  subtracts ``adapt_beta * (dot_r / (||W_{l-1}[r]||^2 + 1e-12)) * W_{l-1}[r]``
  and rescales each modified row to conserve exact ``||W_l[r]||_2`` (and
  hence exact ``||W_l||_F``).
- ``"matrix"`` mode: if ``<W_l, W_{l-1}> > 0``, subtracts
  ``adapt_beta * (<W_l, W_{l-1}> / (||W_{l-1}||_F^2 + 1e-12)) * W_{l-1}``
  and rescales to conserve exact ``||W_l||_F``.

Enforces per-tensor ``max_rel_norm`` (default ``0.15``), preserves ``bfloat16``
via ``stream_transform_checkpoint``, and is an exact bit-for-bit identity at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_ALLOWED_ADAPT_MODULES: frozenset[str] = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
_ALLOWED_ADAPT_MODES: frozenset[str] = frozenset({"row", "matrix"})

DEFAULTS: dict[str, Any] = {
    "adapt_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
    "adapt_modules": ["o_proj", "down_proj"],
    "adapt_beta": 0.0,
    "adapt_mode": "row",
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


def _apply_depth_adaptation(
    w_l: Any,
    w_prev: Any,
    adapt_beta: float,
    adapt_mode: str,
) -> tuple[Any, bool]:
    import torch

    if adapt_mode == "row":
        row_norms_l = torch.linalg.vector_norm(w_l, dim=1)
        prev_sq = (w_prev * w_prev).sum(dim=1)
        dots = (w_l * w_prev).sum(dim=1)
        echo_mask = (dots > 0.0) & (prev_sq > 1e-12) & (row_norms_l > 1e-12)
        if not bool(torch.any(echo_mask)):
            del row_norms_l, prev_sq, dots, echo_mask
            return w_l, False

        coeff = torch.where(
            echo_mask,
            adapt_beta * (dots / (prev_sq + 1e-12)),
            torch.zeros_like(dots),
        )
        w_new = w_l - coeff.unsqueeze(1) * w_prev
        del prev_sq, dots, coeff

        new_norms = torch.linalg.vector_norm(w_new, dim=1)
        scale = torch.where(
            echo_mask & (new_norms > 1e-12),
            row_norms_l / new_norms.clamp_min(1e-12),
            torch.ones_like(row_norms_l),
        )
        w_new = w_new * scale.unsqueeze(1)
        del row_norms_l, echo_mask, new_norms, scale
        return w_new, True

    # matrix mode
    dot = float((w_l * w_prev).sum().item())
    prev_sq = float((w_prev * w_prev).sum().item())
    if dot <= 0.0 or prev_sq <= 1e-12:
        return w_l, False

    orig_frob = torch.linalg.vector_norm(w_l)
    w_new = w_l - (adapt_beta * (dot / (prev_sq + 1e-12))) * w_prev
    new_frob = torch.linalg.vector_norm(w_new)
    if float(new_frob.item()) <= 1e-12 or float(orig_frob.item()) <= 0.0:
        del orig_frob, new_frob, w_new
        return w_l, False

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
    """Apply Predictive-Coding Cortical Depth Adaptation across adjacent layers."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    adapt_layers = _as_int_set(p["adapt_layers"], "adapt_layers")
    adapt_modules = {str(m) for m in p["adapt_modules"]}
    bad_mods = adapt_modules - _ALLOWED_ADAPT_MODULES
    if bad_mods:
        raise ValueError(
            f"Unsupported adapt_modules {sorted(bad_mods)}; allowed: {sorted(_ALLOWED_ADAPT_MODULES)}"
        )
    adapt_beta = _as_finite_float(p["adapt_beta"], "adapt_beta", min_val=0.0)
    adapt_mode = str(p["adapt_mode"]).strip().lower()
    if adapt_mode not in _ALLOWED_ADAPT_MODES:
        raise ValueError(
            f"Unsupported adapt_mode={adapt_mode!r}; allowed: {sorted(_ALLOWED_ADAPT_MODES)}"
        )
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_adapt_any = adapt_beta != 0.0 and bool(adapt_layers) and bool(adapt_modules)
    key_map = _index_shards(base_path) if do_adapt_any else {}

    stats: dict[str, int] = {
        "adapted": 0,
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

        if not (
            do_adapt_any
            and layer_idx > 0
            and layer_idx in adapt_layers
            and mod_name in adapt_modules
        ):
            stats["skipped"] += 1
            return tensor

        prev_key = f"model.layers.{layer_idx - 1}.{rest}"
        w_prev_raw = _read_tensor(key_map, prev_key)
        if w_prev_raw is None or w_prev_raw.shape != tensor.shape:
            del w_prev_raw
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_prev = w_prev_raw.to(torch.float32)
        del w_prev_raw

        w_curr, adapted = _apply_depth_adaptation(
            w_orig, w_prev, adapt_beta=adapt_beta, adapt_mode=adapt_mode
        )
        del w_prev

        if not adapted:
            del w_orig, w_curr
            stats["skipped"] += 1
            return tensor

        stats["adapted"] += 1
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
    summary["transform"] = "cortical_depth_adaptation"
    summary["params"] = {
        "adapt_layers": sorted(adapt_layers),
        "adapt_modules": sorted(adapt_modules),
        "adapt_beta": adapt_beta,
        "adapt_mode": adapt_mode,
        "max_rel_norm": max_rel_norm,
    }
    summary["adapt_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
