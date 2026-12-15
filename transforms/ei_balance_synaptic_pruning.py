"""Cross-Domain Transform L: Cortical E/I Balance + Postnatal Garrote Pruning + Myelination Curve.

Inspired by Developmental Neurobiology (cortical excitatory/inhibitory homeostasis,
postnatal synaptic pruning, and depth-dependent axonal myelination):

1. **Cortical Excitatory/Inhibitory (E/I) Balance** (``ei_layers``, default ``12..22``
   on ``mlp.down_proj.weight`` ``[896, 4864]``):
   Loads partner ``mlp.up_proj.weight`` ``[4864, 896]`` via short-lived ``safe_open``.
   For each neuron ``i``, computes cosine ``c_i = <down[:, i], up[i, :]> / (||down[:, i]|| * ||up[i, :]|| + 1e-12)``.
   Boosts inhibitory/state-rewriting neurons (``c_i < 0``) by ``1 + ei_inhib_boost * (-c_i)``
   and damps excitatory positive-feedback neurons (``c_i > 0``) by
   ``clamp(1 - ei_excit_damp * c_i, min=0.5)``, rescaled to conserve exact ``||W||_F``.
2. **Postnatal Smooth Garrote Synaptic Pruning** (``prune_layers``, default ``12..22``,
   ``prune_modules``, default ``["gate_proj", "up_proj", "down_proj", "o_proj"]``):
   When ``prune_tau > 0.0``, computes ``med = median(|W|).clamp(min=1e-12)`` and
   ``thr = prune_tau * med``, applies smooth non-negative Garrote shrinkage
   ``W_new = W * clamp(1 - (thr / (|W| + 1e-12))^2, min=0.0)``, and rescales
   to conserve exact ``||W||_F``.
3. **Myelination Depth-Conductance Curve**:
   Multiplies ``mlp.down_proj.weight`` by ``myelin_damp_gain`` in ``myelin_damp_layers``
   (default ``[15, 16, 17]``) and by ``myelin_boost_gain`` in ``myelin_boost_layers``
   (default ``[18, 19, 20, 21, 22]``).
4. Enforces per-tensor ``max_rel_norm`` (default ``0.15``), preserves ``bfloat16``
   via ``stream_transform_checkpoint``, and is an exact bit-for-bit identity at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_ALLOWED_PRUNE_MODULES: frozenset[str] = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)

DEFAULTS: dict[str, Any] = {
    # 1. Cortical E/I Balance
    "ei_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
    "ei_inhib_boost": 0.0,
    "ei_excit_damp": 0.0,
    # 2. Postnatal Smooth Garrote Synaptic Pruning
    "prune_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
    "prune_modules": ["gate_proj", "up_proj", "down_proj", "o_proj"],
    "prune_tau": 0.0,
    # 3. Myelination Depth-Conductance Curve
    "myelin_damp_layers": [15, 16, 17],
    "myelin_damp_gain": 1.0,
    "myelin_boost_layers": [18, 19, 20, 21, 22],
    "myelin_boost_gain": 1.0,
    # 4. Trust-region cap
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


def _apply_ei_balance(
    down_fp32: Any,
    up_fp32: Any,
    ei_inhib_boost: float,
    ei_excit_damp: float,
) -> tuple[Any, bool]:
    import torch

    down_norms = torch.linalg.vector_norm(down_fp32, dim=0)
    up_norms = torch.linalg.vector_norm(up_fp32, dim=1)
    dots = (down_fp32 * up_fp32.T).sum(dim=0)
    cos = dots / (down_norms * up_norms + 1e-12)
    del down_norms, up_norms, dots

    scale = torch.ones_like(cos)
    if ei_inhib_boost != 0.0:
        inhib_scale = 1.0 + ei_inhib_boost * (-cos)
        scale = torch.where(cos < 0.0, inhib_scale, scale)
        del inhib_scale
    if ei_excit_damp != 0.0:
        excit_scale = torch.clamp(1.0 - ei_excit_damp * cos, min=0.5)
        scale = torch.where(cos > 0.0, excit_scale, scale)
        del excit_scale
    del cos

    orig_frob = torch.linalg.vector_norm(down_fp32)
    w_new = down_fp32 * scale.unsqueeze(0)
    del scale

    new_frob = torch.linalg.vector_norm(w_new)
    if float(new_frob.item()) > 1e-12 and float(orig_frob.item()) > 0.0:
        w_new = w_new * (orig_frob / new_frob)
    del orig_frob, new_frob
    return w_new, True


def _apply_garrote_pruning(w_fp32: Any, prune_tau: float) -> tuple[Any, bool]:
    import torch

    abs_w = w_fp32.abs()
    med = torch.median(abs_w).clamp(min=1e-12)
    thr = prune_tau * med
    shrink = torch.clamp(1.0 - (thr / (abs_w + 1e-12)).pow(2), min=0.0)
    del abs_w, med, thr

    orig_frob = torch.linalg.vector_norm(w_fp32)
    w_new = w_fp32 * shrink
    del shrink

    new_frob = torch.linalg.vector_norm(w_new)
    if float(new_frob.item()) > 1e-12 and float(orig_frob.item()) > 0.0:
        w_new = w_new * (orig_frob / new_frob)
    elif float(new_frob.item()) <= 1e-12:
        del orig_frob, new_frob, w_new
        return w_fp32, False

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
    """Apply Cortical E/I balance, Garrote synaptic pruning, and myelination depth curve."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    ei_layers = _as_int_set(p["ei_layers"], "ei_layers")
    ei_inhib_boost = _as_finite_float(p["ei_inhib_boost"], "ei_inhib_boost", min_val=0.0)
    ei_excit_damp = _as_finite_float(p["ei_excit_damp"], "ei_excit_damp", min_val=0.0)

    prune_layers = _as_int_set(p["prune_layers"], "prune_layers")
    prune_modules = {str(m) for m in p["prune_modules"]}
    bad_prune = prune_modules - _ALLOWED_PRUNE_MODULES
    if bad_prune:
        raise ValueError(
            f"Unsupported prune_modules {sorted(bad_prune)}; allowed: {sorted(_ALLOWED_PRUNE_MODULES)}"
        )
    prune_tau = _as_finite_float(p["prune_tau"], "prune_tau", min_val=0.0)

    myelin_damp_layers = _as_int_set(p["myelin_damp_layers"], "myelin_damp_layers")
    myelin_damp_gain = _as_finite_float(
        p["myelin_damp_gain"], "myelin_damp_gain", min_val=0.0, strict_gt=True
    )
    myelin_boost_layers = _as_int_set(p["myelin_boost_layers"], "myelin_boost_layers")
    myelin_boost_gain = _as_finite_float(
        p["myelin_boost_gain"], "myelin_boost_gain", min_val=0.0, strict_gt=True
    )
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    do_ei_any = (ei_inhib_boost != 0.0 or ei_excit_damp != 0.0) and bool(ei_layers)
    do_prune_any = prune_tau > 0.0 and bool(prune_layers) and bool(prune_modules)
    do_myelin_damp_any = myelin_damp_gain != 1.0 and bool(myelin_damp_layers)
    do_myelin_boost_any = myelin_boost_gain != 1.0 and bool(myelin_boost_layers)

    key_map = _index_shards(base_path) if do_ei_any else {}

    stats: dict[str, int] = {
        "ei_balanced": 0,
        "garrote_pruned": 0,
        "myelin_damped": 0,
        "myelin_boosted": 0,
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

        do_ei = do_ei_any and layer_idx in ei_layers and rest == "mlp.down_proj.weight"
        do_prune = do_prune_any and layer_idx in prune_layers and mod_name in prune_modules
        do_damp = (
            do_myelin_damp_any
            and layer_idx in myelin_damp_layers
            and rest == "mlp.down_proj.weight"
        )
        do_boost = (
            do_myelin_boost_any
            and layer_idx in myelin_boost_layers
            and rest == "mlp.down_proj.weight"
        )

        if not (do_ei or do_prune or do_damp or do_boost):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = w_orig.clone()
        modified = False

        if do_ei:
            up_key = f"model.layers.{layer_idx}.mlp.up_proj.weight"
            up_raw = _read_tensor(key_map, up_key)
            if (
                up_raw is not None
                and up_raw.ndim == 2
                and up_raw.shape[0] == w_curr.shape[1]
                and up_raw.shape[1] == w_curr.shape[0]
            ):
                up_fp32 = up_raw.to(torch.float32)
                del up_raw
                w_curr, ei_ok = _apply_ei_balance(
                    w_curr,
                    up_fp32,
                    ei_inhib_boost=ei_inhib_boost,
                    ei_excit_damp=ei_excit_damp,
                )
                del up_fp32
                if ei_ok:
                    stats["ei_balanced"] += 1
                    modified = True
            else:
                del up_raw

        if do_prune:
            w_curr, prune_ok = _apply_garrote_pruning(w_curr, prune_tau=prune_tau)
            if prune_ok:
                stats["garrote_pruned"] += 1
                modified = True

        if do_damp:
            w_curr = w_curr * myelin_damp_gain
            stats["myelin_damped"] += 1
            modified = True

        if do_boost:
            w_curr = w_curr * myelin_boost_gain
            stats["myelin_boosted"] += 1
            modified = True

        if not modified:
            del w_orig, w_curr
            stats["skipped"] += 1
            return tensor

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
    summary["transform"] = "ei_balance_synaptic_pruning"
    summary["params"] = {
        "ei_layers": sorted(ei_layers),
        "ei_inhib_boost": ei_inhib_boost,
        "ei_excit_damp": ei_excit_damp,
        "prune_layers": sorted(prune_layers),
        "prune_modules": sorted(prune_modules),
        "prune_tau": prune_tau,
        "myelin_damp_layers": sorted(myelin_damp_layers),
        "myelin_damp_gain": myelin_damp_gain,
        "myelin_boost_layers": sorted(myelin_boost_layers),
        "myelin_boost_gain": myelin_boost_gain,
        "max_rel_norm": max_rel_norm,
    }
    summary["ei_prune_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
