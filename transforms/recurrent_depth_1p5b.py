"""Cross-Domain Paradigm B: Analytical Recurrent-Depth / RK2 Predictor-Corrector Expansion.

Expands a Transformer's sequential reasoning compute depth (e.g., ``28 -> 30``
layers for ``Qwen2.5-1.5B-Instruct``, fitting cleanly inside 4 GB VRAM at
``~3.27 GB`` BF16 across two ``<1.75 GB`` shards) with ZERO SGD by splitting
selected core reasoning layers into damped 2-stage predictor-corrector steps:

- ``substep_mode="recurrent"`` (default, neuron-aligned Heun/RK2 self-iteration):
  For each ``l`` in ``insert_layers`` (e.g. ``[15, 16]``, peak working-memory
  entropy layers), replaces ``h_{l+1} = h_l + f_l(h_l)`` with:
  1. Predictor (original layer ``l``): residual output projections
     (``o_proj``, ``down_proj``) scaled by ``orig_scale`` (e.g. ``0.72``).
  2. Corrector (inserted recurrent copy of layer ``l``): residual output
     projections scaled by ``dup_scale`` (e.g. ``0.36``), with optional
     Frobenius-conserving Hodge skew tilt (``dup_sym_scale``, ``dup_skew_scale``)
     on the corrector's ``o_proj`` and optional ``dup_qk_gain`` so the second
     sequential pass computes a true ``O(alpha_1 alpha_2 J_f(h) f(h))``
     second-order refinement step while keeping every SwiGLU neuron aligned.
- ``substep_mode="midpoint"`` (optional RK2 weight midpoint ``0.5*(W_l + W_{l+1})``).

Handles both single-file and multi-shard checkpoints cleanly: updates
``config.json`` (``num_hidden_layers``, ``max_window_layers``, per-layer lists)
and writes balanced ``<1.75 GB`` ``bfloat16`` safetensors shards + a valid
Hugging Face ``model.safetensors.index.json`` whenever the source checkpoint is
sharded or exceeds ``max_shard_bytes``.

Exact bit-for-bit identity when ``insert_layers == []`` (default).
"""

from __future__ import annotations

import gc
import json
import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import (
    copy_non_weight_files,
    list_weight_files,
    stream_transform_checkpoint,
)

_LAYER_KEY_RE = re.compile(r"^(?P<prefix>.*?\blayers\.)(?P<idx>\d+)\.(?P<rest>.+)$")
_RESIDUAL_OUT_RESTS: frozenset[str] = frozenset(
    {
        "self_attn.o_proj.weight",
        "self_attn.o_proj.bias",
        "mlp.down_proj.weight",
        "mlp.down_proj.bias",
    }
)
_QK_RESTS: frozenset[str] = frozenset(
    {
        "self_attn.q_proj.weight",
        "self_attn.q_proj.bias",
        "self_attn.k_proj.weight",
        "self_attn.k_proj.bias",
    }
)
_ALLOWED_MODES: frozenset[str] = frozenset({"recurrent", "midpoint"})

DEFAULTS: dict[str, Any] = {
    "insert_layers": [],
    "substep_mode": "recurrent",
    "orig_scale": 0.72,
    "dup_scale": 0.36,
    "dup_sym_scale": 1.0,
    "dup_skew_scale": 1.0,
    "dup_qk_gain": 1.0,
    "max_shard_bytes": 1_750_000_000,
    "max_rel_norm": 0.15,
}


def _as_sorted_unique_ints(value: Any, name: str) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple, set)):
        return sorted({int(v) for v in value})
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


def _build_layer_plan(
    num_layers: int,
    insert_layers: list[int],
    substep_mode: str,
) -> list[tuple[int, int | None, str]]:
    """Return list of ``(src_a, src_b_or_None, kind)`` for each output layer index.

    ``kind`` is one of ``"orig"``, ``"predictor"``, ``"corrector"``, ``"midpoint"``.
    """
    ins_set = set(insert_layers)
    plan: list[tuple[int, int | None, str]] = []
    for l in range(num_layers):
        if l in ins_set:
            plan.append((l, None, "predictor"))
            if substep_mode == "midpoint":
                plan.append((l, l + 1, "midpoint"))
            else:
                plan.append((l, None, "corrector"))
        else:
            plan.append((l, None, "orig"))
    return plan


def _update_config(
    base_cfg: dict[str, Any],
    plan: list[tuple[int, int | None, str]],
) -> dict[str, Any]:
    cfg = json.loads(json.dumps(base_cfg))
    old_n = int(base_cfg["num_hidden_layers"])
    cfg["num_hidden_layers"] = len(plan)

    old_types = base_cfg.get("layer_types")
    if isinstance(old_types, list) and len(old_types) == old_n:
        cfg["layer_types"] = [old_types[a] for a, _, _ in plan]

    mwl = base_cfg.get("max_window_layers")
    if isinstance(mwl, int):
        cfg["max_window_layers"] = sum(1 for a, _, _ in plan if a < mwl)

    for key, val in base_cfg.items():
        if key in ("layer_types", "architectures"):
            continue
        if isinstance(val, list) and len(val) == old_n:
            cfg[key] = [val[a] for a, _, _ in plan]
    return cfg


def _apply_hodge_skew_conserving_frob(
    w_fp32: Any,
    sym_scale: float,
    skew_scale: float,
) -> Any:
    import torch

    orig_norm = torch.linalg.vector_norm(w_fp32)
    w_sym = 0.5 * (w_fp32 + w_fp32.T)
    w_skew = 0.5 * (w_fp32 - w_fp32.T)
    w_out = sym_scale * w_sym + skew_scale * w_skew
    del w_sym, w_skew
    new_norm = torch.linalg.vector_norm(w_out)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        w_out = w_out * (orig_norm / new_norm)
    del orig_norm, new_norm
    return w_out


def _index_shards(base_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    from safetensors import safe_open

    weight_files = list_weight_files(base_dir)
    key_map: dict[str, Path] = {}
    for shard_path in weight_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard_path
    return key_map, weight_files


def _read_tensor(key_map: dict[str, Path], key: str) -> Any:
    from safetensors import safe_open

    with safe_open(str(key_map[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).clone()


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Expand core reasoning depth via analytical predictor-corrector substeps."""
    import torch
    from safetensors.torch import save_file

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    insert_layers = _as_sorted_unique_ints(p["insert_layers"], "insert_layers")
    substep_mode = str(p["substep_mode"]).strip().lower()
    if substep_mode not in _ALLOWED_MODES:
        raise ValueError(
            f"Unsupported substep_mode {substep_mode!r}; allowed: {sorted(_ALLOWED_MODES)}"
        )
    orig_scale = _as_finite_float(p["orig_scale"], "orig_scale", min_val=0.0, strict_gt=True)
    dup_scale = _as_finite_float(p["dup_scale"], "dup_scale", min_val=0.0, strict_gt=True)
    dup_sym_scale = _as_finite_float(p["dup_sym_scale"], "dup_sym_scale", min_val=0.0, strict_gt=True)
    dup_skew_scale = _as_finite_float(p["dup_skew_scale"], "dup_skew_scale", min_val=0.0, strict_gt=True)
    dup_qk_gain = _as_finite_float(p["dup_qk_gain"], "dup_qk_gain", min_val=0.0, strict_gt=True)
    max_shard_bytes = int(p["max_shard_bytes"])
    if max_shard_bytes <= 0:
        raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    out_path = Path(out_dir)

    # Exact bit-for-bit identity fast path when insert_layers is empty.
    if not insert_layers:
        summary = stream_transform_checkpoint(
            base_dir=base_path,
            out_dir=out_path,
            tensor_fn=lambda k, t, d: t,
            context=context,
        )
        summary["transform"] = "recurrent_depth_1p5b"
        summary["params"] = {k: p[k] for k in DEFAULTS}
        summary["params"]["insert_layers"] = []
        summary["rel_delta_norm"] = {"mean": 0.0, "max": 0.0}
        return summary

    cfg_path = base_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {base_path}")
    base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    old_num_layers = int(base_cfg["num_hidden_layers"])

    for l in insert_layers:
        if substep_mode == "midpoint":
            if not (0 <= l < old_num_layers - 1):
                raise ValueError(
                    f"midpoint insert_layer {l} out of range [0, {old_num_layers - 2}]"
                )
        else:
            if not (0 <= l < old_num_layers):
                raise ValueError(
                    f"recurrent insert_layer {l} out of range [0, {old_num_layers - 1}]"
                )

    plan = _build_layer_plan(old_num_layers, insert_layers, substep_mode)
    new_cfg = _update_config(base_cfg, plan)

    key_map, src_shards = _index_shards(base_path)
    src_was_sharded = len(src_shards) > 1 or (base_path / "model.safetensors.index.json").exists()

    # Group input keys by layer index vs non-layer keys (preserving logical order).
    layer_keys: dict[int, dict[str, str]] = {}
    other_keys: list[str] = []
    prefix: str | None = None
    for key in key_map:
        m = _LAYER_KEY_RE.match(key)
        if m is None:
            other_keys.append(key)
            continue
        if prefix is None:
            prefix = m.group("prefix")
        layer_keys.setdefault(int(m.group("idx")), {})[m.group("rest")] = key

    if prefix is None:
        raise ValueError("No decoder layer tensors (...layers.<idx>.*) found in checkpoint.")

    # Build ordered recipe of output tensor descriptors (out_key, recipe_tuple)
    # and estimate total bytes to plan exact balanced shards BEFORE allocating all tensors.
    from safetensors import safe_open

    key_nbytes: dict[str, int] = {}
    for shard_path in src_shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                shape = sl.get_shape()
                dtype_str = str(sl.get_dtype())
                bpe = 2 if ("BF16" in dtype_str or "F16" in dtype_str or "I16" in dtype_str) else 4
                n_el = 1
                for dim in shape:
                    n_el *= int(dim)
                key_nbytes[k] = n_el * bpe

    # Ordered items: (out_key, nbytes, producer_spec)
    out_items: list[tuple[str, int, tuple[Any, ...]]] = []
    for k in other_keys:
        if "embed_tokens" in k:
            out_items.append((k, key_nbytes[k], ("copy", k)))
    for new_idx, (src_a, src_b, kind) in enumerate(plan):
        for rest in sorted(layer_keys[src_a].keys()):
            ka = layer_keys[src_a][rest]
            kb = layer_keys[src_b][rest] if (src_b is not None and rest in layer_keys.get(src_b, {})) else None
            out_key = f"{prefix}{new_idx}.{rest}"
            out_items.append((out_key, key_nbytes[ka], ("layer", ka, kb, rest, kind)))
    for k in other_keys:
        if "embed_tokens" not in k:
            out_items.append((k, key_nbytes[k], ("copy", k)))

    total_est_bytes = sum(nb for _, nb, _ in out_items)
    use_sharded = src_was_sharded or (total_est_bytes > max_shard_bytes)

    if use_sharded:
        num_shards = max(2 if src_was_sharded else 1, math.ceil(total_est_bytes / max_shard_bytes))
        target_per_shard = math.ceil(total_est_bytes / num_shards)
        # Ensure target_per_shard never exceeds max_shard_bytes
        if target_per_shard > max_shard_bytes:
            num_shards = math.ceil(total_est_bytes / max_shard_bytes)
            target_per_shard = math.ceil(total_est_bytes / num_shards)
        shard_buckets: list[list[tuple[str, int, tuple[Any, ...]]]] = [[]]
        curr_bytes = 0
        for item in out_items:
            nb = item[1]
            if shard_buckets[-1] and (curr_bytes + nb > max_shard_bytes or (len(shard_buckets) < num_shards and curr_bytes + nb > target_per_shard)):
                shard_buckets.append([])
                curr_bytes = 0
            shard_buckets[-1].append(item)
            curr_bytes += nb
    else:
        shard_buckets = [out_items]

    out_path.mkdir(parents=True, exist_ok=True)
    # Remove any stale safetensors/index files if reusing an existing out_dir
    for stale in list(out_path.glob("*.safetensors")) + list(out_path.glob("*.safetensors.index.json")):
        stale.unlink()

    weight_map: dict[str, str] = {}
    shard_names: list[str] = []
    dtypes_in: set[str] = set()
    dtypes_out: set[str] = set()
    total_params = 0
    total_size_bytes = 0
    total_tensors = 0

    def _produce_tensor(spec: tuple[Any, ...]) -> Any:
        if spec[0] == "copy":
            t = _read_tensor(key_map, spec[1])
            dtypes_in.add(str(t.dtype))
            return t.contiguous()

        _, ka, kb, rest, kind = spec
        ta = _read_tensor(key_map, ka)
        orig_dtype = ta.dtype
        dtypes_in.add(str(orig_dtype))

        if kind == "orig":
            return ta.contiguous()

        if kind == "predictor":
            if rest in _RESIDUAL_OUT_RESTS and orig_scale != 1.0:
                out_t = (ta.to(torch.float32) * orig_scale).to(dtype=orig_dtype)
                del ta
                return out_t.contiguous()
            return ta.contiguous()

        if kind == "midpoint" and kb is not None:
            tb = _read_tensor(key_map, kb)
            w_mid = 0.5 * (ta.to(torch.float32) + tb.to(torch.float32))
            del ta, tb
            if rest in _RESIDUAL_OUT_RESTS and dup_scale != 1.0:
                w_mid.mul_(dup_scale)
            elif rest in _QK_RESTS and dup_qk_gain != 1.0:
                w_mid.mul_(dup_qk_gain)
            out_t = w_mid.to(dtype=orig_dtype)
            del w_mid
            return out_t.contiguous()

        # kind == "corrector" (neuron-aligned recurrent substep)
        w_fp32 = ta.to(torch.float32)
        del ta
        if (
            rest == "self_attn.o_proj.weight"
            and w_fp32.ndim == 2
            and w_fp32.shape[0] == w_fp32.shape[1]
            and (dup_sym_scale != 1.0 or dup_skew_scale != 1.0)
        ):
            w_skewed = _apply_hodge_skew_conserving_frob(
                w_fp32, sym_scale=dup_sym_scale, skew_scale=dup_skew_scale
            )
            if max_rel_norm > 0.0:
                w_norm = float(torch.linalg.vector_norm(w_fp32).item())
                delta = w_skewed - w_fp32
                d_norm = float(torch.linalg.vector_norm(delta).item())
                if w_norm > 0.0 and d_norm > max_rel_norm * w_norm:
                    w_skewed = w_fp32 + delta * ((max_rel_norm * w_norm) / d_norm)
                del delta
            del w_fp32
            w_fp32 = w_skewed

        if rest in _RESIDUAL_OUT_RESTS and dup_scale != 1.0:
            w_fp32.mul_(dup_scale)
        elif rest in _QK_RESTS and dup_qk_gain != 1.0:
            w_fp32.mul_(dup_qk_gain)

        out_t = w_fp32.to(dtype=orig_dtype)
        del w_fp32
        return out_t.contiguous()

    n_out_shards = len(shard_buckets)
    with torch.no_grad():
        for s_idx, bucket in enumerate(shard_buckets, start=1):
            shard_name = (
                f"model-{s_idx:05d}-of-{n_out_shards:05d}.safetensors"
                if use_sharded
                else "model.safetensors"
            )
            shard_tensors: dict[str, Any] = {}
            for out_key, _, spec in bucket:
                t_out = _produce_tensor(spec)
                if t_out.device.type != "cpu":
                    t_out = t_out.cpu()
                if not t_out.is_contiguous():
                    t_out = t_out.contiguous()
                dtypes_out.add(str(t_out.dtype))
                total_params += int(t_out.numel())
                total_size_bytes += int(t_out.numel() * t_out.element_size())
                total_tensors += 1
                shard_tensors[out_key] = t_out
                weight_map[out_key] = shard_name
                del t_out

            save_file(shard_tensors, str(out_path / shard_name), metadata={"format": "pt"})
            shard_names.append(shard_name)
            shard_tensors.clear()
            del shard_tensors
            gc.collect()

    # Write updated config.json and model.safetensors.index.json BEFORE copying non-weight files!
    (out_path / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    if use_sharded:
        index_obj = {
            "metadata": {"total_size": total_size_bytes},
            "weight_map": weight_map,
        }
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )

    copied = copy_non_weight_files(base_path, out_path, skip_existing=True)
    return {
        "transform": "recurrent_depth_1p5b",
        "base_dir": str(base_path),
        "out_dir": str(out_path),
        "old_num_layers": old_num_layers,
        "new_num_layers": len(plan),
        "num_shards": len(shard_names),
        "shards": shard_names,
        "num_tensors": total_tensors,
        "total_params": total_params,
        "total_size_bytes": total_size_bytes,
        "dtypes_in": sorted(dtypes_in),
        "dtypes_out": sorted(dtypes_out),
        "copied_non_weight_files": copied,
        "params": {
            "insert_layers": insert_layers,
            "substep_mode": substep_mode,
            "orig_scale": orig_scale,
            "dup_scale": dup_scale,
            "dup_sym_scale": dup_sym_scale,
            "dup_skew_scale": dup_skew_scale,
            "dup_qk_gain": dup_qk_gain,
            "max_shard_bytes": max_shard_bytes,
            "max_rel_norm": max_rel_norm,
        },
        "config_updates": {
            "num_hidden_layers": new_cfg["num_hidden_layers"],
            "max_window_layers": new_cfg.get("max_window_layers"),
        },
    }
