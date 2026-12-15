"""Theory 3a: config-compatible iterative reasoning-depth duplication.

Duplicates the contiguous block of decoder layers ``[start_layer, end_layer]`` (inclusive)
immediately after layer ``end_layer``, producing a deeper model whose layer order is::

    0 .. end_layer, start_layer .. end_layer (duplicates), end_layer+1 .. N-1

Duplicated layers are damped so they act as a gentle "second pass" refinement instead of
doubling the residual update:

* ``o_proj.weight``   *= ``dup_o_scale``    (attention write-back into the residual stream)
* ``down_proj.weight`` *= ``dup_down_scale`` (MLP write-back into the residual stream)
* ``q_proj`` / ``k_proj`` weights + biases *= ``sqrt(dup_qk_gain)`` (attention logits scale by gain)
* optional extrapolation ``W_l + extrap_beta * (W_l - W_{l-1})`` on projection weights/biases
  (random access into the memory-mapped source shard, so no extra buffer is held).

All ``num_hidden_layers``-dependent config fields (``num_hidden_layers``, ``layer_types``,
``max_window_layers``) are rewritten and ``config.json`` is written *before* the non-weight
files are copied so ``copy_non_weight_files(skip_existing=True)`` preserves it.
"""

from __future__ import annotations

import gc
import json
import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import copy_non_weight_files, list_weight_files

_LAYER_KEY_RE = re.compile(r"^(?P<prefix>.*?\blayers\.)(?P<idx>\d+)\.(?P<rest>.+)$")

DEFAULTS: dict[str, Any] = {
    "start_layer": 12,
    "end_layer": 15,
    "dup_o_scale": 0.25,
    "dup_down_scale": 0.25,
    "dup_qk_gain": 1.0,
    "extrap_beta": 0.0,
    "extrap_norms": False,
}


def _merge_params(params: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULTS)
    if params:
        merged.update({k: v for k, v in params.items() if v is not None})
    return merged


def _build_layer_map(num_layers: int, start: int, end: int) -> list[tuple[int, bool]]:
    """Return new-order list of ``(source_layer_idx, is_duplicate)`` entries."""
    order: list[tuple[int, bool]] = [(i, False) for i in range(0, end + 1)]
    order.extend((i, True) for i in range(start, end + 1))
    order.extend((i, False) for i in range(end + 1, num_layers))
    return order


def _update_config(
    base_cfg: dict[str, Any],
    layer_order: list[tuple[int, bool]],
) -> dict[str, Any]:
    cfg = json.loads(json.dumps(base_cfg))
    old_n = int(base_cfg["num_hidden_layers"])
    new_n = len(layer_order)
    cfg["num_hidden_layers"] = new_n

    # Per-layer type lists (newer transformers configs) follow the source layer mapping.
    old_types = base_cfg.get("layer_types")
    if isinstance(old_types, list) and len(old_types) == old_n:
        cfg["layer_types"] = [old_types[src] for src, _ in layer_order]

    # max_window_layers marks the first sliding-window layer; keep the same split in the new order.
    mwl = base_cfg.get("max_window_layers")
    if isinstance(mwl, int):
        new_mwl = sum(1 for src, _ in layer_order if src < mwl)
        cfg["max_window_layers"] = int(new_mwl)

    # Any other per-layer list (length == old layer count) must follow the same source mapping.
    for key, val in base_cfg.items():
        if key in ("layer_types", "architectures"):
            continue
        if isinstance(val, list) and len(val) == old_n:
            cfg[key] = [val[src] for src, _ in layer_order]
    return cfg


def _qk_sqrt_gain(gain: float) -> float:
    if gain <= 0.0:
        raise ValueError(f"dup_qk_gain must be positive, got {gain}")
    return math.sqrt(gain)


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Duplicate a contiguous decoder block, writing renumbered weights + updated config."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    del context
    p = _merge_params(params)
    base_path = Path(base_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_cfg_path = base_path / "config.json"
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    num_layers = int(base_cfg["num_hidden_layers"])

    start = int(p["start_layer"])
    end = int(p["end_layer"])
    if not (0 <= start <= end < num_layers):
        raise ValueError(
            f"Invalid duplication range start_layer={start}, end_layer={end} for {num_layers} layers."
        )

    o_scale = float(p["dup_o_scale"])
    down_scale = float(p["dup_down_scale"])
    qk_gain = float(p["dup_qk_gain"])
    qk_mult = _qk_sqrt_gain(qk_gain)
    beta = float(p["extrap_beta"])
    extrap_norms = bool(p["extrap_norms"])

    layer_order = _build_layer_map(num_layers, start, end)
    new_cfg = _update_config(base_cfg, layer_order)

    # Write config.json first so skip_existing copy preserves the structural edit.
    (out_path / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

    weight_files = list_weight_files(base_path)
    handles: list[Any] = []
    key_to_handle: dict[str, Any] = {}
    out_tensors: dict[str, Any] = {}
    num_dup_tensors = 0
    num_base_tensors = 0

    try:
        for shard in weight_files:
            h = safe_open(str(shard), framework="pt", device="cpu")
            handles.append(h)
            for k in h.keys():
                key_to_handle[k] = h

        # Group base keys by (layer_idx, rest) and keep non-layer keys separately.
        layer_keys: dict[int, dict[str, str]] = {}
        other_keys: list[str] = []
        for key in key_to_handle:
            m = _LAYER_KEY_RE.match(key)
            if m is None:
                other_keys.append(key)
                continue
            layer_keys.setdefault(int(m.group("idx")), {})[m.group("rest")] = key

        prefix = None
        for key in key_to_handle:
            m = _LAYER_KEY_RE.match(key)
            if m is not None:
                prefix = m.group("prefix")
                break
        if prefix is None:
            raise ValueError("No decoder layer tensors (...layers.<idx>.*) found in checkpoint.")

        def _get(key: str) -> Any:
            return key_to_handle[key].get_tensor(key)

        # Non-layer tensors (embeddings, final norm, optional lm_head) pass through unchanged.
        for key in other_keys:
            out_tensors[key] = _get(key)
            num_base_tensors += 1

        for new_idx, (src_idx, is_dup) in enumerate(layer_order):
            src_map = layer_keys[src_idx]
            prev_map = layer_keys.get(src_idx - 1)
            for rest, src_key in src_map.items():
                new_key = f"{prefix}{new_idx}.{rest}"
                tensor = _get(src_key)
                if not is_dup:
                    out_tensors[new_key] = tensor
                    num_base_tensors += 1
                    continue

                orig_dtype = tensor.dtype
                is_norm = "layernorm" in rest or rest.endswith("norm.weight")
                w = tensor.to(torch.float32).clone()
                del tensor

                if beta != 0.0 and prev_map is not None and rest in prev_map and (extrap_norms or not is_norm):
                    prev = _get(prev_map[rest]).to(torch.float32)
                    if prev.shape == w.shape:
                        w = w + beta * (w - prev)
                    del prev

                if rest.endswith("o_proj.weight") and o_scale != 1.0:
                    w.mul_(o_scale)
                elif rest.endswith("down_proj.weight") and down_scale != 1.0:
                    w.mul_(down_scale)
                elif qk_mult != 1.0 and (
                    rest.endswith("q_proj.weight")
                    or rest.endswith("k_proj.weight")
                    or rest.endswith("q_proj.bias")
                    or rest.endswith("k_proj.bias")
                ):
                    w.mul_(qk_mult)

                out_tensors[new_key] = w.to(dtype=orig_dtype).contiguous()
                del w
                num_dup_tensors += 1

            if new_idx % 4 == 3:
                gc.collect()
    finally:
        # Drop mmap-backed handles before writing / returning (Windows file-lock safety).
        key_to_handle.clear()
        for h in handles:
            try:
                h.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        handles.clear()
        gc.collect()

    # Ensure no tensor shares storage (safetensors rejects aliased tensors).
    seen_ptrs: dict[int, str] = {}
    for key in list(out_tensors.keys()):
        t = out_tensors[key]
        ptr = t.data_ptr()
        if ptr in seen_ptrs and t.numel() > 0:
            out_tensors[key] = t.clone().contiguous()
        else:
            seen_ptrs[ptr] = key

    out_file = out_path / "model.safetensors"
    save_file(out_tensors, str(out_file), metadata={"format": "pt"})
    total_params = sum(int(t.numel()) for t in out_tensors.values())
    num_out = len(out_tensors)
    out_tensors.clear()
    gc.collect()

    # Drop stale index json from the copy phase if present (single-file output).
    copied = copy_non_weight_files(base_path, out_path, skip_existing=True)
    stale_index = out_path / "model.safetensors.index.json"
    if stale_index.exists():
        stale_index.unlink()

    return {
        "transform": "depth_loop_surgery",
        "params": {k: p[k] for k in DEFAULTS},
        "old_num_layers": num_layers,
        "new_num_layers": len(layer_order),
        "layer_order": [
            {"new": i, "src": src, "dup": dup} for i, (src, dup) in enumerate(layer_order) if dup
        ],
        "num_base_tensors": num_base_tensors,
        "num_dup_tensors": num_dup_tensors,
        "num_out_tensors": num_out,
        "total_params": total_params,
        "config_updates": {
            k: new_cfg[k]
            for k in ("num_hidden_layers", "layer_types", "max_window_layers")
            if k in new_cfg
        },
        "copied_non_weight_files": copied,
    }
