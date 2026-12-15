"""Numerical-Physics RK2 Midpoint Depth Sub-Stepping transform.

Interleaves midpoint layers ``W_{l+0.5} = 0.5 * (W_l + W_{l+1})`` between consecutive
layers in ``[start_layer, end_layer]`` (inclusive), scaling ``o_proj.weight`` and
``down_proj.weight`` of original layers in ``[start_layer, end_layer]`` by
``orig_step_scale`` and midpoint layers by ``mid_step_scale``.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any

from transforms._streaming import copy_non_weight_files, list_weight_files

_LAYER_KEY_RE = re.compile(r"^(?P<prefix>.*?\blayers\.)(?P<idx>\d+)\.(?P<rest>.+)$")

DEFAULTS: dict[str, Any] = {
    "start_layer": 11,
    "end_layer": 15,
    "orig_step_scale": 0.65,
    "mid_step_scale": 0.45,
}


def _build_rk2_order(num_layers: int, start: int, end: int) -> list[tuple[int, int | None]]:
    """Return new-order entries ``(src_a, src_b_or_None)``.

    ``src_b is None`` denotes an original layer ``src_a``; ``src_b is not None``
    denotes the midpoint layer ``0.5 * (W_{src_a} + W_{src_b})``.
    """
    order: list[tuple[int, int | None]] = [(i, None) for i in range(0, start)]
    for i in range(start, end):
        order.append((i, None))
        order.append((i, i + 1))
    order.append((end, None))
    order.extend((i, None) for i in range(end + 1, num_layers))
    return order


def _update_config(
    base_cfg: dict[str, Any],
    order: list[tuple[int, int | None]],
) -> dict[str, Any]:
    cfg = json.loads(json.dumps(base_cfg))
    old_n = int(base_cfg["num_hidden_layers"])
    cfg["num_hidden_layers"] = len(order)

    old_types = base_cfg.get("layer_types")
    if isinstance(old_types, list) and len(old_types) == old_n:
        cfg["layer_types"] = [old_types[a] for a, _ in order]

    mwl = base_cfg.get("max_window_layers")
    if isinstance(mwl, int):
        cfg["max_window_layers"] = sum(1 for a, _ in order if a < mwl)

    for key, val in base_cfg.items():
        if key in ("layer_types", "architectures"):
            continue
        if isinstance(val, list) and len(val) == old_n:
            cfg[key] = [val[a] for a, _ in order]
    return cfg


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Insert RK2 midpoint sub-step layers into ``[start_layer, end_layer]``."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    del context
    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    base_path = Path(base_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((base_path / "config.json").read_text(encoding="utf-8"))
    num_layers = int(base_cfg["num_hidden_layers"])

    start = int(p["start_layer"])
    end = int(p["end_layer"])
    if not (0 <= start < end < num_layers):
        raise ValueError(
            f"Invalid RK2 range start_layer={start}, end_layer={end} for {num_layers} layers (need start < end)."
        )

    orig_scale = float(p["orig_step_scale"])
    mid_scale = float(p["mid_step_scale"])

    order = _build_rk2_order(num_layers, start, end)
    new_cfg = _update_config(base_cfg, order)
    (out_path / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

    weight_files = list_weight_files(base_path)
    handles: list[Any] = []
    key_to_handle: dict[str, Any] = {}
    out_tensors: dict[str, Any] = {}
    num_mid_tensors = 0
    num_scaled_orig = 0

    try:
        for shard in weight_files:
            h = safe_open(str(shard), framework="pt", device="cpu")
            handles.append(h)
            for k in h.keys():
                key_to_handle[k] = h

        layer_keys: dict[int, dict[str, str]] = {}
        other_keys: list[str] = []
        prefix: str | None = None
        for key in key_to_handle:
            m = _LAYER_KEY_RE.match(key)
            if m is None:
                other_keys.append(key)
                continue
            if prefix is None:
                prefix = m.group("prefix")
            layer_keys.setdefault(int(m.group("idx")), {})[m.group("rest")] = key

        if prefix is None:
            raise ValueError("No decoder layer tensors (...layers.<idx>.*) found in checkpoint.")

        def _get(key: str) -> Any:
            return key_to_handle[key].get_tensor(key)

        for key in other_keys:
            out_tensors[key] = _get(key)

        for new_idx, (src_a, src_b) in enumerate(order):
            map_a = layer_keys[src_a]
            if src_b is None:
                in_window = start <= src_a <= end
                for rest, src_key in map_a.items():
                    new_key = f"{prefix}{new_idx}.{rest}"
                    t = _get(src_key)
                    if in_window and orig_scale != 1.0 and (
                        rest.endswith("o_proj.weight") or rest.endswith("down_proj.weight")
                    ):
                        orig_dtype = t.dtype
                        w = t.to(torch.float32).mul_(orig_scale)
                        del t
                        out_tensors[new_key] = w.to(dtype=orig_dtype).contiguous()
                        del w
                        num_scaled_orig += 1
                    else:
                        out_tensors[new_key] = t
            else:
                map_b = layer_keys[src_b]
                for rest, key_a in map_a.items():
                    new_key = f"{prefix}{new_idx}.{rest}"
                    ta = _get(key_a)
                    orig_dtype = ta.dtype
                    wa = ta.to(torch.float32)
                    del ta
                    if rest in map_b:
                        tb = _get(map_b[rest])
                        wb = tb.to(torch.float32)
                        del tb
                        w_mid = 0.5 * (wa + wb)
                        del wb
                    else:
                        w_mid = wa.clone()
                    del wa

                    if mid_scale != 1.0 and (
                        rest.endswith("o_proj.weight") or rest.endswith("down_proj.weight")
                    ):
                        w_mid.mul_(mid_scale)

                    out_tensors[new_key] = w_mid.to(dtype=orig_dtype).contiguous()
                    del w_mid
                    num_mid_tensors += 1

            if new_idx % 4 == 3:
                gc.collect()
    finally:
        key_to_handle.clear()
        for h in handles:
            try:
                h.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        handles.clear()
        gc.collect()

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

    copied = copy_non_weight_files(base_path, out_path, skip_existing=True)
    stale_index = out_path / "model.safetensors.index.json"
    if stale_index.exists():
        stale_index.unlink()

    return {
        "transform": "ode_midpoint_substep",
        "params": {k: p[k] for k in DEFAULTS},
        "old_num_layers": num_layers,
        "new_num_layers": len(order),
        "midpoint_layers": [
            {"new": idx, "src_a": a, "src_b": b}
            for idx, (a, b) in enumerate(order)
            if b is not None
        ],
        "num_scaled_orig_tensors": num_scaled_orig,
        "num_midpoint_tensors": num_mid_tensors,
        "num_out_tensors": num_out,
        "total_params": total_params,
        "config_updates": {
            k: new_cfg[k]
            for k in ("num_hidden_layers", "layer_types", "max_window_layers")
            if k in new_cfg
        },
        "copied_non_weight_files": copied,
    }
