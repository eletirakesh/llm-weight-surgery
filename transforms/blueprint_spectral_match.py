"""Cross-Domain Transform P: Cross-Size Geometric Blueprint Spectral & Coherence Matching.

Transfers basis-invariant geometric signatures (singular-value power-law slope
``sv_alpha``, Helmholtz-Hodge ``hodge_skew_ratio``, and SwiGLU gate/up coherence
``gu_cos_mean``) from a larger/reference model's blueprint JSON (extracted by
``diagnostics/extract_blueprint.py``) onto any target checkpoint by linearly
interpolating at normalized depth ``z = l / max(L - 1, 1)``.

Protects ``q_proj``, ``k_proj``, and ``input_layernorm``, enforces per-tensor
``max_rel_norm`` (default ``0.15``), preserves ``bfloat16`` via
``stream_transform_checkpoint``, and is an exact bit-for-bit identity when
``blueprint_json == ""`` or all alphas are ``0.0``.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import compute_gram_svd, list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "blueprint_json": "",
    "match_layers": None,
    "spectral_alpha": 0.0,
    "hodge_alpha": 0.0,
    "gu_alpha": 0.0,
    "max_rel_norm": 0.15,
}


def _as_int_set_or_none(value: Any, name: str) -> set[int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return {int(value)}
    if isinstance(value, (list, tuple, set)):
        return {int(v) for v in value}
    raise ValueError(f"param {name!r} must be a list of ints or null, got {type(value).__name__}")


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
        return f.get_tensor(key).clone()


def _compute_sv_alpha(s: Any) -> float:
    import torch

    n_sv = int(s.numel())
    lo = max(1, int(0.05 * n_sv))
    hi = int(0.85 * n_sv)
    if hi - lo < 2:
        return 0.0

    k = torch.arange(lo, hi, dtype=torch.float64, device=s.device) + 1.0
    x = torch.log(k)
    y = torch.log(s[lo:hi].clamp(min=1e-12).to(torch.float64))
    xm = x.mean()
    ym = y.mean()
    denom = float(((x - xm) ** 2).sum().item())
    if denom <= 1e-12:
        return 0.0
    slope = float((((x - xm) * (y - ym)).sum() / denom).item())
    return slope if math.isfinite(slope) else 0.0


def _interp_metric(
    bp_layers: list[dict[str, Any]],
    z: float,
    extractor: Any,
) -> float | None:
    pts: list[tuple[float, float]] = []
    for entry in bp_layers:
        val = extractor(entry)
        if val is not None and math.isfinite(float(val)):
            pts.append((float(entry["z"]), float(val)))
    if not pts:
        return None
    pts.sort(key=lambda item: item[0])
    if z <= pts[0][0]:
        return pts[0][1]
    if z >= pts[-1][0]:
        return pts[-1][1]
    for idx in range(len(pts) - 1):
        z0, v0 = pts[idx]
        z1, v1 = pts[idx + 1]
        if z0 <= z <= z1:
            if abs(z1 - z0) <= 1e-12:
                return v0
            t = (z - z0) / (z1 - z0)
            return (1.0 - t) * v0 + t * v1
    return pts[-1][1]


def _apply_spectral_morph(
    w_fp32: Any,
    target_alpha: float,
    spectral_alpha: float,
) -> tuple[Any, bool]:
    import torch

    m, n = w_fp32.shape
    if max(m, n) > 4096:
        u, s, vh = compute_gram_svd(w_fp32, compute_uv=True)
    else:
        u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)

    if s.numel() < 4:
        del u, s, vh
        return w_fp32, False

    curr_alpha = _compute_sv_alpha(s)
    delta = max(-0.25, min(0.25, spectral_alpha * (target_alpha - curr_alpha)))
    if abs(delta) <= 1e-6:
        del u, s, vh
        return w_fp32, False

    med = torch.median(s).clamp(min=1e-12)
    orig_frob = torch.linalg.vector_norm(s)
    s_new = s * (s / med).clamp(min=1e-12).pow(-delta)
    new_frob = torch.linalg.vector_norm(s_new)
    if float(new_frob.item()) <= 1e-12 or float(orig_frob.item()) <= 0.0:
        del u, s, vh, med, orig_frob, s_new, new_frob
        return w_fp32, False

    s_new = s_new * (orig_frob / new_frob)
    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, med, orig_frob, s_new, new_frob
    return out, True


def _apply_hodge_match(
    w_fp32: Any,
    target_ratio: float,
    hodge_alpha: float,
) -> tuple[Any, bool]:
    import torch

    w_sym = 0.5 * (w_fp32 + w_fp32.T)
    w_skew = 0.5 * (w_fp32 - w_fp32.T)
    n_sym = float(torch.linalg.vector_norm(w_sym).item())
    n_skew = float(torch.linalg.vector_norm(w_skew).item())
    if n_sym <= 1e-12 or n_skew <= 1e-12:
        del w_sym, w_skew
        return w_fp32, False

    orig_frob = float(torch.linalg.vector_norm(w_fp32).item())
    r_curr = n_skew / (n_sym + 1e-12)
    r_new = max(0.0, (1.0 - hodge_alpha) * r_curr + hodge_alpha * max(0.0, target_ratio))

    n_sym_new = orig_frob / math.sqrt(1.0 + r_new * r_new)
    n_skew_new = r_new * n_sym_new

    w_new = w_sym * (n_sym_new / n_sym) + w_skew * (n_skew_new / n_skew)
    del w_sym, w_skew

    new_frob = float(torch.linalg.vector_norm(w_new).item())
    if new_frob > 1e-12 and orig_frob > 0.0:
        w_new = w_new * (orig_frob / new_frob)
    return w_new, True


def _apply_gu_coherence_match(
    w_fp32: Any,
    partner_fp32: Any,
    target_cos_mean: float,
    gu_alpha: float,
) -> tuple[Any, bool]:
    import torch

    r = torch.linalg.vector_norm(w_fp32, dim=1)
    p_norm = torch.linalg.vector_norm(partner_fp32, dim=1)
    valid = (r > 1e-12) & (p_norm > 1e-12)
    if not bool(torch.any(valid)):
        del r, p_norm, valid
        return w_fp32, False

    v_hat = w_fp32 / r.clamp_min(1e-12).unsqueeze(1)
    p_hat = partner_fp32 / p_norm.clamp_min(1e-12).unsqueeze(1)
    del p_norm

    c = torch.where(
        valid,
        (v_hat * p_hat).sum(dim=1).clamp(-1.0, 1.0),
        torch.zeros_like(r),
    )
    curr_cos_mean = float(c.mean().item())
    if target_cos_mean <= curr_cos_mean:
        del r, valid, v_hat, p_hat, c
        return w_fp32, False

    pos_mask = c > 0.0
    if not bool(torch.any(pos_mask)):
        del r, valid, v_hat, p_hat, c, pos_mask
        return w_fp32, False

    step = min(0.5, gu_alpha * (target_cos_mean - curr_cos_mean))
    v_new = v_hat + step * c.clamp(min=0.0).unsqueeze(1) * (p_hat - c.unsqueeze(1) * v_hat)
    v_new_norm = torch.linalg.vector_norm(v_new, dim=1).clamp_min(1e-12)
    v_hat = torch.where(pos_mask.unsqueeze(1), v_new / v_new_norm.unsqueeze(1), v_hat)
    del p_hat, c, pos_mask, v_new, v_new_norm, valid

    w_out = v_hat * r.unsqueeze(1)
    del r, v_hat
    return w_out, True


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
    """Apply cross-size geometric blueprint spectral, Hodge, and SwiGLU matching."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    blueprint_json = str(p["blueprint_json"]).strip()
    match_layers_in = _as_int_set_or_none(p["match_layers"], "match_layers")
    spectral_alpha = _as_finite_float(p["spectral_alpha"], "spectral_alpha", min_val=0.0)
    hodge_alpha = _as_finite_float(p["hodge_alpha"], "hodge_alpha", min_val=0.0, max_val=1.0)
    gu_alpha = _as_finite_float(p["gu_alpha"], "gu_alpha", min_val=0.0)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    base_path = Path(base_dir)
    is_identity = (
        not blueprint_json
        or (spectral_alpha == 0.0 and hodge_alpha == 0.0 and gu_alpha == 0.0)
    )

    bp_layers: list[dict[str, Any]] = []
    key_map: dict[str, Path] = {}
    num_layers = 0
    match_layers: set[int] = set()

    if not is_identity:
        bp_path = Path(blueprint_json)
        if not bp_path.is_file():
            raise FileNotFoundError(f"blueprint_json not found: {bp_path}")
        bp_data = json.loads(bp_path.read_text(encoding="utf-8"))
        bp_layers = list(bp_data.get("layers", []))
        if not bp_layers:
            raise ValueError(f"blueprint_json has no layers: {bp_path}")

        key_map = _index_shards(base_path)
        layer_indices = {
            int(m.group(1))
            for k in key_map
            if (m := _LAYER_RE.match(k)) is not None
        }
        num_layers = (max(layer_indices) + 1) if layer_indices else 1
        if match_layers_in is None:
            lo = int(0.35 * num_layers)
            hi = min(num_layers - 1, int(0.92 * num_layers))
            match_layers = set(range(lo, hi + 1))
        else:
            match_layers = match_layers_in

    stats: dict[str, int] = {
        "spectral_morphed": 0,
        "hodge_matched": 0,
        "gu_matched": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if is_identity:
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        if layer_idx not in match_layers:
            stats["skipped"] += 1
            return tensor

        rest = m.group(2)
        z = layer_idx / float(max(num_layers - 1, 1))

        do_spectral = spectral_alpha > 0.0 and rest in (
            "self_attn.o_proj.weight",
            "mlp.down_proj.weight",
        )
        do_hodge = (
            hodge_alpha > 0.0
            and rest == "self_attn.o_proj.weight"
            and tensor.shape[0] == tensor.shape[1]
        )
        do_gu = gu_alpha > 0.0 and rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight")

        if not (do_spectral or do_hodge or do_gu):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = w_orig.clone()
        modified = False

        if do_spectral:
            mod_name = "o_proj" if rest == "self_attn.o_proj.weight" else "down_proj"
            t_alpha = _interp_metric(
                bp_layers,
                z,
                lambda e, mn=mod_name: e.get("modules", {}).get(mn, {}).get("sv_alpha"),
            )
            if t_alpha is not None:
                w_curr, morphed = _apply_spectral_morph(
                    w_curr, target_alpha=t_alpha, spectral_alpha=spectral_alpha
                )
                if morphed:
                    stats["spectral_morphed"] += 1
                    modified = True

        if do_hodge:
            t_hodge = _interp_metric(
                bp_layers,
                z,
                lambda e: e.get("modules", {}).get("o_proj", {}).get("hodge_skew_ratio"),
            )
            if t_hodge is not None:
                w_curr, matched = _apply_hodge_match(
                    w_curr, target_ratio=t_hodge, hodge_alpha=hodge_alpha
                )
                if matched:
                    stats["hodge_matched"] += 1
                    modified = True

        if do_gu:
            t_gu = _interp_metric(
                bp_layers,
                z,
                lambda e: e.get("swiglu", {}).get("gu_cos_mean"),
            )
            if t_gu is not None:
                partner_rest = (
                    "mlp.up_proj.weight"
                    if rest == "mlp.gate_proj.weight"
                    else "mlp.gate_proj.weight"
                )
                partner_raw = _read_tensor(
                    key_map, f"model.layers.{layer_idx}.{partner_rest}"
                )
                if partner_raw is not None and partner_raw.shape == w_curr.shape:
                    partner_fp32 = partner_raw.to(torch.float32)
                    del partner_raw
                    w_curr, gu_ok = _apply_gu_coherence_match(
                        w_curr,
                        partner_fp32,
                        target_cos_mean=t_gu,
                        gu_alpha=gu_alpha,
                    )
                    del partner_fp32
                    if gu_ok:
                        stats["gu_matched"] += 1
                        modified = True
                else:
                    del partner_raw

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
    summary["transform"] = "blueprint_spectral_match"
    summary["params"] = {
        "blueprint_json": blueprint_json,
        "match_layers": sorted(match_layers) if match_layers else None,
        "spectral_alpha": spectral_alpha,
        "hodge_alpha": hodge_alpha,
        "gu_alpha": gu_alpha,
        "max_rel_norm": max_rel_norm,
    }
    summary["blueprint_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
