"""Cross-Domain Transform Q: MIMO GQA Subspace Orthogonalization & Value-Rank Restoration.

Inspired by MIMO Wireless Communications (zero-forcing inter-stream interference
cancellation between shared GQA key/value channels) and Random Matrix Theory
(singular-spectrum rank restoration on late collapsed value projections):

1. **Inter-KV-Head MIMO Orthogonalization** (``kv_ortho_layers``, default
   ``14..23`` on ``self_attn.v_proj.weight`` ``[num_kv_heads * head_dim, hidden_size]``):
   Splits ``v_proj`` into ``num_kv_heads`` heads of shape ``[head_dim, hidden_size]``.
   For each KV head ``h``, extracts the orthonormal right-singular input basis
   ``Q_other`` spanned by the top-``kv_ortho_rank`` modes of all other KV heads
   ``j != h``, projects out ``kv_ortho_beta`` of the inter-head overlap
   ``W_h_new = W_h - kv_ortho_beta * (W_h @ Q_other) @ Q_other^T``, and rescales
   to conserve exact per-KV-head Frobenius norm ``||W_h||_F``.
2. **Late-Layer ``v_proj`` Spectral Rank Restoration** (``v_spec_layers``, default
   ``21..23`` on ``self_attn.v_proj.weight``):
   Targets late-layer ``v_proj`` effective-rank collapse by tempering each KV
   head's singular spectrum ``S_new = S * (S / median(S))^{-v_spec_beta}`` and
   rescaling to conserve exact per-KV-head ``||W_h||_F``.
3. **GQA-Group ``o_proj`` Output Decorrelation & Rank Equalization**
   (``o_group_ortho_layers`` / ``o_spec_layers`` on ``self_attn.o_proj.weight``
   ``[hidden_size, num_heads * head_dim]``):
   Splits ``o_proj`` columns into ``num_kv_heads`` GQA head-groups of width
   ``(num_heads // num_kv_heads) * head_dim``. Optionally cancels cross-group
   output-subspace interference along top-``o_group_ortho_rank`` left singular
   modes of other groups (``o_group_ortho_beta``) and flattens local rank dips
   (``o_spec_beta``), conserving exact per-group ``||G_g||_F``.

Protects ``q_proj``, ``k_proj``, ``input_layernorm``, ``post_attention_layernorm``,
and all MLP weights; enforces per-tensor ``max_rel_norm`` (default ``0.15``);
preserves ``bfloat16`` via ``stream_transform_checkpoint``; and is an exact
bit-for-bit identity at defaults.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    # GQA architecture defaults (Qwen2.5-0.5B: 14 Q heads, 2 KV heads, head_dim=64)
    "num_heads": 14,
    "num_kv_heads": 2,
    # 1. Inter-KV-head MIMO zero-forcing orthogonalization on v_proj
    "kv_ortho_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
    "kv_ortho_beta": 0.0,
    "kv_ortho_rank": 8,
    # 2. Late-layer v_proj singular-spectrum rank restoration
    "v_spec_layers": [21, 22, 23],
    "v_spec_beta": 0.0,
    # 3. GQA-group o_proj cross-group output decorrelation
    "o_group_ortho_layers": [11, 14, 15, 16, 17, 20],
    "o_group_ortho_beta": 0.0,
    "o_group_ortho_rank": 16,
    # 4. GQA-group o_proj local rank equalization
    "o_spec_layers": [11, 15, 16, 20],
    "o_spec_beta": 0.0,
    # 5. Per-tensor trust-region cap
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


def _as_int(value: Any, name: str, min_val: int = 1) -> int:
    v = int(value)
    if v < min_val:
        raise ValueError(f"param {name!r} must be >= {min_val}, got {value!r}")
    return v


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


def _orthonormal_basis_from_cols(cols_fp32: Any) -> Any:
    """Return an orthonormal column basis Q of shape [d, r] from columns [d, m]."""
    import torch

    if cols_fp32.numel() == 0 or cols_fp32.shape[1] == 0:
        return cols_fp32
    q, r = torch.linalg.qr(cols_fp32, mode="reduced")
    diag = torch.abs(torch.diagonal(r))
    keep = diag > 1e-10
    if not bool(torch.all(keep)):
        q = q[:, keep]
    del r, diag, keep
    return q


def _temper_singular_values_conserving_frob(w_fp32: Any, beta: float) -> tuple[Any, bool]:
    """Temper singular values via (s / med)^(-beta) while conserving ||W||_F."""
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    if s.numel() < 2:
        del u, s, vh
        return w_fp32, False

    orig_frob = torch.linalg.vector_norm(s)
    med = torch.median(s).clamp_min(1e-12)
    if float(orig_frob.item()) <= 1e-12 or float(med.item()) <= 1e-12:
        del u, s, vh, orig_frob, med
        return w_fp32, False

    s_new = s * (s / med).clamp_min(1e-12).pow(-beta)
    new_frob = torch.linalg.vector_norm(s_new)
    if float(new_frob.item()) <= 1e-12:
        del u, s, vh, orig_frob, med, s_new, new_frob
        return w_fp32, False

    s_new = s_new * (orig_frob / new_frob)
    w_out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, orig_frob, med, s_new, new_frob
    return w_out, True


def _apply_v_proj_mimo(
    w_fp32: Any,
    num_kv_heads: int,
    do_ortho: bool,
    kv_ortho_beta: float,
    kv_ortho_rank: int,
    do_spec: bool,
    v_spec_beta: float,
) -> tuple[Any, bool]:
    """Apply inter-KV-head MIMO orthogonalization and/or late-layer rank restoration."""
    import torch

    d_kv, d_model = w_fp32.shape
    if d_kv % num_kv_heads != 0:
        return w_fp32, False
    head_dim = d_kv // num_kv_heads
    if head_dim < 2:
        return w_fp32, False

    heads = [w_fp32[h * head_dim : (h + 1) * head_dim, :].clone() for h in range(num_kv_heads)]
    changed = False

    if do_ortho and num_kv_heads >= 2 and kv_ortho_beta != 0.0:
        k = min(kv_ortho_rank, head_dim, d_model)
        vh_top: list[Any] = []
        for h in range(num_kv_heads):
            _, _, vh = torch.linalg.svd(heads[h], full_matrices=False)
            vh_top.append(vh[:k, :])
            del vh

        new_heads: list[Any] = []
        for h in range(num_kv_heads):
            w_h = heads[h]
            orig_frob = float(torch.linalg.vector_norm(w_h).item())
            if orig_frob <= 1e-12:
                new_heads.append(w_h)
                continue

            other_rows = torch.cat([vh_top[j] for j in range(num_kv_heads) if j != h], dim=0)
            q_other = _orthonormal_basis_from_cols(other_rows.T)
            del other_rows

            if q_other.shape[1] == 0:
                del q_other
                new_heads.append(w_h)
                continue

            proj = (w_h @ q_other) @ q_other.T
            w_new = w_h - kv_ortho_beta * proj
            del q_other, proj

            new_frob = float(torch.linalg.vector_norm(w_new).item())
            if new_frob > 1e-12:
                w_new = w_new * (orig_frob / new_frob)
                new_heads.append(w_new)
                changed = True
            else:
                del w_new
                new_heads.append(w_h)
        del vh_top
        heads = new_heads

    if do_spec and v_spec_beta != 0.0:
        spec_heads: list[Any] = []
        for w_h in heads:
            w_spec, ok = _temper_singular_values_conserving_frob(w_h, beta=v_spec_beta)
            if ok:
                changed = True
            spec_heads.append(w_spec)
        heads = spec_heads

    if not changed:
        del heads
        return w_fp32, False

    w_out = torch.cat(heads, dim=0)
    del heads
    return w_out, True


def _apply_o_proj_mimo(
    w_fp32: Any,
    num_heads: int,
    num_kv_heads: int,
    do_ortho: bool,
    o_group_ortho_beta: float,
    o_group_ortho_rank: int,
    do_spec: bool,
    o_spec_beta: float,
) -> tuple[Any, bool]:
    """Apply GQA-group output decorrelation and/or per-group spectral rank equalization."""
    import torch

    d_out, d_in = w_fp32.shape
    if d_in % num_heads != 0:
        return w_fp32, False
    head_dim = d_in // num_heads
    heads_per_group = num_heads // num_kv_heads
    group_dim = heads_per_group * head_dim
    if group_dim < 2:
        return w_fp32, False

    groups = [w_fp32[:, g * group_dim : (g + 1) * group_dim].clone() for g in range(num_kv_heads)]
    changed = False

    if do_ortho and num_kv_heads >= 2 and o_group_ortho_beta != 0.0:
        k = min(o_group_ortho_rank, d_out, group_dim)
        u_top: list[Any] = []
        for g in range(num_kv_heads):
            u, _, _ = torch.linalg.svd(groups[g], full_matrices=False)
            u_top.append(u[:, :k])
            del u

        new_groups: list[Any] = []
        for g in range(num_kv_heads):
            g_w = groups[g]
            orig_frob = float(torch.linalg.vector_norm(g_w).item())
            if orig_frob <= 1e-12:
                new_groups.append(g_w)
                continue

            other_cols = torch.cat([u_top[j] for j in range(num_kv_heads) if j != g], dim=1)
            q_other = _orthonormal_basis_from_cols(other_cols)
            del other_cols

            if q_other.shape[1] == 0:
                del q_other
                new_groups.append(g_w)
                continue

            proj = q_other @ (q_other.T @ g_w)
            g_new = g_w - o_group_ortho_beta * proj
            del q_other, proj

            new_frob = float(torch.linalg.vector_norm(g_new).item())
            if new_frob > 1e-12:
                g_new = g_new * (orig_frob / new_frob)
                new_groups.append(g_new)
                changed = True
            else:
                del g_new
                new_groups.append(g_w)
        del u_top
        groups = new_groups

    if do_spec and o_spec_beta != 0.0:
        spec_groups: list[Any] = []
        for g_w in groups:
            g_spec, ok = _temper_singular_values_conserving_frob(g_w, beta=o_spec_beta)
            if ok:
                changed = True
            spec_groups.append(g_spec)
        groups = spec_groups

    if not changed:
        del groups
        return w_fp32, False

    w_out = torch.cat(groups, dim=1)
    del groups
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
    """Apply GQA MIMO subspace orthogonalization and value-rank restoration."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    num_heads = _as_int(p["num_heads"], "num_heads", min_val=1)
    num_kv_heads = _as_int(p["num_kv_heads"], "num_kv_heads", min_val=1)
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

    kv_ortho_layers = _as_int_set(p["kv_ortho_layers"], "kv_ortho_layers")
    kv_ortho_beta = _as_finite_float(
        p["kv_ortho_beta"], "kv_ortho_beta", min_val=0.0, max_val=1.0
    )
    kv_ortho_rank = _as_int(p["kv_ortho_rank"], "kv_ortho_rank", min_val=1)

    v_spec_layers = _as_int_set(p["v_spec_layers"], "v_spec_layers")
    v_spec_beta = _as_finite_float(p["v_spec_beta"], "v_spec_beta", min_val=-1.0, max_val=1.0)

    o_group_ortho_layers = _as_int_set(p["o_group_ortho_layers"], "o_group_ortho_layers")
    o_group_ortho_beta = _as_finite_float(
        p["o_group_ortho_beta"], "o_group_ortho_beta", min_val=0.0, max_val=1.0
    )
    o_group_ortho_rank = _as_int(p["o_group_ortho_rank"], "o_group_ortho_rank", min_val=1)

    o_spec_layers = _as_int_set(p["o_spec_layers"], "o_spec_layers")
    o_spec_beta = _as_finite_float(p["o_spec_beta"], "o_spec_beta", min_val=-1.0, max_val=1.0)

    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    do_kv_ortho_any = kv_ortho_beta != 0.0 and bool(kv_ortho_layers) and num_kv_heads >= 2
    do_v_spec_any = v_spec_beta != 0.0 and bool(v_spec_layers)
    do_o_ortho_any = (
        o_group_ortho_beta != 0.0 and bool(o_group_ortho_layers) and num_kv_heads >= 2
    )
    do_o_spec_any = o_spec_beta != 0.0 and bool(o_spec_layers)

    stats: dict[str, int] = {
        "v_proj_edited": 0,
        "o_proj_edited": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if not (do_kv_ortho_any or do_v_spec_any or do_o_ortho_any or do_o_spec_any):
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)

        if rest == "self_attn.v_proj.weight":
            do_ortho = do_kv_ortho_any and layer_idx in kv_ortho_layers
            do_spec = do_v_spec_any and layer_idx in v_spec_layers
            if not (do_ortho or do_spec):
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            w_curr, edited = _apply_v_proj_mimo(
                w_orig,
                num_kv_heads=num_kv_heads,
                do_ortho=do_ortho,
                kv_ortho_beta=kv_ortho_beta,
                kv_ortho_rank=kv_ortho_rank,
                do_spec=do_spec,
                v_spec_beta=v_spec_beta,
            )
            if not edited:
                del w_orig, w_curr
                stats["skipped"] += 1
                return tensor

            w_curr, rel_norm, clipped = _apply_trust_region(
                w_orig, w_curr, max_rel_norm=max_rel_norm
            )
            if clipped:
                stats["clipped"] += 1
            rel_norms.append(rel_norm)
            stats["v_proj_edited"] += 1
            del w_orig
            return w_curr

        if rest == "self_attn.o_proj.weight":
            do_ortho = do_o_ortho_any and layer_idx in o_group_ortho_layers
            do_spec = do_o_spec_any and layer_idx in o_spec_layers
            if not (do_ortho or do_spec):
                stats["skipped"] += 1
                return tensor

            w_orig = tensor.to(torch.float32)
            w_curr, edited = _apply_o_proj_mimo(
                w_orig,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                do_ortho=do_ortho,
                o_group_ortho_beta=o_group_ortho_beta,
                o_group_ortho_rank=o_group_ortho_rank,
                do_spec=do_spec,
                o_spec_beta=o_spec_beta,
            )
            if not edited:
                del w_orig, w_curr
                stats["skipped"] += 1
                return tensor

            w_curr, rel_norm, clipped = _apply_trust_region(
                w_orig, w_curr, max_rel_norm=max_rel_norm
            )
            if clipped:
                stats["clipped"] += 1
            rel_norms.append(rel_norm)
            stats["o_proj_edited"] += 1
            del w_orig
            return w_curr

        stats["skipped"] += 1
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "gqa_mimo_subspace_ortho"
    summary["params"] = {
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "kv_ortho_layers": sorted(kv_ortho_layers),
        "kv_ortho_beta": kv_ortho_beta,
        "kv_ortho_rank": kv_ortho_rank,
        "v_spec_layers": sorted(v_spec_layers),
        "v_spec_beta": v_spec_beta,
        "o_group_ortho_layers": sorted(o_group_ortho_layers),
        "o_group_ortho_beta": o_group_ortho_beta,
        "o_group_ortho_rank": o_group_ortho_rank,
        "o_spec_layers": sorted(o_spec_layers),
        "o_spec_beta": o_spec_beta,
        "max_rel_norm": max_rel_norm,
    }
    summary["mimo_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
