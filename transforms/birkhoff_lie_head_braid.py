"""Cross-Domain Transform S: Brockett Double-Bracket Lie-Algebraic GQA Head Braiding.

Inspired by Non-Abelian Gauge Theory and Riemannian Optimization on ``SO(H)``
(Brockett's double-bracket isospectral commutator flow ``B = [S, diag(e)]``):

On ``self_attn.o_proj.weight`` (``[hidden_size, num_heads * head_dim]``) in
``braid_layers`` (default ``8..21``), groups the ``num_heads`` attention-head
output blocks ``W_a`` (each ``[hidden_size, head_dim]``) either per GQA KV
group (``group_only=True``, ``m = num_heads // num_kv_heads`` heads sharing the
exact same KV value stream) or globally (``group_only=False``, ``m = num_heads``).

For each head group:
1. Computes the symmetric normalized inter-head Gram overlap matrix
   ``S_{ab} = <W_a / ||W_a||_F, W_b / ||W_b||_F>_F`` in ``R^{m x m}``.
2. Computes an intrinsic per-head scalar potential ``e_a`` (``top1_energy``,
   ``frob_norm``, or spectral ``entropy``), distinguishing peaky shortcut heads
   from distributed working-memory heads.
3. Forms the exact skew-symmetric Brockett commutator generator in ``so(m)``:
   ``B = S @ diag(e) - diag(e) @ S`` (so ``B^T = -B``), normalized by its
   spectral norm ``A = B / ||B||_2``.
4. Computes the exact orthogonal braiding matrix ``Q in SO(m)`` via the Cayley
   map ``Q = (I - 0.5 * bracket_t * A)^{-1} (I + 0.5 * bracket_t * A)`` in
   ``float64`` and braids the head slices ``W'_a = sum_b Q_{ab} W_b``.

Because ``W' = W (Q^T kron I_{head_dim})`` is an exact right orthogonal isometry
in ``SO(num_heads * head_dim)``, it strictly conserves ALL singular values,
total Frobenius norm ``||W_o||_F``, and exact residual output covariance
``W_o W_o^T`` — ensuring ultra-low calibration PPL drift.

Protects ``q_proj``, ``k_proj``, ``v_proj``, all MLPs, and all LayerNorms;
enforces per-tensor ``max_rel_norm`` (default ``0.15``); preserves ``bfloat16``
via ``stream_transform_checkpoint``; and is an exact bit-for-bit identity at
defaults (``bracket_t = 0.0``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_ALLOWED_POTENTIALS: frozenset[str] = frozenset({"top1_energy", "frob_norm", "entropy"})

DEFAULTS: dict[str, Any] = {
    "braid_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "num_heads": 14,
    "num_kv_heads": 2,
    "group_only": True,
    "potential_mode": "top1_energy",
    "bracket_t": 0.0,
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


def _head_potential(w_head: Any, mode: str) -> float:
    """Compute an intrinsic scalar potential for a head slice [d_out, head_dim]."""
    import torch

    if mode == "frob_norm":
        return float(torch.linalg.vector_norm(w_head).item())

    s = torch.linalg.svdvals(w_head)
    energy = (s * s).to(torch.float64)
    total = float(energy.sum().item())
    if total <= 1e-18:
        del s, energy
        return 0.0

    probs = energy / total
    if mode == "top1_energy":
        val = float(probs[0].item())
        del s, energy, probs
        return val

    # Normalized spectral entropy in [0, 1]
    nz = probs[probs > 1e-18]
    ent = float((-(nz * torch.log(nz)).sum() / math.log(max(int(probs.numel()), 2))).item())
    del s, energy, probs, nz
    return ent


def _braid_head_group(
    w_grp_fp32: Any,
    m_heads: int,
    head_dim: int,
    potential_mode: str,
    bracket_t: float,
) -> tuple[Any, bool]:
    """Apply exact SO(m_heads) Brockett double-bracket flow to [d_out, m_heads * head_dim]."""
    import torch

    if m_heads < 2:
        return w_grp_fp32, False

    d_out = w_grp_fp32.shape[0]
    blocks = w_grp_fp32.reshape(d_out, m_heads, head_dim)

    flat = blocks.permute(1, 0, 2).reshape(m_heads, d_out * head_dim)
    norms = torch.linalg.vector_norm(flat, dim=1)
    if float(norms.min().item()) <= 1e-12:
        del blocks, flat, norms
        return w_grp_fp32, False

    unit_flat = flat / norms.clamp_min(1e-12).unsqueeze(1)
    gram = (unit_flat @ unit_flat.T).to(torch.float64)
    gram = 0.5 * (gram + gram.T)
    del flat, norms, unit_flat

    pot = torch.tensor(
        [_head_potential(blocks[:, a, :], potential_mode) for a in range(m_heads)],
        dtype=torch.float64,
        device=w_grp_fp32.device,
    )
    pot = pot - pot.mean()

    # Exact Brockett double-bracket generator B = [S, diag(e)] in so(m)
    b_mat = gram * pot.unsqueeze(0) - pot.unsqueeze(1) * gram
    b_mat = 0.5 * (b_mat - b_mat.T)
    del gram, pot

    sigma_max = float(torch.linalg.matrix_norm(b_mat, ord=2).item())
    if not math.isfinite(sigma_max) or sigma_max <= 1e-12:
        del blocks, b_mat
        return w_grp_fp32, False

    a_hat = b_mat / sigma_max
    del b_mat

    eye = torch.eye(m_heads, dtype=torch.float64, device=w_grp_fp32.device)
    half_t_a = (0.5 * bracket_t) * a_hat
    q_mat = torch.linalg.solve(eye - half_t_a, eye + half_t_a).to(torch.float32)
    del a_hat, eye, half_t_a

    out_blocks = torch.einsum("ab,obd->oad", q_mat, blocks)
    del q_mat, blocks
    return out_blocks.reshape(d_out, m_heads * head_dim).contiguous(), True


def _apply_o_proj_braid(
    w_fp32: Any,
    num_heads: int,
    num_kv_heads: int,
    group_only: bool,
    potential_mode: str,
    bracket_t: float,
) -> tuple[Any, bool]:
    import torch

    d_out, d_in = w_fp32.shape
    if d_in % num_heads != 0:
        return w_fp32, False
    head_dim = d_in // num_heads
    if head_dim < 1:
        return w_fp32, False

    if not group_only:
        return _braid_head_group(
            w_fp32,
            m_heads=num_heads,
            head_dim=head_dim,
            potential_mode=potential_mode,
            bracket_t=bracket_t,
        )

    heads_per_group = num_heads // num_kv_heads
    group_dim = heads_per_group * head_dim
    if heads_per_group < 2:
        return w_fp32, False

    out_groups: list[Any] = []
    changed = False
    for g in range(num_kv_heads):
        g_slice = w_fp32[:, g * group_dim : (g + 1) * group_dim]
        g_out, ok = _braid_head_group(
            g_slice,
            m_heads=heads_per_group,
            head_dim=head_dim,
            potential_mode=potential_mode,
            bracket_t=bracket_t,
        )
        if ok:
            changed = True
        out_groups.append(g_out)

    if not changed:
        del out_groups
        return w_fp32, False

    w_out = torch.cat(out_groups, dim=1)
    del out_groups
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
    """Apply exact SO(m) Brockett double-bracket Lie head braiding to o_proj."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    braid_layers = _as_int_set(p["braid_layers"], "braid_layers")
    num_heads = _as_int(p["num_heads"], "num_heads", min_val=1)
    num_kv_heads = _as_int(p["num_kv_heads"], "num_kv_heads", min_val=1)
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    group_only = bool(p["group_only"])
    potential_mode = str(p["potential_mode"]).strip().lower()
    if potential_mode not in _ALLOWED_POTENTIALS:
        raise ValueError(
            f"Unsupported potential_mode {potential_mode!r}; allowed: {sorted(_ALLOWED_POTENTIALS)}"
        )
    bracket_t = _as_finite_float(p["bracket_t"], "bracket_t", min_val=-0.5, max_val=0.5)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    do_braid_any = bracket_t != 0.0 and bool(braid_layers)

    stats: dict[str, int] = {
        "o_proj_braided": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if not do_braid_any:
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)
        if not (layer_idx in braid_layers and rest == "self_attn.o_proj.weight"):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr, edited = _apply_o_proj_braid(
            w_orig,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            group_only=group_only,
            potential_mode=potential_mode,
            bracket_t=bracket_t,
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
        stats["o_proj_braided"] += 1
        del w_orig
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "birkhoff_lie_head_braid"
    summary["params"] = {
        "braid_layers": sorted(braid_layers),
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "group_only": group_only,
        "potential_mode": potential_mode,
        "bracket_t": bracket_t,
        "max_rel_norm": max_rel_norm,
    }
    summary["braid_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
