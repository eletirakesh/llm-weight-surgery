"""Cross-Scale Zero-SGD Distillation: Shared-Vocabulary Rosetta Bridge Transfer (1.5B -> 0.5B).

Reads a larger teacher checkpoint (e.g. ``models/base_1.5b``, Qwen2.5-1.5B-Instruct)
and the student checkpoint (e.g. ``models/base`` or ``best_ckpt``, Qwen2.5-0.5B-Instruct)
purely by weight inspection — ZERO forward passes, ZERO SGD, ZERO validation data.

Exploits the exact shared 151,936-token vocabulary rows in ``embed_tokens.weight``
(``tie_word_embeddings=true``) to solve:
  1. Centered Stiefel Procrustes Rosetta Bridge ``W in R^{d_T x d_S}`` (``W^T W = I``)
     (or ``model.norm``-weighted Procrustes when ``bridge_mode="fn_procrustes"``).
  2. Exact Canonical Correlation Analysis (CCA) confidence spectrum ``rho_1 >= ... >= rho_{d_S}``
     and student orthonormal canonical basis ``Q_S in O(d_S)``.

Combines four empirically grounded, minimum-perturbation distillation operators
on depth-interpolated layers ``l' = l * (L_T - 1) / (L_S - 1)``:
  - **Mechanism 1 (CCA-Gated Bures-Wasserstein Rosetta Covariance Transport):**
    Inside the high-confidence top-``k`` CCA subspace ``U_k = Q_S[:, :k]``, transports
    student residual write covariances (``down_proj``, ``o_proj``) and/or read covariances
    (``up_proj``, ``gate_proj``) toward ``1.5B``'s Rosetta-projected covariances via the
    exact closed-form Bures-Wasserstein Monge Optimal Transport map ``T_k``, leaving the
    low-confidence orthogonal complement ``U_k^perp`` strictly invariant.
  - **Mechanism 2 (CCA-Gated Closed-Form Residual-Operator Distillation):**
    Distills ``1.5B``'s directional MLP bilinear Jacobian ``M_du = W_down @ W_up`` (traceless)
    into ``down_proj`` and Attention OV circuit ``M_ov = W_o @ W_v_rep`` into ``o_proj`` via
    exact minimum-Frobenius-norm Ridge pseudoinverse inside ``U_k``, optionally gated by
    empirical alignment ``max(0, cos(M_S, M_T))`` while holding ``v_proj``/``q_proj``/``k_proj``
    and LayerNorms 100% frozen.
  - **Mechanism 3 (Full-Spectrum Depth-Interpolated Quantile Matching):**
    Transfers ``1.5B``'s exact width-normalized singular-value quantile curve onto ``0.5B``
    (preserving all student singular vectors and exact Frobenius norm), lifting ``0.5B``'s
    collapsed mid-tail singular mass onto ``1.5B``'s richer spectral profile.
  - **Mechanism 4 (Cross-Layer Bures-Wasserstein Transport Curvature Smoothing):**
    Where ``0.5B``'s consecutive-layer ``o_proj`` write-covariance transport is rougher than
    ``1.5B``'s depth-interpolated smoothness, applies a targeted Bures-Wasserstein geodesic
    smoothing step toward the local neighbor midpoint covariance.

Protects ``q_proj``, ``k_proj``, ``v_proj``, all LayerNorms, biases, and ``embed_tokens``.
Enforces per-tensor ``max_rel_norm`` trust region, preserves ``bfloat16`` via
``stream_transform_checkpoint``, and is an exact bit-for-bit identity at defaults.
"""

from __future__ import annotations

import gc
import json
import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import (
    compute_gram_svd,
    list_weight_files,
    stream_transform_checkpoint,
)

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "teacher_dir": "",
    "target_layers": None,
    "cca_top_k": 256,
    "cca_power": 2.0,
    "bridge_mode": "procrustes",
    "cov_alpha_down": 0.0,
    "cov_alpha_o": 0.0,
    "read_cov_alpha": 0.0,
    "op_alpha_mlp": 0.0,
    "op_alpha_ov": 0.0,
    "align_gate": True,
    "quantile_alpha_o": 0.0,
    "quantile_alpha_mlp": 0.0,
    "transport_alpha_o": 0.0,
    "bw_reg": 0.05,
    "op_ridge": 0.05,
    "max_rel_norm": 0.15,
}


def _as_int_set_or_none(value: Any, name: str) -> set[int] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"param {name!r} must be a list of ints or null, got bool")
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
    if isinstance(value, bool):
        raise ValueError(f"param {name!r} must be a float, got bool")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"param {name!r} must be finite, got {value!r}")
    if min_val is not None and (v < min_val or (strict_gt and v == min_val)):
        op = ">" if strict_gt else ">="
        raise ValueError(f"param {name!r} must be {op} {min_val}, got {value!r}")
    if max_val is not None and v > max_val:
        raise ValueError(f"param {name!r} must be <= {max_val}, got {value!r}")
    return v


def _index_shards(model_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    key_map: dict[str, Path] = {}
    for shard in list_weight_files(model_dir):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard
    return key_map


def _read_tensor(key_map: dict[str, Path], key: str, dtype: Any = None) -> Any:
    from safetensors import safe_open

    shard = key_map.get(key)
    if shard is None:
        return None
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    else:
        t = t.clone()
    return t


def _load_arch_info(model_dir: Path, key_map: dict[str, Path]) -> dict[str, int]:
    cfg_path = model_dir / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    layer_indices = {
        int(m.group(1)) for k in key_map if (m := _LAYER_RE.match(k)) is not None
    }
    num_layers = int(cfg.get("num_hidden_layers", (max(layer_indices) + 1) if layer_indices else 1))

    emb = _read_tensor(key_map, "model.embed_tokens.weight")
    if emb is None:
        raise KeyError(f"model.embed_tokens.weight not found in {model_dir}")
    vocab_size, hidden_size = int(emb.shape[0]), int(emb.shape[1])
    del emb

    num_q = int(cfg.get("num_attention_heads", 0))
    num_kv = int(cfg.get("num_key_value_heads", 0))
    if num_q <= 0 or num_kv <= 0:
        # Infer GQA ratio from layer 0 q_proj / v_proj shapes
        wq = _read_tensor(key_map, "model.layers.0.self_attn.q_proj.weight")
        wv = _read_tensor(key_map, "model.layers.0.self_attn.v_proj.weight")
        if wq is not None and wv is not None and wv.shape[0] > 0:
            ratio = max(1, int(wq.shape[0]) // int(wv.shape[0]))
            num_kv = max(1, num_kv if num_kv > 0 else 1)
            num_q = ratio * num_kv
        else:
            num_q, num_kv = 1, 1
        del wq, wv

    return {
        "num_layers": num_layers,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_q_heads": num_q,
        "num_kv_heads": num_kv,
    }


def _expand_kv_weight(w_v: Any, num_q_heads: int, num_kv_heads: int) -> Any:
    d_in = w_v.shape[1]
    head_dim = w_v.shape[0] // max(num_kv_heads, 1)
    groups = max(1, num_q_heads // max(num_kv_heads, 1))
    v_blocks = w_v.view(num_kv_heads, head_dim, d_in)
    v_rep = v_blocks.unsqueeze(1).expand(num_kv_heads, groups, head_dim, d_in)
    return v_rep.reshape(num_kv_heads * groups * head_dim, d_in).contiguous()


def _traceless(m: Any) -> Any:
    import torch

    d = m.shape[0]
    tr = float(torch.trace(m).item())
    return m - (tr / float(max(d, 1))) * torch.eye(d, dtype=m.dtype, device=m.device)


def _cos_frob(a: Any, b: Any) -> float:
    import torch

    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float((a * b).sum().item() / (na * nb))


def _solve_rosetta_bridge(
    student_map: dict[str, Path],
    teacher_map: dict[str, Path],
    cca_top_k: int,
    cca_power: float,
    bridge_mode: str,
) -> dict[str, Any]:
    """Solve centered Stiefel Procrustes + exact CCA subspace from shared embed_tokens.weight."""
    import torch

    e_s = _read_tensor(student_map, "model.embed_tokens.weight")
    e_t = _read_tensor(teacher_map, "model.embed_tokens.weight")
    if e_s is None or e_t is None:
        raise KeyError("Both student and teacher must contain model.embed_tokens.weight")
    if e_s.shape[0] != e_t.shape[0]:
        raise ValueError(
            f"Shared-vocabulary Rosetta Bridge requires matching vocab_size, got {e_s.shape[0]} vs {e_t.shape[0]}"
        )

    v_size, d_s = int(e_s.shape[0]), int(e_s.shape[1])
    d_t = int(e_t.shape[1])

    # Chunked Gram accumulation (fp32 GEMM accumulated into fp64 -> fast & accurate)
    g_tt = torch.zeros((d_t, d_t), dtype=torch.float64)
    g_ss = torch.zeros((d_s, d_s), dtype=torch.float64)
    g_ts = torch.zeros((d_t, d_s), dtype=torch.float64)
    sum_t = torch.zeros((d_t,), dtype=torch.float64)
    sum_s = torch.zeros((d_s,), dtype=torch.float64)

    chunk = 32768
    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        cs = e_s[start:end].to(torch.float32)
        ct = e_t[start:end].to(torch.float32)
        g_tt += (ct.T @ ct).to(torch.float64)
        g_ss += (cs.T @ cs).to(torch.float64)
        g_ts += (ct.T @ cs).to(torch.float64)
        sum_t += ct.sum(dim=0, dtype=torch.float64)
        sum_s += cs.sum(dim=0, dtype=torch.float64)
        del cs, ct

    del e_s, e_t
    gc.collect()

    mu_t = sum_t / float(v_size)
    mu_s = sum_s / float(v_size)
    c_tt = 0.5 * ((g_tt - float(v_size) * torch.outer(mu_t, mu_t)) + (g_tt - float(v_size) * torch.outer(mu_t, mu_t)).T)
    c_ss = 0.5 * ((g_ss - float(v_size) * torch.outer(mu_s, mu_s)) + (g_ss - float(v_size) * torch.outer(mu_s, mu_s)).T)
    c_ts = g_ts - float(v_size) * torch.outer(mu_t, mu_s)

    if bridge_mode == "fn_procrustes":
        fn_s = _read_tensor(student_map, "model.norm.weight", torch.float64)
        fn_t = _read_tensor(teacher_map, "model.norm.weight", torch.float64)
        if fn_s is not None and fn_t is not None:
            c_ts_bridge = c_ts * torch.outer(fn_t, fn_s)
        else:
            c_ts_bridge = c_ts
    else:
        c_ts_bridge = c_ts

    # Centered Stiefel Procrustes W in R^{d_T x d_S}, W^T W = I_{d_S}
    u_p, _, vh_p = torch.linalg.svd(c_ts_bridge, full_matrices=False)
    w_proc = (u_p @ vh_p).to(torch.float64)

    # Optimal scalar Procrustes R^2 (telemetry)
    denom_p = max(float((w_proc * (c_tt @ w_proc)).sum().item()), 1e-30)
    alpha_p = float((w_proc * c_ts).sum().item()) / denom_p
    tr_s = max(float(torch.trace(c_ss).item()), 1e-30)
    err_p = (
        tr_s
        - 2.0 * alpha_p * float((w_proc * c_ts).sum().item())
        + (alpha_p * alpha_p) * denom_p
    )
    r2_procrustes = 1.0 - err_p / tr_s

    # Exact CCA spectrum & student canonical basis
    et, vt = torch.linalg.eigh(c_tt)
    es, vs = torch.linalg.eigh(c_ss)
    et_reg = et.clamp(min=max(float(et.max().item()) * 1e-8, 1e-12))
    es_reg = es.clamp(min=max(float(es.max().item()) * 1e-8, 1e-12))
    inv_sqrt_t = (vt * et_reg.rsqrt().unsqueeze(0)) @ vt.T
    inv_sqrt_s = (vs * es_reg.rsqrt().unsqueeze(0)) @ vs.T
    k_mat = inv_sqrt_t @ c_ts @ inv_sqrt_s
    _, rho, vh_k = torch.linalg.svd(k_mat, full_matrices=False)
    rho = rho.clamp(0.0, 1.0)

    # Orthonormal student canonical basis ordered by descending canonical correlation rho
    b_cca = inv_sqrt_s @ vh_k.T
    q_s, _ = torch.linalg.qr(b_cca, mode="reduced")

    n_canon = int(rho.numel())
    k_eff = n_canon if (cca_top_k <= 0 or cca_top_k >= n_canon) else int(cca_top_k)
    k_eff = max(1, min(k_eff, d_s, d_t))

    u_k = q_s[:, :k_eff].to(torch.float32).contiguous()  # [d_S, k_eff]
    w_k = (w_proc @ q_s[:, :k_eff]).to(torch.float32).contiguous()  # [d_T, k_eff]
    rho_k = rho[:k_eff].to(torch.float32)
    g_weights = rho_k.clamp(0.0, 1.0).pow(cca_power)  # in [0, 1]

    del g_tt, g_ss, g_ts, c_tt, c_ss, c_ts, c_ts_bridge, u_p, vh_p
    del et, vt, es, vs, inv_sqrt_t, inv_sqrt_s, k_mat, vh_k, b_cca, q_s
    gc.collect()

    return {
        "U_k": u_k,
        "W_k": w_k,
        "g_weights": g_weights,
        "k_eff": k_eff,
        "metrics": {
            "d_teacher": d_t,
            "d_student": d_s,
            "vocab_size": v_size,
            "bridge_mode": bridge_mode,
            "procrustes_r2_T_to_S": round(r2_procrustes, 6),
            "cca_mean_all": round(float(rho.mean().item()), 6),
            "cca_top1": round(float(rho[0].item()), 6),
            "cca_top_k": k_eff,
            "cca_top_k_mean": round(float(rho_k.mean().item()), 6),
            "cca_top_k_min": round(float(rho_k[-1].item()), 6),
        },
    }


def _bures_wasserstein_map(
    c_src: Any,
    c_tgt: Any,
    reg_frac: float,
) -> Any:
    """Compute exact SPD Bures-Wasserstein Monge Optimal Transport map T: T (C_src+eps) T = C_tgt+eps."""
    import torch

    k = c_src.shape[0]
    c_s = 0.5 * (c_src + c_src.T).to(torch.float64)
    c_t = 0.5 * (c_tgt + c_tgt.T).to(torch.float64)

    mean_eig = max(float(torch.trace(c_s).item()) / float(max(k, 1)), 1e-12)
    eps = max(reg_frac, 1e-6) * mean_eig
    eye = torch.eye(k, dtype=torch.float64)

    a = c_s + eps * eye
    b = c_t + eps * eye

    ea, va = torch.linalg.eigh(a)
    ea = ea.clamp(min=eps * 0.1)
    a_sqrt = (va * ea.sqrt().unsqueeze(0)) @ va.T
    a_inv_sqrt = (va * ea.rsqrt().unsqueeze(0)) @ va.T

    mid = a_sqrt @ b @ a_sqrt
    mid = 0.5 * (mid + mid.T)
    em, vm = torch.linalg.eigh(mid)
    em = em.clamp(min=0.0)
    mid_sqrt = (vm * em.sqrt().unsqueeze(0)) @ vm.T

    t_mat = a_inv_sqrt @ mid_sqrt @ a_inv_sqrt
    t_mat = 0.5 * (t_mat + t_mat.T)
    return t_mat.to(torch.float32)


def _cca_blend_cov(
    c_s_k: Any,
    c_t_k: Any,
    g_weights: Any,
    alpha: float,
) -> Any:
    """Guaranteed-PSD CCA-confidence weighted covariance blend preserving trace(C_s_k)."""
    import torch

    tr_s = float(torch.trace(c_s_k).item())
    tr_t = float(torch.trace(c_t_k).item())
    if tr_s <= 1e-12 or tr_t <= 1e-12:
        return c_s_k

    c_t_scaled = c_t_k * (tr_s / tr_t)
    w_g = (alpha * g_weights).clamp(0.0, 1.0)
    s_keep = torch.sqrt((1.0 - w_g).clamp(min=0.0))
    s_take = torch.sqrt(w_g)

    c_blend = (
        (s_keep.unsqueeze(1) * c_s_k * s_keep.unsqueeze(0))
        + (s_take.unsqueeze(1) * c_t_scaled * s_take.unsqueeze(0))
    )
    c_blend = 0.5 * (c_blend + c_blend.T)
    tr_b = float(torch.trace(c_blend).item())
    if tr_b > 1e-12:
        c_blend = c_blend * (tr_s / tr_b)
    return c_blend


def _fast_sv_profile(w_fp32: Any) -> Any:
    """Fast exact descending singular values via eigvalsh of the smaller Gram matrix."""
    import torch

    m, n = w_fp32.shape
    gram = (w_fp32 @ w_fp32.T) if m <= n else (w_fp32.T @ w_fp32)
    gram = 0.5 * (gram + gram.T)
    evals = torch.linalg.eigvalsh(gram.to(torch.float64)).flip(0).clamp(min=0.0)
    return torch.sqrt(evals).to(torch.float32)


def _interp_sv_curve(s_src: Any, target_len: int) -> Any:
    """Resample descending RMS-normalized SV curve onto target_len quantiles."""
    import torch

    n = int(s_src.numel())
    rms = float(torch.sqrt((s_src.to(torch.float64).pow(2)).mean()).item())
    s_norm = (s_src / max(rms, 1e-12)).to(torch.float64)
    if n == target_len:
        return s_norm.to(torch.float32)

    qs = torch.linspace(0.0, float(max(n - 1, 0)), target_len, dtype=torch.float64)
    i0 = qs.floor().long().clamp(0, max(n - 1, 0))
    i1 = qs.ceil().long().clamp(0, max(n - 1, 0))
    frac = qs - i0.to(torch.float64)
    return ((1.0 - frac) * s_norm[i0] + frac * s_norm[i1]).to(torch.float32)


def _apply_quantile_match(
    w_fp32: Any,
    target_norm_sv: Any,
    alpha: float,
) -> tuple[Any, bool]:
    """Match full singular-value quantile curve while conserving singular vectors and ||W||_F."""
    import torch

    m, n = w_fp32.shape
    if max(m, n) > 2048:
        u, s, vh = compute_gram_svd(w_fp32, compute_uv=True)
    else:
        u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)

    if s.numel() < 4:
        del u, s, vh
        return w_fp32, False

    orig_frob = float(torch.linalg.vector_norm(s).item())
    if orig_frob <= 1e-12:
        del u, s, vh
        return w_fp32, False

    rms_s = orig_frob / math.sqrt(float(s.numel()))
    s_tgt = target_norm_sv.to(dtype=torch.float32) * rms_s

    # Protect near-null singular modes (< 2% of s_max) from noisy amplification
    s_max = float(s[0].item())
    active = s > (0.02 * s_max)
    ratio = (s_tgt / s.clamp(min=1e-12)).clamp(0.55, 1.75)
    mult = torch.where(active, ratio.pow(alpha), torch.ones_like(s))
    s_new = s * mult

    new_frob = float(torch.linalg.vector_norm(s_new).item())
    if new_frob <= 1e-12:
        del u, s, vh, s_tgt, active, ratio, mult, s_new
        return w_fp32, False

    s_new = s_new * (orig_frob / new_frob)
    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_tgt, active, ratio, mult, s_new
    return out, True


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


def _preserve_frob(w_curr: Any, orig_frob: float) -> Any:
    import torch

    curr_frob = float(torch.linalg.vector_norm(w_curr).item())
    if curr_frob > 1e-12 and orig_frob > 0.0:
        return w_curr * (orig_frob / curr_frob)
    return w_curr


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply cross-scale Rosetta Bridge weight-reading distillation."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    teacher_dir_str = str(p["teacher_dir"]).strip()
    target_layers_in = _as_int_set_or_none(p["target_layers"], "target_layers")
    cca_top_k = int(p["cca_top_k"])
    cca_power = _as_finite_float(p["cca_power"], "cca_power", min_val=0.0, max_val=8.0)
    bridge_mode = str(p["bridge_mode"]).strip().lower()
    if bridge_mode not in ("procrustes", "fn_procrustes"):
        raise ValueError(f"Unsupported bridge_mode: {bridge_mode!r}")

    cov_alpha_down = _as_finite_float(p["cov_alpha_down"], "cov_alpha_down", min_val=0.0, max_val=1.0)
    cov_alpha_o = _as_finite_float(p["cov_alpha_o"], "cov_alpha_o", min_val=0.0, max_val=1.0)
    read_cov_alpha = _as_finite_float(p["read_cov_alpha"], "read_cov_alpha", min_val=0.0, max_val=1.0)
    op_alpha_mlp = _as_finite_float(p["op_alpha_mlp"], "op_alpha_mlp", min_val=0.0, max_val=1.0)
    op_alpha_ov = _as_finite_float(p["op_alpha_ov"], "op_alpha_ov", min_val=0.0, max_val=1.0)
    align_gate = bool(p["align_gate"])
    quantile_alpha_o = _as_finite_float(p["quantile_alpha_o"], "quantile_alpha_o", min_val=0.0, max_val=1.0)
    quantile_alpha_mlp = _as_finite_float(p["quantile_alpha_mlp"], "quantile_alpha_mlp", min_val=0.0, max_val=1.0)
    transport_alpha_o = _as_finite_float(p["transport_alpha_o"], "transport_alpha_o", min_val=0.0, max_val=1.0)
    bw_reg = _as_finite_float(p["bw_reg"], "bw_reg", min_val=1e-4, max_val=1.0)
    op_ridge = _as_finite_float(p["op_ridge"], "op_ridge", min_val=1e-4, max_val=2.0)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    all_zero = (
        cov_alpha_down == 0.0
        and cov_alpha_o == 0.0
        and read_cov_alpha == 0.0
        and op_alpha_mlp == 0.0
        and op_alpha_ov == 0.0
        and quantile_alpha_o == 0.0
        and quantile_alpha_mlp == 0.0
        and transport_alpha_o == 0.0
    )
    is_identity = (not teacher_dir_str) or all_zero

    base_path = Path(base_dir)
    student_map: dict[str, Path] = {}
    teacher_map: dict[str, Path] = {}
    s_arch: dict[str, int] = {}
    t_arch: dict[str, int] = {}
    bridge: dict[str, Any] = {}
    target_layers: set[int] = set()
    teacher_cache: dict[int, dict[str, Any]] = {}
    teacher_o_transport: list[float] = []
    student_o_cov_cache: dict[int, Any] = {}

    need_bridge = (
        cov_alpha_down > 0.0
        or cov_alpha_o > 0.0
        or read_cov_alpha > 0.0
        or op_alpha_mlp > 0.0
        or op_alpha_ov > 0.0
    )

    if not is_identity:
        teacher_path = Path(teacher_dir_str)
        if not teacher_path.is_dir():
            raise FileNotFoundError(f"teacher_dir not found: {teacher_path}")

        student_map = _index_shards(base_path)
        teacher_map = _index_shards(teacher_path)
        s_arch = _load_arch_info(base_path, student_map)
        t_arch = _load_arch_info(teacher_path, teacher_map)

        num_s = s_arch["num_layers"]
        if target_layers_in is None:
            lo = int(0.33 * num_s)
            target_layers = set(range(lo, num_s))
        else:
            target_layers = {l for l in target_layers_in if 0 <= l < num_s}

        if need_bridge:
            bridge = _solve_rosetta_bridge(
                student_map=student_map,
                teacher_map=teacher_map,
                cca_top_k=cca_top_k,
                cca_power=cca_power,
                bridge_mode=bridge_mode,
            )

        # If transport curvature smoothing is active, compute teacher consecutive-layer C_o smoothness
        if transport_alpha_o > 0.0 and t_arch["num_layers"] >= 2:
            prev_c = None
            for lt in range(t_arch["num_layers"]):
                wo_t = _read_tensor(teacher_map, f"model.layers.{lt}.self_attn.o_proj.weight", torch.float32)
                c_t = _traceless(wo_t @ wo_t.T)
                del wo_t
                if prev_c is not None:
                    teacher_o_transport.append(_cos_frob(c_t, prev_c))
                prev_c = c_t
            del prev_c
            gc.collect()

    def _get_teacher_layer(lt: int) -> dict[str, Any]:
        """Lazy LRU(3) extraction of compact teacher layer summaries (low RAM)."""
        if lt in teacher_cache:
            return teacher_cache[lt]
        if len(teacher_cache) >= 3:
            oldest = next(iter(teacher_cache))
            del teacher_cache[oldest]
            gc.collect()

        prefix = f"model.layers.{lt}"
        entry: dict[str, Any] = {}
        w_k = bridge.get("W_k") if need_bridge else None

        if cov_alpha_down > 0.0 or op_alpha_mlp > 0.0 or quantile_alpha_mlp > 0.0:
            wd = _read_tensor(teacher_map, f"{prefix}.mlp.down_proj.weight", torch.float32)
            if w_k is not None and (cov_alpha_down > 0.0 or op_alpha_mlp > 0.0):
                wd_k = w_k.T @ wd  # [k, ff_T]
                if cov_alpha_down > 0.0:
                    entry["C_down_k"] = wd_k @ wd_k.T
                if op_alpha_mlp > 0.0:
                    wu = _read_tensor(teacher_map, f"{prefix}.mlp.up_proj.weight", torch.float32)
                    entry["M_du_k"] = wd_k @ (wu @ w_k)
                    del wu
                del wd_k
            if quantile_alpha_mlp > 0.0:
                entry["sv_down"] = _fast_sv_profile(wd)
            del wd

        if read_cov_alpha > 0.0 or quantile_alpha_mlp > 0.0:
            for nm in ("up", "gate"):
                w_r = _read_tensor(teacher_map, f"{prefix}.mlp.{nm}_proj.weight", torch.float32)
                if w_k is not None and read_cov_alpha > 0.0:
                    wr_k = w_r @ w_k  # [ff_T, k]
                    entry[f"C_{nm}_k"] = wr_k.T @ wr_k
                    del wr_k
                if quantile_alpha_mlp > 0.0:
                    entry[f"sv_{nm}"] = _fast_sv_profile(w_r)
                del w_r

        if cov_alpha_o > 0.0 or op_alpha_ov > 0.0 or quantile_alpha_o > 0.0:
            wo = _read_tensor(teacher_map, f"{prefix}.self_attn.o_proj.weight", torch.float32)
            if w_k is not None and (cov_alpha_o > 0.0 or op_alpha_ov > 0.0):
                wo_k = w_k.T @ wo  # [k, d_T]
                if cov_alpha_o > 0.0:
                    entry["C_o_k"] = wo_k @ wo_k.T
                if op_alpha_ov > 0.0:
                    wv = _read_tensor(teacher_map, f"{prefix}.self_attn.v_proj.weight", torch.float32)
                    wv_rep = _expand_kv_weight(wv, t_arch["num_q_heads"], t_arch["num_kv_heads"])
                    entry["M_ov_k"] = wo_k @ (wv_rep @ w_k)
                    del wv, wv_rep
                del wo_k
            if quantile_alpha_o > 0.0:
                entry["sv_o"] = _fast_sv_profile(wo)
            del wo

        teacher_cache[lt] = entry
        return entry

    def _interp_teacher_field(layer_s: int, field: str) -> Any:
        num_s = s_arch["num_layers"]
        num_t = t_arch["num_layers"]
        l_prime = (
            float(layer_s) * float(max(num_t - 1, 0)) / float(max(num_s - 1, 1))
            if num_s > 1
            else 0.0
        )
        i0 = int(math.floor(l_prime))
        i1 = min(num_t - 1, i0 + 1)
        frac = l_prime - float(i0)
        e0 = _get_teacher_layer(i0)[field]
        if i1 == i0 or frac <= 1e-8:
            return e0
        e1 = _get_teacher_layer(i1)[field]
        return (1.0 - frac) * e0 + frac * e1

    def _get_student_o_cov(layer_s: int) -> Any:
        if layer_s in student_o_cov_cache:
            return student_o_cov_cache[layer_s]
        if len(student_o_cov_cache) >= 4:
            oldest = next(iter(student_o_cov_cache))
            del student_o_cov_cache[oldest]
        wo = _read_tensor(student_map, f"model.layers.{layer_s}.self_attn.o_proj.weight", torch.float32)
        c_o = wo @ wo.T
        del wo
        student_o_cov_cache[layer_s] = c_o
        return c_o

    def _interp_teacher_o_transport(layer_s: int) -> float:
        if not teacher_o_transport:
            return 0.0
        num_s = s_arch["num_layers"]
        n_tr = len(teacher_o_transport)
        pos = float(layer_s) * float(max(n_tr - 1, 0)) / float(max(num_s - 1, 1))
        i0 = max(0, min(n_tr - 1, int(math.floor(pos))))
        i1 = max(0, min(n_tr - 1, i0 + 1))
        frac = pos - float(i0)
        return (1.0 - frac) * teacher_o_transport[i0] + frac * teacher_o_transport[i1]

    stats: dict[str, int] = {
        "cov_down_distilled": 0,
        "cov_o_distilled": 0,
        "read_cov_distilled": 0,
        "op_mlp_distilled": 0,
        "op_ov_distilled": 0,
        "quantile_matched": 0,
        "transport_smoothed": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []
    op_align_mlp: list[float] = []
    op_align_ov: list[float] = []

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
        if layer_idx not in target_layers:
            stats["skipped"] += 1
            return tensor

        rest = m.group(2)
        if rest not in (
            "mlp.down_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.up_proj.weight",
            "mlp.gate_proj.weight",
        ):
            stats["skipped"] += 1
            return tensor

        do_q = (
            (rest == "self_attn.o_proj.weight" and quantile_alpha_o > 0.0)
            or (rest in ("mlp.down_proj.weight", "mlp.up_proj.weight", "mlp.gate_proj.weight") and quantile_alpha_mlp > 0.0)
        )
        do_cov_down = rest == "mlp.down_proj.weight" and cov_alpha_down > 0.0
        do_cov_o = rest == "self_attn.o_proj.weight" and cov_alpha_o > 0.0
        do_read_cov = rest in ("mlp.up_proj.weight", "mlp.gate_proj.weight") and read_cov_alpha > 0.0
        do_op_mlp = rest == "mlp.down_proj.weight" and op_alpha_mlp > 0.0
        do_op_ov = rest == "self_attn.o_proj.weight" and op_alpha_ov > 0.0
        do_transport_o = (
            rest == "self_attn.o_proj.weight"
            and transport_alpha_o > 0.0
            and 0 < layer_idx < (s_arch["num_layers"] - 1)
        )

        if not (do_q or do_cov_down or do_cov_o or do_read_cov or do_op_mlp or do_op_ov or do_transport_o):
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        orig_frob = float(torch.linalg.vector_norm(w_orig).item())
        w_curr = w_orig.clone()
        modified = False

        # Mechanism 3: Full-spectrum depth-interpolated SV quantile matching
        if do_q:
            sv_key = {
                "self_attn.o_proj.weight": "sv_o",
                "mlp.down_proj.weight": "sv_down",
                "mlp.up_proj.weight": "sv_up",
                "mlp.gate_proj.weight": "sv_gate",
            }[rest]
            q_alpha = quantile_alpha_o if rest == "self_attn.o_proj.weight" else quantile_alpha_mlp
            n_sv_s = min(w_curr.shape[0], w_curr.shape[1])
            # Interpolate normalized quantile curves of neighboring teacher layers
            num_s = s_arch["num_layers"]
            num_t = t_arch["num_layers"]
            l_prime = (
                float(layer_idx) * float(max(num_t - 1, 0)) / float(max(num_s - 1, 1))
                if num_s > 1
                else 0.0
            )
            i0 = int(math.floor(l_prime))
            i1 = min(num_t - 1, i0 + 1)
            frac = l_prime - float(i0)
            q0 = _interp_sv_curve(_get_teacher_layer(i0)[sv_key], n_sv_s)
            if i1 == i0 or frac <= 1e-8:
                q_tgt = q0
            else:
                q1 = _interp_sv_curve(_get_teacher_layer(i1)[sv_key], n_sv_s)
                q_tgt = (1.0 - frac) * q0 + frac * q1
            w_curr, q_ok = _apply_quantile_match(w_curr, q_tgt, alpha=q_alpha)
            if q_ok:
                stats["quantile_matched"] += 1
                modified = True

        # Mechanism 4 (for o_proj): Cross-layer Bures-Wasserstein transport curvature smoothing
        if do_transport_o:
            c_prev = _get_student_o_cov(layer_idx - 1)
            c_curr = w_curr @ w_curr.T
            c_next = _get_student_o_cov(layer_idx + 1)
            c_s_cont = 0.5 * (
                _cos_frob(_traceless(c_curr), _traceless(c_prev))
                + _cos_frob(_traceless(c_curr), _traceless(c_next))
            )
            c_t_cont = _interp_teacher_o_transport(layer_idx)
            if c_t_cont > c_s_cont + 1e-4:
                gap_ratio = min(1.0, (c_t_cont - c_s_cont) / max(c_t_cont, 0.1))
                eff_beta = transport_alpha_o * gap_ratio
                tr_c = float(torch.trace(c_curr).item())
                c_nbr = 0.5 * (
                    c_prev * (tr_c / max(float(torch.trace(c_prev).item()), 1e-12))
                    + c_next * (tr_c / max(float(torch.trace(c_next).item()), 1e-12))
                )
                c_tgt = (1.0 - eff_beta) * c_curr + eff_beta * c_nbr
                t_sm = _bures_wasserstein_map(c_curr, c_tgt, reg_frac=bw_reg)
                w_curr = _preserve_frob(t_sm @ w_curr, orig_frob)
                del c_nbr, c_tgt, t_sm
                stats["transport_smoothed"] += 1
                modified = True
            del c_curr

        # Mechanism 1: CCA-Gated Bures-Wasserstein Rosetta Covariance Transport
        if do_cov_down or do_cov_o:
            u_k = bridge["U_k"]  # [d_S, k]
            g_w = bridge["g_weights"]  # [k]
            field = "C_down_k" if do_cov_down else "C_o_k"
            alpha = cov_alpha_down if do_cov_down else cov_alpha_o

            w_sub = u_k.T @ w_curr  # [k, m]
            c_s_k = w_sub @ w_sub.T  # [k, k]
            c_t_k = _interp_teacher_field(layer_idx, field)
            c_tgt_k = _cca_blend_cov(c_s_k, c_t_k, g_w, alpha=alpha)
            t_k = _bures_wasserstein_map(c_s_k, c_tgt_k, reg_frac=bw_reg)
            eye_k = torch.eye(t_k.shape[0], dtype=torch.float32)
            w_curr = w_curr + u_k @ ((t_k - eye_k) @ w_sub)
            w_curr = _preserve_frob(w_curr, orig_frob)
            del w_sub, c_s_k, c_tgt_k, t_k, eye_k
            if do_cov_down:
                stats["cov_down_distilled"] += 1
            else:
                stats["cov_o_distilled"] += 1
            modified = True

        if do_read_cov:
            u_k = bridge["U_k"]
            g_w = bridge["g_weights"]
            field = "C_up_k" if rest == "mlp.up_proj.weight" else "C_gate_k"

            w_sub = w_curr @ u_k  # [ff_S, k]
            c_s_k = w_sub.T @ w_sub  # [k, k]
            c_t_k = _interp_teacher_field(layer_idx, field)
            c_tgt_k = _cca_blend_cov(c_s_k, c_t_k, g_w, alpha=read_cov_alpha)
            t_k = _bures_wasserstein_map(c_s_k, c_tgt_k, reg_frac=bw_reg)
            eye_k = torch.eye(t_k.shape[0], dtype=torch.float32)
            w_curr = w_curr + (w_sub @ (t_k - eye_k)) @ u_k.T
            w_curr = _preserve_frob(w_curr, orig_frob)
            del w_sub, c_s_k, c_tgt_k, t_k, eye_k
            stats["read_cov_distilled"] += 1
            modified = True

        # Mechanism 2: CCA-Gated Closed-Form Residual-Operator Distillation
        if do_op_mlp:
            u_k = bridge["U_k"]
            g_w = bridge["g_weights"]
            wu_s = _read_tensor(student_map, f"model.layers.{layer_idx}.mlp.up_proj.weight", torch.float32)
            if wu_s is not None:
                u_in = wu_s @ u_k  # [ff_S, k]
                m_s_k = (u_k.T @ w_curr) @ u_in  # [k, k]
                m_t_k = _interp_teacher_field(layer_idx, "M_du_k")

                # Distill anisotropic (traceless) directional MLP operator
                ms_tl = _traceless(m_s_k)
                mt_tl = _traceless(m_t_k)
                cos_val = _cos_frob(ms_tl, mt_tl)
                op_align_mlp.append(cos_val)

                eff_alpha = op_alpha_mlp * max(0.0, cos_val) if align_gate else op_alpha_mlp
                if eff_alpha > 1e-6:
                    n_ms = float(torch.linalg.vector_norm(ms_tl).item())
                    n_mt = float(torch.linalg.vector_norm(mt_tl).item())
                    if n_ms > 1e-12 and n_mt > 1e-12:
                        mt_scaled = mt_tl * (n_ms / n_mt)
                        s_g = torch.sqrt(g_w)
                        delta_m = eff_alpha * (s_g.unsqueeze(1) * (mt_scaled - ms_tl) * s_g.unsqueeze(0))
                        gram_in = u_in.T @ u_in  # [k, k]
                        lam = op_ridge * max(float(torch.trace(gram_in).item()) / float(gram_in.shape[0]), 1e-12)
                        sol = torch.linalg.solve(
                            gram_in.to(torch.float64) + lam * torch.eye(gram_in.shape[0], dtype=torch.float64),
                            delta_m.T.to(torch.float64),
                        ).T.to(torch.float32)
                        delta_w = u_k @ (sol @ u_in.T)
                        w_curr = _preserve_frob(w_curr + delta_w, orig_frob)
                        del mt_scaled, s_g, delta_m, gram_in, sol, delta_w
                        stats["op_mlp_distilled"] += 1
                        modified = True
                del wu_s, u_in, m_s_k, ms_tl, mt_tl

        if do_op_ov:
            u_k = bridge["U_k"]
            g_w = bridge["g_weights"]
            wv_s = _read_tensor(student_map, f"model.layers.{layer_idx}.self_attn.v_proj.weight", torch.float32)
            if wv_s is not None:
                wv_rep_s = _expand_kv_weight(wv_s, s_arch["num_q_heads"], s_arch["num_kv_heads"])
                v_in = wv_rep_s @ u_k  # [d_S, k]
                m_s_k = (u_k.T @ w_curr) @ v_in  # [k, k]
                m_t_k = _interp_teacher_field(layer_idx, "M_ov_k")

                cos_val = _cos_frob(m_s_k, m_t_k)
                op_align_ov.append(cos_val)

                eff_alpha = op_alpha_ov * max(0.0, cos_val) if align_gate else op_alpha_ov
                if eff_alpha > 1e-6:
                    n_ms = float(torch.linalg.vector_norm(m_s_k).item())
                    n_mt = float(torch.linalg.vector_norm(m_t_k).item())
                    if n_ms > 1e-12 and n_mt > 1e-12:
                        mt_scaled = m_t_k * (n_ms / n_mt)
                        s_g = torch.sqrt(g_w)
                        delta_m = eff_alpha * (s_g.unsqueeze(1) * (mt_scaled - m_s_k) * s_g.unsqueeze(0))
                        gram_in = v_in.T @ v_in  # [k, k]
                        lam = op_ridge * max(float(torch.trace(gram_in).item()) / float(gram_in.shape[0]), 1e-12)
                        sol = torch.linalg.solve(
                            gram_in.to(torch.float64) + lam * torch.eye(gram_in.shape[0], dtype=torch.float64),
                            delta_m.T.to(torch.float64),
                        ).T.to(torch.float32)
                        delta_w = u_k @ (sol @ v_in.T)
                        w_curr = _preserve_frob(w_curr + delta_w, orig_frob)
                        del mt_scaled, s_g, delta_m, gram_in, sol, delta_w
                        stats["op_ov_distilled"] += 1
                        modified = True
                del wv_s, wv_rep_s, v_in, m_s_k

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

    teacher_cache.clear()
    student_o_cov_cache.clear()
    gc.collect()

    summary["transform"] = "rosetta_scale_distill"
    summary["params"] = {
        "teacher_dir": teacher_dir_str,
        "target_layers": sorted(target_layers) if target_layers else None,
        "cca_top_k": cca_top_k,
        "cca_power": cca_power,
        "bridge_mode": bridge_mode,
        "cov_alpha_down": cov_alpha_down,
        "cov_alpha_o": cov_alpha_o,
        "read_cov_alpha": read_cov_alpha,
        "op_alpha_mlp": op_alpha_mlp,
        "op_alpha_ov": op_alpha_ov,
        "align_gate": align_gate,
        "quantile_alpha_o": quantile_alpha_o,
        "quantile_alpha_mlp": quantile_alpha_mlp,
        "transport_alpha_o": transport_alpha_o,
        "bw_reg": bw_reg,
        "op_ridge": op_ridge,
        "max_rel_norm": max_rel_norm,
    }
    summary["rosetta_bridge"] = bridge.get("metrics", {})
    summary["distill_stats"] = stats
    summary["op_alignment_cos"] = {
        "mlp_mean": round(sum(op_align_mlp) / len(op_align_mlp), 5) if op_align_mlp else None,
        "ov_mean": round(sum(op_align_ov) / len(op_align_ov), 5) if op_align_ov else None,
    }
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
