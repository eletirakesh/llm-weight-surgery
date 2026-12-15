"""Analyze the Shared-Vocabulary Rosetta Bridge between Qwen2.5-1.5B and Qwen2.5-0.5B.

Strictly CPU-only, pure weight inspection (zero forward passes, zero SGD, zero data).
Reads `models/base` (0.5B, 24L, d=896) and `models/base_1.5b` (1.5B, 28L, d=1536),
solves exact closed-form Ridge, Procrustes, CCA, and RMSNorm-weighted Rosetta Bridges
from the shared 151,936-token `embed_tokens.weight` rows, and measures:

1. Reconstruction R^2 (in-sample & 20% held-out vocab rows) and full CCA spectrum.
2. Layer-by-layer residual-operator alignment between 0.5B layer l (0..23) and
   depth-interpolated 1.5B layer l' = l * 27 / 23 (plus full 24x28 depth map):
   - MLP bilinear Jacobians: W_down @ W_up, W_down @ W_gate (raw & LN-folded)
   - Attention OV circuits: W_o @ W_v_rep (raw & LN-folded)
   - Output & input covariance spectra: W_o W_o^T, W_down W_down^T, W_up^T W_up, W_gate^T W_gate
     (both raw cosine and traceless/anisotropic cosine, plus random-orthogonal baseline)
   - Symmetric/skew (Hodge) decomposition alignment of M_du and M_OV
3. Full singular-value quantile curves (64 quantiles), stable rank, top-k energy,
   and spectral slopes across all layers of 0.5B vs depth-interpolated 1.5B.
4. Cross-layer transport curvature (consecutive-layer subspace overlap, operator
   continuity, Frobenius gain curves, RMSNorm profiles, SwiGLU gate-up coherence).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import configure_cpu_env, get_ram_stats
from transforms._streaming import list_weight_files


def _index_shards(model_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    key_map: dict[str, Path] = {}
    for shard in list_weight_files(model_dir):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard
    return key_map


def _load_tensor(key_map: dict[str, Path], key: str, dtype: Any = None) -> Any:
    import torch
    from safetensors import safe_open

    shard = key_map[key]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    return t


def _load_config(model_dir: Path) -> dict[str, Any]:
    return json.loads((model_dir / "config.json").read_text(encoding="utf-8"))


def _cos_frob(a: Any, b: Any) -> float:
    import torch

    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float((a * b).sum().item() / (na * nb))


def _traceless(m: Any) -> Any:
    import torch

    d = m.shape[0]
    tr = float(torch.trace(m).item())
    return m - (tr / float(d)) * torch.eye(d, dtype=m.dtype, device=m.device)


def _hodge_ratio(m: Any) -> float:
    import torch

    sym = 0.5 * (m + m.T)
    skew = 0.5 * (m - m.T)
    ns = float(torch.linalg.vector_norm(sym).item())
    nk = float(torch.linalg.vector_norm(skew).item())
    return nk / (ns + 1e-12)


def _sv_metrics(s: Any, n_quantiles: int = 33) -> dict[str, Any]:
    import torch

    s_pos = s.clamp(min=0.0).to(torch.float64)
    n = int(s_pos.numel())
    frob2 = float((s_pos * s_pos).sum().item())
    frob = math.sqrt(max(frob2, 0.0))
    smax = float(s_pos[0].item()) if n > 0 else 0.0
    stable_rank = (frob2 / (smax * smax)) if smax > 1e-12 else 0.0

    p = (s_pos * s_pos) / max(frob2, 1e-30)
    p_nz = p[p > 1e-30]
    erank = math.exp(float(-(p_nz * torch.log(p_nz)).sum().item())) if p_nz.numel() > 0 else 0.0

    top1_e = float(p[0].item()) if n >= 1 else 0.0
    top10_e = float(p[: min(10, n)].sum().item()) if n >= 1 else 0.0
    top64_e = float(p[: min(64, n)].sum().item()) if n >= 1 else 0.0

    # Power-law slope in [5%, 85%]
    lo = max(1, int(0.05 * n))
    hi = int(0.85 * n)
    sv_alpha = 0.0
    if hi - lo >= 2:
        k = torch.arange(lo, hi, dtype=torch.float64) + 1.0
        x = torch.log(k)
        y = torch.log(s_pos[lo:hi].clamp(min=1e-12))
        xm = x.mean()
        ym = y.mean()
        denom = float(((x - xm) ** 2).sum().item())
        if denom > 1e-12:
            sv_alpha = float((((x - xm) * (y - ym)).sum() / denom).item())

    # Normalized quantile curve s_norm(q) where s_norm = s / (frob / sqrt(n))
    # so mean(s_norm^2) == 1 across different matrix widths!
    rms_sv = frob / math.sqrt(max(n, 1))
    s_norm = (s_pos / max(rms_sv, 1e-12)).cpu()
    qs = torch.linspace(0.0, 1.0, n_quantiles, dtype=torch.float64)
    idx_f = qs * float(max(n - 1, 0))
    idx0 = idx_f.floor().long().clamp(0, max(n - 1, 0))
    idx1 = idx_f.ceil().long().clamp(0, max(n - 1, 0))
    frac = idx_f - idx0.to(torch.float64)
    q_vals = ((1.0 - frac) * s_norm[idx0] + frac * s_norm[idx1]).tolist()

    return {
        "n_sv": n,
        "frob": round(frob, 6),
        "smax": round(smax, 6),
        "rms_sv": round(rms_sv, 6),
        "stable_rank": round(stable_rank, 4),
        "erank": round(erank, 4),
        "erank_frac": round(erank / max(n, 1), 6),
        "top1_energy": round(top1_e, 6),
        "top10_energy": round(top10_e, 6),
        "top64_energy": round(top64_e, 6),
        "sv_alpha": round(sv_alpha, 6),
        "q_curve_rms_norm": [round(float(v), 5) for v in q_vals],
    }


def _eigh_gram_sv_and_topu(gram_fp32: Any, top_k: int = 32) -> tuple[Any, Any]:
    """Return (singular_values_desc, top_k_eigenvectors) from PSD Gram matrix W W^T or W^T W."""
    import torch

    g = 0.5 * (gram_fp32 + gram_fp32.T)
    evals, evecs = torch.linalg.eigh(g.to(torch.float64))
    evals = evals.flip(0)
    evecs = evecs.flip(1)
    s = torch.sqrt(evals.clamp(min=0.0)).to(torch.float32)
    top_u = evecs[:, : min(top_k, evecs.shape[1])].to(torch.float32).contiguous()
    return s, top_u


def _expand_kv_weight(w_v: Any, num_q_heads: int, num_kv_heads: int) -> Any:
    """Repeat KV head blocks to match Q head count: [kv*hd, d] -> [q*hd, d]."""
    import torch

    d_in = w_v.shape[1]
    head_dim = w_v.shape[0] // num_kv_heads
    groups = num_q_heads // num_kv_heads
    v_blocks = w_v.view(num_kv_heads, head_dim, d_in)
    v_rep = v_blocks.unsqueeze(1).expand(num_kv_heads, groups, head_dim, d_in)
    return v_rep.reshape(num_q_heads * head_dim, d_in).contiguous()


def _solve_bridges(
    base_map: dict[str, Path],
    teacher_map: dict[str, Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact closed-form Rosetta Bridges from shared embed_tokens.weight."""
    import torch

    e_s = _load_tensor(base_map, "model.embed_tokens.weight")
    e_t = _load_tensor(teacher_map, "model.embed_tokens.weight")
    fn_s = _load_tensor(base_map, "model.norm.weight", dtype=torch.float64)
    fn_t = _load_tensor(teacher_map, "model.norm.weight", dtype=torch.float64)

    assert e_s.shape[0] == e_t.shape[0], f"Vocab mismatch: {e_s.shape} vs {e_t.shape}"
    v_size, d_s = e_s.shape
    d_t = e_t.shape[1]

    # Single-pass chunked float64 Gram accumulation (train 80% / test 20% deterministic split)
    g_tt = torch.zeros((d_t, d_t), dtype=torch.float64)
    g_ss = torch.zeros((d_s, d_s), dtype=torch.float64)
    g_ts = torch.zeros((d_t, d_s), dtype=torch.float64)
    sum_t = torch.zeros((d_t,), dtype=torch.float64)
    sum_s = torch.zeros((d_s,), dtype=torch.float64)

    g_tt_tr = torch.zeros((d_t, d_t), dtype=torch.float64)
    g_ss_tr = torch.zeros((d_s, d_s), dtype=torch.float64)
    g_ts_tr = torch.zeros((d_t, d_s), dtype=torch.float64)
    sum_t_tr = torch.zeros((d_t,), dtype=torch.float64)
    sum_s_tr = torch.zeros((d_s,), dtype=torch.float64)
    n_tr = 0

    g_tt_te = torch.zeros((d_t, d_t), dtype=torch.float64)
    g_ss_te = torch.zeros((d_s, d_s), dtype=torch.float64)
    g_ts_te = torch.zeros((d_t, d_s), dtype=torch.float64)
    sum_t_te = torch.zeros((d_t,), dtype=torch.float64)
    sum_s_te = torch.zeros((d_s,), dtype=torch.float64)
    n_te = 0

    norms_s_all = torch.empty((v_size,), dtype=torch.float32)
    norms_t_all = torch.empty((v_size,), dtype=torch.float32)

    chunk = 16384
    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        cs = e_s[start:end].to(torch.float64)
        ct = e_t[start:end].to(torch.float64)

        norms_s_all[start:end] = torch.linalg.vector_norm(cs, dim=1).to(torch.float32)
        norms_t_all[start:end] = torch.linalg.vector_norm(ct, dim=1).to(torch.float32)

        g_tt += ct.T @ ct
        g_ss += cs.T @ cs
        g_ts += ct.T @ cs
        sum_t += ct.sum(dim=0)
        sum_s += cs.sum(dim=0)

        idx = torch.arange(start, end)
        te_mask = (idx % 5) == 0
        tr_mask = ~te_mask

        ct_tr = ct[tr_mask]
        cs_tr = cs[tr_mask]
        g_tt_tr += ct_tr.T @ ct_tr
        g_ss_tr += cs_tr.T @ cs_tr
        g_ts_tr += ct_tr.T @ cs_tr
        sum_t_tr += ct_tr.sum(dim=0)
        sum_s_tr += cs_tr.sum(dim=0)
        n_tr += int(ct_tr.shape[0])

        ct_te = ct[te_mask]
        cs_te = cs[te_mask]
        g_tt_te += ct_te.T @ ct_te
        g_ss_te += cs_te.T @ cs_te
        g_ts_te += ct_te.T @ cs_te
        sum_t_te += ct_te.sum(dim=0)
        sum_s_te += cs_te.sum(dim=0)
        n_te += int(ct_te.shape[0])

    del e_s, e_t
    gc.collect()

    # Row-norm correlation between 1.5B and 0.5B across all 151,936 vocab tokens
    ns_m = norms_s_all.to(torch.float64)
    nt_m = norms_t_all.to(torch.float64)
    row_norm_corr = float(
        ((ns_m - ns_m.mean()) * (nt_m - nt_m.mean())).sum().item()
        / (
            float(torch.linalg.vector_norm(ns_m - ns_m.mean()).item())
            * float(torch.linalg.vector_norm(nt_m - nt_m.mean()).item())
            + 1e-12
        )
    )

    # Centered covariance matrices (unnormalized sum of outer products)
    mu_t = sum_t / float(v_size)
    mu_s = sum_s / float(v_size)
    c_tt = g_tt - float(v_size) * torch.outer(mu_t, mu_t)
    c_ss = g_ss - float(v_size) * torch.outer(mu_s, mu_s)
    c_ts = g_ts - float(v_size) * torch.outer(mu_t, mu_s)

    mu_t_tr = sum_t_tr / float(n_tr)
    mu_s_tr = sum_s_tr / float(n_tr)
    c_tt_tr = g_tt_tr - float(n_tr) * torch.outer(mu_t_tr, mu_t_tr)
    c_ss_tr = g_ss_tr - float(n_tr) * torch.outer(mu_s_tr, mu_s_tr)
    c_ts_tr = g_ts_tr - float(n_tr) * torch.outer(mu_t_tr, mu_s_tr)

    # Evaluate test using train mean (strictly leakage-free centered eval)
    c_tt_te = (
        g_tt_te
        - torch.outer(sum_t_te, mu_t_tr)
        - torch.outer(mu_t_tr, sum_t_te)
        + float(n_te) * torch.outer(mu_t_tr, mu_t_tr)
    )
    c_ss_te = (
        g_ss_te
        - torch.outer(sum_s_te, mu_s_tr)
        - torch.outer(mu_s_tr, sum_s_te)
        + float(n_te) * torch.outer(mu_s_tr, mu_s_tr)
    )
    c_ts_te = (
        g_ts_te
        - torch.outer(sum_t_te, mu_s_tr)
        - torch.outer(mu_t_tr, sum_s_te)
        + float(n_te) * torch.outer(mu_t_tr, mu_s_tr)
    )

    def _r2_from_grams(p_mat: Any, g_xx: Any, g_yy: Any, g_xy: Any) -> float:
        tr_y = float(torch.trace(g_yy).item())
        err = (
            tr_y
            - 2.0 * float((p_mat * g_xy).sum().item())
            + float((p_mat * (g_xx @ p_mat)).sum().item())
        )
        return 1.0 - err / max(tr_y, 1e-30)

    def _solve_ridge_suite(
        m_tt: Any,
        m_ss: Any,
        m_ts: Any,
        m_tt_tr: Any,
        m_ss_tr: Any,
        m_ts_tr: Any,
        m_tt_te: Any,
        m_ss_te: Any,
        m_ts_te: Any,
    ) -> dict[str, Any]:
        eye_t = torch.eye(d_t, dtype=torch.float64)
        eye_s = torch.eye(d_s, dtype=torch.float64)
        results = {}
        # Scale ridge penalty relative to average diagonal of Gram matrix
        diag_t = float(torch.trace(m_tt_tr).item()) / float(d_t)
        diag_s = float(torch.trace(m_ss_tr).item()) / float(d_s)
        for rel_lam in (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.5):
            lam_t = rel_lam * diag_t + 1e-10
            lam_s = rel_lam * diag_s + 1e-10
            p_tr = torch.linalg.solve(m_tt_tr + lam_t * eye_t, m_ts_tr)
            q_tr = torch.linalg.solve(m_ss_tr + lam_s * eye_s, m_ts_tr.T)
            results[f"rel_lam={rel_lam}"] = {
                "r2_T_to_S_train": round(_r2_from_grams(p_tr, m_tt_tr, m_ss_tr, m_ts_tr), 6),
                "r2_T_to_S_test20": round(_r2_from_grams(p_tr, m_tt_te, m_ss_te, m_ts_te), 6),
                "r2_S_to_T_train": round(_r2_from_grams(q_tr, m_ss_tr, m_tt_tr, m_ts_tr.T), 6),
                "r2_S_to_T_test20": round(_r2_from_grams(q_tr, m_ss_te, m_tt_te, m_ts_te.T), 6),
            }
        # Full-vocab optimal weak-ridge P and Q (rel_lam=1e-3)
        lam_t_full = 1e-3 * (float(torch.trace(m_tt).item()) / float(d_t)) + 1e-10
        lam_s_full = 1e-3 * (float(torch.trace(m_ss).item()) / float(d_s)) + 1e-10
        p_full = torch.linalg.solve(m_tt + lam_t_full * eye_t, m_ts)
        q_full = torch.linalg.solve(m_ss + lam_s_full * eye_s, m_ts.T)
        r2_p_full = _r2_from_grams(p_full, m_tt, m_ss, m_ts)
        r2_q_full = _r2_from_grams(q_full, m_ss, m_tt, m_ts.T)
        return {
            "sweep": results,
            "full_r2_T_to_S": round(r2_p_full, 6),
            "full_r2_S_to_T": round(r2_q_full, 6),
            "P_full": p_full,
            "Q_full": q_full,
        }

    ridge_uncentered = _solve_ridge_suite(
        g_tt, g_ss, g_ts, g_tt_tr, g_ss_tr, g_ts_tr, g_tt_te, g_ss_te, g_ts_te
    )
    ridge_centered = _solve_ridge_suite(
        c_tt, c_ss, c_ts, c_tt_tr, c_ss_tr, c_ts_tr, c_tt_te, c_ss_te, c_ts_te
    )

    # Exact CCA on centered and uncentered Gram matrices
    def _compute_cca(m_tt: Any, m_ss: Any, m_ts: Any) -> tuple[dict[str, Any], Any, Any, Any]:
        et, vt = torch.linalg.eigh(0.5 * (m_tt + m_tt.T))
        es, vs = torch.linalg.eigh(0.5 * (m_ss + m_ss.T))
        et_reg = et.clamp(min=float(et.max().item()) * 1e-8)
        es_reg = es.clamp(min=float(es.max().item()) * 1e-8)
        inv_sqrt_t = (vt * (et_reg.rsqrt()).unsqueeze(0)) @ vt.T
        inv_sqrt_s = (vs * (es_reg.rsqrt()).unsqueeze(0)) @ vs.T
        k_mat = inv_sqrt_t @ m_ts @ inv_sqrt_s
        u_k, rho, vh_k = torch.linalg.svd(k_mat, full_matrices=False)
        rho = rho.clamp(0.0, 1.0)
        # Canonical directions: A_t = G_tt^{-1/2} U_k, B_s = G_ss^{-1/2} V_k
        a_t = inv_sqrt_t @ u_k
        b_s = inv_sqrt_s @ vh_k.T
        # Whitened Procrustes / CCA polar factor: W_cca = polar(G_tt^{-1/2} G_ts G_ss^{-1/2})?
        # Also compute exact Stiefel Procrustes from raw cross-covariance:
        rho_list = rho.tolist()
        summary = {
            "mean": round(float(rho.mean().item()), 6),
            "median": round(float(rho.median().item()), 6),
            "top1": round(rho_list[0], 6),
            "top10_mean": round(sum(rho_list[:10]) / 10.0, 6),
            "top64_mean": round(sum(rho_list[:64]) / 64.0, 6),
            "top128_mean": round(sum(rho_list[:128]) / 128.0, 6),
            "top256_mean": round(sum(rho_list[:256]) / 256.0, 6),
            "top512_mean": round(sum(rho_list[:512]) / 512.0, 6),
            "bottom128_mean": round(sum(rho_list[-128:]) / 128.0, 6),
            "min": round(rho_list[-1], 6),
            "count_gt_0p5": int((rho > 0.5).sum().item()),
            "count_gt_0p3": int((rho > 0.3).sum().item()),
            "count_gt_0p7": int((rho > 0.7).sum().item()),
            "mean_rho_sq": round(float((rho * rho).mean().item()), 6),
            "quantiles_17": [
                round(rho_list[min(len(rho_list) - 1, int(round(q * (len(rho_list) - 1))))], 5)
                for q in [i / 16.0 for i in range(17)]
            ],
        }
        return summary, rho, a_t, b_s

    cca_centered_summary, rho_c, a_cca, b_cca = _compute_cca(c_tt, c_ss, c_ts)
    cca_uncentered_summary, rho_u, _, _ = _compute_cca(g_tt, g_ss, g_ts)

    # Orthogonal Procrustes (Stiefel W in R^{d_t x d_s}, W^T W = I_{d_s}):
    # 1) Uncentered raw Procrustes
    u_p, s_p, vh_p = torch.linalg.svd(g_ts, full_matrices=False)
    w_proc_raw = u_p @ vh_p
    # Optimal scalar scale alpha = tr(W^T G_ts) / tr(W^T G_tt W)
    alpha_raw = float((w_proc_raw * g_ts).sum().item()) / max(
        float((w_proc_raw * (g_tt @ w_proc_raw)).sum().item()), 1e-30
    )
    r2_proc_raw = _r2_from_grams(alpha_raw * w_proc_raw, g_tt, g_ss, g_ts)

    # 2) Centered Procrustes
    u_pc, s_pc, vh_pc = torch.linalg.svd(c_ts, full_matrices=False)
    w_proc_cent = u_pc @ vh_pc
    alpha_cent = float((w_proc_cent * c_ts).sum().item()) / max(
        float((w_proc_cent * (c_tt @ w_proc_cent)).sum().item()), 1e-30
    )
    r2_proc_cent = _r2_from_grams(alpha_cent * w_proc_cent, c_tt, c_ss, c_ts)

    # 3) Final-RMSNorm-weighted Procrustes (unembedding-aligned: E_t diag(fn_t) vs E_s diag(fn_s))
    c_tt_fn = c_tt * torch.outer(fn_t, fn_t)
    c_ss_fn = c_ss * torch.outer(fn_s, fn_s)
    c_ts_fn = c_ts * torch.outer(fn_t, fn_s)
    u_fn, _, vh_fn = torch.linalg.svd(c_ts_fn, full_matrices=False)
    w_proc_fn = u_fn @ vh_fn
    alpha_fn = float((w_proc_fn * c_ts_fn).sum().item()) / max(
        float((w_proc_fn * (c_tt_fn @ w_proc_fn)).sum().item()), 1e-30
    )
    r2_proc_fn = _r2_from_grams(alpha_fn * w_proc_fn, c_tt_fn, c_ss_fn, c_ts_fn)

    # Also check how aligned Ridge P_full is with Procrustes W_proc_cent (polar factor of P_full)
    u_pf, s_pf, vh_pf = torch.linalg.svd(ridge_centered["P_full"], full_matrices=False)
    w_polar_p = u_pf @ vh_pf
    r2_polar_p = _r2_from_grams(
        float((w_polar_p * c_ts).sum().item())
        / max(float((w_polar_p * (c_tt @ w_polar_p)).sum().item()), 1e-30)
        * w_polar_p,
        c_tt,
        c_ss,
        c_ts,
    )

    # Random orthogonal baseline W_rand (deterministic seed)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    rand_mat = torch.randn((d_t, d_s), generator=gen, dtype=torch.float64)
    w_rand, _ = torch.linalg.qr(rand_mat, mode="reduced")

    # Embedding spectrum stats
    s_es = torch.sqrt(torch.linalg.eigvalsh(0.5 * (c_ss + c_ss.T)).flip(0).clamp(min=0.0))
    s_et = torch.sqrt(torch.linalg.eigvalsh(0.5 * (c_tt + c_tt.T)).flip(0).clamp(min=0.0))

    bridge_report = {
        "vocab_size": v_size,
        "d_student": d_s,
        "d_teacher": d_t,
        "embed_row_norm_0p5b_mean": round(float(ns_m.mean().item()), 6),
        "embed_row_norm_1p5b_mean": round(float(nt_m.mean().item()), 6),
        "embed_row_norm_ratio_S_over_T": round(
            float(ns_m.mean().item()) / max(float(nt_m.mean().item()), 1e-12), 6
        ),
        "embed_row_norm_pearson_corr": round(row_norm_corr, 6),
        "embed_sv_0p5b": _sv_metrics(s_es, n_quantiles=17),
        "embed_sv_1p5b": _sv_metrics(s_et, n_quantiles=17),
        "ridge_uncentered": {
            "full_r2_T_to_S": ridge_uncentered["full_r2_T_to_S"],
            "full_r2_S_to_T": ridge_uncentered["full_r2_S_to_T"],
            "sweep": ridge_uncentered["sweep"],
        },
        "ridge_centered": {
            "full_r2_T_to_S": ridge_centered["full_r2_T_to_S"],
            "full_r2_S_to_T": ridge_centered["full_r2_S_to_T"],
            "sweep": ridge_centered["sweep"],
        },
        "cca_centered": cca_centered_summary,
        "cca_uncentered": cca_uncentered_summary,
        "procrustes": {
            "raw_scale": round(alpha_raw, 6),
            "raw_r2_T_to_S": round(r2_proc_raw, 6),
            "centered_scale": round(alpha_cent, 6),
            "centered_r2_T_to_S": round(r2_proc_cent, 6),
            "final_norm_weighted_scale": round(alpha_fn, 6),
            "final_norm_weighted_r2_T_to_S": round(r2_proc_fn, 6),
            "polar_of_ridge_P_r2_T_to_S": round(r2_polar_p, 6),
            "cos_W_proc_cent_vs_W_polar_P": round(_cos_frob(w_proc_cent, w_polar_p), 6),
            "cos_W_proc_cent_vs_W_proc_fn": round(_cos_frob(w_proc_cent, w_proc_fn), 6),
            "ridge_P_sv_top1_med_min": [
                round(float(s_pf[0].item()), 5),
                round(float(s_pf[len(s_pf) // 2].item()), 5),
                round(float(s_pf[-1].item()), 5),
            ],
        },
    }

    bridge_mats = {
        "W_proc_cent": w_proc_cent.to(torch.float32),
        "W_proc_raw": w_proc_raw.to(torch.float32),
        "W_proc_fn": w_proc_fn.to(torch.float32),
        "W_polar_P": w_polar_p.to(torch.float32),
        "P_cent": ridge_centered["P_full"].to(torch.float32),
        "Q_cent": ridge_centered["Q_full"].to(torch.float32),
        "W_rand": w_rand.to(torch.float32),
        "fn_s": fn_s.to(torch.float32),
        "fn_t": fn_t.to(torch.float32),
        "rho_c": rho_c.to(torch.float32),
        "A_cca": a_cca.to(torch.float32),
        "B_cca": b_cca.to(torch.float32),
    }
    return bridge_report, bridge_mats


def _extract_model_layers(
    key_map: dict[str, Path],
    cfg: dict[str, Any],
    proj_mats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream layers one-by-one and extract operators, SV profiles, and transport curvature."""
    import torch

    n_layers = int(cfg["num_hidden_layers"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    d = int(cfg["hidden_size"])

    layer_stats: list[dict[str, Any]] = []
    # Store compact d_s x d_s operators (either native student or projected teacher)
    ops_storage: dict[str, list[Any]] = {
        "M_du": [],
        "M_dg": [],
        "M_ov": [],
        "M_du_ln": [],
        "M_ov_ln": [],
        "C_o": [],
        "C_down": [],
        "C_up": [],
        "C_gate": [],
    }
    # For teacher, also store alternate bridge projections on a subset of ops
    alt_ops: dict[str, dict[str, list[Any]]] = {}
    if proj_mats is not None:
        for bname in ("PQ_cent", "W_proc_fn", "W_polar_P", "W_rand"):
            alt_ops[bname] = {"M_du": [], "M_dg": [], "M_ov": [], "C_o": [], "C_down": []}

    prev_c_o = None
    prev_c_down = None
    prev_m_du = None
    prev_m_ov = None
    prev_u_o = None
    prev_u_down = None

    def _proj_op(mat: Any, bname: str) -> Any:
        assert proj_mats is not None
        if bname == "PQ_cent":
            p = proj_mats["P_cent"]
            q = proj_mats["Q_cent"]
            return p.T @ mat @ q.T
        w = proj_mats[bname]
        return w.T @ mat @ w

    for l in range(n_layers):
        prefix = f"model.layers.{l}"
        ln_in = _load_tensor(key_map, f"{prefix}.input_layernorm.weight", torch.float32)
        ln_post = _load_tensor(key_map, f"{prefix}.post_attention_layernorm.weight", torch.float32)
        w_v = _load_tensor(key_map, f"{prefix}.self_attn.v_proj.weight", torch.float32)
        w_o = _load_tensor(key_map, f"{prefix}.self_attn.o_proj.weight", torch.float32)
        w_gate = _load_tensor(key_map, f"{prefix}.mlp.gate_proj.weight", torch.float32)
        w_up = _load_tensor(key_map, f"{prefix}.mlp.up_proj.weight", torch.float32)
        w_down = _load_tensor(key_map, f"{prefix}.mlp.down_proj.weight", torch.float32)

        w_v_rep = _expand_kv_weight(w_v, n_q, n_kv)

        # Residual-to-residual operators
        m_ov = w_o @ w_v_rep
        m_ov_ln = m_ov * ln_in.unsqueeze(0)
        m_du = w_down @ w_up
        m_du_ln = m_du * ln_post.unsqueeze(0)
        m_dg = w_down @ w_gate

        # Output and input covariances (d x d)
        c_o = w_o @ w_o.T
        c_down = w_down @ w_down.T
        c_up = w_up.T @ w_up
        c_gate = w_gate.T @ w_gate

        # Exact SVs from Gram matrices + composite operator SVs
        s_o, u_o = _eigh_gram_sv_and_topu(c_o, top_k=32)
        s_down, u_down = _eigh_gram_sv_and_topu(c_down, top_k=32)
        s_up, _ = _eigh_gram_sv_and_topu(c_up, top_k=1)
        s_gate, _ = _eigh_gram_sv_and_topu(c_gate, top_k=1)
        s_v = torch.linalg.svdvals(w_v)
        s_m_du = torch.linalg.svdvals(m_du)
        s_m_ov = torch.linalg.svdvals(m_ov)

        # SwiGLU gate-up rowwise cosine coherence
        gn = torch.linalg.vector_norm(w_gate, dim=1).clamp_min(1e-12)
        un = torch.linalg.vector_norm(w_up, dim=1).clamp_min(1e-12)
        gu_cos = ((w_gate * w_up).sum(dim=1) / (gn * un)).clamp(-1.0, 1.0)

        # Cross-layer transport curvature (within same model)
        transport: dict[str, float | None] = {
            "cos_C_o_prev": None,
            "cos_C_down_prev": None,
            "cos_M_du_prev": None,
            "cos_M_ov_prev": None,
            "subspace32_o_prev": None,
            "subspace32_down_prev": None,
        }
        if prev_c_o is not None:
            transport["cos_C_o_prev"] = round(_cos_frob(_traceless(c_o), _traceless(prev_c_o)), 6)
            transport["cos_C_down_prev"] = round(
                _cos_frob(_traceless(c_down), _traceless(prev_c_down)), 6
            )
            transport["cos_M_du_prev"] = round(_cos_frob(m_du, prev_m_du), 6)
            transport["cos_M_ov_prev"] = round(_cos_frob(m_ov, prev_m_ov), 6)
            k = min(u_o.shape[1], prev_u_o.shape[1])
            transport["subspace32_o_prev"] = round(
                float((u_o.T @ prev_u_o).pow(2).sum().item()) / float(k), 6
            )
            transport["subspace32_down_prev"] = round(
                float((u_down.T @ prev_u_down).pow(2).sum().item()) / float(k), 6
            )

        prev_c_o = c_o
        prev_c_down = c_down
        prev_m_du = m_du
        prev_m_ov = m_ov
        prev_u_o = u_o
        prev_u_down = u_down

        layer_stats.append(
            {
                "layer": l,
                "z": round(l / float(max(n_layers - 1, 1)), 6),
                "ln_in_rms": round(float(torch.sqrt((ln_in * ln_in).mean()).item()), 6),
                "ln_post_rms": round(float(torch.sqrt((ln_post * ln_post).mean()).item()), 6),
                "hodge_o_proj": round(_hodge_ratio(w_o), 6),
                "hodge_M_ov": round(_hodge_ratio(m_ov), 6),
                "hodge_M_du": round(_hodge_ratio(m_du), 6),
                "hodge_M_dg": round(_hodge_ratio(m_dg), 6),
                "gu_cos_mean": round(float(gu_cos.mean().item()), 6),
                "gu_cos_pos_frac": round(float((gu_cos > 0.0).float().mean().item()), 6),
                "frob_M_du": round(float(torch.linalg.vector_norm(m_du).item()), 6),
                "frob_M_dg": round(float(torch.linalg.vector_norm(m_dg).item()), 6),
                "frob_M_ov": round(float(torch.linalg.vector_norm(m_ov).item()), 6),
                "trace_M_du": round(float(torch.trace(m_du).item()), 6),
                "trace_M_ov": round(float(torch.trace(m_ov).item()), 6),
                "sv_o": _sv_metrics(s_o),
                "sv_down": _sv_metrics(s_down),
                "sv_up": _sv_metrics(s_up),
                "sv_gate": _sv_metrics(s_gate),
                "sv_v": _sv_metrics(s_v),
                "sv_M_du": _sv_metrics(s_m_du),
                "sv_M_ov": _sv_metrics(s_m_ov),
                "transport": transport,
            }
        )

        # Store operators (native for student, Rosetta-projected for teacher)
        if proj_mats is None:
            ops_storage["M_du"].append(m_du.clone())
            ops_storage["M_dg"].append(m_dg.clone())
            ops_storage["M_ov"].append(m_ov.clone())
            ops_storage["M_du_ln"].append(m_du_ln.clone())
            ops_storage["M_ov_ln"].append(m_ov_ln.clone())
            ops_storage["C_o"].append(c_o.clone())
            ops_storage["C_down"].append(c_down.clone())
            ops_storage["C_up"].append(c_up.clone())
            ops_storage["C_gate"].append(c_gate.clone())
        else:
            w = proj_mats["W_proc_cent"]
            ops_storage["M_du"].append(w.T @ m_du @ w)
            ops_storage["M_dg"].append(w.T @ m_dg @ w)
            ops_storage["M_ov"].append(w.T @ m_ov @ w)
            ops_storage["M_du_ln"].append(w.T @ m_du_ln @ w)
            ops_storage["M_ov_ln"].append(w.T @ m_ov_ln @ w)
            ops_storage["C_o"].append(w.T @ c_o @ w)
            ops_storage["C_down"].append(w.T @ c_down @ w)
            ops_storage["C_up"].append(w.T @ c_up @ w)
            ops_storage["C_gate"].append(w.T @ c_gate @ w)

            for bname in alt_ops:
                alt_ops[bname]["M_du"].append(_proj_op(m_du, bname))
                alt_ops[bname]["M_dg"].append(_proj_op(m_dg, bname))
                alt_ops[bname]["M_ov"].append(_proj_op(m_ov, bname))
                alt_ops[bname]["C_o"].append(_proj_op(c_o, bname))
                alt_ops[bname]["C_down"].append(_proj_op(c_down, bname))

        del ln_in, ln_post, w_v, w_o, w_gate, w_up, w_down, w_v_rep
        del m_ov_ln, m_du_ln, m_dg, c_up, c_gate, s_o, s_down, s_up, s_gate, s_v, s_m_du, s_m_ov
        if l % 6 == 0:
            gc.collect()

    return {
        "n_layers": n_layers,
        "hidden_size": d,
        "layers": layer_stats,
        "ops": ops_storage,
        "alt_ops": alt_ops,
    }


def _interp_tensor(seq: list[Any], idx_float: float) -> Any:
    n = len(seq)
    if idx_float <= 0.0:
        return seq[0]
    if idx_float >= float(n - 1):
        return seq[-1]
    i0 = int(math.floor(idx_float))
    i1 = min(n - 1, i0 + 1)
    t = idx_float - float(i0)
    return (1.0 - t) * seq[i0] + t * seq[i1]


def _interp_list(seq: list[list[float]], idx_float: float) -> list[float]:
    n = len(seq)
    if idx_float <= 0.0:
        return seq[0]
    if idx_float >= float(n - 1):
        return seq[-1]
    i0 = int(math.floor(idx_float))
    i1 = min(n - 1, i0 + 1)
    t = idx_float - float(i0)
    return [(1.0 - t) * a + t * b for a, b in zip(seq[i0], seq[i1])]


def _interp_scalar(seq: list[float], idx_float: float) -> float:
    n = len(seq)
    if idx_float <= 0.0:
        return seq[0]
    if idx_float >= float(n - 1):
        return seq[-1]
    i0 = int(math.floor(idx_float))
    i1 = min(n - 1, i0 + 1)
    t = idx_float - float(i0)
    return (1.0 - t) * seq[i0] + t * seq[i1]


def main() -> int:
    import torch

    configure_cpu_env()
    t0 = time.perf_counter()

    base_dir = ROOT / "models" / "base"
    teacher_dir = ROOT / "models" / "base_1.5b"

    cfg_s = _load_config(base_dir)
    cfg_t = _load_config(teacher_dir)
    map_s = _index_shards(base_dir)
    map_t = _index_shards(teacher_dir)

    print("[1/4] Solving closed-form Rosetta Bridges from shared embed_tokens.weight...")
    bridge_report, bridge_mats = _solve_bridges(map_s, map_t)
    t1 = time.perf_counter()
    print(f"      Done in {t1 - t0:.2f}s | RAM={get_ram_stats()['rss_mb']} MB")

    print("[2/4] Extracting 0.5B native residual operators & spectra (24 layers)...")
    data_s = _extract_model_layers(map_s, cfg_s, proj_mats=None)
    t2 = time.perf_counter()
    print(f"      Done in {t2 - t1:.2f}s | RAM={get_ram_stats()['rss_mb']} MB")

    print("[3/4] Extracting 1.5B Rosetta-projected operators & spectra (28 layers)...")
    data_t = _extract_model_layers(map_t, cfg_t, proj_mats=bridge_mats)
    t3 = time.perf_counter()
    print(f"      Done in {t3 - t2:.2f}s | RAM={get_ram_stats()['rss_mb']} MB")

    print("[4/4] Computing layer-wise circuit alignment, 24x28 depth map, and spectral gaps...")
    n_s = data_s["n_layers"]
    n_t = data_t["n_layers"]

    layer_alignments: list[dict[str, Any]] = []
    # Also compute full 24x28 depth alignment matrices for key operators
    best_depth_map: dict[str, list[dict[str, Any]]] = {
        "M_du": [],
        "M_ov": [],
        "C_down_tl": [],
        "C_o_tl": [],
    }

    for l in range(n_s):
        l_prime = l * float(n_t - 1) / float(n_s - 1)
        row: dict[str, Any] = {"layer_0p5b": l, "interp_1p5b": round(l_prime, 3)}

        # Primary bridge: W_proc_cent
        for op_name in ("M_du", "M_dg", "M_ov", "M_du_ln", "M_ov_ln"):
            ms = data_s["ops"][op_name][l]
            mt = _interp_tensor(data_t["ops"][op_name], l_prime)
            row[f"cos_{op_name}"] = round(_cos_frob(ms, mt), 6)
            # Separate symmetric & skew-symmetric alignment for M_du and M_ov
            if op_name in ("M_du", "M_ov"):
                ms_sym, ms_sk = 0.5 * (ms + ms.T), 0.5 * (ms - ms.T)
                mt_sym, mt_sk = 0.5 * (mt + mt.T), 0.5 * (mt - mt.T)
                row[f"cos_{op_name}_sym"] = round(_cos_frob(ms_sym, mt_sym), 6)
                row[f"cos_{op_name}_skew"] = round(_cos_frob(ms_sk, mt_sk), 6)

        for cov_name in ("C_o", "C_down", "C_up", "C_gate"):
            cs = data_s["ops"][cov_name][l]
            ct = _interp_tensor(data_t["ops"][cov_name], l_prime)
            row[f"cos_{cov_name}_raw"] = round(_cos_frob(cs, ct), 6)
            row[f"cos_{cov_name}_traceless"] = round(
                _cos_frob(_traceless(cs), _traceless(ct)), 6
            )

        # Alternate bridges comparison
        for bname in ("PQ_cent", "W_proc_fn", "W_polar_P", "W_rand"):
            for op_name in ("M_du", "M_dg", "M_ov"):
                ms = data_s["ops"][op_name][l]
                mt = _interp_tensor(data_t["alt_ops"][bname][op_name], l_prime)
                row[f"{bname}_cos_{op_name}"] = round(_cos_frob(ms, mt), 6)
            for cov_name in ("C_o", "C_down"):
                cs = data_s["ops"][cov_name][l]
                ct = _interp_tensor(data_t["alt_ops"][bname][cov_name], l_prime)
                row[f"{bname}_cos_{cov_name}_tl"] = round(
                    _cos_frob(_traceless(cs), _traceless(ct)), 6
                )

        # Spectral quantile curve L2 gap (RMS-normalized) & slope/erank gap
        for mod in ("sv_o", "sv_down", "sv_up", "sv_gate", "sv_M_du", "sv_M_ov"):
            qs_s = data_s["layers"][l][mod]["q_curve_rms_norm"]
            qs_t = _interp_list([x[mod]["q_curve_rms_norm"] for x in data_t["layers"]], l_prime)
            l2_gap = math.sqrt(sum((a - b) ** 2 for a, b in zip(qs_s, qs_t)) / len(qs_s))
            alpha_s = data_s["layers"][l][mod]["sv_alpha"]
            alpha_t = _interp_scalar([x[mod]["sv_alpha"] for x in data_t["layers"]], l_prime)
            er_s = data_s["layers"][l][mod]["erank_frac"]
            er_t = _interp_scalar([x[mod]["erank_frac"] for x in data_t["layers"]], l_prime)
            row[f"{mod}_q_l2_gap"] = round(l2_gap, 5)
            row[f"{mod}_alpha_diff_T_minus_S"] = round(alpha_t - alpha_s, 5)
            row[f"{mod}_erank_frac_diff_T_minus_S"] = round(er_t - er_s, 5)

        layer_alignments.append(row)

        # Best-matching 1.5B layer out of all 28 layers
        for key, op_name, use_tl in (
            ("M_du", "M_du", False),
            ("M_ov", "M_ov", False),
            ("C_down_tl", "C_down", True),
            ("C_o_tl", "C_o", True),
        ):
            ms = _traceless(data_s["ops"][op_name][l]) if use_tl else data_s["ops"][op_name][l]
            best_j = -1
            best_c = -2.0
            for j in range(n_t):
                mt = (
                    _traceless(data_t["ops"][op_name][j])
                    if use_tl
                    else data_t["ops"][op_name][j]
                )
                c = _cos_frob(ms, mt)
                if c > best_c:
                    best_c = c
                    best_j = j
            best_depth_map[key].append(
                {"l_0p5b": l, "lin_l_1p5b": round(l_prime, 2), "best_l_1p5b": best_j, "best_cos": round(best_c, 5)}
            )

    # Aggregate means across all layers, mid/late layers (L8..22), and early layers (L0..7)
    def _mean_key(rows: list[dict[str, Any]], k: str) -> float:
        vals = [r[k] for r in rows if r.get(k) is not None]
        return round(sum(vals) / max(len(vals), 1), 6)

    metric_keys = [
        "cos_M_du", "cos_M_du_sym", "cos_M_du_skew",
        "cos_M_dg", "cos_M_ov", "cos_M_ov_sym", "cos_M_ov_skew",
        "cos_M_du_ln", "cos_M_ov_ln",
        "cos_C_o_raw", "cos_C_o_traceless",
        "cos_C_down_raw", "cos_C_down_traceless",
        "cos_C_up_raw", "cos_C_up_traceless",
        "cos_C_gate_raw", "cos_C_gate_traceless",
        "PQ_cent_cos_M_du", "PQ_cent_cos_M_dg", "PQ_cent_cos_M_ov",
        "PQ_cent_cos_C_o_tl", "PQ_cent_cos_C_down_tl",
        "W_proc_fn_cos_M_du", "W_proc_fn_cos_M_ov",
        "W_proc_fn_cos_C_o_tl", "W_proc_fn_cos_C_down_tl",
        "W_polar_P_cos_M_du", "W_polar_P_cos_M_ov",
        "W_polar_P_cos_C_o_tl", "W_polar_P_cos_C_down_tl",
        "W_rand_cos_M_du", "W_rand_cos_M_ov",
        "W_rand_cos_C_o_tl", "W_rand_cos_C_down_tl",
        "sv_o_q_l2_gap", "sv_down_q_l2_gap", "sv_up_q_l2_gap", "sv_gate_q_l2_gap",
        "sv_o_alpha_diff_T_minus_S", "sv_down_alpha_diff_T_minus_S",
        "sv_o_erank_frac_diff_T_minus_S", "sv_down_erank_frac_diff_T_minus_S",
    ]
    agg = {
        "all_L0_23": {k: _mean_key(layer_alignments, k) for k in metric_keys},
        "early_L0_7": {k: _mean_key(layer_alignments[:8], k) for k in metric_keys},
        "mid_L8_17": {k: _mean_key(layer_alignments[8:18], k) for k in metric_keys},
        "late_L18_23": {k: _mean_key(layer_alignments[18:], k) for k in metric_keys},
    }

    # Cross-layer transport curvature summary: 0.5B vs 1.5B
    def _transport_summary(layers: list[dict[str, Any]]) -> dict[str, Any]:
        keys = [
            "cos_C_o_prev",
            "cos_C_down_prev",
            "cos_M_du_prev",
            "cos_M_ov_prev",
            "subspace32_o_prev",
            "subspace32_down_prev",
        ]
        out: dict[str, Any] = {}
        for k in keys:
            vals = [x["transport"][k] for x in layers[1:] if x["transport"][k] is not None]
            out[k] = {
                "mean": round(sum(vals) / max(len(vals), 1), 6),
                "min": round(min(vals), 6),
                "max": round(max(vals), 6),
                "series": [round(v, 4) for v in vals],
            }
        return out

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_ram_stats()["peak_rss_mb"],
        "rosetta_bridge": bridge_report,
        "aggregate_alignment": agg,
        "transport_curvature": {
            "0p5b": _transport_summary(data_s["layers"]),
            "1p5b": _transport_summary(data_t["layers"]),
        },
        "best_depth_map": best_depth_map,
        "layer_alignments": layer_alignments,
        "model_0p5b_layers": data_s["layers"],
        "model_1p5b_layers": data_t["layers"],
    }

    out_path = ROOT / "diagnostics" / "rosetta_bridge_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print crisp quantitative report
    print("\n" + "=" * 78)
    print("ROSETTA BRIDGE QUANTITATIVE SUMMARY (Qwen2.5-1.5B -> Qwen2.5-0.5B)")
    print("=" * 78)
    rb = bridge_report
    print(f"Vocab={rb['vocab_size']} | d_T={rb['d_teacher']} -> d_S={rb['d_student']} | row_norm_corr={rb['embed_row_norm_pearson_corr']}")
    print(
        f"Ridge Centered  T->S: full R^2={rb['ridge_centered']['full_r2_T_to_S']:.4f} | "
        f"test20 R^2 (lam=1e-3)={rb['ridge_centered']['sweep']['rel_lam=0.001']['r2_T_to_S_test20']:.4f}"
    )
    print(
        f"Ridge Centered  S->T: full R^2={rb['ridge_centered']['full_r2_S_to_T']:.4f} | "
        f"test20 R^2 (lam=1e-3)={rb['ridge_centered']['sweep']['rel_lam=0.001']['r2_S_to_T_test20']:.4f}"
    )
    print(
        f"Ridge Uncenter  T->S: full R^2={rb['ridge_uncentered']['full_r2_T_to_S']:.4f} | "
        f"test20 R^2 (lam=1e-3)={rb['ridge_uncentered']['sweep']['rel_lam=0.001']['r2_T_to_S_test20']:.4f}"
    )
    cc = rb["cca_centered"]
    print(
        f"CCA Centered (896 dims): mean={cc['mean']:.4f}, median={cc['median']:.4f}, "
        f"top1={cc['top1']:.4f}, top64={cc['top64_mean']:.4f}, top256={cc['top256_mean']:.4f}, "
        f"top512={cc['top512_mean']:.4f}, bot128={cc['bottom128_mean']:.4f}, "
        f">0.7:{cc['count_gt_0p7']}, >0.5:{cc['count_gt_0p5']}, mean(rho^2)={cc['mean_rho_sq']:.4f}"
    )
    pr = rb["procrustes"]
    print(
        f"Procrustes T->S R^2: centered={pr['centered_r2_T_to_S']:.4f} (s={pr['centered_scale']:.4f}), "
        f"raw={pr['raw_r2_T_to_S']:.4f}, fn_weighted={pr['final_norm_weighted_r2_T_to_S']:.4f}, "
        f"polar(P)={pr['polar_of_ridge_P_r2_T_to_S']:.4f}"
    )

    print("\n--- Aggregate Layer-Wise Residual-Operator Alignment (W_proc_cent vs alt bridges vs W_rand) ---")
    for seg in ("all_L0_23", "early_L0_7", "mid_L8_17", "late_L18_23"):
        a = agg[seg]
        print(
            f"[{seg:11s}] M_du={a['cos_M_du']:+.4f} (sym={a['cos_M_du_sym']:+.4f}, sk={a['cos_M_du_skew']:+.4f}) | "
            f"M_dg={a['cos_M_dg']:+.4f} | M_ov={a['cos_M_ov']:+.4f} (sym={a['cos_M_ov_sym']:+.4f}, sk={a['cos_M_ov_skew']:+.4f})"
        )
        print(
            f"              C_o_tl={a['cos_C_o_traceless']:+.4f} | C_down_tl={a['cos_C_down_traceless']:+.4f} | "
            f"C_up_tl={a['cos_C_up_traceless']:+.4f} | C_gate_tl={a['cos_C_gate_traceless']:+.4f}"
        )
        print(
            f"              PQ_cent: M_du={a['PQ_cent_cos_M_du']:+.4f}, M_ov={a['PQ_cent_cos_M_ov']:+.4f}, "
            f"C_o_tl={a['PQ_cent_cos_C_o_tl']:+.4f}, C_down_tl={a['PQ_cent_cos_C_down_tl']:+.4f}"
        )
        print(
            f"              W_proc_fn: M_du={a['W_proc_fn_cos_M_du']:+.4f}, M_ov={a['W_proc_fn_cos_M_ov']:+.4f}, "
            f"C_o_tl={a['W_proc_fn_cos_C_o_tl']:+.4f}, C_down_tl={a['W_proc_fn_cos_C_down_tl']:+.4f}"
        )
        print(
            f"              W_rand:    M_du={a['W_rand_cos_M_du']:+.4f}, M_ov={a['W_rand_cos_M_ov']:+.4f}, "
            f"C_o_tl={a['W_rand_cos_C_o_tl']:+.4f}, C_down_tl={a['W_rand_cos_C_down_tl']:+.4f}"
        )

    print("\n--- Per-Layer Alignment Profile (L0..23) ---")
    print(" L  | l'_1.5B |  M_du   |  M_dg   |  M_ov   | C_o_tl  | C_dn_tl | C_up_tl | o_qGap  | dn_qGap | best_Cdn")
    for r, bd in zip(layer_alignments, best_depth_map["C_down_tl"]):
        print(
            f"{r['layer_0p5b']:2d}  | {r['interp_1p5b']:7.2f} | "
            f"{r['cos_M_du']:+7.4f} | {r['cos_M_dg']:+7.4f} | {r['cos_M_ov']:+7.4f} | "
            f"{r['cos_C_o_traceless']:+7.4f} | {r['cos_C_down_traceless']:+7.4f} | "
            f"{r['cos_C_up_traceless']:+7.4f} | {r['sv_o_q_l2_gap']:7.4f} | "
            f"{r['sv_down_q_l2_gap']:7.4f} | L{bd['best_l_1p5b']:02d}({bd['best_cos']:+.3f})"
        )

    print("\n--- Cross-Layer Transport Curvature (mean across consecutive layers) ---")
    tc0 = report["transport_curvature"]["0p5b"]
    tc1 = report["transport_curvature"]["1p5b"]
    for k in ("cos_C_o_prev", "cos_C_down_prev", "cos_M_du_prev", "cos_M_ov_prev", "subspace32_o_prev", "subspace32_down_prev"):
        print(f"  {k:22s}: 0.5B={tc0[k]['mean']:+.4f} [{tc0[k]['min']:+.3f}, {tc0[k]['max']:+.3f}] | 1.5B={tc1[k]['mean']:+.4f} [{tc1[k]['min']:+.3f}, {tc1[k]['max']:+.3f}]")

    print(f"\nSaved full report to {out_path} in {report['elapsed_s']}s (peak RAM {report['peak_rss_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
