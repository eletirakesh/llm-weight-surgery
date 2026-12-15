"""Wave 7: Second-order subspace & calibration-nullspace SFT delta transform.

Loads ``W_base`` from ``models/secondary/base_pretrain`` and full second-moment
covariances ``(C_calib, C_dev)`` from ``diagnostics/second_order_base.pt``.
Projects the SFT weight delta ``dW = W_instruct - W_base`` through a closed-form
operator that suppresses calibration/fluency directions and boosts high
dev-vs-calibration variance directions:

- ``proj_mode="ridge_whitened"`` (default): solves the ridge-whitened
  generalized-eigenvalue system ``W_dev = C_reg^{-1/2} C_dev C_reg^{-1/2}``
  with ``C_reg = C_calib + lambda * I``, ``lambda = ridge * tr(C_calib) / d``,
  and builds the symmetric bounded-norm operator
  ``M = lambda * C_reg^{-1/2} Q diag(g(mu)) Q^T C_reg^{-1/2}`` (``||M||_2 <= 1``).
- ``proj_mode="nullspace_contrast"``: projects out the top calibration variance
  subspace ``P_null = I - V_top V_top^T`` and boosts top eigenvectors of
  ``P_null C_dev P_null``.

Supports optional ``calib_suppress`` damping on calibration-subspace deltas,
``retinal_beta`` ZCA decorrelation on ``o_proj``/``up_proj``, ``mlp_gamma``
spectral reshaping on MLP weights, and strict per-tensor ``max_rel_norm`` bounds.
"""

from __future__ import annotations

import gc
import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_ROOT = Path(__file__).resolve().parent.parent
_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

DEFAULTS: dict[str, Any] = {
    "secondary_dir": "models/secondary/base_pretrain",
    "second_order_path": "diagnostics/second_order_base.pt",
    "proj_mode": "ridge_whitened",
    "device": "auto",
    "layer_start": 4,
    "layer_end": 23,
    "ridge": 0.05,
    "null_calib_frac": 0.90,
    "null_calib_k": 0,
    "zero_below_q": 0.50,
    "top_frac": 0.25,
    "mu_power": 1.0,
    "mlp_alpha": 1.50,
    "gate_up_scale": 0.50,
    "attn_alpha": 0.80,
    "qkv_alpha": 0.0,
    "norm_alpha": 0.0,
    "bias_alpha": 0.0,
    "embed_alpha": 0.0,
    "calib_suppress": 0.0,
    "retinal_beta": 0.0,
    "retinal_eps": 1e-4,
    "mlp_gamma": 1.0,
    "max_rel_norm": 0.25,
}


def _resolve_workspace_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (_ROOT / p)


def _resolve_compute_device(device_spec: str, torch_mod: Any) -> str:
    spec = device_spec.strip().lower()
    if spec == "auto":
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    if spec == "cuda" and not torch_mod.cuda.is_available():
        raise RuntimeError("device='cuda' requested, but CUDA is not available.")
    if spec not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device {device_spec!r}; expected auto, cpu, or cuda.")
    return spec


def _as_finite_float(
    value: Any,
    name: str,
    min_val: float | None = None,
    strict_gt: bool = False,
) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if v < min_val or (strict_gt and v == min_val):
            op = ">" if strict_gt else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {value!r}")
    return v


def _index_secondary_shards(sec_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    key_map: dict[str, Path] = {}
    for shard_path in list_weight_files(sec_dir):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard_path
    return key_map


def _spectral_gain(
    scores: Any,
    zero_below_q: float,
    top_frac: float,
    mu_power: float,
    torch_mod: Any,
) -> Any:
    """Map non-negative generalized/contrast eigenvalues to [0, 1] spectral gains."""
    s = scores.to(torch_mod.float32).clamp_min(0.0)
    if s.numel() == 0:
        raise ValueError("Score vector cannot be empty.")
    hi_q = max(zero_below_q, min(1.0, 1.0 - top_frac))
    lo_val = torch_mod.quantile(s, zero_below_q)
    hi_val = torch_mod.quantile(s, hi_q)
    span = hi_val - lo_val
    if float(span.item()) <= 1e-12:
        g = (s >= hi_val).to(torch_mod.float32)
    else:
        g = ((s - lo_val) / span).clamp(0.0, 1.0)
    if mu_power != 1.0:
        g = g.pow(mu_power)
    # Suppress degenerate zero-energy modes even if quantile thresholds are zero.
    s_max = float(s.max().item())
    if s_max > 0.0:
        g = torch_mod.where(s > 1e-12 * s_max, g, torch_mod.zeros_like(g))
    else:
        g = torch_mod.zeros_like(g)
    return g


def build_subspace_operator(
    c_calib: Any,
    c_dev: Any,
    proj_mode: str = "ridge_whitened",
    ridge: float = 0.05,
    zero_below_q: float = 0.50,
    top_frac: float = 0.25,
    mu_power: float = 1.0,
    null_calib_frac: float = 0.90,
    null_calib_k: int = 0,
    need_calib_proj: bool = False,
    compute_device: str = "cpu",
) -> tuple[Any, Any | None, dict[str, float]]:
    """Build closed-form symmetric second-order subspace operator from (C_calib, C_dev).

    Returns ``(m_proj_cpu_fp32, p_calib_cpu_fp32_or_None, diagnostics)``.
    """
    import torch

    if c_calib.ndim != 2 or c_dev.ndim != 2 or c_calib.shape != c_dev.shape:
        raise ValueError(
            f"Incompatible covariance shapes: C_calib={tuple(c_calib.shape)}, C_dev={tuple(c_dev.shape)}"
        )
    if c_calib.shape[0] != c_calib.shape[1] or c_calib.shape[0] == 0:
        raise ValueError(f"Covariances must be non-empty square matrices, got {tuple(c_calib.shape)}")

    d = int(c_calib.shape[0])
    cc = c_calib.detach().to(device=compute_device, dtype=torch.float32)
    cd = c_dev.detach().to(device=compute_device, dtype=torch.float32)
    cc = 0.5 * (cc + cc.T)
    cd = 0.5 * (cd + cd.T)

    p_calib_cpu: Any | None = None
    if proj_mode == "ridge_whitened":
        mean_eig = max(float((torch.trace(cc) / float(d)).item()), 1e-12)
        lam = max(ridge * mean_eig, 1e-12)
        eye = torch.eye(d, dtype=torch.float32, device=compute_device)
        c_reg = cc + lam * eye
        del eye

        evals_c, vc = torch.linalg.eigh(c_reg)
        del c_reg
        evals_c = evals_c.clamp_min(lam * 1e-4)
        inv_sqrt = (vc * evals_c.rsqrt().unsqueeze(0)) @ vc.T
        w_dev = inv_sqrt @ cd @ inv_sqrt
        w_dev = 0.5 * (w_dev + w_dev.T)

        mu, q = torch.linalg.eigh(w_dev)
        del w_dev
        mu = mu.clamp_min(0.0)
        g = _spectral_gain(mu, zero_below_q, top_frac, mu_power, torch)

        basis = inv_sqrt @ q
        del inv_sqrt, q
        m_proj = (lam * (basis * g.unsqueeze(0))) @ basis.T
        m_proj = 0.5 * (m_proj + m_proj.T)
        del basis

        if need_calib_proj:
            calib_w = ((evals_c - lam).clamp_min(0.0)) / evals_c
            p_calib = (vc * calib_w.unsqueeze(0)) @ vc.T
            p_calib = 0.5 * (p_calib + p_calib.T)
            p_calib_cpu = p_calib.to(device="cpu", dtype=torch.float32).contiguous()
            del p_calib, calib_w

        diag = {
            "mu_max": round(float(mu.max().item()), 6),
            "mu_med": round(float(mu.median().item()), 6),
            "active_frac": round(float((g > 0).to(torch.float32).mean().item()), 4),
            "calib_top_eig": round(float(evals_c[-1].item()), 6),
        }
        del evals_c, vc, mu, g
    elif proj_mode == "nullspace_contrast":
        evals_c, vc = torch.linalg.eigh(cc)
        evals_c = evals_c.clamp_min(0.0)
        if null_calib_k > 0:
            k_drop = min(null_calib_k, d - 1)
        elif null_calib_frac <= 0.0:
            k_drop = 0
        else:
            evals_desc = evals_c.flip(0)
            total_e = float(evals_desc.sum().item())
            if total_e <= 1e-12:
                k_drop = 0
            else:
                cum_frac = torch.cumsum(evals_desc, dim=0) / total_e
                k_drop = min(d - 1, int((cum_frac < null_calib_frac).sum().item()) + 1)

        d_null = d - k_drop
        v_null = vc[:, :d_null]
        c_dev_null = v_null.T @ cd @ v_null
        c_dev_null = 0.5 * (c_dev_null + c_dev_null.T)

        sigma, q_null = torch.linalg.eigh(c_dev_null)
        del c_dev_null
        sigma = sigma.clamp_min(0.0)
        g = _spectral_gain(sigma, zero_below_q, top_frac, mu_power, torch)

        basis = v_null @ q_null
        del v_null, q_null
        m_proj = (basis * g.unsqueeze(0)) @ basis.T
        m_proj = 0.5 * (m_proj + m_proj.T)
        del basis

        if need_calib_proj and k_drop > 0:
            v_top = vc[:, d_null:]
            p_calib = v_top @ v_top.T
            p_calib = 0.5 * (p_calib + p_calib.T)
            p_calib_cpu = p_calib.to(device="cpu", dtype=torch.float32).contiguous()
            del p_calib, v_top

        diag = {
            "k_drop": float(k_drop),
            "sigma_max": round(float(sigma.max().item()), 6),
            "sigma_med": round(float(sigma.median().item()), 6),
            "active_frac": round(float((g > 0).to(torch.float32).mean().item()), 4),
            "calib_top_eig": round(float(evals_c[-1].item()), 6),
        }
        del evals_c, vc, sigma, g
    else:
        raise ValueError(
            f"Unsupported proj_mode {proj_mode!r}; expected 'ridge_whitened' or 'nullspace_contrast'."
        )

    m_proj_cpu = m_proj.to(device="cpu", dtype=torch.float32).contiguous()
    del m_proj, cc, cd
    return m_proj_cpu, p_calib_cpu, diag


def _apply_retinal_zca(w_fp32: Any, beta: float, eps: float) -> Any:
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch.linalg.vector_norm(s)
    s_new = s * (s * s + eps).pow(-beta)
    new_norm = torch.linalg.vector_norm(s_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        s_new = s_new * (orig_norm / new_norm)
    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm, new_norm
    return out


def _apply_spectral_gamma(w_fp32: Any, gamma: float) -> Any:
    import torch

    u, s, vh = torch.linalg.svd(w_fp32, full_matrices=False)
    orig_norm = torch.linalg.vector_norm(s)
    s_new = s.clamp_min(1e-12).pow(gamma)
    new_norm = torch.linalg.vector_norm(s_new)
    if float(new_norm.item()) > 1e-12 and float(orig_norm.item()) > 0.0:
        s_new = s_new * (orig_norm / new_norm)
    out = (u * s_new.unsqueeze(0)) @ vh
    del u, s, vh, s_new, orig_norm, new_norm
    return out


def _chunked_embed_delta(
    w_curr: Any,
    w_sec: Any,
    alpha: float,
    max_rel_norm: float,
    orig_dtype: Any,
) -> tuple[Any, float, bool]:
    import torch

    rows = w_curr.shape[0]
    chunk_size = 16384
    w_norm_sq = 0.0
    dw_norm_sq = 0.0
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        wc = w_curr[start:end].to(torch.float32)
        ws = w_sec[start:end].to(torch.float32)
        w_norm_sq += float((wc * wc).sum().item())
        dw = alpha * (wc - ws)
        dw_norm_sq += float((dw * dw).sum().item())
        del wc, ws, dw

    w_norm = w_norm_sq ** 0.5
    dw_norm = dw_norm_sq ** 0.5
    scale = 1.0
    clipped = False
    if w_norm > 0.0 and dw_norm > max_rel_norm * w_norm:
        scale = (max_rel_norm * w_norm) / dw_norm
        dw_norm = max_rel_norm * w_norm
        clipped = True

    out = torch.empty_like(w_curr, dtype=orig_dtype)
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        wc = w_curr[start:end].to(torch.float32)
        ws = w_sec[start:end].to(torch.float32)
        out[start:end] = (wc + (alpha * scale) * (wc - ws)).to(dtype=orig_dtype)
        del wc, ws

    rel_norm = dw_norm / w_norm if w_norm > 0.0 else 0.0
    return out, rel_norm, clipped


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project SFT deltas using second-order calibration-vs-dev covariances."""
    import torch
    from safetensors import safe_open

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    sec_dir = _resolve_workspace_path(str(p["secondary_dir"]))
    so_path = _resolve_workspace_path(str(p["second_order_path"]))
    if not sec_dir.is_dir():
        raise FileNotFoundError(f"secondary_dir not found: {sec_dir}")
    if not so_path.is_file():
        raise FileNotFoundError(f"Second-order covariance artifact not found: {so_path}")

    proj_mode = str(p["proj_mode"]).strip().lower()
    compute_device = _resolve_compute_device(str(p["device"]), torch)
    layer_start = int(p["layer_start"])
    layer_end = int(p["layer_end"])
    if layer_end < layer_start:
        raise ValueError("layer_end must be >= layer_start")

    ridge = _as_finite_float(p["ridge"], "ridge", min_val=0.0, strict_gt=True)
    null_calib_frac = _as_finite_float(p["null_calib_frac"], "null_calib_frac", min_val=0.0)
    if null_calib_frac > 1.0:
        raise ValueError(f"null_calib_frac must be in [0, 1], got {null_calib_frac!r}")
    null_calib_k = int(p["null_calib_k"])
    if null_calib_k < 0:
        raise ValueError(f"null_calib_k must be >= 0, got {null_calib_k!r}")

    zero_below_q = _as_finite_float(p["zero_below_q"], "zero_below_q", min_val=0.0)
    top_frac = _as_finite_float(p["top_frac"], "top_frac", min_val=0.0)
    if zero_below_q > 1.0 or top_frac > 1.0 or (1.0 - top_frac) < zero_below_q - 1e-9:
        raise ValueError(
            f"Invalid quantile bounds: zero_below_q={zero_below_q}, top_frac={top_frac}"
        )
    mu_power = _as_finite_float(p["mu_power"], "mu_power", min_val=0.0, strict_gt=True)
    mlp_alpha = _as_finite_float(p["mlp_alpha"], "mlp_alpha")
    gate_up_scale = _as_finite_float(p["gate_up_scale"], "gate_up_scale")
    attn_alpha = _as_finite_float(p["attn_alpha"], "attn_alpha")
    qkv_alpha = _as_finite_float(p["qkv_alpha"], "qkv_alpha")
    norm_alpha = _as_finite_float(p["norm_alpha"], "norm_alpha")
    bias_alpha = _as_finite_float(p["bias_alpha"], "bias_alpha")
    embed_alpha = _as_finite_float(p["embed_alpha"], "embed_alpha")
    calib_suppress = _as_finite_float(p["calib_suppress"], "calib_suppress")
    retinal_beta = _as_finite_float(p["retinal_beta"], "retinal_beta", min_val=0.0)
    retinal_eps = _as_finite_float(p["retinal_eps"], "retinal_eps", min_val=0.0, strict_gt=True)
    mlp_gamma = _as_finite_float(p["mlp_gamma"], "mlp_gamma", min_val=0.0, strict_gt=True)
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0, strict_gt=True)

    so_data = torch.load(str(so_path), map_location="cpu", weights_only=False)
    c_calib_down_map = {int(k): v for k, v in so_data["C_calib_down"].items()}
    c_dev_down_map = {int(k): v for k, v in so_data["C_dev_down"].items()}
    c_calib_o_map = {int(k): v for k, v in so_data["C_calib_o"].items()}
    c_dev_o_map = {int(k): v for k, v in so_data["C_dev_o"].items()}
    del so_data
    gc.collect()

    m_down: dict[int, Any] = {}
    p_calib_down: dict[int, Any] = {}
    m_o: dict[int, Any] = {}
    p_calib_o: dict[int, Any] = {}
    layer_diags: dict[int, dict[str, Any]] = {}
    need_calib_proj = calib_suppress != 0.0

    try:
        for l_idx in range(layer_start, layer_end + 1):
            layer_diag: dict[str, Any] = {}
            if l_idx in c_calib_down_map and l_idx in c_dev_down_map:
                cc_d = c_calib_down_map.pop(l_idx)
                cd_d = c_dev_down_map.pop(l_idx)
                if mlp_alpha != 0.0 or need_calib_proj:
                    m_d, pc_d, d_stat = build_subspace_operator(
                        c_calib=cc_d,
                        c_dev=cd_d,
                        proj_mode=proj_mode,
                        ridge=ridge,
                        zero_below_q=zero_below_q,
                        top_frac=top_frac,
                        mu_power=mu_power,
                        null_calib_frac=null_calib_frac,
                        null_calib_k=null_calib_k,
                        need_calib_proj=need_calib_proj,
                        compute_device=compute_device,
                    )
                    m_down[l_idx] = m_d
                    if pc_d is not None:
                        p_calib_down[l_idx] = pc_d
                    layer_diag["down"] = d_stat
                del cc_d, cd_d

            if l_idx in c_calib_o_map and l_idx in c_dev_o_map:
                cc_o = c_calib_o_map.pop(l_idx)
                cd_o = c_dev_o_map.pop(l_idx)
                if attn_alpha != 0.0 or need_calib_proj:
                    m_attn, pc_o, o_stat = build_subspace_operator(
                        c_calib=cc_o,
                        c_dev=cd_o,
                        proj_mode=proj_mode,
                        ridge=ridge,
                        zero_below_q=zero_below_q,
                        top_frac=top_frac,
                        mu_power=mu_power,
                        null_calib_frac=null_calib_frac,
                        null_calib_k=null_calib_k,
                        need_calib_proj=need_calib_proj,
                        compute_device=compute_device,
                    )
                    m_o[l_idx] = m_attn
                    if pc_o is not None:
                        p_calib_o[l_idx] = pc_o
                    layer_diag["o_proj"] = o_stat
                del cc_o, cd_o

            if layer_diag:
                layer_diags[l_idx] = layer_diag

        c_calib_down_map.clear()
        c_dev_down_map.clear()
        c_calib_o_map.clear()
        c_dev_o_map.clear()
        gc.collect()
    finally:
        if compute_device == "cuda":
            torch.cuda.empty_cache()

    sec_shards = _index_secondary_shards(sec_dir)
    stats = {
        "edited_tensors": 0,
        "subspace_projected_tensors": 0,
        "retinal_zca_tensors": 0,
        "mlp_gamma_tensors": 0,
        "clipped_tensors": 0,
        "skipped_tensors": 0,
    }
    rel_norms: list[float] = []

    def _read_sec(key: str) -> Any:
        shard_path = sec_shards.get(key)
        if shard_path is None:
            return None
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            return sf.get_tensor(key)

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        if "embed_tokens" in key or "lm_head" in key:
            if embed_alpha == 0.0:
                stats["skipped_tensors"] += 1
                return tensor
            w_sec = _read_sec(key)
            if w_sec is None or w_sec.shape != tensor.shape:
                stats["skipped_tensors"] += 1
                return tensor
            out, rel_n, clipped = _chunked_embed_delta(
                tensor, w_sec, embed_alpha, max_rel_norm, orig_dtype
            )
            del w_sec
            stats["edited_tensors"] += 1
            if clipped:
                stats["clipped_tensors"] += 1
            rel_norms.append(rel_n)
            return out, True

        m = _LAYER_KEY_RE.match(key)
        if m is None:
            stats["skipped_tensors"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)
        if not (layer_start <= layer_idx <= layer_end):
            stats["skipped_tensors"] += 1
            return tensor

        is_down = rest == "mlp.down_proj.weight" and layer_idx in m_down
        is_gate_up = (
            rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight")
            and layer_idx in m_down
            and gate_up_scale != 0.0
        )
        is_o = rest == "self_attn.o_proj.weight" and layer_idx in m_o
        is_qkv = (
            rest in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
            and qkv_alpha != 0.0
        )
        is_norm = (
            rest in ("input_layernorm.weight", "post_attention_layernorm.weight")
            and norm_alpha != 0.0
        )
        is_bias = rest.endswith(".bias") and bias_alpha != 0.0

        needs_delta = is_down or is_gate_up or is_o or is_qkv or is_norm or is_bias
        needs_retinal = (
            retinal_beta > 0.0
            and rest in ("self_attn.o_proj.weight", "mlp.up_proj.weight")
            and tensor.ndim == 2
        )
        needs_mlp_gamma = (
            mlp_gamma != 1.0
            and rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
            and tensor.ndim == 2
        )

        if not needs_delta and not needs_retinal and not needs_mlp_gamma:
            stats["skipped_tensors"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        w_curr = w_orig.clone()
        w_norm = float(torch.linalg.vector_norm(w_orig).item())
        edited = False

        if needs_delta:
            w_sec = _read_sec(key)
            if w_sec is not None and w_sec.shape == tensor.shape:
                dw = w_orig - w_sec.to(torch.float32)
                del w_sec
                dw_eff: Any = None
                if is_down:
                    dw_eff = mlp_alpha * (dw @ m_down[layer_idx])
                    if need_calib_proj and layer_idx in p_calib_down:
                        dw_eff = dw_eff - calib_suppress * (dw @ p_calib_down[layer_idx])
                    stats["subspace_projected_tensors"] += 1
                elif is_gate_up:
                    eff_scale = mlp_alpha * gate_up_scale
                    dw_eff = eff_scale * (m_down[layer_idx] @ dw)
                    if need_calib_proj and layer_idx in p_calib_down:
                        dw_eff = dw_eff - (calib_suppress * gate_up_scale) * (
                            p_calib_down[layer_idx] @ dw
                        )
                    stats["subspace_projected_tensors"] += 1
                elif is_o:
                    dw_eff = attn_alpha * (dw @ m_o[layer_idx])
                    if need_calib_proj and layer_idx in p_calib_o:
                        dw_eff = dw_eff - calib_suppress * (dw @ p_calib_o[layer_idx])
                    stats["subspace_projected_tensors"] += 1
                elif is_qkv:
                    dw_eff = qkv_alpha * dw
                elif is_norm:
                    dw_eff = norm_alpha * dw
                elif is_bias:
                    dw_eff = bias_alpha * dw

                del dw
                if dw_eff is not None:
                    dw_norm = float(torch.linalg.vector_norm(dw_eff).item())
                    if w_norm > 0.0 and dw_norm > max_rel_norm * w_norm:
                        dw_eff = dw_eff * ((max_rel_norm * w_norm) / dw_norm)
                    w_curr = w_orig + dw_eff
                    edited = True
                    del dw_eff

        if needs_retinal:
            w_curr = _apply_retinal_zca(w_curr, retinal_beta, retinal_eps)
            stats["retinal_zca_tensors"] += 1
            edited = True

        if needs_mlp_gamma:
            w_curr = _apply_spectral_gamma(w_curr, mlp_gamma)
            stats["mlp_gamma_tensors"] += 1
            edited = True

        if not edited:
            del w_orig, w_curr
            stats["skipped_tensors"] += 1
            return tensor

        total_delta = w_curr - w_orig
        delta_norm = float(torch.linalg.vector_norm(total_delta).item())
        if w_norm > 0.0 and delta_norm > max_rel_norm * w_norm:
            scale = (max_rel_norm * w_norm) / delta_norm
            w_curr = w_orig + total_delta * scale
            delta_norm = max_rel_norm * w_norm
            stats["clipped_tensors"] += 1

        rel_norms.append(delta_norm / w_norm if w_norm > 0.0 else 0.0)
        stats["edited_tensors"] += 1
        del w_orig, total_delta
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "subspace_nullspace_sft"
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["subspace_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    summary["layer_diagnostics"] = layer_diags
    return summary
