"""Cross-Domain Paradigm A: Unembedding-Dual Vocabulary-Manifold Weight Surgery.

Exploits the exact residual-to-logit duality of tied-embedding Transformers
(``logits(h) = E @ RMSNorm(h) ~ (E * diag(gamma)) @ h``) purely by reading
the checkpoint's own ``model.embed_tokens.weight``, ``model.norm.weight``, and
``tokenizer.json`` — zero SGD, zero forward passes, zero validation leakage:

1. Computes the effective unembedding Gram matrix
   ``G = (E * gamma)^T (E * gamma)`` in memory-safe chunks and extracts the
   top-``fluency_k`` (default ``64``) general-language principal subspace
   ``U_fl`` to keep fluency/perplexity strictly invariant.
2. Resolves exact single-token IDs (``len(encode(v)) == 1``) for generic
   formatting/boilerplate tokens (``fence_words``: markdown code fences,
   headers, verbose filler) and crisp symbolic/logical/structured tokens
   (``sym_words``: digits, arithmetic/logic operators, JSON brackets, booleans).
3. Constructs three **mutually orthogonal** orthonormal bases:
   ``U_fl`` (fluency), ``U_S`` (symbolic, ``U_S perp U_fl``), and
   ``U_F`` (fence/boilerplate, ``U_F perp U_fl`` and ``U_F perp U_S``).
4. On target ``o_proj`` / ``down_proj`` weights in ``target_layers`` (default
   ``16..25``, strictly protecting ``L26 o_proj``, ``q_proj``, ``k_proj``,
   ``v_proj``, and LayerNorms), applies Frobenius-conserving dual projection:
   ``W_new = W - alpha_fence * U_F (U_F^T W) + alpha_sym * U_S (U_S^T W)``,
   rescaled to exact ``||W||_F``.

Enforces per-tensor ``max_rel_norm`` (default ``0.15``), preserves ``bfloat16``
and multi-shard layout via ``stream_transform_checkpoint``, and is an exact
bit-for-bit identity at defaults (``alpha_fence=0.0, alpha_sym=0.0,
final_norm_scale=1.0``).
"""

from __future__ import annotations

import gc
import math
import re
from pathlib import Path
from typing import Any

from transforms._streaming import list_weight_files, stream_transform_checkpoint

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_ALLOWED_MODULES: frozenset[str] = frozenset({"o_proj", "down_proj"})

DEFAULT_FENCE_WORDS: list[str] = [
    "```", "```json", "json", "markdown", "**", "###", "##",
    "Explanation", "Reasoning", "Note", "Therefore", "However",
    "Sure", "Here", "Let", "Given", "Certainly", "Below", "Following",
    "\n\n", ":\n\n", "```python", "```csv", "```text",
]

DEFAULT_SYM_WORDS: list[str] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "=", "+", "-", "*", "/", "<", ">", ",", ":", ";",
    "{", "}", "[", "]", "\"", "'", "true", "false",
    "YES", "NO", "yes", "no", "if", "else", "and", "or", "not",
    "swap", "Swap", "Step", "step", "sort", "order", "final", "####",
]

DEFAULTS: dict[str, Any] = {
    "target_layers": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    "target_modules": ["o_proj", "down_proj"],
    "fluency_k": 64,
    "fence_rank": 12,
    "sym_rank": 16,
    "alpha_fence": 0.0,
    "alpha_sym": 0.0,
    "fence_words": None,
    "sym_words": None,
    "fence_token_ids": None,
    "sym_token_ids": None,
    "final_norm_scale": 1.0,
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


def _as_int(value: Any, name: str, min_val: int = 0) -> int:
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


def _resolve_single_token_ids(
    base_dir: Path,
    vocab_size: int,
    words: list[str],
    explicit_ids: list[int] | None,
) -> list[int]:
    if explicit_ids is not None:
        return sorted({int(i) for i in explicit_ids if 0 <= int(i) < vocab_size})

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    ids: set[int] = set()
    for w in words:
        for variant in (w, " " + w, "\n" + w):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and 0 <= enc[0] < vocab_size:
                ids.add(int(enc[0]))
    return sorted(ids)


def _build_orthogonal_subspaces(
    base_dir: Path,
    key_map: dict[str, Path],
    fluency_k: int,
    fence_rank: int,
    sym_rank: int,
    fence_words: list[str],
    sym_words: list[str],
    fence_token_ids: list[int] | None,
    sym_token_ids: list[int] | None,
) -> tuple[Any | None, Any | None, dict[str, Any]]:
    import torch

    e_raw = _read_tensor(key_map, "model.embed_tokens.weight")
    if e_raw is None or e_raw.ndim != 2:
        raise FileNotFoundError("model.embed_tokens.weight not found or not 2D in checkpoint.")
    gamma_raw = _read_tensor(key_map, "model.norm.weight")
    vocab_size, d_model = int(e_raw.shape[0]), int(e_raw.shape[1])
    if gamma_raw is not None and gamma_raw.ndim == 1 and int(gamma_raw.shape[0]) == d_model:
        gamma = gamma_raw.to(torch.float32)
    else:
        gamma = torch.ones(d_model, dtype=torch.float32)
    del gamma_raw

    f_ids = _resolve_single_token_ids(base_dir, vocab_size, fence_words, fence_token_ids)
    s_ids = _resolve_single_token_ids(base_dir, vocab_size, sym_words, sym_token_ids)
    overlap = set(f_ids) & set(s_ids)
    if overlap:
        f_ids = [i for i in f_ids if i not in overlap]
        s_ids = [i for i in s_ids if i not in overlap]

    # Chunked Gram matrix G = E_eff^T E_eff to stay lean in CPU RAM.
    u_fl = None
    k_fl = min(fluency_k, d_model - 1) if fluency_k > 0 else 0
    if k_fl > 0:
        gram = torch.zeros((d_model, d_model), dtype=torch.float64)
        chunk_rows = 8192
        for start in range(0, vocab_size, chunk_rows):
            end = min(start + chunk_rows, vocab_size)
            blk = e_raw[start:end].to(torch.float32) * gamma.unsqueeze(0)
            gram.add_((blk.T @ blk).to(torch.float64))
            del blk
        gram = 0.5 * (gram + gram.T)
        _, evecs = torch.linalg.eigh(gram)
        u_fl = evecs.flip(1)[:, :k_fl].to(torch.float32).contiguous()
        del gram, evecs

    f_mat = (e_raw[f_ids].to(torch.float32) * gamma.unsqueeze(0)) if f_ids else None
    s_mat = (e_raw[s_ids].to(torch.float32) * gamma.unsqueeze(0)) if s_ids else None
    del e_raw, gamma
    gc.collect()

    u_sym = None
    if s_mat is not None and sym_rank > 0 and s_mat.shape[0] > 0:
        if u_fl is not None:
            s_mat = s_mat - (s_mat @ u_fl) @ u_fl.T
        _, s_vals, vh_s = torch.linalg.svd(s_mat, full_matrices=False)
        keep_s = int((s_vals > 1e-8).sum().item())
        r_s = min(sym_rank, keep_s)
        if r_s > 0:
            u_sym = vh_s[:r_s, :].T.contiguous()
        del s_vals, vh_s
    del s_mat

    u_fence = None
    if f_mat is not None and fence_rank > 0 and f_mat.shape[0] > 0:
        if u_fl is not None:
            f_mat = f_mat - (f_mat @ u_fl) @ u_fl.T
        if u_sym is not None:
            f_mat = f_mat - (f_mat @ u_sym) @ u_sym.T
        _, s_vals, vh_f = torch.linalg.svd(f_mat, full_matrices=False)
        keep_f = int((s_vals > 1e-8).sum().item())
        r_f = min(fence_rank, keep_f)
        if r_f > 0:
            u_fence = vh_f[:r_f, :].T.contiguous()
        del s_vals, vh_f
    del f_mat, u_fl

    meta = {
        "vocab_size": vocab_size,
        "hidden_size": d_model,
        "fluency_k": k_fl,
        "num_fence_tokens": len(f_ids),
        "num_sym_tokens": len(s_ids),
        "fence_subspace_rank": int(u_fence.shape[1]) if u_fence is not None else 0,
        "sym_subspace_rank": int(u_sym.shape[1]) if u_sym is not None else 0,
    }
    return u_fence, u_sym, meta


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
    """Apply fluency-orthogonal unembedding-dual vocabulary manifold weight surgery."""
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    target_layers = _as_int_set(p["target_layers"], "target_layers")
    target_modules = {str(m) for m in p["target_modules"]}
    bad_mods = target_modules - _ALLOWED_MODULES
    if bad_mods:
        raise ValueError(
            f"Unsupported target_modules {sorted(bad_mods)}; allowed: {sorted(_ALLOWED_MODULES)}"
        )

    fluency_k = _as_int(p["fluency_k"], "fluency_k", min_val=0)
    fence_rank = _as_int(p["fence_rank"], "fence_rank", min_val=0)
    sym_rank = _as_int(p["sym_rank"], "sym_rank", min_val=0)
    alpha_fence = _as_finite_float(p["alpha_fence"], "alpha_fence", min_val=0.0, max_val=1.0)
    alpha_sym = _as_finite_float(p["alpha_sym"], "alpha_sym", min_val=0.0, max_val=1.0)
    final_norm_scale = _as_finite_float(
        p["final_norm_scale"], "final_norm_scale", min_val=0.0, strict_gt=True
    )
    max_rel_norm = _as_finite_float(p["max_rel_norm"], "max_rel_norm", min_val=0.0)

    fence_words = list(p["fence_words"]) if p["fence_words"] is not None else list(DEFAULT_FENCE_WORDS)
    sym_words = list(p["sym_words"]) if p["sym_words"] is not None else list(DEFAULT_SYM_WORDS)
    fence_token_ids = list(p["fence_token_ids"]) if p["fence_token_ids"] is not None else None
    sym_token_ids = list(p["sym_token_ids"]) if p["sym_token_ids"] is not None else None

    base_path = Path(base_dir)
    do_dual_any = (alpha_fence > 0.0 or alpha_sym > 0.0) and bool(target_layers) and bool(target_modules)
    do_norm_any = final_norm_scale != 1.0

    u_fence = None
    u_sym = None
    subspace_meta: dict[str, Any] = {}
    if do_dual_any:
        key_map = _index_shards(base_path)
        u_fence, u_sym, subspace_meta = _build_orthogonal_subspaces(
            base_dir=base_path,
            key_map=key_map,
            fluency_k=fluency_k,
            fence_rank=fence_rank if alpha_fence > 0.0 else 0,
            sym_rank=sym_rank if alpha_sym > 0.0 else 0,
            fence_words=fence_words,
            sym_words=sym_words,
            fence_token_ids=fence_token_ids,
            sym_token_ids=sym_token_ids,
        )
        del key_map

    stats: dict[str, int] = {
        "dual_edited": 0,
        "final_norm_scaled": 0,
        "clipped": 0,
        "skipped": 0,
    }
    rel_norms: list[float] = []

    @torch.no_grad()
    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del orig_dtype
        if key == "model.norm.weight":
            if do_norm_any:
                w_orig = tensor.to(torch.float32)
                w_curr, rel_norm, clipped = _apply_trust_region(
                    w_orig, w_orig * final_norm_scale, max_rel_norm=max_rel_norm
                )
                if clipped:
                    stats["clipped"] += 1
                rel_norms.append(rel_norm)
                stats["final_norm_scaled"] += 1
                del w_orig
                return w_curr
            stats["skipped"] += 1
            return tensor

        if not do_dual_any or (u_fence is None and u_sym is None):
            stats["skipped"] += 1
            return tensor

        m = _LAYER_RE.match(key)
        if m is None or tensor.ndim != 2:
            stats["skipped"] += 1
            return tensor

        layer_idx = int(m.group(1))
        rest = m.group(2)
        mod_name = None
        if rest == "self_attn.o_proj.weight":
            mod_name = "o_proj"
        elif rest == "mlp.down_proj.weight":
            mod_name = "down_proj"

        if mod_name is None or layer_idx not in target_layers or mod_name not in target_modules:
            stats["skipped"] += 1
            return tensor

        w_orig = tensor.to(torch.float32)
        orig_frob = float(torch.linalg.vector_norm(w_orig).item())
        if orig_frob <= 1e-12:
            del w_orig
            stats["skipped"] += 1
            return tensor

        w_curr = w_orig.clone()
        if u_fence is not None and alpha_fence > 0.0 and u_fence.shape[0] == w_orig.shape[0]:
            w_curr.sub_(alpha_fence * (u_fence @ (u_fence.T @ w_orig)))
        if u_sym is not None and alpha_sym > 0.0 and u_sym.shape[0] == w_orig.shape[0]:
            w_curr.add_(alpha_sym * (u_sym @ (u_sym.T @ w_orig)))

        new_frob = float(torch.linalg.vector_norm(w_curr).item())
        if new_frob <= 1e-12:
            del w_orig, w_curr
            stats["skipped"] += 1
            return tensor
        w_curr.mul_(orig_frob / new_frob)

        w_curr, rel_norm, clipped = _apply_trust_region(
            w_orig, w_curr, max_rel_norm=max_rel_norm
        )
        if clipped:
            stats["clipped"] += 1
        rel_norms.append(rel_norm)
        stats["dual_edited"] += 1
        del w_orig
        return w_curr

    summary = stream_transform_checkpoint(
        base_dir=base_path,
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    del u_fence, u_sym
    gc.collect()

    summary["transform"] = "vocab_manifold_surgery"
    summary["params"] = {
        "target_layers": sorted(target_layers),
        "target_modules": sorted(target_modules),
        "fluency_k": fluency_k,
        "fence_rank": fence_rank,
        "sym_rank": sym_rank,
        "alpha_fence": alpha_fence,
        "alpha_sym": alpha_sym,
        "final_norm_scale": final_norm_scale,
        "max_rel_norm": max_rel_norm,
    }
    summary["subspace_meta"] = subspace_meta
    summary["vocab_stats"] = stats
    summary["rel_delta_norm"] = {
        "mean": round(sum(rel_norms) / len(rel_norms), 6) if rel_norms else 0.0,
        "max": round(max(rel_norms), 6) if rel_norms else 0.0,
    }
    return summary
