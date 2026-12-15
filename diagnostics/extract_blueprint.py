"""Extract basis-invariant cross-size geometric blueprints from a safetensors checkpoint.

Streams shards one tensor at a time using ``compute_gram_svd`` for large matrices
(``max(m, n) > 4096``) so even 7B/14B checkpoints stay well under 3 GB RAM.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transforms._streaming import compute_gram_svd, list_weight_files  # noqa: E402

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_TARGET_MODULE_RESTS: dict[str, str] = {
    "self_attn.o_proj.weight": "o_proj",
    "self_attn.v_proj.weight": "v_proj",
    "mlp.gate_proj.weight": "gate_proj",
    "mlp.up_proj.weight": "up_proj",
    "mlp.down_proj.weight": "down_proj",
}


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


def compute_sv_alpha(s: Any) -> float:
    """Compute middle-spectrum log-log power-law slope over indices [0.05*n : 0.85*n]."""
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


def _module_signature(w_fp32: Any, mod_name: str) -> dict[str, float]:
    import torch

    m, n = w_fp32.shape
    if max(m, n) > 4096:
        s = compute_gram_svd(w_fp32, compute_uv=False)
    else:
        s = torch.linalg.svdvals(w_fp32)

    frob_norm = float(torch.linalg.vector_norm(s).item())
    s_sq = s * s
    total_e = s_sq.sum().clamp(min=1e-12)
    p = s_sq / total_e
    p_pos = p[p > 1e-12]
    entropy = float((-(p_pos * p_pos.log()).sum()).item()) if p_pos.numel() > 0 else 0.0
    eff_rank_ratio = math.exp(entropy) / float(max(min(m, n), 1))
    top1_energy = float((s_sq[0] / total_e).item()) if s.numel() > 0 else 0.0
    sv_alpha = compute_sv_alpha(s)

    sig: dict[str, float] = {
        "frob_norm": round(frob_norm, 6),
        "eff_rank_ratio": round(eff_rank_ratio, 6),
        "top1_energy": round(top1_energy, 6),
        "sv_alpha": round(sv_alpha, 6),
    }

    if mod_name == "o_proj" and m == n:
        w_sym = 0.5 * (w_fp32 + w_fp32.T)
        w_skew = 0.5 * (w_fp32 - w_fp32.T)
        n_sym = float(torch.linalg.vector_norm(w_sym).item())
        n_skew = float(torch.linalg.vector_norm(w_skew).item())
        sig["hodge_skew_ratio"] = round(n_skew / (n_sym + 1e-12), 6)
        del w_sym, w_skew

    del s, s_sq, p, p_pos
    return sig


def _swiglu_signature(
    gate_fp32: Any,
    up_fp32: Any,
    down_fp32: Any,
    o_frob: float,
) -> dict[str, float]:
    import torch

    g_norms = torch.linalg.vector_norm(gate_fp32, dim=1)
    u_norms = torch.linalg.vector_norm(up_fp32, dim=1)
    d_norms = torch.linalg.vector_norm(down_fp32, dim=0)

    gu_cos = (gate_fp32 * up_fp32).sum(dim=1) / (g_norms * u_norms + 1e-12)
    du_cos = (down_fp32 * up_fp32.T).sum(dim=0) / (d_norms * u_norms + 1e-12)

    d_mean = d_norms.mean()
    d_std = d_norms.std(unbiased=False)
    d_kurt = float((((d_norms - d_mean) / (d_std + 1e-12)) ** 4).mean().item())
    down_frob = float(torch.linalg.vector_norm(down_fp32).item())

    out = {
        "gu_cos_mean": round(float(gu_cos.mean().item()), 6),
        "gu_cos_std": round(float(gu_cos.std(unbiased=False).item()), 6),
        "du_cos_mean": round(float(du_cos.mean().item()), 6),
        "du_cos_std": round(float(du_cos.std(unbiased=False).item()), 6),
        "down_col_norm_kurtosis": round(d_kurt, 6),
        "attn_mlp_frob_ratio": round(o_frob / (down_frob + 1e-12), 6),
    }
    del g_norms, u_norms, d_norms, gu_cos, du_cos, d_mean, d_std
    return out


def extract_blueprint(model_dir: Path, out_json: Path | None = None) -> dict[str, Any]:
    """Stream safetensors shards in ``model_dir`` and extract per-layer geometric blueprint."""
    import torch
    from safetensors import safe_open

    base_path = Path(model_dir)
    key_map = _index_shards(base_path)

    layer_indices: set[int] = set()
    for key in key_map:
        m = _LAYER_RE.match(key)
        if m is not None:
            layer_indices.add(int(m.group(1)))

    if not layer_indices:
        raise ValueError(f"No model.layers.{{l}}.* tensors found in {base_path}")

    num_layers = max(layer_indices) + 1
    layer_modules: dict[int, dict[str, dict[str, float]]] = {
        idx: {} for idx in sorted(layer_indices)
    }

    with torch.no_grad():
        for shard_path in list_weight_files(base_path):
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    m = _LAYER_RE.match(key)
                    if m is None:
                        continue
                    layer_idx = int(m.group(1))
                    rest = m.group(2)
                    mod_name = _TARGET_MODULE_RESTS.get(rest)
                    if mod_name is None:
                        continue
                    t = f.get_tensor(key).clone()
                    if t.ndim != 2:
                        del t
                        continue
                    w_fp32 = t.to(torch.float32)
                    del t
                    layer_modules[layer_idx][mod_name] = _module_signature(w_fp32, mod_name)
                    del w_fp32
            gc.collect()

        layers_out: list[dict[str, Any]] = []
        with contextlib.ExitStack() as stack:
            open_handles = {
                shard_path: stack.enter_context(
                    safe_open(str(shard_path), framework="pt", device="cpu")
                )
                for shard_path in list_weight_files(base_path)
            }

            for layer_idx in sorted(layer_indices):
                mods = layer_modules[layer_idx]
                z = round(layer_idx / float(max(num_layers - 1, 1)), 6)
                entry: dict[str, Any] = {
                    "layer": layer_idx,
                    "z": z,
                    "modules": mods,
                }

                g_key = f"model.layers.{layer_idx}.mlp.gate_proj.weight"
                u_key = f"model.layers.{layer_idx}.mlp.up_proj.weight"
                d_key = f"model.layers.{layer_idx}.mlp.down_proj.weight"
                g_shard = key_map.get(g_key)
                u_shard = key_map.get(u_key)
                d_shard = key_map.get(d_key)

                if g_shard is not None and u_shard is not None and d_shard is not None:
                    gate_raw = open_handles[g_shard].get_tensor(g_key).clone()
                    up_raw = open_handles[u_shard].get_tensor(u_key).clone()
                    down_raw = open_handles[d_shard].get_tensor(d_key).clone()
                    if gate_raw.ndim == 2 and up_raw.ndim == 2 and down_raw.ndim == 2:
                        o_frob = mods.get("o_proj", {}).get("frob_norm", 0.0)
                        gate_fp32 = gate_raw.to(torch.float32)
                        up_fp32 = up_raw.to(torch.float32)
                        down_fp32 = down_raw.to(torch.float32)
                        del gate_raw, up_raw, down_raw
                        entry["swiglu"] = _swiglu_signature(
                            gate_fp32, up_fp32, down_fp32, o_frob=o_frob
                        )
                        del gate_fp32, up_fp32, down_fp32
                    else:
                        del gate_raw, up_raw, down_raw

                layers_out.append(entry)
                gc.collect()
        gc.collect()

    blueprint: dict[str, Any] = {
        "model_dir": str(base_path),
        "num_layers": num_layers,
        "layers": layers_out,
    }
    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(blueprint, indent=2) + "\n", encoding="utf-8")
    return blueprint


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract geometric blueprint from a checkpoint.")
    parser.add_argument("--model-dir", required=True, help="Path to safetensors checkpoint dir.")
    parser.add_argument("--out-json", required=True, help="Output JSON path.")
    args = parser.parse_args()

    extract_blueprint(Path(args.model_dir), Path(args.out_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
