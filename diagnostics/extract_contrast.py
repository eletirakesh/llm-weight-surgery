"""Dev-only mechanistic activation-contrast extraction in the calibration null space (Theory 3b).

STRICTLY DEV-ONLY: reads only ``benchmark.CALIBRATION_PARAGRAPHS``, ``benchmark.get_dev_items()``
and an optional dev trace JSON.  Never imports or touches validation items.

Pass 1 (fluency covariance): forward ``CALIBRATION_PARAGRAPHS`` and, at each target layer's output
residual stream, accumulate ``C = X^T X`` (RMS-normalised rows, attention-sink position excluded).
The top ``calib_k`` eigenvectors form the fluency basis ``U_calib[l]``.  Also records the mean
inputs of ``o_proj`` / ``down_proj`` (used later to realise a steering vector as a weight outer
product) and the typical residual norm.

Pass 2 (dev contrast): for failed dev items, compare mean-pooled residuals of
(a) prompt + clean/concise continuation cue vs (b) prompt + the baseline's actual failed response
prefix.  Per-layer contrast vectors are projected onto the exact calibration null space
``I - U U^T`` and compressed to a mean direction plus top ``contrast_rank`` difference directions.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DIAGNOSTICS_DIR, configure_cpu_env, get_ram_stats, load_runtime_config

DEFAULT_LAYERS = "12,13,14,15,16,17,18,19,20,21,22"
_FENCE_LINE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*$")


def _parse_layers(spec: str) -> list[int]:
    layers = sorted({int(x.strip()) for x in spec.split(",") if x.strip()})
    if not layers:
        raise ValueError("--layers must contain at least one layer index")
    return layers


def _clean_format(text: str) -> str:
    """Strip markdown fences / bold / header markers while keeping the content."""
    lines = [ln for ln in text.splitlines() if not _FENCE_LINE_RE.match(ln)]
    out = "\n".join(lines).replace("**", "").replace("\\(", "").replace("\\)", "")
    return out.strip()


def _clean_cue(item: dict[str, Any], failed_response: str) -> str | None:
    """Return the clean/concise continuation cue for an item, or None to skip it."""
    cat = str(item.get("category", ""))
    if cat in ("math", "logic", "state"):
        return "Step 1:"
    if cat == "instruction":
        cleaned = _clean_format(failed_response)
        if cleaned and cleaned != failed_response.strip():
            return cleaned
        if "json" in str(item.get("prompt", "")).lower():
            return "{"
        return None
    return "Step 1:"


def _load_failed_responses(traces_json: Path | None, valid_ids: set[str]) -> dict[str, str]:
    if traces_json is None:
        return {}
    raw = json.loads(traces_json.read_text(encoding="utf-8"))
    traces = raw.get("traces") if isinstance(raw, dict) else raw
    if not isinstance(traces, list):
        return {}
    out: dict[str, str] = {}
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("id"))
        if tid in valid_ids and not tr.get("passed", False) and isinstance(tr.get("response"), str):
            if tr["response"].strip():
                out[tid] = tr["response"]
    return out


def _top_eigvecs(cov: Any, k: int) -> Any:
    import torch

    evals, evecs = torch.linalg.eigh(cov.to(torch.float64))
    k = min(k, evecs.shape[1])
    return evecs[:, -k:].flip(1).to(torch.float32).contiguous(), evals.flip(0)[:k].to(torch.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dev-only calibration-null-space activation contrast extractor.")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--traces-json", default=str(DIAGNOSTICS_DIR / "baseline_dev_traces.json"))
    parser.add_argument("--out-pt", default=str(DIAGNOSTICS_DIR / "contrast_artifact.pt"))
    parser.add_argument("--layers", default=DEFAULT_LAYERS)
    parser.add_argument("--calib-k", type=int, default=64)
    parser.add_argument("--contrast-rank", type=int, default=8)
    parser.add_argument("--prefix-tokens", type=int, default=24, help="Max continuation tokens pooled per side.")
    parser.add_argument("--no-row-norm", action="store_true", help="Do not RMS-normalise rows for the covariance.")
    args = parser.parse_args(argv)

    configure_cpu_env()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmark import CALIBRATION_PARAGRAPHS, format_prompt, get_dev_items

    from config import BASE_MODEL_DIR

    cfg = load_runtime_config()
    dtype_str = args.dtype or str(cfg.get("eval_dtype", "float32"))
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_str]
    model_dir = Path(args.model_dir) if args.model_dir else BASE_MODEL_DIR
    layers = _parse_layers(args.layers)
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    has_chat_tmpl = bool(getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch_dtype, low_cpu_mem_usage=True, trust_remote_code=False
    )
    model.eval()
    core = getattr(model, "model", model)
    n_layers = len(core.layers)
    bad = [l for l in layers if not (0 <= l < n_layers - 1)]
    if bad:
        raise ValueError(f"Layers {bad} out of range for residual capture (valid 0..{n_layers - 2}).")
    d_model = int(model.config.hidden_size)

    # Forward pre-hooks capture mean module inputs for the steering outer product.
    capture: dict[str, dict[int, Any]] = {"o": {}, "down": {}}
    hooks: list[Any] = []

    def _mk(kind: str, l_idx: int):
        def _hook(_m: Any, inputs: tuple[Any, ...]) -> None:
            capture[kind][l_idx] = inputs[0].detach()

        return _hook

    for l in layers:
        layer = core.layers[l]
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(_mk("o", l)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(_mk("down", l)))

    def _forward_hidden(input_ids: Any) -> Any:
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False, output_hidden_states=True).hidden_states

    # ---------------- Pass 1: calibration covariance ----------------
    cov = {l: torch.zeros(d_model, d_model, dtype=torch.float32) for l in layers}
    sum_o: dict[int, Any] = {}
    sum_down: dict[int, Any] = {}
    norm_sum = {l: 0.0 for l in layers}
    count = 0
    for para in CALIBRATION_PARAGRAPHS:
        ids = tokenizer(para, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if ids.shape[1] < 3:
            continue
        hs = _forward_hidden(ids)
        for l in layers:
            x = hs[l + 1][0, 1:, :].to(torch.float32)  # drop attention-sink position 0
            norm_sum[l] += float(torch.linalg.vector_norm(x, dim=-1).sum().item())
            if not args.no_row_norm:
                x = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
            cov[l] += x.T @ x
            ao = capture["o"][l][0, 1:, :].to(torch.float32).sum(dim=0)
            ad = capture["down"][l][0, 1:, :].to(torch.float32).sum(dim=0)
            sum_o[l] = ao if l not in sum_o else sum_o[l] + ao
            sum_down[l] = ad if l not in sum_down else sum_down[l] + ad
            del x, ao, ad
        count += int(ids.shape[1] - 1)
        del hs
        capture["o"].clear()
        capture["down"].clear()
        gc.collect()
    if count == 0:
        raise RuntimeError("No calibration tokens processed.")

    for h in hooks:
        h.remove()
    hooks.clear()
    capture["o"].clear()
    capture["down"].clear()

    u_calib: dict[int, Any] = {}
    calib_evals: dict[int, Any] = {}
    for l in layers:
        cov[l] /= float(count)
        u_calib[l], calib_evals[l] = _top_eigvecs(cov[l], args.calib_k)
    del cov
    mu_o = {l: (sum_o[l] / count).contiguous() for l in layers}
    mu_down = {l: (sum_down[l] / count).contiguous() for l in layers}
    resid_norm = {l: norm_sum[l] / count for l in layers}
    del sum_o, sum_down
    gc.collect()

    # ---------------- Pass 2: dev mechanistic contrast ----------------
    dev_items = get_dev_items()
    valid_ids = {str(it["id"]) for it in dev_items}
    failed = _load_failed_responses(Path(args.traces_json) if args.traces_json else None, valid_ids)

    diffs: dict[int, list[Any]] = {l: [] for l in layers}
    used_ids: list[str] = []
    skipped_ids: list[str] = []
    for item in dev_items:
        iid = str(item["id"])
        if iid not in failed:
            continue
        resp = failed[iid]
        cue = _clean_cue(item, resp)
        if cue is None:
            skipped_ids.append(iid)
            continue
        prompt_text = format_prompt(tokenizer, item)
        p_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=not has_chat_tmpl)["input_ids"]
        n_p = int(p_ids.shape[1])

        def _side(text: str) -> list[Any] | None:
            c_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][:, : args.prefix_tokens]
            if c_ids.shape[1] == 0:
                return None
            full = torch.cat([p_ids, c_ids], dim=1)
            hs = _forward_hidden(full)
            pooled = [hs[l + 1][0, n_p:, :].to(torch.float32).mean(dim=0) for l in layers]
            del hs
            return pooled

        good = _side(cue)
        bad_side = _side(resp)
        if good is None or bad_side is None:
            skipped_ids.append(iid)
            continue
        for l, g, b in zip(layers, good, bad_side):
            diffs[l].append(g - b)
        used_ids.append(iid)
        gc.collect()

    for h in hooks:
        h.remove()
    del model, tokenizer
    gc.collect()

    if not used_ids:
        raise RuntimeError("No usable failed dev items for contrast (check --traces-json).")

    artifact: dict[str, Any] = {
        "meta": {
            "model_dir": str(model_dir),
            "dtype": dtype_str,
            "layers": layers,
            "calib_k": args.calib_k,
            "contrast_rank": args.contrast_rank,
            "d_model": d_model,
            "row_norm": not args.no_row_norm,
            "calib_tokens": count,
            "dev_items_used": used_ids,
            "dev_items_skipped": skipped_ids,
            "dev_only": True,
        },
        "layers": {},
    }
    summary_rows: list[dict[str, Any]] = []
    for l in layers:
        d_mat = torch.stack(diffs[l], dim=0)  # [n, d]
        delta = d_mat.mean(dim=0)
        proj_basis = u_calib[l]
        delta_null = delta - proj_basis @ (proj_basis.T @ delta)
        d_null = d_mat - (d_mat @ proj_basis) @ proj_basis.T
        r = max(1, min(args.contrast_rank, int(d_null.shape[0]), d_model))
        _, s, vh = torch.linalg.svd(d_null, full_matrices=False)
        dirs = vh[:r].clone()
        # Sign-align directions with the mean null-space contrast.
        signs = torch.sign(dirs @ delta_null)
        signs[signs == 0] = 1.0
        dirs = dirs * signs.unsqueeze(1)
        delta_norm = float(torch.linalg.vector_norm(delta).item())
        null_norm = float(torch.linalg.vector_norm(delta_null).item())
        total_e = float((d_mat * d_mat).sum().item())
        null_e = float((d_null * d_null).sum().item())
        artifact["layers"][l] = {
            "delta_null": delta_null.to(torch.float32).contiguous(),
            "dirs": dirs.to(torch.float32).contiguous(),
            "svals": s[:r].to(torch.float32).contiguous(),
            "mu_o": mu_o[l].to(torch.float32),
            "mu_down": mu_down[l].to(torch.float32),
            "resid_norm": float(resid_norm[l]),
            "delta_raw_norm": delta_norm,
            "delta_null_norm": null_norm,
            "null_energy_frac": null_e / total_e if total_e > 0 else 0.0,
            "calib_top_eval": float(calib_evals[l][0].item()),
            "calib_kth_eval": float(calib_evals[l][-1].item()),
        }
        summary_rows.append(
            {
                "layer": l,
                "delta_raw_norm": round(delta_norm, 4),
                "delta_null_norm": round(null_norm, 4),
                "null_energy_frac": round(null_e / total_e if total_e > 0 else 0.0, 4),
                "resid_norm": round(float(resid_norm[l]), 3),
                "top_sval": round(float(s[0].item()), 4),
            }
        )
    artifact["summary"] = summary_rows

    out_path = Path(args.out_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, str(out_path))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    ram = get_ram_stats()
    print(
        f"[contrast] layers={layers} used={len(used_ids)} skipped={len(skipped_ids)} "
        f"calib_tokens={count} artifact={out_path} ({size_mb:.2f} MB) "
        f"elapsed_s={time.perf_counter() - t0:.1f} peak_rss_mb={ram['peak_rss_mb']}"
    )
    for row in summary_rows:
        print(f"[contrast] {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
