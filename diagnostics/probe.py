"""Standalone dev-only weight spectral and activation/logit-lens diagnostics CLI."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    BASE_MODEL_DIR,
    DIAGNOSTICS_DIR,
    configure_cpu_env,
    get_ram_stats,
    load_runtime_config,
)
from transforms._streaming import compute_gram_svd, list_weight_files

_LINEAR_LAYER_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$"
)
_NORM_LAYER_RE = re.compile(
    r"^model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight$"
)


def _resolve_torch_dtype(dtype_str: str) -> Any:
    import torch

    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    key = dtype_str.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str!r}")
    return mapping[key]


def _mean_or_none(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 6)


def _compute_linear_spectral_stats(tensor: Any) -> dict[str, Any]:
    import torch

    w = tensor.detach().to(device="cpu", dtype=torch.float32)
    m, n = w.shape
    frob_norm = float(torch.linalg.vector_norm(w).item())

    if max(m, n) <= 8192:
        s = torch.linalg.svdvals(w)
    else:
        s = compute_gram_svd(w, compute_uv=False)
    del w

    s = torch.clamp(s, min=0.0)
    k = int(s.numel())
    s_sum = float(s.sum().item())
    s2 = s * s
    total_energy = float(s2.sum().item())

    if s_sum > 1e-12:
        p = s / s_sum
        valid_p = p > 1e-12
        entropy = float(-(p[valid_p] * torch.log(p[valid_p])).sum().item())
        effective_rank = math.exp(entropy)
    else:
        effective_rank = 0.0

    if total_energy > 1e-24:
        q = s2 / total_energy
        valid_q = q > 1e-24
        energy_entropy = float(-(q[valid_q] * torch.log(q[valid_q])).sum().item())
        energy_rank = math.exp(energy_entropy)
        top1_energy = float(s2[0].item() / total_energy)
        top10_energy = float(s2[: min(10, k)].sum().item() / total_energy)
    else:
        energy_rank = 0.0
        top1_energy = 0.0
        top10_energy = 0.0

    s_max = float(s[0].item()) if k > 0 else 0.0
    s_min = float(s[-1].item()) if k > 0 else 0.0
    min_dim = min(m, n)

    del s, s2
    return {
        "shape": [int(m), int(n)],
        "frob_norm": round(frob_norm, 6),
        "s_max": round(s_max, 6),
        "s_min": round(s_min, 6),
        "cond_ratio": round(s_max / max(s_min, 1e-12), 4),
        "effective_rank": round(effective_rank, 4),
        "norm_effective_rank": round(effective_rank / min_dim, 6) if min_dim > 0 else 0.0,
        "energy_rank": round(energy_rank, 4),
        "top1_energy": round(top1_energy, 6),
        "top10_energy": round(top10_energy, 6),
    }


def _compute_norm_stats(tensor: Any) -> dict[str, Any]:
    import torch

    v = tensor.detach().to(device="cpu", dtype=torch.float32).flatten()
    numel = max(int(v.numel()), 1)
    mean_val = float(v.mean().item())
    std_val = float(v.std(unbiased=False).item())
    min_val = float(v.min().item())
    max_val = float(v.max().item())
    l2_norm = float(torch.linalg.vector_norm(v).item())
    abs_v = torch.abs(v)
    abs_max = float(abs_v.max().item())
    frac_gt_2 = float((abs_v > 2.0).sum().item()) / numel
    frac_lt_0_1 = float((abs_v < 0.1).sum().item()) / numel
    del v, abs_v
    return {
        "dim": numel,
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "min": round(min_val, 6),
        "max": round(max_val, 6),
        "l2_norm": round(l2_norm, 6),
        "abs_max": round(abs_max, 6),
        "frac_gt_2": round(frac_gt_2, 6),
        "frac_lt_0_1": round(frac_lt_0_1, 6),
    }


def run_part_a_weight_spectral(model_dir: Path) -> dict[str, Any]:
    """Stream safetensors shard-by-shard and compute spectral + RMSNorm stats."""
    from safetensors import safe_open

    weight_files = list_weight_files(model_dir)
    by_layer: dict[str, dict[str, Any]] = {}
    module_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    model_norm_stats: dict[str, Any] | None = None
    inspected_tensors = 0

    for shard_path in weight_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for idx, key in enumerate(keys, start=1):
                lin_match = _LINEAR_LAYER_RE.match(key)
                norm_match = _NORM_LAYER_RE.match(key)
                if lin_match:
                    layer_idx, mod_name = lin_match.group(1), lin_match.group(2)
                    tensor = f.get_tensor(key)
                    stats = _compute_linear_spectral_stats(tensor)
                    del tensor
                    by_layer.setdefault(layer_idx, {})[mod_name] = stats
                    module_buckets[mod_name].append(stats)
                    inspected_tensors += 1
                elif norm_match:
                    layer_idx, norm_name = norm_match.group(1), norm_match.group(2)
                    tensor = f.get_tensor(key)
                    stats = _compute_norm_stats(tensor)
                    del tensor
                    by_layer.setdefault(layer_idx, {})[norm_name] = stats
                    module_buckets[norm_name].append(stats)
                    inspected_tensors += 1
                elif key == "model.norm.weight":
                    tensor = f.get_tensor(key)
                    model_norm_stats = _compute_norm_stats(tensor)
                    del tensor
                    inspected_tensors += 1

                if idx % 16 == 0:
                    gc.collect()
        gc.collect()

    ordered_layers = {k: by_layer[k] for k in sorted(by_layer.keys(), key=lambda x: int(x))}
    module_summary: dict[str, Any] = {}
    for mod_name, items in sorted(module_buckets.items()):
        if not items:
            continue
        if "effective_rank" in items[0]:
            eff_ranks = [x["effective_rank"] for x in items]
            norm_ranks = [x["norm_effective_rank"] for x in items]
            top1s = [x["top1_energy"] for x in items]
            top10s = [x["top10_energy"] for x in items]
            frobs = [x["frob_norm"] for x in items]
            module_summary[mod_name] = {
                "count": len(items),
                "mean_effective_rank": _mean_or_none(eff_ranks),
                "min_effective_rank": round(min(eff_ranks), 4),
                "max_effective_rank": round(max(eff_ranks), 4),
                "mean_norm_effective_rank": _mean_or_none(norm_ranks),
                "mean_top1_energy": _mean_or_none(top1s),
                "max_top1_energy": round(max(top1s), 6),
                "mean_top10_energy": _mean_or_none(top10s),
                "mean_frob_norm": _mean_or_none(frobs),
            }
        else:
            means = [x["mean"] for x in items]
            stds = [x["std"] for x in items]
            mins = [x["min"] for x in items]
            maxs = [x["max"] for x in items]
            l2s = [x["l2_norm"] for x in items]
            module_summary[mod_name] = {
                "count": len(items),
                "mean_of_means": _mean_or_none(means),
                "mean_of_stds": _mean_or_none(stds),
                "global_min": round(min(mins), 6),
                "global_max": round(max(maxs), 6),
                "mean_l2_norm": _mean_or_none(l2s),
            }

    return {
        "num_layers": len(ordered_layers),
        "inspected_tensors": inspected_tensors,
        "module_summary": module_summary,
        "model_norm": model_norm_stats,
        "by_layer": ordered_layers,
    }


def _load_dev_trace_status(traces_json: Path | None, valid_dev_ids: set[str]) -> dict[str, bool]:
    """Read optional dev traces JSON and map dev item ID -> passed bool (strictly dev-only)."""
    if traces_json is None:
        return {}
    if not traces_json.is_file():
        raise FileNotFoundError(f"Traces JSON not found: {traces_json}")

    raw = json.loads(traces_json.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        traces = raw.get("traces")
        if traces is None and isinstance(raw.get("dev"), dict):
            traces = raw["dev"].get("traces")
    elif isinstance(raw, list):
        traces = raw
    else:
        raise ValueError(f"Unsupported traces JSON structure in {traces_json}")

    if not isinstance(traces, list):
        return {}

    status_map: dict[str, bool] = {}
    for entry in traces:
        if not isinstance(entry, dict):
            continue
        item_id = entry.get("id")
        if item_id in valid_dev_ids and "passed" in entry:
            status_map[str(item_id)] = bool(entry["passed"])
    return status_map


def _stratified_pick(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Pick up to `limit` items spread evenly across categories."""
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_cat[str(item.get("category", "unknown"))].append(item)

    cats = sorted(by_cat.keys())
    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < limit:
        added_any = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket):
                picked.append(bucket[idx])
                added_any = True
                if len(picked) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return picked


def _select_dev_subset(
    dev_items: list[dict[str, Any]],
    status_map: dict[str, bool],
    max_items: int,
) -> list[tuple[dict[str, Any], str]]:
    """Select balanced failed vs passed dev items (or stratified unlabeled subset)."""
    if max_items <= 0 or not dev_items:
        return []

    if not status_map:
        chosen = _stratified_pick(dev_items, max_items)
        return [(item, "unlabeled") for item in chosen]

    failed_pool = [it for it in dev_items if status_map.get(str(it.get("id"))) is False]
    passed_pool = [it for it in dev_items if status_map.get(str(it.get("id"))) is True]

    target_failed = min(len(failed_pool), max_items // 2)
    target_passed = min(len(passed_pool), max_items - target_failed)
    if target_failed + target_passed < max_items:
        extra_failed = min(len(failed_pool) - target_failed, max_items - target_failed - target_passed)
        target_failed += extra_failed
    if target_failed + target_passed < max_items:
        extra_passed = min(len(passed_pool) - target_passed, max_items - target_failed - target_passed)
        target_passed += extra_passed

    chosen_failed = _stratified_pick(failed_pool, target_failed)
    chosen_passed = _stratified_pick(passed_pool, target_passed)

    selected = [(it, "failed") for it in chosen_failed] + [(it, "passed") for it in chosen_passed]
    if len(selected) < max_items:
        used_ids = {str(it.get("id")) for it, _ in selected}
        remaining = [it for it in dev_items if str(it.get("id")) not in used_ids]
        for it in _stratified_pick(remaining, max_items - len(selected)):
            selected.append((it, "unlabeled"))
    return selected


def _compute_mlp_activation_stats(act_tensor: Any) -> dict[str, float]:
    """Compute scalar magnitude, sparsity, and excess kurtosis for gated MLP activations."""
    import torch

    x = act_tensor.detach().to(device="cpu", dtype=torch.float32)
    if x.ndim == 3:
        x_seq = x[0]
        x_last = x[0, -1, :]
    elif x.ndim == 2:
        x_seq = x
        x_last = x[-1, :]
    else:
        x_seq = x.reshape(1, -1)
        x_last = x_seq[-1]

    seq_rms = float(torch.sqrt(torch.mean(x_seq * x_seq)).item())
    last_l2 = float(torch.linalg.vector_norm(x_last).item())
    last_rms = float(torch.sqrt(torch.mean(x_last * x_last)).item())
    near_zero_frac = float((torch.abs(x_last) < 1e-2).float().mean().item())
    max_abs = float(torch.abs(x_last).max().item())

    centered = x_last - x_last.mean()
    var = float(torch.mean(centered * centered).item())
    if var > 1e-12:
        m4 = float(torch.mean((centered * centered) * (centered * centered)).item())
        excess_kurtosis = (m4 / (var * var)) - 3.0
    else:
        excess_kurtosis = 0.0

    return {
        "seq_rms": seq_rms,
        "last_rms": last_rms,
        "last_l2": last_l2,
        "kurtosis": excess_kurtosis,
        "near_zero_frac": near_zero_frac,
        "max_abs": max_abs,
    }


def _aggregate_layer_records(records: list[dict[str, dict[int, float]]]) -> dict[str, dict[int, float]]:
    if not records:
        return {}
    metric_names = sorted(records[0].keys())
    out: dict[str, dict[int, float]] = {}
    for metric in metric_names:
        layer_buckets: dict[int, list[float]] = defaultdict(list)
        for rec in records:
            for layer_idx, val in rec.get(metric, {}).items():
                if math.isfinite(val):
                    layer_buckets[layer_idx].append(val)
        out[metric] = {
            layer_idx: round(sum(vals) / len(vals), 6)
            for layer_idx, vals in sorted(layer_buckets.items())
            if vals
        }
    return out


def run_part_b_forward_diagnostics(
    model_dir: Path,
    dtype_str: str,
    traces_json: Path | None,
    max_dev_items: int,
) -> dict[str, Any]:
    """Run lightweight forward passes on dev items only (never val items)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmark import format_prompt, get_dev_items

    dev_items = get_dev_items()
    valid_dev_ids = {str(it.get("id")) for it in dev_items}
    status_map = _load_dev_trace_status(traces_json, valid_dev_ids)
    selected = _select_dev_subset(dev_items, status_map, max_dev_items)

    if not selected:
        return {
            "num_probed": 0,
            "reason": "no_dev_items_selected",
        }

    torch_dtype = _resolve_torch_dtype(dtype_str)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
    has_chat_tmpl = bool(
        getattr(tokenizer, "chat_template", None)
        and hasattr(tokenizer, "apply_chat_template")
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
            trust_remote_code=False,
        )
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
    model.eval()

    core_model = getattr(model, "model", model)
    layers = getattr(core_model, "layers", [])
    final_norm = getattr(core_model, "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        lm_head = model.get_output_embeddings()

    num_layers = len(layers)
    mlp_hook_stats: dict[int, dict[str, float]] = {}
    hook_handles: list[Any] = []

    def _make_mlp_pre_hook(layer_idx: int):
        def _hook(_module: Any, inputs: tuple[Any, ...]) -> None:
            if inputs and inputs[0] is not None:
                mlp_hook_stats[layer_idx] = _compute_mlp_activation_stats(inputs[0])

        return _hook

    for l_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
        if down_proj is not None:
            hook_handles.append(down_proj.register_forward_pre_hook(_make_mlp_pre_hook(l_idx)))

    per_item_records: list[dict[str, dict[int, float]]] = []
    passed_records: list[dict[str, dict[int, float]]] = []
    failed_records: list[dict[str, dict[int, float]]] = []
    per_item_summary: list[dict[str, Any]] = []

    try:
        with torch.no_grad():
            for item, status in selected:
                prompt_text = format_prompt(tokenizer, item)
                encoded = tokenizer(
                    prompt_text,
                    return_tensors="pt",
                    add_special_tokens=not has_chat_tmpl,
                )
                seq_len = int(encoded["input_ids"].shape[1])
                mlp_hook_stats.clear()

                outputs = model(
                    **encoded,
                    use_cache=False,
                    output_hidden_states=True,
                    output_attentions=True,
                )

                rec: dict[str, dict[int, float]] = {
                    "residual_last_norm": {},
                    "residual_mean_norm": {},
                    "logit_lens_entropy": {},
                    "logit_lens_top1_prob": {},
                    "attn_mean_entropy": {},
                    "attn_mean_norm_entropy": {},
                    "attn_mean_sink0": {},
                    "mlp_seq_rms": {},
                    "mlp_last_rms": {},
                    "mlp_kurtosis": {},
                    "mlp_near_zero_frac": {},
                }

                hidden_states = getattr(outputs, "hidden_states", None) or ()
                for l_idx, h in enumerate(hidden_states):
                    h_seq = h[0].to(dtype=torch.float32)
                    h_last = h_seq[-1]
                    rec["residual_last_norm"][l_idx] = float(torch.linalg.vector_norm(h_last).item())
                    rec["residual_mean_norm"][l_idx] = float(
                        torch.linalg.vector_norm(h_seq, dim=-1).mean().item()
                    )

                    if lm_head is not None:
                        # HF DecoderModel appends post-norm hidden state as hidden_states[num_layers].
                        if l_idx < num_layers and final_norm is not None:
                            h_for_head = final_norm(h[:, -1, :])
                        else:
                            h_for_head = h[:, -1, :]
                        logits = lm_head(h_for_head)[0].to(dtype=torch.float32)
                        probs = torch.softmax(logits, dim=-1)
                        p_safe = probs.clamp_min(1e-12)
                        entropy = float(-(probs * torch.log(p_safe)).sum().item())
                        top1_prob = float(probs.max().item())
                        rec["logit_lens_entropy"][l_idx] = entropy
                        rec["logit_lens_top1_prob"][l_idx] = top1_prob
                        del logits, probs, p_safe, h_for_head
                    del h_seq, h_last

                attentions = getattr(outputs, "attentions", None)
                if attentions is not None:
                    denom = math.log(max(seq_len, 2))
                    for l_idx, attn_tensor in enumerate(attentions):
                        if attn_tensor is None:
                            continue
                        attn_last = attn_tensor[0, :, -1, :].to(dtype=torch.float32)
                        p_safe = attn_last.clamp_min(1e-12)
                        head_ent = -(attn_last * torch.log(p_safe)).sum(dim=-1)
                        rec["attn_mean_entropy"][l_idx] = float(head_ent.mean().item())
                        rec["attn_mean_norm_entropy"][l_idx] = float((head_ent / denom).mean().item())
                        rec["attn_mean_sink0"][l_idx] = float(attn_last[:, 0].mean().item())
                        del attn_last, p_safe, head_ent

                for l_idx, mstats in mlp_hook_stats.items():
                    rec["mlp_seq_rms"][l_idx] = mstats["seq_rms"]
                    rec["mlp_last_rms"][l_idx] = mstats["last_rms"]
                    rec["mlp_kurtosis"][l_idx] = mstats["kurtosis"]
                    rec["mlp_near_zero_frac"][l_idx] = mstats["near_zero_frac"]

                per_item_records.append(rec)
                if status == "passed":
                    passed_records.append(rec)
                elif status == "failed":
                    failed_records.append(rec)

                final_layer_idx = max(rec["logit_lens_top1_prob"].keys()) if rec["logit_lens_top1_prob"] else 0
                kurt_vals = list(rec["mlp_kurtosis"].values())
                per_item_summary.append(
                    {
                        "id": item.get("id"),
                        "category": item.get("category"),
                        "status": status,
                        "prompt_tokens": seq_len,
                        "final_logit_lens_entropy": round(
                            rec["logit_lens_entropy"].get(final_layer_idx, 0.0), 4
                        ),
                        "final_logit_lens_top1_prob": round(
                            rec["logit_lens_top1_prob"].get(final_layer_idx, 0.0), 4
                        ),
                        "mean_mlp_kurtosis": round(sum(kurt_vals) / len(kurt_vals), 4) if kurt_vals else None,
                    }
                )

                del outputs, encoded
                gc.collect()
    finally:
        for handle in hook_handles:
            handle.remove()
        del model, tokenizer
        gc.collect()

    overall_agg = _aggregate_layer_records(per_item_records)
    result: dict[str, Any] = {
        "num_probed": len(selected),
        "num_layers": num_layers,
        "counts_by_status": {
            "passed": len(passed_records),
            "failed": len(failed_records),
            "unlabeled": len(selected) - len(passed_records) - len(failed_records),
        },
        "overall_by_layer": overall_agg,
        "per_item_summary": per_item_summary,
    }

    if passed_records and failed_records:
        passed_agg = _aggregate_layer_records(passed_records)
        failed_agg = _aggregate_layer_records(failed_records)
        contrast: dict[str, Any] = {}
        for metric in (
            "residual_last_norm",
            "logit_lens_entropy",
            "logit_lens_top1_prob",
            "attn_mean_entropy",
            "mlp_last_rms",
            "mlp_kurtosis",
            "mlp_near_zero_frac",
        ):
            p_map = passed_agg.get(metric, {})
            f_map = failed_agg.get(metric, {})
            diffs: dict[int, float] = {}
            for l_idx in sorted(set(p_map.keys()) & set(f_map.keys())):
                diffs[l_idx] = round(f_map[l_idx] - p_map[l_idx], 6)
            contrast[metric] = {
                "passed": p_map,
                "failed": f_map,
                "failed_minus_passed": diffs,
            }
        result["passed_vs_failed_contrast"] = contrast

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dev-only weight spectral and activation/logit-lens diagnostics."
    )
    parser.add_argument(
        "--model-dir",
        default=str(BASE_MODEL_DIR),
        help="Path to the checkpoint directory to inspect.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "bfloat16", "float16"],
        help="CPU inference dtype for forward diagnostics (defaults to runtime_config eval_dtype or float32).",
    )
    parser.add_argument(
        "--traces-json",
        default=None,
        help="Optional path to dev traces JSON (e.g. diagnostics/baseline_dev_traces.json).",
    )
    parser.add_argument(
        "--out-json",
        default=str(DIAGNOSTICS_DIR / "probe_report.json"),
        help="Output JSON path for compact diagnostics summary.",
    )
    parser.add_argument(
        "--max-dev-items",
        type=int,
        default=12,
        help="Maximum number of dev items for Part B forward diagnostics (default: 12).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_cpu_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    dtype_str = args.dtype
    if dtype_str is None:
        cfg = load_runtime_config()
        dtype_str = str(cfg.get("eval_dtype", "float32"))

    model_dir = Path(args.model_dir)
    traces_json = Path(args.traces_json) if args.traces_json else None
    out_json = Path(args.out_json)

    t0 = time.perf_counter()
    part_a = run_part_a_weight_spectral(model_dir)
    gc.collect()
    part_b = run_part_b_forward_diagnostics(
        model_dir=model_dir,
        dtype_str=dtype_str,
        traces_json=traces_json,
        max_dev_items=args.max_dev_items,
    )
    gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 3)
    ram = get_ram_stats()

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "dtype": dtype_str,
        "traces_json": str(traces_json) if traces_json else None,
        "elapsed_s": elapsed_s,
        "peak_rss_mb": ram["peak_rss_mb"],
        "part_a_weight_spectral": part_a,
        "part_b_forward_diagnostics": part_b,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(
        f"[probe] model={model_dir} dtype={dtype_str} "
        f"layers={part_a.get('num_layers')} tensors={part_a.get('inspected_tensors')} "
        f"probed_dev={part_b.get('num_probed')} elapsed_s={elapsed_s} peak_rss_mb={ram['peak_rss_mb']} "
        f"out={out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
