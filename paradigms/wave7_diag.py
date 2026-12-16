"""Wave-7 Stage-0 Zero-Train Diagnostic Probe (H7-0).

Evaluates a base model or saved LoRA adapter (e.g. ``w6b_final_3b_adapter``) with
zero training to separate generation-budget truncation from syntax/reasoning drift:
  1. GSM8K (`openai/gsm8k` test split) at `max_new_tokens=320` vs `512`, logging
     `truncated_count`, `gen_s`, token length stats, failure buckets, and decoded failures.
  2. `hard_5x_suite` `ood` (`algo_trace` + `symbolic_logic d=15`, or full `ood`) at `320` vs `512`
     with decoded failure dumps.
  3. `hard_5x_suite` `val` (`arc_rule_induction`, or full `val`) at `320` with decoded failure dumps.

Never modifies ``benchmark.py`` or ``diagnostics/hard_5x_suite.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics import hard_5x_suite as h5x
from paradigms.common import (
    attach_lora_to_qwen,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    load_qwen_model,
)
from paradigms.fast_probe import HashAnswerStoppingCriteria, StoppingCriteriaList
from paradigms.phase2_common import build_tiny_qwen_for_smoke_test, resolve_cuda_dtype
from paradigms.single_atom_lab import (
    assert_fluency_disjointness,
    compute_protected_hashes,
    verify_protected_hashes,
)
from paradigms.wave3_deep_breakthrough import merge_all_lora_layers, save_lora_adapter
from paradigms.wave4_full_suite import _fetch_hf_rows

_TRACE_LEAK_RE = re.compile(
    r"(?:^\s*\d+>\s*|\bInit:\s*|\bFacts:\s*|\bSig:\s*|\bD0:\s*|\bCheck1:\s*|\bT1:\s*|\bE1:\s*)",
    re.MULTILINE,
)


def _load_state_dict_safe(pt_path: Path) -> dict[str, torch.Tensor]:
    try:
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(pt_path, map_location="cpu")
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Adapter checkpoint at {pt_path} is empty or invalid.")
    return sd


def infer_lora_rank(state_dict: dict[str, torch.Tensor], default_r: int = 32) -> int:
    """Infer LoRA rank `r` from the first `lora_A` tensor shape `(r, in_features)`."""
    for key, tensor in state_dict.items():
        if "lora_A" in key and hasattr(tensor, "ndim") and tensor.ndim == 2:
            return int(tensor.shape[0])
    return int(default_r)


def load_and_merge_lora_adapter(
    model: nn.Module,
    load_adapter_dir: str | Path,
    lora_r: int | None = None,
    lora_alpha: float | None = None,
) -> dict[str, Any]:
    """Attach LoRA modules matching the saved checkpoint, load weights strictly, and merge."""
    adapter_path = Path(load_adapter_dir)
    pt_path = adapter_path if adapter_path.is_file() else (adapter_path / "lora_adapter.pt")
    if not pt_path.is_file():
        raise FileNotFoundError(f"LoRA adapter file not found: {pt_path}")

    sd = _load_state_dict_safe(pt_path)
    resolved_r = int(lora_r) if lora_r and lora_r > 0 else infer_lora_rank(sd)
    resolved_alpha = float(lora_alpha) if lora_alpha and lora_alpha > 0 else float(2 * resolved_r)

    for param in model.parameters():
        param.requires_grad_(False)
    attach_lora_to_qwen(model, layer_indices=None, r=resolved_r, alpha=resolved_alpha, freeze_base=True)

    expected_lora_keys = {k for k in model.state_dict() if "lora_A" in k or "lora_B" in k}
    missing_lora = sorted(expected_lora_keys - set(sd.keys()))
    if missing_lora:
        raise RuntimeError(f"Adapter missing {len(missing_lora)} LoRA keys (first: {missing_lora[0]})")

    _, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Adapter had {len(unexpected)} unexpected keys (first: {unexpected[0]})")

    merged_layers = merge_all_lora_layers(model)
    return {
        "loaded_from": str(pt_path),
        "lora_r": resolved_r,
        "lora_alpha": resolved_alpha,
        "tensors": len(sd),
        "unexpected": len(unexpected),
        "merged_layers": merged_layers,
    }


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _summarize_gen_stats(metas: Sequence[dict[str, Any]], gen_s: float) -> dict[str, Any]:
    toks = sorted(int(m["gen_tokens"]) for m in metas)
    n = max(1, len(metas))
    no_eos_max = sum(1 for m in metas if m["hit_max_no_eos"])
    trunc_no_hash = sum(1 for m in metas if m["truncated_no_hash"])
    has_hash = sum(1 for m in metas if m["hit_hash"])
    return {
        "gen_s": round(gen_s, 3),
        "no_eos_at_max_count": no_eos_max,
        "no_eos_at_max_rate": round(no_eos_max / n, 4),
        "truncated_no_hash_count": trunc_no_hash,
        "truncated_no_hash_rate": round(trunc_no_hash / n, 4),
        "has_hash_rate": round(has_hash / n, 4),
        "mean_gen_tokens": round(sum(toks) / n, 2),
        "p50_gen_tokens": _percentile(toks, 0.50),
        "p95_gen_tokens": _percentile(toks, 0.95),
        "max_gen_tokens": toks[-1] if toks else 0,
    }


@torch.no_grad()
def greedy_generate_with_meta(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str | torch.device,
    max_new_tokens: int = 320,
    batch_size: int = 16,
    stop_on_hash: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    """Length-sorted batched greedy generation returning per-item metadata and elapsed seconds."""
    was_training = model.training
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    results: list[dict[str, Any]] = [{} for _ in prompts]
    t0 = time.monotonic()

    if hasattr(model, "generate") and hasattr(tokenizer, "padding_side"):
        prev_pad_side = getattr(tokenizer, "padding_side", "right")
        prev_pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", 0)
        tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = eos_id
        bs = max(1, int(batch_size))
        try:
            for start in range(0, len(order), bs):
                idx_chunk = order[start : start + bs]
                p_chunk = [prompts[i] for i in idx_chunk]
                enc = tokenizer(p_chunk, return_tensors="pt", padding=True, add_special_tokens=False)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                p_len = int(input_ids.size(1))
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": eos_id,
                }
                if stop_on_hash:
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [HashAnswerStoppingCriteria(tokenizer, prompt_len=p_len)]
                    )
                gen_ids = model.generate(**gen_kwargs)
                for li, oi in enumerate(idx_chunk):
                    gen_slice = gen_ids[li, p_len:]
                    raw_len = int(gen_slice.numel())
                    eos_pos = (
                        (gen_slice == int(eos_id)).nonzero(as_tuple=False)
                        if eos_id is not None
                        else torch.empty((0, 1))
                    )
                    if eos_pos.numel() > 0:
                        first_eos = int(eos_pos[0, 0].item())
                        hit_eos = True
                        eff_slice = gen_slice[: first_eos + 1]
                        gen_tokens = first_eos
                    else:
                        hit_eos = False
                        eff_slice = gen_slice
                        gen_tokens = raw_len
                    text = tokenizer.decode(eff_slice, skip_special_tokens=True)
                    hit_hash = bool(re.search(r"####\s*\S+", text))
                    hit_max_no_eos = bool((not hit_eos) and raw_len >= int(max_new_tokens))
                    results[oi] = {
                        "text": text,
                        "gen_tokens": gen_tokens,
                        "hit_eos": hit_eos,
                        "hit_hash": hit_hash,
                        "hit_max_no_eos": hit_max_no_eos,
                        "truncated_no_hash": bool(hit_max_no_eos and (not hit_hash)),
                    }
        finally:
            tokenizer.padding_side = prev_pad_side
            tokenizer.pad_token_id = prev_pad_id
    else:
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        eos_id = getattr(tokenizer, "eos_token_id", 1)
        for oi in order:
            cur = tokenizer(prompts[oi], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            p_len = int(cur.size(1))
            hit_eos = False
            for _ in range(int(max_new_tokens)):
                h = backbone(input_ids=cur, use_cache=False)
                h_last = (h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0])[:, -1, :]
                nxt = F.linear(h_last.to(lm_w.dtype), lm_w, lm_b).argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
                if int(nxt.item()) == eos_id:
                    hit_eos = True
                    break
            gen_slice = cur[0, p_len:]
            gen_tokens = int(gen_slice.numel()) - (1 if hit_eos else 0)
            text = tokenizer.decode(gen_slice, skip_special_tokens=True)
            hit_hash = bool(re.search(r"####\s*\S+", text))
            hit_max_no_eos = bool((not hit_eos) and int(gen_slice.numel()) >= int(max_new_tokens))
            results[oi] = {
                "text": text,
                "gen_tokens": gen_tokens,
                "hit_eos": hit_eos,
                "hit_hash": hit_hash,
                "hit_max_no_eos": hit_max_no_eos,
                "truncated_no_hash": bool(hit_max_no_eos and (not hit_hash)),
            }

    if was_training:
        model.train()
    return results, time.monotonic() - t0


def _extract_gsm8k_pair(gold_answer: str, pred: str) -> tuple[str, str, str]:
    m_g = re.search(r"####\s*([+-]?[\d,\.]+)", str(gold_answer))
    gold = m_g.group(1).replace(",", "").strip() if m_g else ""
    m_p = list(re.finditer(r"####\s*([+-]?[\d,\.]+)", pred))
    got_hash = m_p[-1].group(1).replace(",", "").strip() if m_p else ""
    got = got_hash
    if not got:
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?", pred)
        got = nums[-1] if nums else ""
    return gold, got, got_hash


def _nums_match(gold: str, got: str) -> bool:
    if not gold or not got:
        return False
    try:
        return abs(float(gold) - float(got)) < 1e-4
    except ValueError:
        return False


def classify_gsm8k_failure(meta: dict[str, Any], got_hash: str) -> str:
    """Bucket a failed GSM8K prediction into truncation, trace leak, drift, or arithmetic."""
    text = str(meta["text"])
    if meta["truncated_no_hash"]:
        return "truncated_no_hash"
    if _TRACE_LEAK_RE.search(text):
        return "trace_syntax_leak"
    if "<<" in text or ">>" in text or not got_hash:
        return "calc_tag_or_format_drift"
    return "arithmetic_or_reasoning_error"


def eval_gsm8k_diag(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    token_budgets: Sequence[int] = (320, 512),
    gsm8k_limit: int = 200,
    batch_size: int = 16,
    max_failure_dumps: int = 20,
    gsm8k_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate GSM8K across token budgets and bucket decoded failures."""
    rows = list(gsm8k_rows) if gsm8k_rows is not None else _fetch_hf_rows("openai/gsm8k", "main", "test", limit=gsm8k_limit)
    prompts = [
        format_chat_prompt(
            f"Solve the following math problem step by step. End with `#### <number>`.\n\n{r['question']}",
            tokenizer=tokenizer,
        )
        for r in rows
    ]

    by_budget: dict[str, Any] = {}
    pass_vectors: dict[int, list[bool]] = {}
    for max_tok in token_budgets:
        metas, gen_s = greedy_generate_with_meta(
            model,
            tokenizer,
            prompts,
            device=device,
            max_new_tokens=int(max_tok),
            batch_size=batch_size,
            stop_on_hash=True,
        )
        official_ok = 0
        strict_ok = 0
        buckets: dict[str, int] = {
            "truncated_no_hash": 0,
            "trace_syntax_leak": 0,
            "calc_tag_or_format_drift": 0,
            "arithmetic_or_reasoning_error": 0,
        }
        failures: list[dict[str, Any]] = []
        pass_vec: list[bool] = []
        for idx, (row, meta) in enumerate(zip(rows, metas)):
            gold, got, got_hash = _extract_gsm8k_pair(str(row["answer"]), str(meta["text"]))
            ok = _nums_match(gold, got)
            pass_vec.append(ok)
            official_ok += int(ok)
            if _nums_match(gold, got_hash):
                strict_ok += 1
            if not ok:
                bucket = classify_gsm8k_failure(meta, got_hash)
                buckets[bucket] += 1
                if len(failures) < max_failure_dumps:
                    failures.append(
                        {
                            "idx": idx,
                            "question": str(row["question"]),
                            "gold": gold,
                            "got": got,
                            "got_hash": got_hash,
                            "bucket": bucket,
                            "gen_tokens": meta["gen_tokens"],
                            "hit_eos": meta["hit_eos"],
                            "truncated_no_hash": meta["truncated_no_hash"],
                            "prediction": meta["text"],
                        }
                    )

        n = max(1, len(rows))
        pass_vectors[int(max_tok)] = pass_vec
        summary = {
            "total": len(rows),
            "passed": official_ok,
            "accuracy": round(official_ok / n, 4),
            "strict_hash_passed": strict_ok,
            "strict_hash_accuracy": round(strict_ok / n, 4),
            "failure_buckets": buckets,
            "decoded_failures": failures,
        }
        summary.update(_summarize_gen_stats(metas, gen_s))
        by_budget[str(int(max_tok))] = summary

    out: dict[str, Any] = {"by_max_new_tokens": by_budget}
    budgets_sorted = sorted(pass_vectors.keys())
    if len(budgets_sorted) >= 2:
        b_lo, b_hi = budgets_sorted[0], budgets_sorted[-1]
        v_lo, v_hi = pass_vectors[b_lo], pass_vectors[b_hi]
        recovered = [i for i, (a, b) in enumerate(zip(v_lo, v_hi)) if (not a) and b]
        regressed = [i for i, (a, b) in enumerate(zip(v_lo, v_hi)) if a and (not b)]
        out["budget_comparison"] = {
            "low_budget": b_lo,
            "high_budget": b_hi,
            "delta_accuracy": round(by_budget[str(b_hi)]["accuracy"] - by_budget[str(b_lo)]["accuracy"], 4),
            "recovered_count": len(recovered),
            "regressed_count": len(regressed),
            "recovered_indices": recovered[:20],
            "regressed_indices": regressed[:20],
        }
    return out


def classify_h5x_failure(category: str, meta: dict[str, Any]) -> str:
    """Bucket a failed hard_5x_suite prediction cleanly."""
    text = str(meta["text"])
    if meta["truncated_no_hash"]:
        return "truncated_no_hash"
    if not meta["hit_hash"]:
        return "missing_hash"
    if category == "arc_rule_induction":
        has_sig = "Sig:" in text
        has_e1 = ("E1:" in text) or ("Check1:" in text)
        if not has_sig and not has_e1:
            return "no_sig_or_ex1_check"
        return "wrong_rule_or_exec"
    return "value_or_branch_error"


def eval_hard5x_diag(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    split: str,
    items: Sequence[dict[str, Any]],
    token_budgets: Sequence[int],
    batch_size: int = 16,
    max_failure_dumps: int = 20,
) -> dict[str, Any]:
    """Evaluate a slice (or full split) of hard_5x_suite across token budgets with failure dumps."""
    prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
    by_budget: dict[str, Any] = {}
    pass_vectors: dict[int, list[bool]] = {}

    for max_tok in token_budgets:
        metas, gen_s = greedy_generate_with_meta(
            model,
            tokenizer,
            prompts,
            device=device,
            max_new_tokens=int(max_tok),
            batch_size=batch_size,
            stop_on_hash=True,
        )
        passed = 0
        by_cat: dict[str, list[int]] = {}
        by_sub: dict[str, list[int]] = {}
        by_cat_depth: dict[str, list[int]] = {}
        buckets: dict[str, int] = {}
        failures: list[dict[str, Any]] = []
        pass_vec: list[bool] = []

        for idx, (it, meta) in enumerate(zip(items, metas)):
            ok, parsed, reason = it["verifier"](meta["text"])
            ok_b = bool(ok)
            pass_vec.append(ok_b)
            passed += int(ok_b)
            cat = str(it["category"])
            sub = str(it["subtype"])
            depth = int(it["depth"])
            by_cat.setdefault(cat, []).append(int(ok_b))
            by_sub.setdefault(f"{cat}:{sub}", []).append(int(ok_b))
            by_cat_depth.setdefault(f"{cat}:d{depth}", []).append(int(ok_b))
            if not ok_b:
                bucket = classify_h5x_failure(cat, meta)
                buckets[bucket] = buckets.get(bucket, 0) + 1
                if len(failures) < max_failure_dumps:
                    failures.append(
                        {
                            "idx": idx,
                            "id": it.get("id", ""),
                            "category": cat,
                            "subtype": sub,
                            "depth": depth,
                            "expected": it.get("expected", ""),
                            "parsed": str(parsed),
                            "verifier_reason": str(reason),
                            "bucket": bucket,
                            "gen_tokens": meta["gen_tokens"],
                            "hit_eos": meta["hit_eos"],
                            "truncated_no_hash": meta["truncated_no_hash"],
                            "prediction": meta["text"],
                        }
                    )

        n = max(1, len(items))
        pass_vectors[int(max_tok)] = pass_vec
        summary = {
            "split": split,
            "total": len(items),
            "passed": passed,
            "accuracy": round(passed / n, 4),
            "by_category": {k: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_cat.items())},
            "by_subtype": {k: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_sub.items())},
            "by_cat_depth": {k: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_cat_depth.items())},
            "failure_buckets": buckets,
            "decoded_failures": failures,
        }
        summary.update(_summarize_gen_stats(metas, gen_s))
        by_budget[str(int(max_tok))] = summary

    out: dict[str, Any] = {"by_max_new_tokens": by_budget}
    budgets_sorted = sorted(pass_vectors.keys())
    if len(budgets_sorted) >= 2:
        b_lo, b_hi = budgets_sorted[0], budgets_sorted[-1]
        v_lo, v_hi = pass_vectors[b_lo], pass_vectors[b_hi]
        recovered = [str(items[i].get("id", i)) for i, (a, b) in enumerate(zip(v_lo, v_hi)) if (not a) and b]
        regressed = [str(items[i].get("id", i)) for i, (a, b) in enumerate(zip(v_lo, v_hi)) if a and (not b)]
        out["budget_comparison"] = {
            "low_budget": b_lo,
            "high_budget": b_hi,
            "delta_accuracy": round(by_budget[str(b_hi)]["accuracy"] - by_budget[str(b_lo)]["accuracy"], 4),
            "recovered_count": len(recovered),
            "regressed_count": len(regressed),
            "recovered_ids": recovered[:20],
            "regressed_ids": regressed[:20],
        }
    return out


def _select_diag_items(
    suite: dict[str, list[dict[str, Any]]],
    full_ood: bool = False,
    full_val: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if full_ood:
        ood_items = list(suite["ood"])
    else:
        ood_items = [
            it
            for it in suite["ood"]
            if it["category"] == "algo_trace" or (it["category"] == "symbolic_logic" and int(it["depth"]) >= 15)
        ]
    if full_val:
        val_items = list(suite["val"])
    else:
        val_items = [it for it in suite["val"] if it["category"] == "arc_rule_induction"]
    return ood_items, val_items


def _parse_token_list(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated integers, got {spec!r}")
    return vals


def run_wave7_diag(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    load_adapter_dir: str = "",
    lora_r: int | None = None,
    lora_alpha: float | None = None,
    gsm8k_limit: int = 200,
    gsm8k_tokens: Sequence[int] = (320, 512),
    h5x_ood_tokens: Sequence[int] = (320, 512),
    arc_val_tokens: Sequence[int] = (320,),
    batch_size: int = 16,
    max_failure_dumps: int = 20,
    full_ood: bool = False,
    full_val: bool = False,
    load_s: float = 0.0,
) -> dict[str, Any]:
    """Run full H7-0 zero-train diagnostic probe across GSM8K, algo_trace/CSP ood, and arc val."""
    adapter_info: dict[str, Any] = {}
    if load_adapter_dir:
        adapter_info = load_and_merge_lora_adapter(
            model, load_adapter_dir, lora_r=lora_r, lora_alpha=lora_alpha
        )

    suite = h5x.build_suite()
    ood_items, val_items = _select_diag_items(suite, full_ood=full_ood, full_val=full_val)

    gsm_res = eval_gsm8k_diag(
        model,
        tokenizer,
        device=device,
        token_budgets=gsm8k_tokens,
        gsm8k_limit=gsm8k_limit,
        batch_size=batch_size,
        max_failure_dumps=max_failure_dumps,
    )
    ood_res = eval_hard5x_diag(
        model,
        tokenizer,
        device=device,
        split="ood",
        items=ood_items,
        token_budgets=h5x_ood_tokens,
        batch_size=batch_size,
        max_failure_dumps=max_failure_dumps,
    )
    val_res = eval_hard5x_diag(
        model,
        tokenizer,
        device=device,
        split="val",
        items=val_items,
        token_budgets=arc_val_tokens,
        batch_size=batch_size,
        max_failure_dumps=max_failure_dumps,
    )
    return {
        "stage": "H7-0",
        "load_s": round(load_s, 3),
        "adapter": adapter_info,
        "gsm8k": gsm_res,
        "hard_5x_ood_diag": ood_res,
        "hard_5x_arc_val_diag": val_res,
    }


def run_cpu_smoke_test() -> dict[str, Any]:
    """Offline CPU verification of adapter load/merge, bucketing, GSM8K & hard_5x failure dumps."""
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()

    # 1. Verify LoRA adapter save -> auto-rank load -> merge -> missing-path error
    m, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    attach_lora_to_qwen(m, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_info = save_lora_adapter(m, tmpdir)
        m2, tok2 = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
        load_info = load_and_merge_lora_adapter(m2, tmpdir)
        assert load_info["lora_r"] == 4
        assert load_info["lora_alpha"] == 8.0
        assert load_info["unexpected"] == 0
        assert load_info["merged_layers"] > 0
        missing_raised = False
        try:
            load_and_merge_lora_adapter(m2, Path(tmpdir) / "nonexistent_adapter")
        except FileNotFoundError:
            missing_raised = True
        assert missing_raised

    # 2. Verify all 4 GSM8K failure buckets explicitly
    assert classify_gsm8k_failure({"text": "1+1", "truncated_no_hash": True}, "") == "truncated_no_hash"
    assert classify_gsm8k_failure({"text": "1> x=2\n#### 2", "truncated_no_hash": False}, "2") == "trace_syntax_leak"
    assert classify_gsm8k_failure({"text": "2+2=<<2+2=4>>4\n#### 4", "truncated_no_hash": False}, "4") == "calc_tag_or_format_drift"
    assert classify_gsm8k_failure({"text": "So 2+2=5.\n#### 5", "truncated_no_hash": False}, "5") == "arithmetic_or_reasoning_error"

    # 3. Run offline GSM8K + hard_5x_suite diagnostic paths on tiny model
    mock_gsm_rows = [
        {"question": "Alice has 2 apples and buys 3 more. How many apples?", "answer": "2+3=<<2+3=5>>5\n#### 5"},
        {"question": "Bob has 10 pens and gives away 4. How many pens?", "answer": "10-4=<<10-4=6>>6\n#### 6"},
    ]
    gsm_res = eval_gsm8k_diag(
        m2, tok2, device="cpu", token_budgets=(16, 32), batch_size=2, max_failure_dumps=5, gsm8k_rows=mock_gsm_rows
    )
    assert set(gsm_res["by_max_new_tokens"].keys()) == {"16", "32"}
    assert "budget_comparison" in gsm_res

    suite = h5x.build_suite()
    ood_items, val_items = _select_diag_items(suite, full_ood=False, full_val=False)
    assert len(ood_items) == 22, f"Expected 18 algo_trace + 4 symbolic_logic d=15, got {len(ood_items)}"
    assert len(val_items) == 18, f"Expected 18 arc_rule_induction val items, got {len(val_items)}"

    ood_slice = [next(it for it in ood_items if it["category"] == "algo_trace"), next(it for it in ood_items if it["category"] == "symbolic_logic")]
    val_slice = val_items[:2]
    ood_res = eval_hard5x_diag(m2, tok2, device="cpu", split="ood", items=ood_slice, token_budgets=(16, 32), batch_size=2, max_failure_dumps=4)
    val_res = eval_hard5x_diag(m2, tok2, device="cpu", split="val", items=val_slice, token_budgets=(16,), batch_size=2, max_failure_dumps=4)
    assert ood_res["by_max_new_tokens"]["16"]["total"] == 2
    assert val_res["by_max_new_tokens"]["16"]["total"] == 2

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "adapter_smoke": {"saved_tensors": save_info["tensors"], **load_info},
        "diag_counts": {"ood_target_total": len(ood_items), "val_target_total": len(val_items)},
        "smoke_gsm8k_budgets": sorted(gsm_res["by_max_new_tokens"].keys()),
        "smoke_ood_trunc_16": ood_res["by_max_new_tokens"]["16"]["truncated_no_hash_count"],
        "smoke_val_failures_16": len(val_res["by_max_new_tokens"]["16"]["decoded_failures"]),
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-7 Stage-0 Zero-Train Diagnostic Probe (H7-0).")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--load-adapter-dir", default="")
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument("--lora-alpha", type=float, default=0.0)
    parser.add_argument("--gsm8k-limit", type=int, default=200)
    parser.add_argument("--gsm8k-tokens", default="320,512")
    parser.add_argument("--h5x-ood-tokens", default="320,512")
    parser.add_argument("--arc-val-tokens", default="320")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-failure-dumps", type=int, default=20)
    parser.add_argument("--full-ood", action="store_true")
    parser.add_argument("--full-val", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    if args.cpu_smoke_test:
        out = run_cpu_smoke_test()
    else:
        prot_before = compute_protected_hashes()
        assert_fluency_disjointness()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_cuda_dtype(device)
        t_ld = time.monotonic()
        model, tok = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        load_s = time.monotonic() - t_ld
        out = run_wave7_diag(
            model=model,
            tokenizer=tok,
            device=device,
            load_adapter_dir=args.load_adapter_dir,
            lora_r=(args.lora_r if args.lora_r > 0 else None),
            lora_alpha=(args.lora_alpha if args.lora_alpha > 0 else None),
            gsm8k_limit=args.gsm8k_limit,
            gsm8k_tokens=_parse_token_list(args.gsm8k_tokens),
            h5x_ood_tokens=_parse_token_list(args.h5x_ood_tokens),
            arc_val_tokens=_parse_token_list(args.arc_val_tokens),
            batch_size=args.batch_size,
            max_failure_dumps=args.max_failure_dumps,
            full_ood=args.full_ood,
            full_val=args.full_val,
            load_s=load_s,
        )
        out["model_dir"] = args.model_dir
        out["protected_files"] = verify_protected_hashes(prot_before)

    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
