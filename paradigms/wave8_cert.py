"""Wave-8 Stage-2 Unified Certification Runner (Mix Rebalance + Native Math Distillation).

Tests two equal-compute (`1,200` steps, `eff_bs=8`, `9,600` items) arms on Qwen2.5-3B-Instruct:
  1. Rebalanced 16-item mix (`5 arc, 4 algo, 3 symbolic_logic, 2 deep_state, 2 gsm8k_train`)
     to restore `symbolic_logic val` (`35.3% -> 58.8%+`) & `benchmark.py` while keeping
     `W7-Weighted`'s `deep_state` / `algo_trace` / `arc_rule` gains.
  2. `--math-mode`:
     - ``human`` : `W7` calc-stripped `gsm8k_train` replay + `CachedMathKL(16, kl_math_w=0.15)`
     - ``native``: Pre-LoRA base-distilled gold-verified native CoT replay on disjoint
       `gsm8k_train` prompts + `CachedMathKL(32, kl_math_w=0.22)` to eliminate the
       terse-CoT `-9.0 pt` GSM8K compression gap.
  3. `--algo-version`: ``v2_fixed`` (Wave-7 baseline) or ``v5`` (Wave-8 Stage-1 grounded).

Never modifies ``benchmark.py`` or ``diagnostics/hard_5x_suite.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import CALIBRATION_PARAGRAPHS
from diagnostics import hard_5x_suite as h5x
from paradigms.common import (
    DEFAULT_CHUNK_SIZE,
    TRAIN_SEED_OFFSET,
    _normalize_prompt,
    attach_lora_to_qwen,
    chunked_ce_loss,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    get_suite_prompts,
    load_qwen_model,
)
from paradigms.phase2_common import (
    FP32MasterAdamW,
    build_tiny_qwen_for_smoke_test,
    ensure_fp32_trainable_params,
    resolve_cuda_dtype,
)
from paradigms.single_atom_lab import (
    HELD_OUT_FLUENCY_PARAGRAPHS,
    CachedCalibrationKL,
    assert_fluency_disjointness,
    compute_protected_hashes,
    compute_text_list_ppl,
    greedy_generate_batch,
    verify_protected_hashes,
)
from paradigms.wave2_atomic_lab import cosine_warmup_lr
from paradigms.wave3_deep_breakthrough import merge_all_lora_layers, save_lora_adapter
from paradigms.wave4_full_suite import (
    eval_external_benchmarks,
    eval_official_hard_5x_suite,
    eval_untouched_benchmark_py,
)
from paradigms.wave5b_atoms import _encode_sft_with_masked_prefix
from paradigms.wave7_cert import (
    ALL_CATEGORIES,
    CachedMathKL,
    _build_synth_item,
    load_disjoint_gsm8k_train_pool,
)
from paradigms.wave7_diag import _extract_gsm8k_pair, _nums_match, load_and_merge_lora_adapter
from paradigms.wave8_atoms import _gen_algo_v5

# 16-item Wave-8 rebalanced cycle: 5 arc, 4 algo, 3 symbolic_logic, 2 deep_state, 2 gsm8k_train.
# Every 8-item step gets (3 arc, 2 algo, 1 sym, 1 deep, 1 gsm8k) then (2 arc, 2 algo, 2 sym, 1 deep, 1 gsm8k),
# with zero consecutive category repeats across micro_bs=2 pairs or cycle boundaries.
REBAL_16_SCHEDULE: tuple[str, ...] = (
    "arc_rule_induction",
    "algo_trace",
    "arc_rule_induction",
    "symbolic_logic",
    "deep_state",
    "algo_trace",
    "arc_rule_induction",
    "gsm8k_train",
    "arc_rule_induction",
    "symbolic_logic",
    "algo_trace",
    "deep_state",
    "arc_rule_induction",
    "algo_trace",
    "symbolic_logic",
    "gsm8k_train",
)

_REBAL_COUNTS_PER_CYCLE: dict[str, int] = {
    cat: sum(1 for c in REBAL_16_SCHEDULE if c == cat)
    for cat in (*ALL_CATEGORIES, "gsm8k_train")
}
_REBAL_PREFIX: dict[str, list[int]] = {}
for _cat in (*ALL_CATEGORIES, "gsm8k_train"):
    _pref: list[int] = [0]
    for _c in REBAL_16_SCHEDULE:
        _pref.append(_pref[-1] + (1 if _c == _cat else 0))
    _REBAL_PREFIX[_cat] = _pref


def _rebal_cat_and_sub_idx(item_idx: int) -> tuple[str, int]:
    pos = item_idx % 16
    cyc = item_idx // 16
    cat = REBAL_16_SCHEDULE[pos]
    sub_idx = cyc * _REBAL_COUNTS_PER_CYCLE[cat] + _REBAL_PREFIX[cat][pos]
    return cat, sub_idx


def build_native_gsm8k_pool_and_kl(
    model: nn.Module,
    tokenizer: Any,
    gsm_pool: Sequence[dict[str, Any]],
    device: str | torch.device,
    candidate_limit: int = 160,
    kl_entries: int = 32,
    max_gen_tokens: int = 384,
    max_len: int = 512,
    batch_size: int = 32,
    allow_fallback: bool = False,
) -> tuple[list[dict[str, Any]], CachedMathKL]:
    """Distill base-model gold-verified native CoTs on disjoint `gsm8k_train` prompts."""
    cands = list(gsm_pool[:candidate_limit])
    cand_prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in cands]
    preds, _ = greedy_generate_batch(
        model,
        tokenizer,
        cand_prompts,
        device=device,
        max_new_tokens=max_gen_tokens,
        batch_size=batch_size,
        stop_on_hash=True,
    )

    verified_pool: list[dict[str, Any]] = []
    kl_entries_data: list[tuple[str, str, bool]] = []
    for it, cp, pred in zip(cands, cand_prompts, preds):
        gold, _, got_hash = _extract_gsm8k_pair(f"#### {it['expected']}", pred)
        if _nums_match(gold, got_hash) and "<<" not in pred and ">>" not in pred:
            m_end = re.search(r"####\s*[+-]?[\d,\.]+", pred)
            clean_cot = pred[: m_end.end()].strip() if m_end else pred.strip()
            item_copy = dict(it)
            item_copy["trace"] = clean_cot
            item_copy["cot_source"] = "base_native"
            verified_pool.append(item_copy)
            if len(kl_entries_data) < kl_entries:
                kl_entries_data.append((cp, clean_cot, True))

    if allow_fallback and not verified_pool:
        verified_pool = [dict(it) for it in cands]
    if allow_fallback and len(kl_entries_data) < kl_entries:
        seen = {cp for cp, _, _ in kl_entries_data}
        for it, cp in zip(cands, cand_prompts):
            if len(kl_entries_data) >= kl_entries:
                break
            if cp not in seen:
                kl_entries_data.append((cp, str(it["trace"]).strip(), False))
                seen.add(cp)

    math_kl = CachedMathKL(model, tokenizer, gsm_pool=(), device=device, num_entries=0)
    math_kl.stats = {
        "candidates_tried": len(cands),
        "verified_base_cots": len(verified_pool),
        "fallback_cots": 0,
        "entries": 0,
    }
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for cp, cot, is_verified in kl_entries_data:
            p_ids = tokenizer(cp, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(cot, add_special_tokens=False)["input_ids"]
            if not c_ids:
                continue
            full_ids = p_ids + c_ids
            if len(full_ids) > max_len:
                keep_p = max(16, max_len - len(c_ids))
                p_ids = p_ids[-keep_p:]
                full_ids = (p_ids + c_ids)[:max_len]
            if len(full_ids) < 2:
                continue
            ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            out = backbone(input_ids=ids, use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            seq_len = int(ids.size(1))
            resp_mask = torch.zeros((1, seq_len - 1), dtype=torch.float32)
            resp_mask[:, max(0, len(p_ids) - 1) :] = 1.0
            if float(resp_mask.sum().item()) <= 0.0:
                continue
            math_kl.entries.append((ids.detach().cpu(), h[:, :-1, :].detach().cpu(), resp_mask))
            if not is_verified:
                math_kl.stats["fallback_cots"] += 1
    math_kl.stats["entries"] = len(math_kl.entries)
    if was_training:
        model.train()
    return verified_pool, math_kl


def sample_wave8_cert_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
    gsm_pool: Sequence[dict[str, Any]] | None = None,
    algo_version: str = "v2_fixed",
) -> list[dict[str, Any]]:
    """Sample rebalanced Wave-8 batch (`5 arc, 4 algo, 3 sym, 2 deep, 2 gsm8k`)."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    if algo_version not in ("v2_fixed", "v5"):
        raise ValueError(f"Unsupported algo_version={algo_version!r}")

    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        cat, sub_idx = _rebal_cat_and_sub_idx(item_idx)
        if cat == "gsm8k_train":
            if gsm_pool:
                out.append(dict(gsm_pool[sub_idx % len(gsm_pool)]))
                continue
            cat = ALL_CATEGORIES[sub_idx % 4]
        if cat == "algo_trace" and algo_version == "v5":
            for retry in range(25):
                rng = random.Random(base_seed + item_idx * 59 + retry * 1009)
                depth = (2, 4, 8, 12, 16)[(sub_idx // 3) % 5]
                cand = _gen_algo_v5(rng, depth, sub_idx, alpha_ren=((sub_idx // 15) % 4 != 0))
                if _normalize_prompt(cand["prompt"]) not in forbidden_prompts:
                    out.append(cand)
                    break
            else:
                raise RuntimeError(f"Failed disjoint Wave-8 algo_v5 sample at {item_idx}")
        else:
            out.append(_build_synth_item(cat, sub_idx, item_idx, base_seed, forbidden_prompts))
    return out


def run_wave8_cert(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    math_mode: str = "native",
    algo_version: str = "v2_fixed",
    steps: int = 1200,
    micro_bs: int = 2,
    grad_accum: int = 4,
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    kl_w: float = 0.12,
    kl_math_w: float | None = None,
    math_kl_entries: int | None = None,
    native_cand_limit: int = 160,
    train_seed: int = 0,
    max_seq_len: int = 1024,
    eval_batch_size: int = 16,
    gsm8k_limit: int = 200,
    arc_limit: int = 200,
    save_adapter_dir: str = "",
    load_adapter_dir: str = "",
    load_s: float = 0.0,
) -> dict[str, Any]:
    if math_mode not in ("human", "native"):
        raise ValueError(f"Unsupported math_mode={math_mode!r}")
    eff_kl_math_w = float(kl_math_w) if kl_math_w is not None else (0.22 if math_mode == "native" else 0.15)
    eff_kl_entries = int(math_kl_entries) if math_kl_entries is not None else (32 if math_mode == "native" else 16)

    t_ppl0 = time.monotonic()
    base_cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    base_ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    base_ppl_s = time.monotonic() - t_ppl0

    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())
    train_s = 0.0
    total_tokens = 0
    skipped_steps = 0
    ce_hist: list[float] = []
    kl_hist: list[float] = []
    math_kl_hist: list[float] = []
    adapter_info: dict[str, Any] = {}
    gsm_pool_len = 0
    math_kl_stats: dict[str, Any] = {}

    if not load_adapter_dir:
        raw_gsm_pool = load_disjoint_gsm8k_train_pool(forbidden, limit=800)
        cal_kl = CachedCalibrationKL(model, tokenizer, device=device)
        if math_mode == "native":
            gsm_pool, math_kl = build_native_gsm8k_pool_and_kl(
                model,
                tokenizer,
                gsm_pool=raw_gsm_pool,
                device=device,
                candidate_limit=native_cand_limit,
                kl_entries=eff_kl_entries,
                allow_fallback=False,
            )
            if not gsm_pool:
                gsm_pool = raw_gsm_pool
        else:
            gsm_pool = raw_gsm_pool
            math_kl = CachedMathKL(
                model,
                tokenizer,
                gsm_pool=gsm_pool,
                device=device,
                num_entries=eff_kl_entries,
                allow_fallback=False,
            )
        gsm_pool_len = len(gsm_pool)
        math_kl_stats = dict(math_kl.stats)
        print(
            f"[W8-{math_mode}/{algo_version}] gsm_pool={gsm_pool_len} math_kl={math_kl_stats} kl_math_w={eff_kl_math_w}",
            flush=True,
        )

        for p in model.parameters():
            p.requires_grad_(False)
        attach_lora_to_qwen(model, layer_indices=None, r=lora_r, alpha=lora_alpha, freeze_base=True)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        trainable = ensure_fp32_trainable_params(model.parameters())
        opt = FP32MasterAdamW(trainable, lr=peak_lr, weight_decay=0.01)
        backbone = model.model if hasattr(model, "model") else model
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        eff_bs = micro_bs * grad_accum
        base_train_seed = TRAIN_SEED_OFFSET + 12_000_000 + int(train_seed) * 200_000

        t_tr0 = time.monotonic()
        model.train()
        for step in range(steps):
            opt.lr = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=min_lr)
            opt.zero_grad()
            full_batch = sample_wave8_cert_batch(
                eff_bs, step, base_train_seed, forbidden, gsm_pool=gsm_pool, algo_version=algo_version
            )
            step_ce = 0.0
            for ga in range(grad_accum):
                sub = full_batch[ga * micro_bs : (ga + 1) * micro_bs]
                ids, mask, lbls = _encode_sft_with_masked_prefix(sub, tokenizer, max_seq_len=max_seq_len, device=device)
                total_tokens += int(mask.sum().item())
                out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
                ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b, chunk_size=DEFAULT_CHUNK_SIZE)
                (ce / float(grad_accum)).backward()
                step_ce += float(ce.item()) / float(grad_accum)
            kl = cal_kl.loss(model, step)
            (kl_w * kl).backward()
            mkl_val = 0.0
            if eff_kl_math_w > 0.0 and math_kl.entries:
                mkl = math_kl.loss(model, step)
                (eff_kl_math_w * mkl).backward()
                mkl_val = float(mkl.item())
            if not opt.step():
                skipped_steps += 1
            ce_hist.append(step_ce)
            kl_hist.append(float(kl.item()))
            math_kl_hist.append(mkl_val)
            if (step + 1) % 100 == 0 or step == steps - 1:
                print(
                    f"[W8-{math_mode}/{algo_version}] step={step+1}/{steps} lr={opt.lr:.2e} ce={step_ce:.4f} "
                    f"kl={float(kl.item()):.4f} mkl={mkl_val:.4f} skip={skipped_steps} elapsed={time.monotonic()-t_tr0:.1f}s",
                    flush=True,
                )
        train_s = round(time.monotonic() - t_tr0, 3)
        if save_adapter_dir:
            adapter_info = save_lora_adapter(model, save_adapter_dir)
        merge_all_lora_layers(model)
    else:
        adapter_info = load_and_merge_lora_adapter(model, load_adapter_dir, lora_r=lora_r, lora_alpha=lora_alpha)

    model.eval()
    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(base_ppl_s + (time.monotonic() - t_ppl1), 3)

    h5x_res = eval_official_hard_5x_suite(
        model, tokenizer, device=device, splits=("val", "ood"), max_new_tokens=320, batch_size=eval_batch_size
    )
    bm_res = eval_untouched_benchmark_py(
        model, tokenizer, device=device, max_new_tokens=256, batch_size=eval_batch_size
    )
    ext_res = eval_external_benchmarks(
        model, tokenizer, device=device, gsm8k_limit=gsm8k_limit, arc_limit=arc_limit, batch_size=eval_batch_size
    )

    return {
        "wave": "wave8_cert",
        "math_mode": math_mode,
        "algo_version": algo_version,
        "steps": steps if not load_adapter_dir else 0,
        "mix_per_16": dict(_REBAL_COUNTS_PER_CYCLE),
        "kl_w": kl_w,
        "kl_math_w": eff_kl_math_w,
        "gsm_train_pool": gsm_pool_len,
        "math_kl_stats": math_kl_stats,
        "adapter_saved": adapter_info,
        "timings": {"load_s": round(load_s, 3), "train_s": train_s, "ppl_s": ppl_s},
        "train_metrics": {
            "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
            "mean_math_kl": round(sum(math_kl_hist) / max(1, len(math_kl_hist)), 4) if math_kl_hist else 0.0,
            "total_tokens": total_tokens,
            "skipped_steps": skipped_steps,
        },
        "fluency": {
            "base_cal_ppl": round(base_cal_ppl, 6),
            "cal_ppl": round(cal_ppl, 6),
            "cal_ppl_ratio": round(cal_ppl / max(base_cal_ppl, 1e-8), 6),
            "base_heldout_ppl": round(base_ho_ppl, 6),
            "heldout_ppl": round(ho_ppl, 6),
            "heldout_ppl_ratio": round(ho_ppl / max(base_ho_ppl, 1e-8), 6),
            "passes_g5_ppl": (cal_ppl / max(base_cal_ppl, 1e-8) <= 1.05) and (ho_ppl / max(base_ho_ppl, 1e-8) <= 1.05),
        },
        "hard_5x_suite": h5x_res,
        "benchmark_py": bm_res,
        "external": ext_res,
    }


def run_cpu_smoke_test() -> dict[str, Any]:
    """Offline CPU verification of rebalanced 16-item mix, native GSM pool, and tiny-Qwen SFT."""
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())

    mock_train_rows = [
        {"question": f"Train math problem #{i}?", "answer": f"Step: {i}+1 = <<{i}+1={i+1}>>{i+1}\n#### {i+1}"}
        for i in range(16)
    ]
    gsm_pool = load_disjoint_gsm8k_train_pool(forbidden, limit=32, gsm_train_rows=mock_train_rows, gsm_test_rows=[])
    assert len(gsm_pool) == 16

    for algo_ver in ("v2_fixed", "v5"):
        batch = sample_wave8_cert_batch(
            32, 0, TRAIN_SEED_OFFSET + 12_000_000, forbidden, gsm_pool=gsm_pool, algo_version=algo_ver
        )
        counts: dict[str, int] = {}
        for it in batch:
            counts[it["category"]] = counts.get(it["category"], 0) + 1
            assert it["trace"].endswith(f"#### {it['expected']}")
        assert counts == {
            "arc_rule_induction": 10,
            "algo_trace": 8,
            "symbolic_logic": 6,
            "deep_state": 4,
            "gsm8k_train": 4,
        }, counts
        for step_half in (batch[:8], batch[8:16]):
            for i in range(0, 8, 2):
                assert step_half[i]["category"] != step_half[i + 1]["category"], "Adjacent pair repeated category"

    m, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    native_pool, math_kl = build_native_gsm8k_pool_and_kl(
        m, tok, gsm_pool=gsm_pool, device="cpu", candidate_limit=8, kl_entries=4, max_gen_tokens=16, max_len=128, batch_size=4, allow_fallback=True
    )
    assert len(native_pool) == 8 and math_kl.stats["entries"] == 4
    cal_kl = CachedCalibrationKL(m, tok, device="cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(m, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    opt = FP32MasterAdamW(ensure_fp32_trainable_params(m.parameters()), lr=2e-4, weight_decay=0.01)
    lm_w, lm_b = get_lm_head_weight_and_bias(m)

    b_sft = sample_wave8_cert_batch(4, 0, TRAIN_SEED_OFFSET + 12_000_000, forbidden, gsm_pool=native_pool, algo_version="v5")
    ids, mask, lbls = _encode_sft_with_masked_prefix(b_sft, tok, max_seq_len=256, device="cpu")
    out = m.model(input_ids=ids, attention_mask=mask, use_cache=False)
    ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b)
    kl = cal_kl.loss(m, 0)
    mkl = math_kl.loss(m, 0)
    (ce + 0.12 * kl + 0.22 * mkl).backward()
    assert opt.step()
    opt.zero_grad()

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "rebal_counts_per_16": dict(_REBAL_COUNTS_PER_CYCLE),
        "math_kl_stats": math_kl.stats,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-8 Stage-2 Unified Certification Runner.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--math-mode", default="native", choices=("human", "native"))
    parser.add_argument("--algo-version", default="v2_fixed", choices=("v2_fixed", "v5"))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--kl-w", type=float, default=0.12)
    parser.add_argument("--kl-math-w", type=float, default=-1.0)
    parser.add_argument("--math-kl-entries", type=int, default=0)
    parser.add_argument("--native-cand-limit", type=int, default=160)
    parser.add_argument("--gsm8k-limit", type=int, default=200)
    parser.add_argument("--arc-limit", type=int, default=200)
    parser.add_argument("--save-adapter-dir", default="")
    parser.add_argument("--load-adapter-dir", default="")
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
        out = run_wave8_cert(
            model=model,
            tokenizer=tok,
            device=device,
            math_mode=args.math_mode,
            algo_version=args.algo_version,
            steps=args.steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            kl_w=args.kl_w,
            kl_math_w=(args.kl_math_w if args.kl_math_w >= 0.0 else None),
            math_kl_entries=(args.math_kl_entries if args.math_kl_entries > 0 else None),
            native_cand_limit=args.native_cand_limit,
            gsm8k_limit=args.gsm8k_limit,
            arc_limit=args.arc_limit,
            save_adapter_dir=args.save_adapter_dir,
            load_adapter_dir=args.load_adapter_dir,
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
