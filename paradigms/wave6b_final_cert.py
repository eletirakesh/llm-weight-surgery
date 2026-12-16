"""Wave-6B Grand Unified 4-Family + Disjoint GSM8K-Train Replay & Official Certification.

Compounds ALL four verified atomic execution representations on Qwen2.5-3B-Instruct:
  1. deep_state         : Checkpointed Delta-Atomic (Wave 3 winner: 60% val, d=20 50%)
  2. symbolic_logic     : 1-Hop Boolean DAG (100% val) + Fixed Alphabetical Domain-Table CSP (Wave 6A)
  3. algo_trace         : <=305-tok 1-Hop Branch-Cond + Arithmetic + OOD var/mod/len diversity (Wave 6A)
  4. arc_rule_induction : Signed Ex1+Ex2 Diffs + Stepwise Ex1 Verification + OOD mod/grid diversity (Wave 6A)
  + 12.5% Disjoint `openai/gsm8k` TRAIN split replay (0% overlap with test/benchmarks) + `kl_w=0.12`
    to prevent synthetic trace notation from leaking into English CoT benchmarks.

Certifies on:
  - Untouched diagnostics/hard_5x_suite.py (`val=72`, `ood=72`)
  - Untouched benchmark.py (`dev=24`, `val=16`)
  - Official CALIBRATION_PARAGRAPHS PPL + 30-para HELD_OUT_FLUENCY_PARAGRAPHS PPL
  - External GSM8K (test, 200 items) & ARC-Challenge (test, 200 items)

Never modifies benchmark.py or diagnostics/hard_5x_suite.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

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
    verify_protected_hashes,
)
from paradigms.wave2_atomic_lab import cosine_warmup_lr
from paradigms.wave3_deep_breakthrough import build_wave3_trace, merge_all_lora_layers, save_lora_adapter
from paradigms.wave4_full_suite import (
    _fetch_hf_rows,
    eval_external_benchmarks,
    eval_official_hard_5x_suite,
    eval_untouched_benchmark_py,
)
from paradigms.wave5b_atoms import _alpha_rename_symbolic_item, _encode_sft_with_masked_prefix, _gen_algo_v2
from paradigms.wave6a_atoms import _gen_arc_v3, build_fixed_csp_trace

ALL_CATEGORIES: tuple[str, ...] = ("deep_state", "symbolic_logic", "arc_rule_induction", "algo_trace")


def load_disjoint_gsm8k_train_pool(forbidden_prompts: frozenset[str], limit: int = 800) -> list[dict[str, Any]]:
    """Load disjoint GSM8K TRAIN split rows (zero overlap with test, benchmarks, or calibration)."""
    try:
        rows = _fetch_hf_rows("openai/gsm8k", "main", "train", limit=limit)
    except Exception:
        return []
    pool: list[dict[str, Any]] = []
    for r in rows:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if not q or "####" not in a:
            continue
        prompt = f"Solve the following math problem step by step. End with `#### <number>`.\n\n{q}"
        if _normalize_prompt(prompt) in forbidden_prompts:
            continue
        pool.append({
            "category": "gsm8k_train",
            "subtype": "math_cot",
            "depth": 0,
            "prompt": prompt,
            "expected": a.split("####")[-1].strip(),
            "trace": a,
            "masked_prefix": "",
        })
    return pool


def sample_wave6b_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
    gsm_pool: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Sample balanced 4-family batch + 1-in-8 disjoint GSM8K-train natural CoT replay item."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        # Every 8th item (12.5%) replays a natural-language GSM8K-train CoT if available
        if gsm_pool and (item_idx % 8 == 7):
            out.append(gsm_pool[(item_idx // 8) % len(gsm_pool)])
            continue

        synth_idx = item_idx - (item_idx // 8) if gsm_pool else item_idx
        cat = ALL_CATEGORIES[synth_idx % 4]
        sub_idx = synth_idx // 4
        built: dict[str, Any] | None = None
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 59 + retry * 1009)
            if cat == "deep_state":
                depth = (2, 3, 5, 8, 10)[(sub_idx // 3) % 5]
                it = h5x._generate_deep_state(rng, depth, "dev", sub_idx)
                cand = {
                    "category": cat,
                    "subtype": it["subtype"],
                    "depth": depth,
                    "prompt": it["prompt"],
                    "expected": it["expected"],
                    "trace": build_wave3_trace(it["prompt"], it["expected"]),
                    "masked_prefix": "",
                }
            elif cat == "symbolic_logic":
                depth = (2, 3, 5, 8, 12)[(sub_idx // 2) % 5]
                want_csp = (sub_idx % 2 == 0)
                kind_idx = (1 if want_csp else 0) if depth <= 2 else (2 if want_csp else 0)
                it = h5x._generate_symbolic_logic(rng, depth, "dev", kind_idx)
                if sub_idx % 3 == 1:
                    it = _alpha_rename_symbolic_item(it, rng)
                cand = {
                    "category": cat,
                    "subtype": it["subtype"],
                    "depth": depth,
                    "prompt": it["prompt"],
                    "expected": it["expected"],
                    "trace": build_fixed_csp_trace(it["prompt"], it["expected"]),
                    "masked_prefix": "",
                }
            elif cat == "algo_trace":
                depth = (2, 4, 8, 12, 16)[(sub_idx // 3) % 5]
                cand = _gen_algo_v2(rng, depth, sub_idx, alpha_ren=(sub_idx % 5 != 0))
            else:
                depth = (1, 2, 3, 4, 5, 6)[(sub_idx // 2) % 6]
                cand = _gen_arc_v3(rng, depth, sub_idx, shift_ood_style=(sub_idx % 2 == 1), include_confuser=(sub_idx % 3 == 1))

            if _normalize_prompt(cand["prompt"]) not in forbidden_prompts:
                built = cand
                break
        if built is None:
            raise RuntimeError(f"Failed disjoint Wave-6B sample for {cat} at idx={item_idx}")
        out.append(built)
    return out


def run_wave6b_cert(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    mode: str = "train",
    steps: int = 1200,
    micro_bs: int = 2,
    grad_accum: int = 4,
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    kl_w: float = 0.12,
    train_seed: int = 0,
    max_seq_len: int = 1024,
    eval_batch_size: int = 16,
    gsm8k_limit: int = 200,
    arc_limit: int = 200,
    save_adapter_dir: str = "",
    load_adapter_dir: str = "",
    load_s: float = 0.0,
) -> dict[str, Any]:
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
    adapter_info: dict[str, Any] = {}
    gsm_pool_len = 0

    if mode == "train":
        gsm_pool = load_disjoint_gsm8k_train_pool(forbidden, limit=800)
        gsm_pool_len = len(gsm_pool)
        print(f"[W6B] Loaded {gsm_pool_len} disjoint GSM8K-train replay items", flush=True)

        cal_kl = CachedCalibrationKL(model, tokenizer, device=device)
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
        base_train_seed = TRAIN_SEED_OFFSET + 8_000_000 + int(train_seed) * 200_000

        t_tr0 = time.monotonic()
        model.train()
        for step in range(steps):
            opt.lr = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=min_lr)
            opt.zero_grad()
            full_batch = sample_wave6b_batch(eff_bs, step, base_train_seed, forbidden, gsm_pool=gsm_pool)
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
            if not opt.step():
                skipped_steps += 1
            ce_hist.append(step_ce)
            kl_hist.append(float(kl.item()))
            if (step + 1) % 100 == 0 or step == steps - 1:
                print(
                    f"[W6B] step={step+1}/{steps} lr={opt.lr:.2e} ce={step_ce:.4f} "
                    f"kl={float(kl.item()):.4f} skip={skipped_steps} elapsed={time.monotonic()-t_tr0:.1f}s",
                    flush=True,
                )
        train_s = round(time.monotonic() - t_tr0, 3)
        if save_adapter_dir:
            adapter_info = save_lora_adapter(model, save_adapter_dir)
        merge_all_lora_layers(model)
    elif load_adapter_dir:
        for p in model.parameters():
            p.requires_grad_(False)
        attach_lora_to_qwen(model, layer_indices=None, r=lora_r, alpha=lora_alpha, freeze_base=True)
        pt_path = Path(load_adapter_dir) / "lora_adapter.pt"
        sd = torch.load(pt_path, map_location="cpu")
        _, unexpected = model.load_state_dict(sd, strict=False)
        adapter_info = {"loaded_from": str(pt_path), "tensors": len(sd), "unexpected": len(unexpected)}
        merge_all_lora_layers(model)

    model.eval()
    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(base_ppl_s + (time.monotonic() - t_ppl1), 3)

    h5x_res = eval_official_hard_5x_suite(model, tokenizer, device=device, splits=("val", "ood"), max_new_tokens=320, batch_size=eval_batch_size)
    bm_res = eval_untouched_benchmark_py(model, tokenizer, device=device, max_new_tokens=256, batch_size=eval_batch_size)
    ext_res = eval_external_benchmarks(model, tokenizer, device=device, gsm8k_limit=gsm8k_limit, arc_limit=arc_limit, batch_size=eval_batch_size)

    return {
        "mode": mode,
        "steps": steps if mode == "train" else 0,
        "gsm_train_pool": gsm_pool_len,
        "adapter_saved": adapter_info,
        "timings": {"load_s": round(load_s, 3), "train_s": train_s, "ppl_s": ppl_s},
        "train_metrics": {
            "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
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
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())
    dummy_gsm = [
        {"category": "gsm8k_train", "subtype": "math_cot", "depth": 0, "prompt": f"Solve math #{i}", "expected": str(i), "trace": f"Step 1: {i}\n#### {i}", "masked_prefix": ""}
        for i in range(16)
    ]
    batch = sample_wave6b_batch(32, 0, TRAIN_SEED_OFFSET + 8_500_000, forbidden, gsm_pool=dummy_gsm)
    counts: dict[str, int] = {}
    for it in batch:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
        assert it["trace"].endswith(f"#### {it['expected']}")
    assert counts["gsm8k_train"] == 4
    assert all(counts[c] == 7 for c in ALL_CATEGORIES), f"Unexpected balance: {counts}"

    m, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    cal_kl = CachedCalibrationKL(m, tok, device="cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(m, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    opt = FP32MasterAdamW(ensure_fp32_trainable_params(m.parameters()), lr=2e-4, weight_decay=0.01)
    ids, mask, lbls = _encode_sft_with_masked_prefix(batch[:4], tok, max_seq_len=256, device="cpu")
    lm_w, lm_b = get_lm_head_weight_and_bias(m)
    out = m.model(input_ids=ids, attention_mask=mask, use_cache=False)
    ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b)
    kl = cal_kl.loss(m, 0)
    (ce + 0.12 * kl).backward()
    assert opt.step()

    prot_after = verify_protected_hashes(prot_before)
    return {"status": "PASS", "elapsed_s": round(time.monotonic() - t0, 3), "counts": counts, "smoke_ce": round(float(ce.item()), 4), "protected_files": prot_after}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-6B Unified 4-Family + GSM8K-Safe Official Certification.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--mode", default="train", choices=("base", "train"))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--kl-w", type=float, default=0.12)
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
        out = run_wave6b_cert(
            model=model, tokenizer=tok, device=device, mode=args.mode, steps=args.steps,
            micro_bs=args.micro_bs, grad_accum=args.grad_accum, kl_w=args.kl_w,
            gsm8k_limit=args.gsm8k_limit, arc_limit=args.arc_limit,
            save_adapter_dir=args.save_adapter_dir, load_adapter_dir=args.load_adapter_dir, load_s=load_s,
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
