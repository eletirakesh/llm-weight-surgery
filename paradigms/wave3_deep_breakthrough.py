"""Wave-3 Breakthrough Harness: Checkpointed Delta-Atomic Execution + Curriculum/Step-DPO + 3B Scaling.

Tests 4 clean arms on deep_state (private gate pool d in {2,3,5,8,12,16,20} + OOD):
  - W3-A (1.5B, Checkpointed-Atomic, d in {2,3,5,8,10}, 600 steps)
  - W3-B (1.5B, Checkpointed-Atomic, d in {2,3,5,8,10}, 450 SFT + 150 Step-DPO on d in {5,8,10})
  - W3-C (3B,   Checkpointed-Atomic, d in {2,3,5,8,10}, 600 steps, micro_bs=4 x accum=2 = eff_bs=8)
  - W3-D (3B,   Checkpointed-Atomic, d in {2,3,5} ONLY, 600 steps — pure length extrapolation control)

Never modifies benchmark.py or diagnostics/hard_5x_suite.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    chunked_token_logprobs,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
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
    _parse_and_replay_fsm,
    _parse_and_replay_registers,
    _parse_and_replay_stack,
    assert_fluency_disjointness,
    build_private_gate_pool,
    compute_protected_hashes,
    compute_text_list_ppl,
    greedy_generate_batch,
    verify_protected_hashes,
)
from paradigms.wave2_atomic_lab import (
    _format_atomic_reg_line,
    _format_atomic_stack_line,
    _seq_completion_logprob,
    cosine_warmup_lr,
    evaluate_wave2_pool,
    extract_first_error_pair,
    run_wave2_state_faithfulness_probe,
)

WAVE3_ARMS: tuple[str, ...] = ("W3-A", "W3-B", "W3-C", "W3-D")

WAVE3_CONFIGS: dict[str, dict[str, Any]] = {
    "W3-A": {
        "model_dir": "Qwen/Qwen2.5-1.5B-Instruct",
        "depths": (2, 3, 5, 8, 10),
        "steps": 600,
        "sft_steps": 600,
        "dpo_steps": 0,
        "dpo_depths": (),
        "micro_bs": 8,
        "grad_accum": 1,
        "lora_r": 32,
        "lora_alpha": 64.0,
        "peak_lr": 2e-4,
        "min_lr": 2e-5,
        "kl_w": 0.05,
    },
    "W3-B": {
        "model_dir": "Qwen/Qwen2.5-1.5B-Instruct",
        "depths": (2, 3, 5, 8, 10),
        "steps": 600,
        "sft_steps": 450,
        "dpo_steps": 150,
        "dpo_depths": (5, 8, 10),
        "micro_bs": 8,
        "grad_accum": 1,
        "lora_r": 32,
        "lora_alpha": 64.0,
        "peak_lr": 2e-4,
        "min_lr": 2e-5,
        "kl_w": 0.05,
    },
    "W3-C": {
        "model_dir": "Qwen/Qwen2.5-3B-Instruct",
        "depths": (2, 3, 5, 8, 10),
        "steps": 600,
        "sft_steps": 600,
        "dpo_steps": 0,
        "dpo_depths": (),
        "micro_bs": 4,
        "grad_accum": 2,
        "lora_r": 32,
        "lora_alpha": 64.0,
        "peak_lr": 2e-4,
        "min_lr": 2e-5,
        "kl_w": 0.05,
    },
    "W3-D": {
        "model_dir": "Qwen/Qwen2.5-3B-Instruct",
        "depths": (2, 3, 5),
        "steps": 600,
        "sft_steps": 600,
        "dpo_steps": 0,
        "dpo_depths": (),
        "micro_bs": 4,
        "grad_accum": 2,
        "lora_r": 32,
        "lora_alpha": 64.0,
        "peak_lr": 2e-4,
        "min_lr": 2e-5,
        "kl_w": 0.05,
    },
}


# ---------------------------------------------------------------------------
# Checkpointed Delta-Atomic Trace Builder (0% d=20 overflow, periodic full state)
# ---------------------------------------------------------------------------
def build_wave3_trace(prompt: str, expected: str, ckpt_every: int = 8) -> str:
    """Checkpointed Delta-Atomic trace:
    - registers: 1-hop atomic delta (`k>T c=23+5=28`) + compact named full-state
      checkpoint (`|a=6 b=-14 c=28`) every `ckpt_every` steps (avoiding redundant ckpt on final step).
    - stack_ops: Full-Markov atomic (`k>L*w=prod ST acc`).
    - fsm: Full-Markov token-anchored atomic (`k{tok}>S2 +d visits score`).
    """
    lines: list[str] = []

    if "Initial: stack=[" in prompt:
        parsed = _parse_and_replay_stack(prompt)
        if parsed is None:
            return f"#### {expected}"
        weights, init_st, init_acc, steps = parsed
        lines.append(f"Init: {''.join(init_st) if init_st else '-'} {init_acc}")
        for st in steps:
            lines.append(
                _format_atomic_stack_line(
                    st["idx"], st["op"], st["prev_stack"], st["prev_acc"], st["stack"], st["acc"], weights
                )
            )
        lines.append(f"#### {expected}")
        return "\n".join(lines)

    if "Transition table" in prompt:
        parsed = _parse_and_replay_fsm(prompt)
        if parsed is None:
            return f"#### {expected}"
        table, _all_states, init_s, init_sc, _watch, steps = parsed
        lines.append(f"Init: {init_s} 0 {init_sc}")
        for st in steps:
            dlt = table.get((st["prev_state"], st["tok"]), (st["state"], 0))[1]
            lines.append(f"{st['idx']}{st['tok']}>{st['state']} {dlt:+d} {st['visits']} {st['score']}")
        lines.append(f"#### {expected}")
        return "\n".join(lines)

    parsed = _parse_and_replay_registers(prompt)
    if parsed is None:
        return f"#### {expected}"
    init_env, steps = parsed
    reg_keys = list(init_env.keys())
    depth = len(steps)
    lines.append("Init: " + " ".join(f"{rk}={init_env[rk]}" for rk in reg_keys))
    for st in steps:
        k = int(st["idx"])
        base_line = _format_atomic_reg_line(k, st["op"], st["prev"], st["curr"])
        if (k % ckpt_every == 0) and (k < depth):
            ckpt = " ".join(f"{rk}={st['curr'][rk]}" for rk in reg_keys)
            lines.append(f"{base_line}|{ckpt}")
        else:
            lines.append(base_line)
    lines.append(f"#### {expected}")
    return "\n".join(lines)


def sample_wave3_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
    depth_choices: Sequence[int],
) -> list[dict[str, Any]]:
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        depth = int(depth_choices[(item_idx // 3) % len(depth_choices)])
        built: dict[str, Any] | None = None
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 37 + retry * 1009)
            item = h5x._generate_deep_state(rng, depth, "dev", item_idx)
            if _normalize_prompt(item["prompt"]) in forbidden_prompts:
                continue
            trace = build_wave3_trace(item["prompt"], item["expected"])
            built = {
                "prompt": item["prompt"],
                "expected": item["expected"],
                "trace": trace,
                "depth": depth,
                "subtype": item["subtype"],
            }
            break
        if built is None:
            raise RuntimeError(f"Failed to sample disjoint Wave-3 item at idx={item_idx}")
        out.append(built)
    return out


def _encode_sft_batch(
    batch: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eos_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id
    seqs, lbls = [], []
    for it in batch:
        p_txt = format_chat_prompt(it["prompt"], tokenizer=tokenizer)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(it["trace"], add_special_tokens=False)["input_ids"] + [int(eos_id)]
        if len(p_ids) + len(t_ids) > max_seq_len:
            keep_p = max(32, max_seq_len - len(t_ids))
            p_ids = p_ids[-keep_p:]
            if len(p_ids) + len(t_ids) > max_seq_len:
                t_ids = t_ids[: max_seq_len - len(p_ids)]
        seqs.append(p_ids + t_ids)
        lbls.append([-100] * len(p_ids) + list(t_ids))
    max_l = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_l), int(pad_id), dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    labels = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, lbls)):
        n = len(s)
        input_ids[i, :n] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(l, dtype=torch.long)
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def save_lora_adapter(model: nn.Module, save_dir: str | Path) -> dict[str, Any]:
    """Save only LoRA A/B weights cleanly (tiny ~40-90MB file, zero base bloat)."""
    p = Path(save_dir)
    p.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}
    out_file = p / "lora_adapter.pt"
    torch.save(state, out_file)
    return {"path": str(out_file), "tensors": len(state), "size_mb": round(out_file.stat().st_size / (1024 * 1024), 2)}


def merge_all_lora_layers(model: nn.Module) -> int:
    merged = 0
    for mod in model.modules():
        if hasattr(mod, "merge_delta") and callable(mod.merge_delta):
            mod.merge_delta()
            merged += 1
    return merged


@torch.no_grad()
def mine_wave3_step_dpo_pairs(
    model: nn.Module,
    tokenizer: Any,
    forbidden_prompts: frozenset[str],
    device: str | torch.device,
    base_seed: int,
    dpo_depths: Sequence[int] = (5, 8, 10),
    num_prompts: int = 480,
    gen_batch_size: int = 32,
    max_new_tokens: int = 240,
    max_seq_len: int = 896,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.monotonic()
    items = sample_wave3_batch(
        batch_size=num_prompts,
        step_seed=0,
        base_seed=base_seed,
        forbidden_prompts=forbidden_prompts,
        depth_choices=dpo_depths,
    )
    prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
    preds, _trunc = greedy_generate_batch(
        model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=gen_batch_size, stop_on_hash=True
    )
    was_training = model.training
    model.eval()
    pairs: list[dict[str, Any]] = []
    for it, pred in zip(items, preds):
        ext = extract_first_error_pair(it["prompt"], it["trace"], pred, tokenizer=tokenizer, max_seq_len=max_seq_len)
        if ext is None:
            continue
        w_ids, w_start, l_ids, l_start, div_idx = ext
        ref_lp_w = float(_seq_completion_logprob(model, w_ids, w_start, device=device).item())
        ref_lp_l = float(_seq_completion_logprob(model, l_ids, l_start, device=device).item())
        pairs.append(
            {
                "w_ids": w_ids,
                "w_start": w_start,
                "l_ids": l_ids,
                "l_start": l_start,
                "div_idx": div_idx,
                "ref_lp_w": ref_lp_w,
                "ref_lp_l": ref_lp_l,
                "depth": it["depth"],
                "subtype": it["subtype"],
            }
        )
    if was_training:
        model.train()
    stats = {
        "rollout_prompts": len(items),
        "failed_pairs_mined": len(pairs),
        "failure_yield_rate": round(len(pairs) / max(1, len(items)), 4),
        "rollout_s": round(time.monotonic() - t0, 3),
        "dpo_depths": list(dpo_depths),
    }
    return pairs, stats


def run_wave3_arm(
    arm: str,
    model: nn.Module,
    tokenizer: Any,
    gate_pool: dict[str, Any],
    device: str | torch.device,
    steps_override: int | None = None,
    dpo_rollout_prompts: int = 480,
    train_seed: int = 0,
    max_seq_len: int = 896,
    max_new_tokens: int = 320,
    eval_batch_size: int = 16,
    probe_limit: int = 24,
    load_s: float = 0.0,
    save_adapter_dir: str = "",
) -> dict[str, Any]:
    cfg = dict(WAVE3_CONFIGS[arm])
    total_steps = int(steps_override) if steps_override is not None else int(cfg["steps"])
    sft_steps = int(cfg["sft_steps"]) if steps_override is None else (max(1, total_steps // 2) if cfg["dpo_steps"] > 0 else total_steps)
    dpo_steps = int(total_steps - sft_steps)
    micro_bs = int(cfg["micro_bs"])
    grad_accum = int(cfg["grad_accum"])
    eff_bs = micro_bs * grad_accum
    peak_lr = float(cfg["peak_lr"])
    min_lr = float(cfg["min_lr"])
    kl_w = float(cfg["kl_w"])

    t_ppl0 = time.monotonic()
    base_cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    base_ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    base_ppl_s = time.monotonic() - t_ppl0

    cal_kl = CachedCalibrationKL(model, tokenizer, device=device)

    total_params = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(
        model,
        layer_indices=None,
        r=int(cfg["lora_r"]),
        alpha=float(cfg["lora_alpha"]),
        freeze_base=True,
    )
    trainable = ensure_fp32_trainable_params(model.parameters())
    trainable_params_count = sum(p.numel() for p in trainable)
    opt = FP32MasterAdamW(trainable, lr=peak_lr, weight_decay=0.01)

    backbone = model.model if hasattr(model, "model") else model
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    forbidden = gate_pool["prompts"]
    base_train_seed = TRAIN_SEED_OFFSET + 800_000 + int(train_seed) * 100_000

    ce_hist: list[float] = []
    dpo_hist: list[float] = []
    kl_hist: list[float] = []
    dpo_metrics: dict[str, Any] = {}
    total_tokens = 0
    skipped_steps = 0
    t_train0 = time.monotonic()
    model.train()

    # Stage 1: SFT
    for step in range(sft_steps):
        lr_now = cosine_warmup_lr(step, total_steps, peak_lr=peak_lr, min_lr=min_lr)
        opt.lr = lr_now
        opt.zero_grad()

        step_ce = 0.0
        full_batch = sample_wave3_batch(
            batch_size=eff_bs,
            step_seed=step,
            base_seed=base_train_seed,
            forbidden_prompts=forbidden,
            depth_choices=cfg["depths"],
        )
        for ga in range(grad_accum):
            sub = full_batch[ga * micro_bs : (ga + 1) * micro_bs]
            ids, mask, lbls = _encode_sft_batch(sub, tokenizer, max_seq_len=max_seq_len, device=device)
            total_tokens += int(mask.sum().item())
            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
            ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b, chunk_size=DEFAULT_CHUNK_SIZE)
            (ce / float(grad_accum)).backward()
            step_ce += float(ce.item()) / float(grad_accum)

        kl = cal_kl.loss(model, step)
        (kl_w * kl).backward()
        stepped = opt.step()
        if not stepped:
            skipped_steps += 1
        ce_hist.append(step_ce)
        kl_hist.append(float(kl.item()))
        if (step + 1) % 50 == 0 or step == sft_steps - 1:
            print(
                f"[{arm}] SFT step={step+1}/{total_steps} lr={lr_now:.2e} ce={step_ce:.4f} "
                f"kl={float(kl.item()):.4f} skip={skipped_steps} elapsed={time.monotonic()-t_train0:.1f}s",
                flush=True,
            )

    # Stage 2: On-Policy First-Error Step-DPO (W3-B only)
    if dpo_steps > 0:
        pairs, dpo_stats = mine_wave3_step_dpo_pairs(
            model=model,
            tokenizer=tokenizer,
            forbidden_prompts=forbidden,
            device=device,
            base_seed=base_train_seed + 500_000,
            dpo_depths=cfg["dpo_depths"],
            num_prompts=dpo_rollout_prompts,
            gen_batch_size=32,
            max_new_tokens=240,
            max_seq_len=max_seq_len,
        )
        dpo_metrics = dict(dpo_stats)
        rng_dpo = random.Random(base_train_seed + 777)
        model.train()
        for d_idx in range(dpo_steps):
            g_step = sft_steps + d_idx
            lr_now = cosine_warmup_lr(g_step, total_steps, peak_lr=peak_lr, min_lr=min_lr)
            opt.lr = lr_now
            opt.zero_grad()

            # Fresh SFT anchor batch
            sft_batch = sample_wave3_batch(
                batch_size=micro_bs,
                step_seed=g_step,
                base_seed=base_train_seed,
                forbidden_prompts=forbidden,
                depth_choices=cfg["depths"],
            )
            ids, mask, lbls = _encode_sft_batch(sft_batch, tokenizer, max_seq_len=max_seq_len, device=device)
            total_tokens += int(mask.sum().item())
            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
            ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b, chunk_size=DEFAULT_CHUNK_SIZE)
            ce.backward()

            dpo_val = 0.0
            if pairs:
                chosen_pairs = [rng_dpo.choice(pairs) for _ in range(min(4, len(pairs)))]
                for pr in chosen_pairs:
                    w_ids = torch.tensor([pr["w_ids"]], dtype=torch.long, device=device)
                    l_ids = torch.tensor([pr["l_ids"]], dtype=torch.long, device=device)
                    total_tokens += int(w_ids.numel() + l_ids.numel())
                    hw = backbone(input_ids=w_ids, use_cache=False).last_hidden_state
                    hl = backbone(input_ids=l_ids, use_cache=False).last_hidden_state
                    lp_w = chunked_token_logprobs(hw[:, :-1, :], w_ids[:, 1:], lm_w, lm_b, chunk_size=DEFAULT_CHUNK_SIZE)[0]
                    lp_l = chunked_token_logprobs(hl[:, :-1, :], l_ids[:, 1:], lm_w, lm_b, chunk_size=DEFAULT_CHUNK_SIZE)[0]
                    s_idx = int(pr["w_start"]) - 1
                    pol_w = lp_w[s_idx:].sum()
                    pol_l = lp_l[s_idx:].sum()
                    margin = 0.1 * ((pol_w - float(pr["ref_lp_w"])) - (pol_l - float(pr["ref_lp_l"])))
                    loss_p = (-0.5 * F.logsigmoid(margin)) / float(len(chosen_pairs))
                    loss_p.backward()
                    dpo_val += float((-F.logsigmoid(margin)).item()) / float(len(chosen_pairs))

            kl = cal_kl.loss(model, g_step)
            (kl_w * kl).backward()
            stepped = opt.step()
            if not stepped:
                skipped_steps += 1
            ce_hist.append(float(ce.item()))
            dpo_hist.append(dpo_val)
            kl_hist.append(float(kl.item()))
            if (d_idx + 1) % 50 == 0 or d_idx == dpo_steps - 1:
                print(
                    f"[{arm}] DPO step={g_step+1}/{total_steps} lr={lr_now:.2e} ce={float(ce.item()):.4f} "
                    f"dpo={dpo_val:.4f} kl={float(kl.item()):.4f} skip={skipped_steps} elapsed={time.monotonic()-t_train0:.1f}s",
                    flush=True,
                )
        dpo_metrics["final_dpo_loss"] = round(dpo_hist[-1], 4) if dpo_hist else 0.0

    train_s = round(time.monotonic() - t_train0, 3)

    adapter_info: dict[str, Any] = {}
    if save_adapter_dir:
        adapter_info = save_lora_adapter(model, save_adapter_dir)

    merge_all_lora_layers(model)
    model.eval()

    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(base_ppl_s + (time.monotonic() - t_ppl1), 3)

    probe_res = run_wave2_state_faithfulness_probe(
        model, tokenizer, gate_pool["in_vocab"], device=device, trace_fmt="atomic", limit=probe_limit
    )
    in_vocab_res = evaluate_wave2_pool(
        model, tokenizer, gate_pool["in_vocab"], device=device, split_name="private_val", max_new_tokens=max_new_tokens, batch_size=eval_batch_size
    )
    ood_res = evaluate_wave2_pool(
        model, tokenizer, gate_pool["ood"], device=device, split_name="private_ood", max_new_tokens=max_new_tokens, batch_size=eval_batch_size
    )

    skipped_rate = round(skipped_steps / max(1, total_steps), 4)
    return {
        "arm": arm,
        "config": cfg,
        "train_seed": int(train_seed),
        "adapter_saved": adapter_info,
        "timings": {
            "load_s": round(load_s, 3),
            "train_s": train_s,
            "probe_tf_s": probe_res["elapsed_s"],
            "gen_s": round(in_vocab_res["gen_s"] + ood_res["gen_s"], 3),
            "eval_s": round(in_vocab_res["eval_s"] + ood_res["eval_s"], 3),
            "ppl_s": ppl_s,
        },
        "compute": {
            "steps": total_steps,
            "eff_batch_size": eff_bs,
            "total_tokens": int(total_tokens),
            "tokens_per_step": round(total_tokens / max(1, total_steps), 1),
            "total_params": int(total_params),
            "trainable_params": int(trainable_params_count),
            "est_flops": int(6 * total_params * total_tokens),
            "skipped_steps": int(skipped_steps),
            "skipped_step_rate": skipped_rate,
            "valid_run": skipped_rate <= 0.01,
        },
        "train_metrics": {
            "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
        },
        "dpo_metrics": dpo_metrics,
        "fluency": {
            "base_cal_ppl": round(base_cal_ppl, 6),
            "cal_ppl": round(cal_ppl, 6),
            "cal_ppl_ratio": round(cal_ppl / max(base_cal_ppl, 1e-8), 6),
            "base_heldout_ppl": round(base_ho_ppl, 6),
            "heldout_ppl": round(ho_ppl, 6),
            "heldout_ppl_ratio": round(ho_ppl / max(base_ho_ppl, 1e-8), 6),
            "passes_g5_ppl": (cal_ppl / max(base_cal_ppl, 1e-8) <= 1.05) and (ho_ppl / max(base_ho_ppl, 1e-8) <= 1.05),
        },
        "mechanism_probe": probe_res,
        "private_val": in_vocab_res,
        "private_ood": ood_res,
    }


def run_cpu_smoke_test() -> dict[str, Any]:
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    gate_pool = build_private_gate_pool(items_per_depth=1, ood_items_per_depth=1)

    # Real Qwen2.5 tokenizer d=20 length & replay verification (60 items, 20/subtype)
    real_tok_check: dict[str, Any] = {}
    base_dir = ROOT / "models" / "base"
    if base_dir.is_dir():
        from transformers import AutoTokenizer

        rtok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
        rng = random.Random(202603)
        max_by_sub: dict[str, int] = {"registers": 0, "stack_ops": 0, "fsm": 0}
        for i in range(60):
            it = h5x._generate_deep_state(rng, 20, "dev", i)
            tr = build_wave3_trace(it["prompt"], it["expected"])
            ok, _, _ = it["verifier"](tr)
            assert ok, f"Wave-3 trace verifier failed on {it['subtype']}"
            n_tok = len(rtok(tr, add_special_tokens=False)["input_ids"])
            if n_tok > max_by_sub[it["subtype"]]:
                max_by_sub[it["subtype"]] = n_tok
        assert max(max_by_sub.values()) <= 315, f"d=20 trace too long: {max_by_sub}"
        real_tok_check = {"d20_max_tokens_by_subtype": max_by_sub, "d20_over_320": 0}

    summaries: dict[str, Any] = {}
    for arm in WAVE3_ARMS:
        model, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
        res = run_wave3_arm(
            arm=arm,
            model=model,
            tokenizer=tok,
            gate_pool=gate_pool,
            device="cpu",
            steps_override=2,
            dpo_rollout_prompts=6,
            max_seq_len=192,
            max_new_tokens=6,
            eval_batch_size=2,
            probe_limit=2,
        )
        summaries[arm] = {
            "final_ce": res["train_metrics"]["final_ce"],
            "valid_run": res["compute"]["valid_run"],
            "dpo_metrics": res["dpo_metrics"],
        }
    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "real_tok_check": real_tok_check,
        "summaries": summaries,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-3 Checkpointed Delta-Atomic + 3B Breakthrough Harness.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--arm", default="W3-A", choices=list(WAVE3_ARMS))
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--items-per-depth", type=int, default=24)
    parser.add_argument("--ood-items-per-depth", type=int, default=12)
    parser.add_argument("--max-seq-len", type=int, default=896)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--probe-limit", type=int, default=24)
    parser.add_argument("--save-adapter-dir", default="")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    if args.cpu_smoke_test:
        out = run_cpu_smoke_test()
    else:
        prot_before = compute_protected_hashes()
        assert_fluency_disjointness()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_cuda_dtype(device)
        model_dir = args.model_dir or WAVE3_CONFIGS[args.arm]["model_dir"]
        t_ld = time.monotonic()
        model, tok = load_qwen_model(model_dir, device=device, dtype=dtype)
        load_s = time.monotonic() - t_ld
        gate_pool = build_private_gate_pool(
            items_per_depth=args.items_per_depth, ood_items_per_depth=args.ood_items_per_depth
        )
        out = run_wave3_arm(
            arm=args.arm,
            model=model,
            tokenizer=tok,
            gate_pool=gate_pool,
            device=device,
            steps_override=args.steps if args.steps > 0 else None,
            train_seed=args.train_seed,
            max_seq_len=args.max_seq_len,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            probe_limit=args.probe_limit,
            load_s=load_s,
            save_adapter_dir=args.save_adapter_dir,
        )
        out["model_dir"] = model_dir
        out["device"] = device
        out["dtype"] = str(dtype)
        out["protected_files"] = verify_protected_hashes(prot_before)

    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
