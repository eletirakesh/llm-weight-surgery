"""Track 1: VeriSynth-R1 (Trace-Primed SFT d<=5 -> Batched Cloud GRPO d=2..16 -> fp32 Dual-Gram A_l P_perp).

Implements Phase 1 specifications & skeptic gates:
- Stage 1: Shallow trace-primed SFT (d <= 5) + KL-only calibration regularization.
- Stage 2: Batched cloud GRPO (d = 2..16, G = 12, B_p = 4) with fp32 chunked
  log-softmax, clamped log-ratios [-20, 20], Schulman unbiased KL, and training-only
  anti-shortcut penalty (-0.30 * I[toks_before_#### < 2d]).
- Stage 3: Fast fp32 Dual-Gram A_l P_perp sleep merge (< 1e-5 orth residual).
- Mandatory ablations:
  - ``none``: Full VeriSynth-R1
  - ``sft_only_d5``: Equal-FLOP SFT-only on d <= 5
  - ``sft_only_d2_16``: Equal-FLOP SFT-only on d = 2..16 oracle traces
  - ``no_p_perp``: Full SFT+GRPO merged without P_perp projection
"""

from __future__ import annotations

import argparse
import json
import math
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

from diagnostics import hard_5x_suite as h5x
from paradigms.phase2_common import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TARGET_MODULES,
    TRAIN_SEED_OFFSET,
    LoRALinear,
    assert_zero_suite_overlap,
    attach_lora_to_qwen,
    build_fp32_master_optimizer,
    build_optimizer,
    build_tiny_qwen_for_smoke_test,
    chunked_ce_loss,
    chunked_token_logprobs,
    collect_calibration_activations,
    compute_calibration_kl,
    compute_step0_ppl_delta,
    default_baseline_ppl,
    disable_lora_context,
    dual_gram_project_and_merge,
    ensure_fp32_trainable_params,
    evaluate_model_on_suite,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    load_qwen_model,
    resolve_cuda_dtype,
    resolve_upper_half_layers,
    run_equal_flop_sft,
    sample_trace_primed_batch,
    unwrap_lora_adapters,
)

ABLATIONS: tuple[str, ...] = ("none", "sft_only_d5", "sft_only_d2_16", "no_p_perp")


def _tokens_before_hash(response_text: str, response_len: int, tokenizer: Any = None) -> tuple[bool, bool, int]:
    m = re.search(r"####", response_text)
    if m:
        prefix = response_text[: m.start()].strip()
        if not prefix:
            return True, False, 0
        if tokenizer is not None:
            try:
                return True, False, len(tokenizer.encode(prefix, add_special_tokens=False))
            except Exception:
                pass
        return True, False, len(prefix.split())
    has_fb = bool(re.search(r"(?:final\s+answer|answer)\s*[:=]", response_text, re.IGNORECASE))
    return False, has_fb, int(response_len)


def compute_verisynth_r1_reward(
    item: dict[str, Any],
    response_text: str,
    response_len: int,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Training-only VeriSynth-R1 reward with length budget & anti-shortcut penalty."""
    verified_bool, extracted, detail = item["verifier"](response_text)
    verified = 1.0 if verified_bool else 0.0
    depth = max(1, int(item.get("depth", 2)))
    l_budget = min(320, 48 + 16 * depth)

    has_hash, has_fb, tok_before = _tokens_before_hash(response_text, response_len, tokenizer=tokenizer)
    r_fmt = 1.0 if has_hash else (0.5 if has_fb else 0.0)
    len_penalty = 0.001 * max(0, int(response_len) - l_budget)
    shortcut_penalty = 0.30 if (tok_before < 2 * depth) else 0.0

    reward = verified + 0.10 * r_fmt - len_penalty - shortcut_penalty
    return {
        "reward": float(reward),
        "verified": bool(verified_bool),
        "r_fmt": float(r_fmt),
        "toks_before_hash": int(tok_before),
        "extracted": extracted,
        "detail": detail,
    }


def _backbone_hidden(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    if attention_mask is not None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    else:
        out = backbone(input_ids=input_ids, use_cache=False)
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


@torch.no_grad()
def _generate_rollouts(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    group_size: int,
    max_new_tokens: int,
    temperature: float = 0.8,
) -> torch.Tensor:
    """Sample ``group_size`` parallel token rollouts for one prompt."""
    was_training = model.training
    model.eval()
    device = prompt_ids.device
    batch_prompt = prompt_ids.expand(group_size, -1)

    if hasattr(model, "generate"):
        try:
            eos_id = getattr(tokenizer, "eos_token_id", 1)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = eos_id
            gen_ids = model.generate(
                input_ids=batch_prompt,
                attention_mask=torch.ones_like(batch_prompt),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            if was_training:
                model.train()
            return gen_ids[:, prompt_ids.size(1) :]
        except Exception:
            pass

    # Fallback greedy/sampled loop for mock or minimal models
    cur = batch_prompt
    eos_id = getattr(tokenizer, "eos_token_id", 1)
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    for _ in range(max_new_tokens):
        h = _backbone_hidden(model, cur)[:, -1, :]
        logits = torch.nn.functional.linear(h.to(lm_w.dtype), lm_w, lm_b).float() / max(temperature, 1e-3)
        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        cur = torch.cat([cur, next_tok], dim=1)
        finished |= next_tok.squeeze(-1) == eos_id
        if bool(finished.all().item()):
            break
    if was_training:
        model.train()
    return cur[:, prompt_ids.size(1) :]


def _trim_rollout(resp_1d: torch.Tensor, eos_id: int | None, pad_id: int | None) -> torch.Tensor:
    """Strip trailing padding and tokens after the first EOS token."""
    seq = resp_1d
    if eos_id is not None:
        eos_pos = (seq == int(eos_id)).nonzero(as_tuple=False)
        if eos_pos.numel() > 0:
            seq = seq[: int(eos_pos[0].item()) + 1]
    if pad_id is not None and pad_id != eos_id:
        while seq.numel() > 0 and int(seq[-1].item()) == int(pad_id):
            seq = seq[:-1]
    return seq.unsqueeze(0)


def compute_grpo_rollout_loss(
    model: nn.Module,
    adapters: dict[str, LoRALinear],
    prompt_ids: torch.Tensor,
    resp_ids: torch.Tensor,
    lp_old: torch.Tensor,
    lp_ref: torch.Tensor,
    advantage: float,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, float]:
    """Compute clipped GRPO surrogate + Schulman unbiased KL in ``fp32`` chunks."""
    t_p = int(prompt_ids.size(1))
    t_y = int(resp_ids.size(1))
    if t_y == 0:
        z = sum((p.sum() * 0.0 for p in model.parameters() if p.requires_grad), torch.zeros((), device=prompt_ids.device))
        return z, 0.0

    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
    h_full = _backbone_hidden(model, full_ids)
    h_resp = h_full[:, t_p - 1 : t_p + t_y - 1, :]
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    lp_new = chunked_token_logprobs(h_resp, resp_ids, lm_w, lm_b, chunk_size=chunk_size)

    log_ratio = torch.clamp(lp_new - lp_old.detach().float(), -20.0, 20.0)
    rho = torch.exp(log_ratio)
    adv_t = lp_new.new_full(lp_new.shape, float(advantage))
    surr1 = rho * adv_t
    surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
    surrogate = torch.minimum(surr1, surr2)

    delta_kl = torch.clamp(lp_ref.detach().float() - lp_new, -20.0, 20.0)
    d_kl = torch.exp(delta_kl) - delta_kl - 1.0
    loss = -(surrogate - beta_kl * d_kl).mean()
    return loss, float(d_kl.mean().item())


def run_verisynth_r1_train(
    model: nn.Module,
    tokenizer: Any,
    ablation: str = "none",
    device: str = "cpu",
    sft_steps: int = 150,
    grpo_steps: int = 200,
    batch_size: int = 4,
    grpo_batch_size: int = 2,
    group_size: int = 12,
    lr: float = 1e-4,
    kl_weight: float = 0.1,
    beta_kl: float = 0.04,
    max_new_tokens: int = 320,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    offload_to_cpu: bool = False,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    """Execute VeriSynth-R1 or one of its mandatory ablations."""
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}; expected one of {ABLATIONS}.")

    upper_layers = resolve_upper_half_layers(int(model.config.num_hidden_layers))
    adapters = attach_lora_to_qwen(
        model,
        layer_indices=upper_layers,
        target_modules=DEFAULT_TARGET_MODULES,
        r=lora_r,
        alpha=lora_alpha,
        freeze_base=True,
    )
    params = ensure_fp32_trainable_params([p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)])
    step0 = compute_step0_ppl_delta(model, tok := tokenizer, device=device)

    total_equal_steps = int(sft_steps) + int(grpo_steps)
    stage1_stats: dict[str, Any] = {}
    stage2_stats: dict[str, Any] = {}

    if ablation == "sft_only_d5":
        stage1_stats = run_equal_flop_sft(
            model=model,
            tokenizer=tok,
            trainable_params=params,
            num_steps=total_equal_steps,
            batch_size=batch_size,
            depth_range=(1, 5),
            device=device,
            lr=lr,
            kl_weight=kl_weight,
            chunk_size=chunk_size,
            base_seed=TRAIN_SEED_OFFSET,
            offload_to_cpu=offload_to_cpu,
        )
    elif ablation == "sft_only_d2_16":
        stage1_stats = run_equal_flop_sft(
            model=model,
            tokenizer=tok,
            trainable_params=params,
            num_steps=total_equal_steps,
            batch_size=batch_size,
            depth_range=(2, 16),
            device=device,
            lr=lr,
            kl_weight=kl_weight,
            chunk_size=chunk_size,
            base_seed=TRAIN_SEED_OFFSET + 100_000,
            offload_to_cpu=offload_to_cpu,
        )
    else:
        # Stage 1: Shallow trace-primed SFT (d <= 5)
        stage1_stats = run_equal_flop_sft(
            model=model,
            tokenizer=tok,
            trainable_params=params,
            num_steps=sft_steps,
            batch_size=batch_size,
            depth_range=(1, 5),
            device=device,
            lr=lr,
            kl_weight=kl_weight,
            chunk_size=chunk_size,
            base_seed=TRAIN_SEED_OFFSET,
            offload_to_cpu=offload_to_cpu,
        )

        # Stage 2: Batched Cloud GRPO (curriculum d=2..7 -> 4..12 -> 6..16)
        optimizer = build_fp32_master_optimizer(params, lr=lr * 0.5, offload_to_cpu=offload_to_cpu)
        grad_scale = 64.0 if any(p.dtype == torch.float16 for p in params) else 1.0
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        rewards_hist: list[float] = []
        pass_hist: list[float] = []
        nonzero_std_count = 0
        kl_hist: list[float] = []
        eos_id = getattr(tok, "eos_token_id", None)
        pad_id = getattr(tok, "pad_token_id", None)
        t_grpo = time.monotonic()
        model.train()

        for step in range(max(1, int(grpo_steps))):
            frac = step / max(1, int(grpo_steps))
            cur_depth = (2, 7) if frac < 0.35 else ((4, 12) if frac < 0.70 else (6, 16))
            batch = sample_trace_primed_batch(
                batch_size=max(1, int(grpo_batch_size)),
                depth_range=cur_depth,
                step_seed=step,
                base_seed=TRAIN_SEED_OFFSET + 200_000,
                include_suite_overlap_check=True,
            )
            assert_zero_suite_overlap(batch)
            optimizer.zero_grad()

            total_rollouts = max(1, len(batch) * group_size)
            for item in batch:
                p_str = format_chat_prompt(item["prompt"], tokenizer=tok)
                p_ids = tok(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                resp_batch = _generate_rollouts(model, tok, p_ids, group_size=group_size, max_new_tokens=max_new_tokens)

                trimmed_list: list[torch.Tensor] = []
                item_rewards: list[float] = []
                for g in range(group_size):
                    r_trim = _trim_rollout(resp_batch[g], eos_id=eos_id, pad_id=pad_id)
                    trimmed_list.append(r_trim)
                    r_txt = tok.decode(r_trim[0], skip_special_tokens=True)
                    rw = compute_verisynth_r1_reward(item, r_txt, int(r_trim.size(1)), tokenizer=tok)
                    item_rewards.append(rw["reward"])
                    pass_hist.append(1.0 if rw["verified"] else 0.0)

                r_tensor = torch.tensor(item_rewards, dtype=torch.float32)
                mean_r = float(r_tensor.mean().item())
                std_r = float(r_tensor.std(unbiased=False).item())
                rewards_hist.append(mean_r)
                if std_r >= 1e-8:
                    nonzero_std_count += 1
                advantages = [0.0 if std_r < 1e-8 else (r - mean_r) / (std_r + 1e-6) for r in item_rewards]

                t_p = int(p_ids.size(1))
                valid_entries = [(g, r_trim[0]) for g, r_trim in enumerate(trimmed_list) if int(r_trim.size(1)) > 0]
                if valid_entries:
                    g_cnt = len(valid_entries)
                    max_y = max(int(seq.size(0)) for _, seq in valid_entries)
                    fill_id = int(pad_id if pad_id is not None else (eos_id if eos_id is not None else 0))
                    resp_mat = torch.full((g_cnt, max_y), fill_id, dtype=torch.long, device=device)
                    resp_mask = torch.zeros((g_cnt, max_y), dtype=torch.float32, device=device)
                    adv_vec = torch.zeros((g_cnt, 1), dtype=torch.float32, device=device)
                    for row_i, (g_idx, seq) in enumerate(valid_entries):
                        ly = int(seq.size(0))
                        resp_mat[row_i, :ly] = seq
                        resp_mask[row_i, :ly] = 1.0
                        adv_vec[row_i, 0] = float(advantages[g_idx])

                    full_mat = torch.cat([p_ids.expand(g_cnt, -1), resp_mat], dim=1)
                    attn_mat = torch.cat(
                        [torch.ones((g_cnt, t_p), dtype=torch.long, device=device), resp_mask.long()],
                        dim=1,
                    )
                    with torch.no_grad():
                        h_old = _backbone_hidden(model, full_mat, attention_mask=attn_mat)[:, t_p - 1 : t_p + max_y - 1, :]
                        lp_old = chunked_token_logprobs(h_old, resp_mat, lm_w, lm_b, chunk_size=chunk_size)
                        with disable_lora_context(adapters):
                            h_ref = _backbone_hidden(model, full_mat, attention_mask=attn_mat)[:, t_p - 1 : t_p + max_y - 1, :]
                            lp_ref = chunked_token_logprobs(h_ref, resp_mat, lm_w, lm_b, chunk_size=chunk_size)

                    h_new = _backbone_hidden(model, full_mat, attention_mask=attn_mat)[:, t_p - 1 : t_p + max_y - 1, :]
                    lp_new = chunked_token_logprobs(h_new, resp_mat, lm_w, lm_b, chunk_size=chunk_size)

                    log_ratio = torch.clamp(lp_new - lp_old.detach().float(), -20.0, 20.0)
                    rho = torch.exp(log_ratio)
                    surr1 = rho * adv_vec
                    surr2 = torch.clamp(rho, 0.8, 1.2) * adv_vec
                    surrogate = torch.minimum(surr1, surr2)

                    delta_kl = torch.clamp(lp_ref.detach().float() - lp_new, -20.0, 20.0)
                    d_kl = torch.exp(delta_kl) - delta_kl - 1.0
                    per_tok_obj = (surrogate - beta_kl * d_kl) * resp_mask
                    tok_counts = resp_mask.sum(dim=1).clamp_min(1.0)
                    prompt_loss = -(per_tok_obj.sum(dim=1) / tok_counts).sum() * (1.0 / float(total_rollouts))
                    if torch.isfinite(prompt_loss):
                        (prompt_loss * grad_scale).backward()
                    mean_kl_prompt = float(((d_kl * resp_mask).sum() / resp_mask.sum().clamp_min(1.0)).item())
                    kl_hist.append(mean_kl_prompt)

            cal_kl = compute_calibration_kl(model, tok, device=device, adapters=adapters, step_idx=step, chunk_size=chunk_size)
            if kl_weight > 0.0 and cal_kl.requires_grad and torch.isfinite(cal_kl):
                (kl_weight * cal_kl * grad_scale).backward()

            optimizer.step(grad_scale=grad_scale, max_grad_norm=1.0)

            if (step + 1) % 10 == 0 or step == int(grpo_steps) - 1:
                recent_pass = sum(pass_hist[-max(1, len(batch) * group_size) :]) / max(1, len(batch) * group_size)
                print(
                    f"[VeriSynth-R1] step={step + 1}/{grpo_steps} depth={cur_depth} "
                    f"mean_r={rewards_hist[-1]:.3f} pass_rate={recent_pass:.3f} "
                    f"nonzero_std={nonzero_std_count} elapsed={time.monotonic() - t_grpo:.1f}s",
                    flush=True,
                )

        stage2_stats = {
            "grpo_steps": int(grpo_steps),
            "grpo_batch_size": int(grpo_batch_size),
            "group_size": int(group_size),
            "mean_reward": float(sum(rewards_hist) / max(1, len(rewards_hist))),
            "mean_pass_rate": float(sum(pass_hist) / max(1, len(pass_hist))),
            "nonzero_std_prompts": int(nonzero_std_count),
            "mean_grpo_kl": float(sum(kl_hist) / max(1, len(kl_hist))),
            "elapsed_s": round(time.monotonic() - t_grpo, 3),
        }

    # Stage 3: Dual-Gram A_l P_perp Sleep Merge
    acts = collect_calibration_activations(model, tok, adapters, device=device, max_cal_tokens=512)
    merge_stats = dual_gram_project_and_merge(
        adapters,
        acts,
        tau_cal=0.95,
        no_p_perp=(ablation == "no_p_perp"),
    )
    unwrap_lora_adapters(model)

    return {
        "paradigm": "VeriSynth-R1",
        "ablation": ablation,
        "trainable_params": sum(p.numel() for p in params),
        "lora_layers": upper_layers,
        "step0_ppl": step0,
        "stage1_sft": stage1_stats,
        "stage2_grpo": stage2_stats,
        "stage3_merge": merge_stats,
    }


def run_cpu_smoke_test(ablation: str = "none") -> dict[str, Any]:
    """Run fast CPU verification of VeriSynth-R1 and all anti-cheat invariants."""
    t0 = time.monotonic()
    results_by_ablation: dict[str, Any] = {}
    to_run = ABLATIONS if ablation == "none" else (ablation,)
    for abl in to_run:
        model, tok = build_tiny_qwen_for_smoke_test(num_layers=8, hidden_size=32, inter_size=64)
        res = run_verisynth_r1_train(
            model=model,
            tokenizer=tok,
            ablation=abl,
            device="cpu",
            sft_steps=1,
            grpo_steps=1,
            batch_size=1,
            group_size=2,
            max_new_tokens=8,
            chunk_size=8,
            lora_r=4,
            lora_alpha=8.0,
        )
        assert res["step0_ppl"]["rel_delta_pct"] < 1e-4
        if abl != "no_p_perp":
            assert res["stage3_merge"]["max_orth_residual"] < 1e-5
        results_by_ablation[abl] = res

    return {
        "status": "passed",
        "module": "phase2_verisynth_r1",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "ablations_verified": list(to_run),
        "results": results_by_ablation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 1: VeriSynth-R1 Cloud Runner & Smoke Test.")
    parser.add_argument("--cpu-smoke-test", "--smoke-test", dest="smoke_test", action="store_true")
    parser.add_argument("--mode", default="smoke", choices=["smoke", "train", "eval", "all"])
    parser.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--sft-steps", type=int, default=150)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grpo-batch-size", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-splits", default="val,ood")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, default=72)
    parser.add_argument("--baseline-ppl", type=float, default=None)
    parser.add_argument("--save-dir", default="")
    args = parser.parse_args(argv)

    if args.smoke_test or args.mode == "smoke":
        out = run_cpu_smoke_test(ablation=args.ablation)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_cuda_dtype(device)
        model, tok = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        out: dict[str, Any] = {"model_dir": args.model_dir, "mode": args.mode, "ablation": args.ablation, "dtype": str(dtype)}
        if args.mode in ("train", "all"):
            out["train"] = run_verisynth_r1_train(
                model=model,
                tokenizer=tok,
                ablation=args.ablation,
                device=device,
                sft_steps=args.sft_steps,
                grpo_steps=args.grpo_steps,
                batch_size=args.batch_size,
                grpo_batch_size=args.grpo_batch_size,
                group_size=args.group_size,
                lr=args.lr,
                max_new_tokens=args.max_new_tokens,
            )
            if args.save_dir:
                save_path = Path(args.save_dir)
                save_path.mkdir(parents=True, exist_ok=True)
                if hasattr(model, "save_pretrained"):
                    model.save_pretrained(str(save_path), safe_serialization=True)
                else:
                    torch.save(model.state_dict(), save_path / "model.pt")
                if hasattr(tok, "save_pretrained"):
                    tok.save_pretrained(str(save_path))
                out["saved_dir"] = str(save_path)
        if args.mode in ("eval", "all"):
            splits = tuple(s.strip() for s in str(args.eval_splits).split(",") if s.strip())
            b_ppl = args.baseline_ppl if args.baseline_ppl is not None else default_baseline_ppl(args.model_dir)
            out["eval"] = evaluate_model_on_suite(
                model=model,
                tokenizer=tok,
                splits=splits,
                device=device,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.eval_batch_size,
                eval_limit=args.eval_limit,
                baseline_ppl=b_ppl,
            )

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
