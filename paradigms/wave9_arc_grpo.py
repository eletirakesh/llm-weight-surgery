"""Wave-9 Verifier-Guided GRPO on `arc_rule_induction` atop Merged Wave-8 Adapter.

Warm-starts from an optional `--load-adapter-dir` (inferred rank via `infer_lora_rank`
and merged via `load_and_merge_lora_adapter` + `unwrap_lora_adapters`), attaches fresh
trainable LoRA (`--lora-r 16`, `--lora-alpha 32.0`) on all transformer linear layers,
and optimizes clipped GRPO + Schulman unbiased KL (`adapter_enabled=False` for `pi_ref`,
chunked `T_c=32` LM-head log-softmax) on strictly disjoint `_gen_arc_v4` prompts across
depths `1..6`.

Preserves all other families & fluency via configurable SFT replay
(`--sft-replay-weight`) on `deep_state`/`algo_trace`/`symbolic_logic`,
`CachedCalibrationKL` (`--kl-w`), and optional native `CachedMathKL` (`--kl-math-w`).

Never modifies `benchmark.py` or `diagnostics/hard_5x_suite.py`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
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

from benchmark import CALIBRATION_PARAGRAPHS
from diagnostics import hard_5x_suite as h5x
from paradigms.common import (
    DEFAULT_CHUNK_SIZE,
    TRAIN_SEED_OFFSET,
    _normalize_prompt,
    attach_lora_to_qwen,
    chunked_ce_loss,
    disable_lora_context,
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
    unwrap_lora_adapters,
)
from paradigms.single_atom_lab import (
    HELD_OUT_FLUENCY_PARAGRAPHS,
    CachedCalibrationKL,
    assert_fluency_disjointness,
    compute_protected_hashes,
    compute_text_list_ppl,
    verify_protected_hashes,
)
from paradigms.track_c_verisynth import (
    _count_tokens_before_marker,
    compute_chunked_grpo_rollout_loss,
    compute_sequence_resp_logprobs,
    generate_group_rollouts,
)
from paradigms.wave2_atomic_lab import cosine_warmup_lr
from paradigms.wave3_deep_breakthrough import merge_all_lora_layers, save_lora_adapter
from paradigms.wave4_full_suite import (
    eval_external_benchmarks,
    eval_official_hard_5x_suite,
    eval_untouched_benchmark_py,
)
from paradigms.wave5b_atoms import _encode_sft_with_masked_prefix
from paradigms.wave7_atoms import _gen_arc_v4, sample_wave7_arc_batch
from paradigms.wave7_cert import _build_synth_item, load_disjoint_gsm8k_train_pool
from paradigms.wave7_diag import infer_lora_rank, load_and_merge_lora_adapter
from paradigms.wave8_atoms import _gen_algo_v5
from paradigms.wave8_cert import build_native_gsm8k_pool_and_kl

REPLAY_FAMILIES: tuple[str, ...] = ("deep_state", "algo_trace", "symbolic_logic")


def _verify_arc_grid_v4(expected_grid: list[list[str]]) -> Any:
    """Verify 2D grid responses including `_gen_arc_v4` OOD background tokens (`_`, `*`, `#`)."""
    exp_norm = [[str(c).upper() for c in row] for row in expected_grid]
    has_star = any("*" in row for row in exp_norm)

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = h5x.extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = raw_ext.strip().strip("`").strip()
        if not has_star:
            cand = re.sub(r"^\*+|\*+$", "", cand).strip()
        rows_raw = [r.strip() for r in cand.split("|") if r.strip()]
        if len(rows_raw) != len(exp_norm):
            return False, cand, f"{src}; expected {len(exp_norm)} rows, got {len(rows_raw)}"
        got: list[list[str]] = []
        for idx_r, row_s in enumerate(rows_raw):
            toks = re.findall(r"[A-Za-z0-9._*#]+", row_s)
            if idx_r == len(rows_raw) - 1 and len(toks) == len(exp_norm[idx_r]) + 1 and toks[-1] == ".":
                toks = toks[:-1]
            got.append([t.upper() for t in toks])
        ok = got == exp_norm
        return ok, cand, f"{src}; expected={exp_norm}, got={got}"

    return _fn


def attach_arc_verifier(item: dict[str, Any]) -> dict[str, Any]:
    """Attach exact verifier callable to a `_gen_arc_v4` item."""
    if callable(item.get("verifier")):
        return item
    sub = item["subtype"]
    if sub == "seq_arc":
        expected_list = [int(x) for x in ast.literal_eval(str(item["expected"]))]
        item["verifier"] = h5x._verify_int_list(expected_list)
    elif sub == "grid_arc":
        expected_grid = [
            [tok for tok in row.strip().split()]
            for row in str(item["expected"]).split("|")
            if row.strip()
        ]
        item["verifier"] = _verify_arc_grid_v4(expected_grid)
    else:
        raise ValueError(f"Unsupported ARC subtype for verifier attachment: {sub!r}")
    return item


def sample_arc_grpo_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden: frozenset[str],
    depths: Sequence[int] = (1, 2, 3, 4, 5, 6),
) -> list[dict[str, Any]]:
    """Sample strictly disjoint `arc_rule_induction` prompts with attached verifiers."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    depth_tuple = tuple(int(d) for d in depths)
    if depth_tuple == (1, 2, 3, 4, 5, 6):
        items = sample_wave7_arc_batch(batch_size, step_seed, base_seed, forbidden)
        return [attach_arc_verifier(it) for it in items]

    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 61 + retry * 1009)
            depth = depth_tuple[(item_idx // 2) % len(depth_tuple)]
            cand = _gen_arc_v4(
                rng,
                depth,
                item_idx,
                shift_ood_style=((item_idx // 12) % 2 == 1),
                include_confuser=((item_idx // 24) % 3 == 1),
            )
            if _normalize_prompt(cand["prompt"]) not in forbidden:
                out.append(attach_arc_verifier(cand))
                break
        else:
            raise RuntimeError(f"Failed disjoint ARC sample at item_idx={item_idx}")
    return out


def sample_replay_sft_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden: frozenset[str],
) -> list[dict[str, Any]]:
    """Sample disjoint SFT replay items across `deep_state`, `algo_trace`, and `symbolic_logic`."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        cat = REPLAY_FAMILIES[item_idx % len(REPLAY_FAMILIES)]
        sub_idx = item_idx // len(REPLAY_FAMILIES)
        if cat == "algo_trace":
            for retry in range(25):
                rng = random.Random(base_seed + item_idx * 59 + retry * 1009)
                depth = (2, 4, 8, 12, 16)[(sub_idx // 3) % 5]
                cand = _gen_algo_v5(rng, depth, sub_idx, alpha_ren=((sub_idx // 15) % 4 != 0))
                if _normalize_prompt(cand["prompt"]) not in forbidden:
                    out.append(cand)
                    break
            else:
                raise RuntimeError(f"Failed disjoint algo_v5 replay sample at {item_idx}")
        else:
            out.append(_build_synth_item(cat, sub_idx, item_idx, base_seed, forbidden))
    return out


def compute_arc_grpo_reward(
    item: dict[str, Any],
    response_text: str,
    response_token_count: int,
    tokenizer: Any = None,
    premature_token_thresh: int = 8,
) -> dict[str, Any]:
    """Compute verifiable outcome + anti-shortcut format reward for ARC GRPO.

    - ``+1.0`` for exact verifier match
    - ``+0.10`` format/reasoning shaping when `Rule:`/`Sig:` and `####` are present
      without premature shortcut (``+0.05`` if only one of reasoning tag or `####` is present)
    - ``-0.25`` anti-shortcut penalty when `< 8` tokens precede `####`
    """
    verified_bool, extracted, detail = item["verifier"](response_text)
    verified = 1.0 if verified_bool else 0.0

    has_hash, _has_fb, tok_before = _count_tokens_before_marker(
        response_text, response_token_count, tokenizer=tokenizer
    )
    has_reasoning_tag = bool(re.search(r"(?:Rule:|Sig:)", response_text))
    premature = bool(has_hash and tok_before < premature_token_thresh)

    if premature:
        format_bonus = 0.0
        shortcut_penalty = 0.25
    else:
        shortcut_penalty = 0.0
        if has_hash and has_reasoning_tag:
            format_bonus = 0.10
        elif has_hash or has_reasoning_tag:
            format_bonus = 0.05
        else:
            format_bonus = 0.0

    total_reward = verified + format_bonus - shortcut_penalty
    return {
        "reward": float(total_reward),
        "verified": bool(verified_bool),
        "format_bonus": float(format_bonus),
        "premature": premature,
        "tokens_before_hash": int(tok_before),
        "extracted": extracted,
        "detail": detail,
    }


@torch.no_grad()
def _generate_group_rollouts_compat(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str,
    device: str | torch.device,
    group_size: int = 6,
    rollout_batch_size: int = 6,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> tuple[torch.Tensor, list[torch.Tensor], list[str]]:
    """Delegate to `generate_group_rollouts` on HF models; fallback loop on mock smoke models."""
    if hasattr(model, "generate"):
        return generate_group_rollouts(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt_text,
            device=str(device),
            group_size=group_size,
            rollout_batch_size=rollout_batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    formatted = format_chat_prompt(prompt_text, tokenizer=tokenizer)
    prompt_ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device).clone()
    eos_id = getattr(tokenizer, "eos_token_id", 1)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    lm_w, lm_b = get_lm_head_weight_and_bias(model)

    was_training = model.training
    model.eval()
    resp_id_list: list[torch.Tensor] = []
    resp_text_list: list[str] = []
    try:
        cur = prompt_ids.expand(int(group_size), -1).contiguous()
        finished = torch.zeros(int(group_size), dtype=torch.bool, device=device)
        t_p = int(prompt_ids.size(1))
        for _ in range(int(max_new_tokens)):
            out = backbone(input_ids=cur, use_cache=False)
            h = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[:, -1, :]
            logits = F.linear(h.to(lm_w.dtype), lm_w, lm_b).float() / max(float(temperature), 1e-3)
            probs = torch.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, next_tok], dim=1)
            if eos_id is not None:
                finished |= next_tok.squeeze(-1) == int(eos_id)
                if bool(finished.all().item()):
                    break
        gen = cur[:, t_p:]
        for idx in range(int(group_size)):
            seq = gen[idx]
            if eos_id is not None:
                eos_pos = (seq == int(eos_id)).nonzero(as_tuple=False)
                if eos_pos.numel() > 0:
                    seq = seq[: int(eos_pos[0].item()) + 1]
            if seq.numel() == 0 and eos_id is not None:
                seq = torch.tensor([int(eos_id)], device=device, dtype=prompt_ids.dtype)
            resp_id_list.append(seq.unsqueeze(0).contiguous().clone())
            resp_text_list.append(tokenizer.decode(seq, skip_special_tokens=True))
    finally:
        if was_training:
            model.train()
    return prompt_ids, resp_id_list, resp_text_list


def _warmstart_merge_and_attach_lora(
    model: nn.Module,
    load_adapter_dir: str,
    lora_r: int,
    lora_alpha: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Optionally merge `--load-adapter-dir` (unwrapping old LoRA), then attach fresh LoRA."""
    warmstart_info: dict[str, Any] = {}
    if load_adapter_dir:
        warmstart_info = load_and_merge_lora_adapter(model, load_adapter_dir)
        warmstart_info["unwrapped_layers"] = unwrap_lora_adapters(model)

    for p in model.parameters():
        p.requires_grad_(False)
    adapters = attach_lora_to_qwen(
        model,
        layer_indices=None,
        r=int(lora_r),
        alpha=float(lora_alpha),
        freeze_base=True,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return warmstart_info, adapters


def _grpo_step_update(
    model: nn.Module,
    tokenizer: Any,
    adapters: dict[str, Any],
    opt: FP32MasterAdamW,
    active_bundles: Sequence[dict[str, Any]],
    step: int,
    device: str | torch.device,
    forbidden: frozenset[str],
    base_replay_seed: int,
    cal_kl: CachedCalibrationKL,
    math_kl: Any | None,
    lm_w: torch.Tensor,
    lm_b: torch.Tensor | None,
    ppo_epochs: int,
    clip_eps: float,
    beta_kl: float,
    kl_w: float,
    kl_math_w: float,
    sft_replay_weight: float,
    sft_replay_bs: int,
    max_seq_len: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Run clipped GRPO + Schulman KL + SFT replay + Calibration/Math KL backward and step."""
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    total_rollouts = sum(len(b["resp_ids_list"]) for b in active_bundles)
    step_loss = 0.0
    step_grpo_kl = 0.0
    step_sft_ce = 0.0
    step_cal_kl = 0.0
    step_math_kl = 0.0
    skipped_opt = 0

    model.train()
    for ep in range(max(1, int(ppo_epochs))):
        opt.zero_grad()
        ep_loss = 0.0
        ep_kl = 0.0
        for bundle in active_bundles:
            p_ids = bundle["prompt_ids"]
            for r_ids, lp_old, lp_ref, adv in zip(
                bundle["resp_ids_list"],
                bundle["lp_olds"],
                bundle["lp_refs"],
                bundle["advantages"],
            ):
                if abs(adv) < 1e-8:
                    continue
                loss_i, kl_i = compute_chunked_grpo_rollout_loss(
                    model=model,
                    prompt_ids=p_ids,
                    resp_ids=r_ids,
                    lp_old=lp_old,
                    lp_ref=lp_ref,
                    advantage=adv,
                    clip_eps=clip_eps,
                    beta_kl=beta_kl,
                    chunk_size=chunk_size,
                    checkpoint_chunks=True,
                )
                scaled = loss_i / float(max(1, total_rollouts))
                if torch.isfinite(scaled):
                    scaled.backward()
                    ep_loss += float(scaled.detach().item())
                ep_kl += float(kl_i) / float(max(1, total_rollouts))

        if sft_replay_weight > 0.0 and sft_replay_bs > 0:
            replay_batch = sample_replay_sft_batch(
                batch_size=int(sft_replay_bs),
                step_seed=step * max(1, int(ppo_epochs)) + ep,
                base_seed=base_replay_seed,
                forbidden=forbidden,
            )
            ids_sft, mask_sft, lbls_sft = _encode_sft_with_masked_prefix(
                replay_batch, tokenizer, max_seq_len=max_seq_len, device=device
            )
            out_sft = backbone(input_ids=ids_sft, attention_mask=mask_sft, use_cache=False)
            h_sft = out_sft.last_hidden_state if hasattr(out_sft, "last_hidden_state") else out_sft[0]
            ce_sft = chunked_ce_loss(h_sft[:, :-1, :], lbls_sft[:, 1:], lm_w, lm_b, chunk_size=chunk_size)
            if torch.isfinite(ce_sft):
                (float(sft_replay_weight) * ce_sft).backward()
                step_sft_ce = float(ce_sft.detach().item())

        if kl_w > 0.0:
            ckl = cal_kl.loss(model, step, chunk_size=chunk_size)
            if torch.isfinite(ckl):
                (float(kl_w) * ckl).backward()
                step_cal_kl = float(ckl.detach().item())

        if kl_math_w > 0.0 and math_kl is not None and getattr(math_kl, "entries", None):
            mkl = math_kl.loss(model, step, chunk_size=chunk_size)
            if torch.isfinite(mkl):
                (float(kl_math_w) * mkl).backward()
                step_math_kl = float(mkl.detach().item())

        if not opt.step():
            skipped_opt += 1
        step_loss = ep_loss
        step_grpo_kl = ep_kl

    return {
        "grpo_loss": step_loss,
        "grpo_kl": step_grpo_kl,
        "sft_ce": step_sft_ce,
        "cal_kl": step_cal_kl,
        "math_kl": step_math_kl,
        "skipped_opt": skipped_opt,
    }


def run_wave9_arc_grpo(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    load_adapter_dir: str = "",
    save_adapter_dir: str = "",
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    steps: int = 200,
    prompts_per_step: int = 2,
    group_size: int = 6,
    rollout_batch_size: int = 6,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 256,
    ppo_epochs: int = 1,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    peak_lr: float = 2e-5,
    min_lr: float = 2e-6,
    kl_w: float = 0.12,
    kl_math_w: float = 0.10,
    math_kl_entries: int = 32,
    native_cand_limit: int = 160,
    sft_replay_weight: float = 0.15,
    sft_replay_bs: int = 2,
    max_seq_len: int = 1024,
    arc_depths: Sequence[int] = (1, 2, 3, 4, 5, 6),
    train_seed: int = 0,
    eval_batch_size: int = 16,
    extra_eval_tokens: int = 0,
    gsm8k_limit: int = 200,
    arc_limit: int = 200,
    load_s: float = 0.0,
) -> dict[str, Any]:
    """Warm-start from Wave-8 adapter, run verifier-guided ARC GRPO, merge, and evaluate."""
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())

    warmstart_info: dict[str, Any] = {}
    if load_adapter_dir:
        warmstart_info = load_and_merge_lora_adapter(model, load_adapter_dir)
        warmstart_info["unwrapped_layers"] = unwrap_lora_adapters(model)

    model.eval()
    t_ppl0 = time.monotonic()
    base_cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    base_ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    base_ppl_s = time.monotonic() - t_ppl0

    train_s = 0.0
    adapter_info: dict[str, Any] = {}
    math_kl_stats: dict[str, Any] = {}
    reward_hist: list[float] = []
    pass_hist: list[float] = []
    premature_hist: list[float] = []
    grpo_loss_hist: list[float] = []
    grpo_kl_hist: list[float] = []
    sft_ce_hist: list[float] = []
    cal_kl_hist: list[float] = []
    math_kl_hist: list[float] = []
    skipped_zero_var_prompts = 0
    skipped_zero_var_steps = 0
    skipped_opt_steps = 0
    total_prompts_sampled = 0

    if steps > 0:
        cal_kl = CachedCalibrationKL(model, tokenizer, device=device)
        math_kl = None
        if kl_math_w > 0.0:
            raw_gsm_pool = load_disjoint_gsm8k_train_pool(forbidden, limit=800)
            _, math_kl = build_native_gsm8k_pool_and_kl(
                model,
                tokenizer,
                gsm_pool=raw_gsm_pool,
                device=device,
                candidate_limit=native_cand_limit,
                kl_entries=math_kl_entries,
                allow_fallback=False,
            )
            math_kl_stats = dict(math_kl.stats)

        _, adapters = _warmstart_merge_and_attach_lora(
            model, load_adapter_dir="", lora_r=lora_r, lora_alpha=lora_alpha
        )
        trainable = ensure_fp32_trainable_params(model.parameters())
        opt = FP32MasterAdamW(trainable, lr=peak_lr, weight_decay=0.01)
        lm_w, lm_b = get_lm_head_weight_and_bias(model)

        base_arc_seed = TRAIN_SEED_OFFSET + 15_000_000 + int(train_seed) * 200_000
        base_replay_seed = TRAIN_SEED_OFFSET + 16_000_000 + int(train_seed) * 200_000

        t_tr0 = time.monotonic()
        for step in range(int(steps)):
            opt.lr = cosine_warmup_lr(step, int(steps), peak_lr=peak_lr, min_lr=min_lr)
            arc_batch = sample_arc_grpo_batch(
                batch_size=int(prompts_per_step),
                step_seed=step,
                base_seed=base_arc_seed,
                forbidden=forbidden,
                depths=arc_depths,
            )

            active_bundles: list[dict[str, Any]] = []
            for item in arc_batch:
                total_prompts_sampled += 1
                prompt_ids, resp_ids_list, resp_texts = _generate_group_rollouts_compat(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=item["prompt"],
                    device=device,
                    group_size=int(group_size),
                    rollout_batch_size=int(rollout_batch_size),
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                )
                r_infos = [
                    compute_arc_grpo_reward(item, txt, int(r_ids.size(1)), tokenizer=tokenizer)
                    for txt, r_ids in zip(resp_texts, resp_ids_list)
                ]
                rewards = [r["reward"] for r in r_infos]
                mean_r = sum(rewards) / len(rewards)
                var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
                std_r = math.sqrt(var_r)

                reward_hist.append(mean_r)
                pass_hist.append(sum(1.0 for r in r_infos if r["verified"]) / len(r_infos))
                premature_hist.append(sum(1.0 for r in r_infos if r["premature"]) / len(r_infos))

                if std_r < 1e-6:
                    skipped_zero_var_prompts += 1
                    continue

                advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
                model.eval()
                with disable_lora_context(adapters):
                    lp_refs = [
                        compute_sequence_resp_logprobs(model, prompt_ids, r_ids, chunk_size=DEFAULT_CHUNK_SIZE)
                        for r_ids in resp_ids_list
                    ]
                lp_olds: list[torch.Tensor | None] = (
                    [
                        compute_sequence_resp_logprobs(model, prompt_ids, r_ids, chunk_size=DEFAULT_CHUNK_SIZE)
                        for r_ids in resp_ids_list
                    ]
                    if int(ppo_epochs) > 1
                    else [None] * len(resp_ids_list)
                )
                active_bundles.append(
                    {
                        "prompt_ids": prompt_ids,
                        "resp_ids_list": resp_ids_list,
                        "lp_olds": lp_olds,
                        "lp_refs": lp_refs,
                        "advantages": advantages,
                    }
                )

            if not active_bundles:
                skipped_zero_var_steps += 1
                continue

            upd = _grpo_step_update(
                model=model,
                tokenizer=tokenizer,
                adapters=adapters,
                opt=opt,
                active_bundles=active_bundles,
                step=step,
                device=device,
                forbidden=forbidden,
                base_replay_seed=base_replay_seed,
                cal_kl=cal_kl,
                math_kl=math_kl,
                lm_w=lm_w,
                lm_b=lm_b,
                ppo_epochs=ppo_epochs,
                clip_eps=clip_eps,
                beta_kl=beta_kl,
                kl_w=kl_w,
                kl_math_w=kl_math_w,
                sft_replay_weight=sft_replay_weight,
                sft_replay_bs=sft_replay_bs,
                max_seq_len=max_seq_len,
                chunk_size=DEFAULT_CHUNK_SIZE,
            )
            grpo_loss_hist.append(upd["grpo_loss"])
            grpo_kl_hist.append(upd["grpo_kl"])
            sft_ce_hist.append(upd["sft_ce"])
            cal_kl_hist.append(upd["cal_kl"])
            math_kl_hist.append(upd["math_kl"])
            skipped_opt_steps += upd["skipped_opt"]

            if (step + 1) % 20 == 0 or step == int(steps) - 1:
                recent_pass = sum(pass_hist[-max(1, int(prompts_per_step)) :]) / max(1, min(len(pass_hist), int(prompts_per_step)))
                recent_r = sum(reward_hist[-max(1, int(prompts_per_step)) :]) / max(1, min(len(reward_hist), int(prompts_per_step)))
                print(
                    f"[W9-ARC-GRPO] step={step+1}/{steps} lr={opt.lr:.2e} mean_r={recent_r:.3f} "
                    f"pass={recent_pass:.3f} loss={upd['grpo_loss']:.4f} grpo_kl={upd['grpo_kl']:.4f} "
                    f"sft={upd['sft_ce']:.4f} cal_kl={upd['cal_kl']:.4f} skip0={skipped_zero_var_prompts} "
                    f"elapsed={time.monotonic()-t_tr0:.1f}s",
                    flush=True,
                )

        train_s = round(time.monotonic() - t_tr0, 3)
        if save_adapter_dir:
            adapter_info = save_lora_adapter(model, save_adapter_dir)
        merge_all_lora_layers(model)
        unwrap_lora_adapters(model)

    model.eval()
    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(base_ppl_s + (time.monotonic() - t_ppl1), 3)

    h5x_res = eval_official_hard_5x_suite(
        model, tokenizer, device=device, splits=("val", "ood"), max_new_tokens=320, batch_size=eval_batch_size
    )
    extra_h5x: dict[str, Any] = {}
    if int(extra_eval_tokens) > 0 and int(extra_eval_tokens) != 320:
        extra_h5x[f"hard_5x_suite_{int(extra_eval_tokens)}"] = eval_official_hard_5x_suite(
            model,
            tokenizer,
            device=device,
            splits=("val", "ood"),
            max_new_tokens=int(extra_eval_tokens),
            batch_size=eval_batch_size,
        )
    bm_res = eval_untouched_benchmark_py(
        model, tokenizer, device=device, max_new_tokens=256, batch_size=eval_batch_size
    )
    ext_res = eval_external_benchmarks(
        model, tokenizer, device=device, gsm8k_limit=gsm8k_limit, arc_limit=arc_limit, batch_size=eval_batch_size
    )

    out: dict[str, Any] = {
        "wave": "wave9_arc_grpo",
        "warmstart_adapter": warmstart_info,
        "lora": {"r": int(lora_r), "alpha": float(lora_alpha)},
        "steps": int(steps),
        "prompts_per_step": int(prompts_per_step),
        "group_size": int(group_size),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_new_tokens": int(max_new_tokens),
        "clip_eps": float(clip_eps),
        "beta_kl": float(beta_kl),
        "kl_w": float(kl_w),
        "kl_math_w": float(kl_math_w),
        "sft_replay_weight": float(sft_replay_weight),
        "arc_depths": list(arc_depths),
        "math_kl_stats": math_kl_stats,
        "adapter_saved": adapter_info,
        "timings": {"load_s": round(load_s, 3), "train_s": train_s, "ppl_s": ppl_s},
        "train_metrics": {
            "total_prompts_sampled": total_prompts_sampled,
            "skipped_zero_var_prompts": skipped_zero_var_prompts,
            "skipped_zero_var_steps": skipped_zero_var_steps,
            "skipped_opt_steps": skipped_opt_steps,
            "mean_reward": round(sum(reward_hist) / max(1, len(reward_hist)), 4) if reward_hist else 0.0,
            "mean_pass_rate": round(sum(pass_hist) / max(1, len(pass_hist)), 4) if pass_hist else 0.0,
            "mean_premature_rate": round(sum(premature_hist) / max(1, len(premature_hist)), 4) if premature_hist else 0.0,
            "mean_grpo_loss": round(sum(grpo_loss_hist) / max(1, len(grpo_loss_hist)), 5) if grpo_loss_hist else 0.0,
            "mean_grpo_kl": round(sum(grpo_kl_hist) / max(1, len(grpo_kl_hist)), 5) if grpo_kl_hist else 0.0,
            "mean_sft_ce": round(sum(sft_ce_hist) / max(1, len(sft_ce_hist)), 4) if sft_ce_hist else 0.0,
            "mean_cal_kl": round(sum(cal_kl_hist) / max(1, len(cal_kl_hist)), 5) if cal_kl_hist else 0.0,
            "mean_math_kl": round(sum(math_kl_hist) / max(1, len(math_kl_hist)), 5) if math_kl_hist else 0.0,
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
    out.update(extra_h5x)
    return out


def run_cpu_smoke_test() -> dict[str, Any]:
    """Offline CPU verification: disjoint ARC sampling, adapter merge+reattach, GRPO+SFT+KL, hashes."""
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())

    # 1. Disjoint ARC sampling across depths 1..6 + exact verifier check
    arc_batch = sample_arc_grpo_batch(
        batch_size=48,
        step_seed=0,
        base_seed=TRAIN_SEED_OFFSET + 15_000_000,
        forbidden=forbidden,
        depths=(1, 2, 3, 4, 5, 6),
    )
    seen_depths: set[int] = set()
    seen_subs: set[str] = set()
    for it in arc_batch:
        assert it["category"] == "arc_rule_induction"
        assert _normalize_prompt(it["prompt"]) not in forbidden
        seen_depths.add(int(it["depth"]))
        seen_subs.add(str(it["subtype"]))
        ok_trace, _, _ = it["verifier"](it["trace"])
        ok_direct, _, _ = it["verifier"](f"Sig: test\n#### {it['expected']}")
        assert ok_trace and ok_direct, f"ARC verifier failed on oracle item: {it['subtype']}/d{it['depth']}"
    assert seen_depths == {1, 2, 3, 4, 5, 6}, f"Missing depths: {seen_depths}"
    assert seen_subs == {"seq_arc", "grid_arc"}, f"Missing subtypes: {seen_subs}"

    # 2. SFT replay sampling across deep_state, algo_trace, symbolic_logic
    replay_batch = sample_replay_sft_batch(
        batch_size=6,
        step_seed=0,
        base_seed=TRAIN_SEED_OFFSET + 16_000_000,
        forbidden=forbidden,
    )
    replay_cats = {it["category"] for it in replay_batch}
    assert replay_cats == set(REPLAY_FAMILIES), f"Unexpected replay categories: {replay_cats}"
    for it in replay_batch:
        assert _normalize_prompt(it["prompt"]) not in forbidden
        assert it["trace"].endswith(f"#### {it['expected']}")

    # 3. Reward shaping & anti-shortcut invariants
    sample_it = arc_batch[0]
    r_full = compute_arc_grpo_reward(
        sample_it,
        f"Sig: len=6->6\nRule: reverse -> add1\nStep 1: apply reverse\nStep 2: add 1\n#### {sample_it['expected']}",
        response_token_count=24,
    )
    assert r_full["verified"] and not r_full["premature"] and abs(r_full["reward"] - 1.10) < 1e-6, r_full
    r_short = compute_arc_grpo_reward(sample_it, f"#### {sample_it['expected']}", response_token_count=4)
    assert r_short["verified"] and r_short["premature"] and abs(r_short["reward"] - 0.75) < 1e-6, r_short
    r_wrong_fmt = compute_arc_grpo_reward(
        sample_it,
        "Rule: try something invalid with enough reasoning tokens before marker\n#### [999, 999]",
        response_token_count=16,
    )
    assert not r_wrong_fmt["verified"] and not r_wrong_fmt["premature"] and abs(r_wrong_fmt["reward"] - 0.10) < 1e-6, r_wrong_fmt
    r_wrong_short = compute_arc_grpo_reward(sample_it, "#### [999]", response_token_count=3)
    assert not r_wrong_short["verified"] and r_wrong_short["premature"] and abs(r_wrong_short["reward"] + 0.25) < 1e-6, r_wrong_short

    # 4. Warm-start adapter save (r=8), merge via load_and_merge_lora_adapter, unwrap, re-attach fresh LoRA (r=4)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_model, _ = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
        src_adapters = attach_lora_to_qwen(src_model, layer_indices=None, r=8, alpha=16.0, freeze_base=True)
        torch.manual_seed(123)
        for ad in src_adapters.values():
            ad.lora_B.data.normal_(std=0.02)
        saved_info = save_lora_adapter(src_model, tmpdir)
        assert saved_info["tensors"] > 0

        model, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
        base_w0 = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
        warm_info, adapters = _warmstart_merge_and_attach_lora(model, tmpdir, lora_r=4, lora_alpha=8.0)
        assert warm_info["lora_r"] == 8, f"Expected inferred r=8, got {warm_info}"
        assert warm_info["unwrapped_layers"] == len(src_adapters)
        assert not torch.allclose(base_w0, model.model.layers[0].self_attn.q_proj.base.weight, atol=1e-6)
        assert all(ad.r == 4 for ad in adapters.values())

    # 5. CachedCalibrationKL + mock CachedMathKL + Rollout -> Chunked GRPO + SFT/KL backward -> FP32MasterAdamW
    mock_train_rows = [
        {"question": f"Smoke math problem #{i}?", "answer": f"Step {i}+1\n#### {i+1}"}
        for i in range(6)
    ]
    gsm_pool = load_disjoint_gsm8k_train_pool(forbidden, limit=12, gsm_train_rows=mock_train_rows, gsm_test_rows=[])
    _, math_kl = build_native_gsm8k_pool_and_kl(
        model,
        tok,
        gsm_pool=gsm_pool,
        device="cpu",
        candidate_limit=4,
        kl_entries=2,
        max_gen_tokens=8,
        max_len=64,
        batch_size=2,
        allow_fallback=True,
    )
    assert math_kl.stats["entries"] == 2
    cal_kl = CachedCalibrationKL(model, tok, device="cpu")

    trainable = ensure_fp32_trainable_params(model.parameters())
    opt = FP32MasterAdamW(trainable, lr=5e-2, weight_decay=0.01)
    lm_w, lm_b = get_lm_head_weight_and_bias(model)

    prompt_ids, resp_ids_list, _resp_texts = _generate_group_rollouts_compat(
        model=model,
        tokenizer=tok,
        prompt_text=sample_it["prompt"],
        device="cpu",
        group_size=4,
        rollout_batch_size=2,
        max_new_tokens=10,
        temperature=0.8,
        top_p=0.95,
    )
    assert len(resp_ids_list) == 4

    # Verify zero-variance skip branch cleanly
    zero_var_rewards = [0.0, 0.0, 0.0, 0.0]
    mean_z = sum(zero_var_rewards) / len(zero_var_rewards)
    std_z = math.sqrt(sum((r - mean_z) ** 2 for r in zero_var_rewards) / len(zero_var_rewards))
    assert std_z < 1e-6

    # Exercise non-zero variance GRPO + SFT + Calibration KL + Math KL backward and optimizer step
    synth_rewards = [1.10, 0.10, -0.25, 0.10]
    mean_r = sum(synth_rewards) / len(synth_rewards)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in synth_rewards) / len(synth_rewards))
    advantages = [(r - mean_r) / (std_r + 1e-6) for r in synth_rewards]

    with disable_lora_context(adapters):
        lp_refs = [compute_sequence_resp_logprobs(model, prompt_ids, r_ids, chunk_size=4) for r_ids in resp_ids_list]
    lp_olds = [compute_sequence_resp_logprobs(model, prompt_ids, r_ids, chunk_size=4) for r_ids in resp_ids_list]

    upd0 = _grpo_step_update(
        model=model,
        tokenizer=tok,
        adapters=adapters,
        opt=opt,
        active_bundles=[
            {
                "prompt_ids": prompt_ids,
                "resp_ids_list": resp_ids_list,
                "lp_olds": lp_olds,
                "lp_refs": lp_refs,
                "advantages": advantages,
            }
        ],
        step=0,
        device="cpu",
        forbidden=forbidden,
        base_replay_seed=TRAIN_SEED_OFFSET + 16_000_000,
        cal_kl=cal_kl,
        math_kl=math_kl,
        lm_w=lm_w,
        lm_b=lm_b,
        ppo_epochs=1,
        clip_eps=0.2,
        beta_kl=0.04,
        kl_w=0.12,
        kl_math_w=0.10,
        sft_replay_weight=0.15,
        sft_replay_bs=2,
        max_seq_len=256,
        chunk_size=4,
    )
    assert upd0["skipped_opt"] == 0
    assert math.isfinite(upd0["grpo_loss"]) and math.isfinite(upd0["sft_ce"]) and upd0["sft_ce"] > 0.0
    assert any(ad.lora_B.abs().sum().item() > 0.0 for ad in adapters.values())

    # Step 1 after lora_B is non-zero verifies non-zero Schulman KL, CalKL, and MathKL
    lp_olds_1 = [compute_sequence_resp_logprobs(model, prompt_ids, r_ids, chunk_size=4) for r_ids in resp_ids_list]
    upd1 = _grpo_step_update(
        model=model,
        tokenizer=tok,
        adapters=adapters,
        opt=opt,
        active_bundles=[
            {
                "prompt_ids": prompt_ids,
                "resp_ids_list": resp_ids_list,
                "lp_olds": lp_olds_1,
                "lp_refs": lp_refs,
                "advantages": advantages,
            }
        ],
        step=1,
        device="cpu",
        forbidden=forbidden,
        base_replay_seed=TRAIN_SEED_OFFSET + 16_000_000,
        cal_kl=cal_kl,
        math_kl=math_kl,
        lm_w=lm_w,
        lm_b=lm_b,
        ppo_epochs=1,
        clip_eps=0.2,
        beta_kl=0.04,
        kl_w=0.12,
        kl_math_w=0.10,
        sft_replay_weight=0.15,
        sft_replay_bs=2,
        max_seq_len=256,
        chunk_size=4,
    )
    assert upd1["skipped_opt"] == 0
    assert upd1["grpo_kl"] > 0.0 and upd1["cal_kl"] > 0.0 and upd1["math_kl"] > 0.0
    assert math.isfinite(upd1["grpo_loss"]) and math.isfinite(upd1["sft_ce"])

    merged_cnt = merge_all_lora_layers(model)
    unwrapped_cnt = unwrap_lora_adapters(model)
    assert merged_cnt == len(adapters) and unwrapped_cnt == len(adapters)
    ppl_val = compute_text_list_ppl(model, tok, CALIBRATION_PARAGRAPHS[:2], device="cpu")
    assert math.isfinite(ppl_val) and ppl_val > 0.0

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "module": "wave9_arc_grpo",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "arc_items_checked": len(arc_batch),
        "arc_depths_seen": sorted(seen_depths),
        "replay_categories": sorted(replay_cats),
        "warmstart_inferred_r": warm_info["lora_r"],
        "fresh_lora_r": 4,
        "smoke_update_step0": upd0,
        "smoke_update_step1": upd1,
        "merged_layers": merged_cnt,
        "smoke_cal_ppl": round(ppl_val, 4),
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-9 ARC Rule Induction Verifier-Guided GRPO Runner.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--load-adapter-dir", default="")
    parser.add_argument("--save-adapter-dir", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--rollout-batch-size", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--peak-lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--kl-w", type=float, default=0.12)
    parser.add_argument("--kl-math-w", type=float, default=0.10)
    parser.add_argument("--math-kl-entries", type=int, default=32)
    parser.add_argument("--native-cand-limit", type=int, default=160)
    parser.add_argument("--sft-replay-weight", type=float, default=0.15)
    parser.add_argument("--sft-replay-bs", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--arc-depths", default="1,2,3,4,5,6")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--extra-eval-tokens", type=int, default=0)
    parser.add_argument("--gsm8k-limit", type=int, default=200)
    parser.add_argument("--arc-limit", type=int, default=200)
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
        depths = tuple(int(d.strip()) for d in str(args.arc_depths).split(",") if d.strip())
        out = run_wave9_arc_grpo(
            model=model,
            tokenizer=tok,
            device=device,
            load_adapter_dir=args.load_adapter_dir,
            save_adapter_dir=args.save_adapter_dir,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            steps=args.steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            rollout_batch_size=args.rollout_batch_size,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            ppo_epochs=args.ppo_epochs,
            clip_eps=args.clip_eps,
            beta_kl=args.beta_kl,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            kl_w=args.kl_w,
            kl_math_w=args.kl_math_w,
            math_kl_entries=args.math_kl_entries,
            native_cand_limit=args.native_cand_limit,
            sft_replay_weight=args.sft_replay_weight,
            sft_replay_bs=args.sft_replay_bs,
            max_seq_len=args.max_seq_len,
            arc_depths=depths,
            train_seed=args.train_seed,
            eval_batch_size=args.eval_batch_size,
            extra_eval_tokens=args.extra_eval_tokens,
            gsm8k_limit=args.gsm8k_limit,
            arc_limit=args.arc_limit,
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
