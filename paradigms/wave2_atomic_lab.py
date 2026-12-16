"""Wave-2 Controlled A/B Experiment Harness: 1-Hop Atomic Micro-Op Decomposition + On-Policy Step-DPO.

Implements the 4 locked Wave-2 arms on Qwen2.5-1.5B-Instruct (deep_state, d in {2,3,5} train only):
  - W2-A (NamedCompact)   : 400 steps, cosine LR 2e-4->2e-5 (5% warmup), k> + named regs + (tok) + compact stack, CE + KL
  - W2-B (Atomic-Exec)    : 400 steps, cosine LR 2e-4->2e-5 (5% warmup), 1-hop atomic micro-ops, CE + KL
  - W2-C (Atomic-2x)      : 800 steps, cosine LR 2e-4->2e-5 (5% warmup), 1-hop atomic micro-ops, CE + KL
  - W2-D (Atomic-StepDPO) : 300 SFT + 100 on-policy First-Error Step-DPO (mined strictly on d in {3,5}, precomputed pi_sft ref)

Imports shared gate pool, fluency PPL, LoRA, CachedCalibrationKL, and protected-file SHA-256 helpers
from paradigms/single_atom_lab.py so Wave 1 remains 100% reproducible.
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
from dataclasses import dataclass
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
    get_suite_prompts,
    load_qwen_model,
)
from paradigms.phase2_common import (
    FP32MasterAdamW,
    _exec_register_stmt,
    assert_zero_suite_overlap,
    build_tiny_qwen_for_smoke_test,
    ensure_fp32_trainable_params,
    resolve_cuda_dtype,
)
from paradigms.single_atom_lab import (
    HELD_OUT_FLUENCY_PARAGRAPHS,
    CachedCalibrationKL,
    _corrupt_fsm_step,
    _corrupt_register_step,
    _corrupt_stack_step,
    _extract_dummy_example,
    _parse_and_replay_fsm,
    _parse_and_replay_registers,
    _parse_and_replay_stack,
    _step_stack_op,
    assert_fluency_disjointness,
    build_private_gate_pool,
    compute_protected_hashes,
    compute_text_list_ppl,
    greedy_generate_batch,
    verify_protected_hashes,
)

WAVE2_ARMS: tuple[str, ...] = ("W2-A", "W2-B", "W2-C", "W2-D")


# ---------------------------------------------------------------------------
# L1: Cosine LR Schedule with 5% Warmup (matched across all 4 Wave-2 arms)
# ---------------------------------------------------------------------------
def cosine_warmup_lr(step: int, total_steps: int, peak_lr: float = 2e-4, min_lr: float = 2e-5, warmup_frac: float = 0.05) -> float:
    total = max(1, int(total_steps))
    warmup = max(1, int(round(total * warmup_frac)))
    if step < warmup:
        return min_lr + (peak_lr - min_lr) * (float(step + 1) / float(warmup))
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Wave-2 Trace Builders: named_compact (W2-A) & atomic (W2-B, W2-C, W2-D)
# ---------------------------------------------------------------------------
def _format_atomic_reg_op(op: str, prev_env: dict[str, int], curr_env: dict[str, int]) -> str:
    """Format one register op into 1-hop atomic form (e.g. 'c=23+5=28' or 'sw a=-14 b=12')."""
    s = op.strip()
    swap_m = re.fullmatch(r"SWAP\s+([A-Za-z_]\w*)\s+and\s+([A-Za-z_]\w*)", s)
    if swap_m:
        a, b = swap_m.group(1), swap_m.group(2)
        return f"sw {a}={curr_env[a]} {b}={curr_env[b]}"
    if "=" in s:
        lhs, rhs = [p.strip() for p in s.split("=", 1)]

        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            if tok in prev_env:
                v = prev_env[tok]
                return f"({v})" if v < 0 and m.start() > 0 else str(v)
            return tok

        rhs_sub = re.sub(r"\b[A-Za-z_]\w*\b", _repl, rhs)
        rhs_sub = re.sub(r"\s+", "", rhs_sub)
        return f"{lhs}={rhs_sub}={curr_env[lhs]}"
    return s


def _format_atomic_reg_line(
    k: int,
    op: str,
    prev_env: dict[str, int],
    curr_env: dict[str, int],
) -> str:
    if_m = re.fullmatch(r"IF\s+(.+?):\s*(.+?)\s+ELSE:\s*(.+)", op.strip())
    if if_m:
        cond_s, then_s, else_s = if_m.group(1).strip(), if_m.group(2).strip(), if_m.group(3).strip()
        cond_val = bool(eval(cond_s, {"__builtins__": {}}, dict(prev_env)))  # noqa: S307
        b_s = "T" if cond_val else "F"
        body = _format_atomic_reg_op(then_s if cond_val else else_s, prev_env, curr_env)
        return f"{k}>{b_s} {body}"
    body = _format_atomic_reg_op(op, prev_env, curr_env)
    return f"{k}> {body}"


def _format_atomic_stack_line(
    k: int,
    op: str,
    prev_stack: list[str],
    prev_acc: int,
    curr_stack: list[str],
    curr_acc: int,
    weights: dict[str, int],
) -> str:
    st_c = "".join(curr_stack) if curr_stack else "-"
    parts = op.split()
    kind = parts[0]
    if kind == "PUSH" and len(parts) >= 2:
        w = weights.get(parts[1], 0)
        return f"{k}>{w:+d} {st_c} {curr_acc}"
    if kind == "POP_ADD":
        if prev_stack:
            w = weights.get(prev_stack[-1], 0)
            return f"{k}>{w:+d} {st_c} {curr_acc}"
        return f"{k}>-1 {st_c} {curr_acc}"
    if kind == "ROT2":
        return f"{k}>+1 {st_c} {curr_acc}"
    if kind == "PEEK_MUL":
        if prev_stack:
            L = len(prev_stack)
            w = weights.get(prev_stack[-1], 0)
            return f"{k}>{L}*{w}={L * w} {st_c} {curr_acc}"
        return f"{k}>0 {st_c} {curr_acc}"
    if kind == "COND_POP":
        cond = (prev_acc % 2 == 0) and bool(prev_stack)
        tag = "E" if cond else "O+2"
        return f"{k}>{tag} {st_c} {curr_acc}"
    return f"{k}> {st_c} {curr_acc}"


def build_wave2_trace(prompt: str, expected: str, fmt: str = "atomic") -> str:
    """Build exact Wave-2 trace in 'named_compact' (W2-A) or 'atomic' (W2-B/C/D) format."""
    assert fmt in ("named_compact", "atomic"), f"Unsupported Wave-2 format: {fmt}"
    lines: list[str] = []

    if "Initial: stack=[" in prompt:
        parsed = _parse_and_replay_stack(prompt)
        if parsed is None:
            return f"#### {expected}"
        weights, init_st, init_acc, steps = parsed
        lines.append(f"Init: {''.join(init_st) if init_st else '-'} {init_acc}")
        for st in steps:
            k = st["idx"]
            if fmt == "atomic":
                lines.append(_format_atomic_stack_line(k, st["op"], st["prev_stack"], st["prev_acc"], st["stack"], st["acc"], weights))
            else:
                st_c = "".join(st["stack"]) if st["stack"] else "-"
                lines.append(f"{k}> {st_c} {st['acc']}")
        lines.append(f"#### {expected}")
        return "\n".join(lines)

    if "Transition table" in prompt:
        parsed = _parse_and_replay_fsm(prompt)
        if parsed is None:
            return f"#### {expected}"
        table, _all_states, init_s, init_sc, _watch, steps = parsed
        lines.append(f"Init: {init_s} 0 {init_sc}")
        for st in steps:
            k = st["idx"]
            if fmt == "atomic":
                dlt = table.get((st["prev_state"], st["tok"]), (st["state"], 0))[1]
                lines.append(f"{k}{st['tok']}>{st['state']} {dlt:+d} {st['visits']} {st['score']}")
            else:
                lines.append(f"{k}{st['tok']}> {st['state']} {st['visits']} {st['score']}")
        lines.append(f"#### {expected}")
        return "\n".join(lines)

    parsed = _parse_and_replay_registers(prompt)
    if parsed is None:
        return f"#### {expected}"
    init_env, steps = parsed
    reg_keys = list(init_env.keys())
    lines.append("Init: " + " ".join(f"{rk}={init_env[rk]}" for rk in reg_keys))
    for st in steps:
        k = st["idx"]
        if fmt == "atomic":
            lines.append(_format_atomic_reg_line(k, st["op"], st["prev"], st["curr"]))
        else:
            lines.append(f"{k}> " + " ".join(f"{rk}={st['curr'][rk]}" for rk in reg_keys))
    lines.append(f"#### {expected}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Disjoint Training Sampler (Exact 3x3 Cartesian balance across subtype x depth)
# ---------------------------------------------------------------------------
def sample_wave2_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
    depth_choices: Sequence[int] = (2, 3, 5),
    trace_fmt: str = "atomic",
) -> list[dict[str, Any]]:
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        depth = int(depth_choices[(item_idx // 3) % len(depth_choices)])
        built: dict[str, Any] | None = None
        for retry in range(25):
            seed_used = base_seed + item_idx * 97 + retry * 7919
            rng = random.Random(seed_used)
            cand = h5x._generate_deep_state(rng, depth, "train", item_idx)
            np = _normalize_prompt(cand["prompt"])
            if np not in forbidden_prompts:
                built = {
                    "id": f"w2_train_d{depth}_{item_idx}",
                    "category": "deep_state",
                    "subtype": cand["subtype"],
                    "depth": depth,
                    "prompt": cand["prompt"],
                    "expected": cand["expected"],
                    "verifier": cand["verifier"],
                    "seed_used": seed_used,
                    "trace": build_wave2_trace(cand["prompt"], cand["expected"], fmt=trace_fmt),
                }
                break
        if built is None:
            raise RuntimeError(f"Could not sample disjoint Wave-2 item at step={step_seed}, b={b_idx}")
        assert_zero_suite_overlap([built])
        out.append(built)
    return out


def encode_sft_example(prompt: str, trace: str, tokenizer: Any, max_seq_len: int = 768) -> tuple[list[int], list[int]]:
    p_str = format_chat_prompt(prompt, tokenizer=tokenizer)
    p_ids = list(tokenizer(p_str, add_special_tokens=False)["input_ids"])
    t_ids = list(tokenizer(trace, add_special_tokens=False)["input_ids"])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not t_ids or t_ids[-1] != int(eos_id)):
        t_ids = t_ids + [int(eos_id)]
    if len(t_ids) >= max_seq_len:
        t_ids = t_ids[:max_seq_len]
        p_ids = []
    elif len(p_ids) + len(t_ids) > max_seq_len:
        p_ids = p_ids[-(max_seq_len - len(t_ids)) :]
    return p_ids + t_ids, [-100] * len(p_ids) + t_ids


# ---------------------------------------------------------------------------
# W2-D: On-Policy First-Error Step-DPO Mining & Precomputed pi_sft Ref Logprobs
# ---------------------------------------------------------------------------
@dataclass
class StepDPOPair:
    w_ids: list[int]
    w_start: int  # index in w_ids where y_w starts (target positions w_start..len-1)
    l_ids: list[int]
    l_start: int
    ref_logp_w: float
    ref_logp_l: float
    step_idx: int
    subtype: str


def _seq_completion_logprob(
    model: nn.Module,
    ids_list: list[int],
    comp_start: int,
    device: str | torch.device,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Compute exact sum log p(y | prefix) for completion tokens ids_list[comp_start:]."""
    if comp_start <= 0 or comp_start >= len(ids_list):
        return torch.zeros((), device=device, dtype=torch.float32)
    ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    out = backbone(input_ids=ids_t[:, :-1], use_cache=False)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    # Slice strictly to completion prediction positions (comp_start-1 .. len-2)
    h_comp = h[:, comp_start - 1 :, :]
    y_comp = ids_t[:, comp_start:]
    lps = chunked_token_logprobs(h_comp, y_comp, lm_head_weight=lm_w, lm_head_bias=lm_b, chunk_size=chunk_size)
    return lps.sum()


def extract_first_error_pair(
    prompt: str,
    oracle_trace: str,
    pred_text: str,
    tokenizer: Any,
    max_seq_len: int = 768,
) -> tuple[list[int], int, list[int], int, int] | None:
    """Find first diverging line k* between oracle_trace and pred_text -> (w_ids, w_start, l_ids, l_start, line_idx)."""
    o_lines = [ln.strip() for ln in oracle_trace.splitlines() if ln.strip()]
    p_lines = [ln.strip() for ln in pred_text.splitlines() if ln.strip()]
    if not o_lines:
        return None
    if not p_lines:
        raw = pred_text.strip() or pred_text[:24]
        if not raw:
            return None
        p_lines = [raw]
    div_idx = -1
    for i, o_ln in enumerate(o_lines):
        if i >= len(p_lines):
            break
        if p_lines[i] != o_ln:
            div_idx = i
            break
    if div_idx < 0:
        return None
    y_w = o_lines[div_idx] + "\n"
    y_l = p_lines[div_idx] + "\n"
    if y_w == y_l:
        return None
    prefix_str = format_chat_prompt(prompt, tokenizer=tokenizer)
    if div_idx > 0:
        prefix_str = prefix_str + "\n".join(o_lines[:div_idx]) + "\n"
    p_ids = list(tokenizer(prefix_str, add_special_tokens=False)["input_ids"])
    w_toks = list(tokenizer(y_w, add_special_tokens=False)["input_ids"])
    l_toks = list(tokenizer(y_l, add_special_tokens=False)["input_ids"])
    if not w_toks or not l_toks or w_toks == l_toks:
        return None
    max_comp = max(len(w_toks), len(l_toks))
    if max_comp >= max_seq_len - 4:
        return None
    if len(p_ids) + max_comp > max_seq_len:
        p_ids = p_ids[-(max_seq_len - max_comp) :]
    if not p_ids:
        return None
    return p_ids + w_toks, len(p_ids), p_ids + l_toks, len(p_ids), div_idx


@torch.no_grad()
def mine_step_dpo_pairs(
    model: nn.Module,
    tokenizer: Any,
    forbidden_prompts: frozenset[str],
    base_seed: int,
    device: str | torch.device,
    num_rollouts: int = 480,
    gen_batch_size: int = 32,
    max_new_tokens: int = 160,
    max_seq_len: int = 768,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[list[StepDPOPair], dict[str, Any]]:
    """Mine on-policy failed rollouts strictly on d in {3,5} and precompute pi_sft reference logprobs."""
    t0 = time.monotonic()
    items = sample_wave2_batch(
        batch_size=num_rollouts,
        step_seed=0,
        base_seed=base_seed,
        forbidden_prompts=forbidden_prompts,
        depth_choices=(3, 5),  # L2: strictly d in {3,5}, NEVER d >= 8!
        trace_fmt="atomic",
    )
    prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
    preds, _trunc = greedy_generate_batch(
        model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=gen_batch_size, stop_on_hash=True
    )

    was_training = model.training
    model.eval()
    pairs: list[StepDPOPair] = []
    n_failed = 0
    rollout_tokens = 0
    for it, pred in zip(items, preds):
        rollout_tokens += len(tokenizer(pred, add_special_tokens=False)["input_ids"])
        ok, _, _ = it["verifier"](pred)
        if ok:
            continue
        n_failed += 1
        ext = extract_first_error_pair(it["prompt"], it["trace"], pred, tokenizer, max_seq_len=max_seq_len)
        if ext is None:
            continue
        w_ids, w_start, l_ids, l_start, line_idx = ext
        ref_w = float(_seq_completion_logprob(model, w_ids, w_start, device=device, chunk_size=chunk_size).item())
        ref_l = float(_seq_completion_logprob(model, l_ids, l_start, device=device, chunk_size=chunk_size).item())
        pairs.append(
            StepDPOPair(
                w_ids=w_ids,
                w_start=w_start,
                l_ids=l_ids,
                l_start=l_start,
                ref_logp_w=ref_w,
                ref_logp_l=ref_l,
                step_idx=line_idx,
                subtype=str(it["subtype"]),
            )
        )
    if was_training:
        model.train()

    stats = {
        "dpo_rollouts": int(num_rollouts),
        "dpo_failed_rollouts": int(n_failed),
        "dpo_failure_yield": round(n_failed / max(1, num_rollouts), 4),
        "dpo_pairs_mined": int(len(pairs)),
        "dpo_rollout_tokens": int(rollout_tokens),
        "dpo_mine_s": round(time.monotonic() - t0, 3),
    }
    return pairs, stats


# ---------------------------------------------------------------------------
# L3/L4 Evaluation + G3.2 State-Faithfulness Probe (Delta-Atomic Aware!)
# ---------------------------------------------------------------------------
def _count_w2_step_lines(pred: str) -> int:
    count = 0
    for ln in pred.splitlines():
        s = ln.strip()
        if re.match(r"^\d+[A-Za-z0-9_]*>", s):
            count += 1
    return count


def evaluate_wave2_pool(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    split_name: str,
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> dict[str, Any]:
    t_gen = time.monotonic()
    prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
    preds, truncated = greedy_generate_batch(
        model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=batch_size, stop_on_hash=True
    )
    gen_s = round(time.monotonic() - t_gen, 3)

    t_eval = time.monotonic()
    per_item_ok: list[int] = []
    by_depth: dict[int, list[int]] = {}
    by_subtype_by_depth: dict[str, dict[int, list[int]]] = {}
    d8_plus_total = 0
    d8_plus_exact_lines = 0
    dummy_copies = 0
    trunc_d16_le = 0
    total_d16_le = 0

    for it, pred in zip(items, preds):
        ok, extracted, _ = it["verifier"](pred)
        ok_i = 1 if ok else 0
        per_item_ok.append(ok_i)
        d = int(it["depth"])
        st = str(it.get("subtype", "unknown"))
        by_depth.setdefault(d, []).append(ok_i)
        by_subtype_by_depth.setdefault(st, {}).setdefault(d, []).append(ok_i)
        if d >= 8:
            d8_plus_total += 1
            if _count_w2_step_lines(pred) == d:
                d8_plus_exact_lines += 1
        dummy = _extract_dummy_example(it["prompt"])
        if dummy and extracted.strip() == dummy:
            dummy_copies += 1
        if d <= 16:
            total_d16_le += 1
            if "####" not in pred and len(tokenizer(pred, add_special_tokens=False)["input_ids"]) >= max_new_tokens:
                trunc_d16_le += 1

    depth_acc = {str(d): round(sum(v) / max(1, len(v)), 4) for d, v in sorted(by_depth.items())}
    per_step_fidelity = {
        str(d): round((sum(v) / max(1, len(v))) ** (1.0 / d), 4) if sum(v) > 0 else 0.0
        for d, v in sorted(by_depth.items())
    }
    subtype_depth_acc = {
        st: {str(d): round(sum(v) / max(1, len(v)), 4) for d, v in sorted(dmap.items())}
        for st, dmap in sorted(by_subtype_by_depth.items())
    }
    d_in = [ok for d in (2, 3, 5) for ok in by_depth.get(d, [])]
    d_ext = [ok for d in (8, 12, 16) for ok in by_depth.get(d, [])]
    eval_s = round(time.monotonic() - t_eval, 3)
    return {
        "split": split_name,
        "total": len(items),
        "passed": int(sum(per_item_ok)),
        "accuracy": round(sum(per_item_ok) / max(1, len(per_item_ok)), 4),
        "acc_d2_3_5": round(sum(d_in) / max(1, len(d_in)), 4),
        "acc_d8_12_16": round(sum(d_ext) / max(1, len(d_ext)), 4),
        "by_depth": depth_acc,
        "per_step_fidelity": per_step_fidelity,
        "by_subtype_by_depth": subtype_depth_acc,
        "d8_plus_exact_line_rate": round(d8_plus_exact_lines / max(1, d8_plus_total), 4),
        "dummy_copy_rate": round(dummy_copies / max(1, len(items)), 4),
        "truncated_count": int(truncated),
        "truncated_rate": round(truncated / max(1, len(items)), 4),
        "truncated_rate_d16_le": round(trunc_d16_le / max(1, total_d16_le), 4),
        "per_item_ok": per_item_ok,
        "gen_s": gen_s,
        "eval_s": eval_s,
    }


def _reg_op_written_vars(op: str, prev_env: dict[str, int]) -> list[str]:
    s = op.strip()
    if_m = re.fullmatch(r"IF\s+(.+?):\s*(.+?)\s+ELSE:\s*(.+)", s)
    if if_m:
        cv = bool(eval(if_m.group(1).strip(), {"__builtins__": {}}, dict(prev_env)))  # noqa: S307
        s = if_m.group(2).strip() if cv else if_m.group(3).strip()
    sw = re.fullmatch(r"SWAP\s+([A-Za-z_]\w*)\s+and\s+([A-Za-z_]\w*)", s)
    if sw:
        return [sw.group(1), sw.group(2)]
    if "=" in s:
        return [s.split("=", 1)[0].strip()]
    return []


@torch.no_grad()
def run_wave2_state_faithfulness_probe(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    trace_fmt: str = "atomic",
    limit: int = 24,
    max_new_tokens: int = 36,
) -> dict[str, Any]:
    """G3.2 State-Faithfulness Probe for W2-A (named_compact) & W2-B/C/D (atomic, incl. delta-atomic registers)."""
    t0 = time.monotonic()
    subset = [it for it in items if int(it["depth"]) >= 3][: int(limit)]
    rng = random.Random(20261216)
    hits = 0
    total = 0
    by_sub: dict[str, list[int]] = {}

    for it in subset:
        tr = build_wave2_trace(it["prompt"], it["expected"], fmt=trace_fmt)
        raw_lines = tr.splitlines()
        if len(raw_lines) < 4:
            continue
        base_prompt = format_chat_prompt(it["prompt"], tokenizer=tokenizer)
        sub = str(it["subtype"])

        prefix_lines: list[str] = []
        corrupt_line = ""
        expected_next = ""

        if sub == "registers":
            parsed = _parse_and_replay_registers(it["prompt"])
            if parsed is None or len(parsed[1]) < 2:
                continue
            init_env, steps = parsed
            reg_keys = list(init_env.keys())
            # Pick a step si whose written register is referenced in step si+1 (exact L4 delta-atomic test)
            chosen_si = 0
            chosen_var = reg_keys[0]
            for si in range(len(steps) - 1):
                wvars = _reg_op_written_vars(steps[si]["op"], steps[si]["prev"])
                nxt_op = steps[si + 1]["op"]
                found = [v for v in wvars if re.search(rf"\b{re.escape(v)}\b", nxt_op)]
                if found:
                    chosen_si = si
                    chosen_var = found[0]
                    break
            st_k = steps[chosen_si]
            st_next = steps[chosen_si + 1]
            c_env = dict(st_k["curr"])
            c_env[chosen_var] += rng.choice([-2, -1, 1, 2])
            if trace_fmt == "atomic":
                corrupt_line = _format_atomic_reg_line(st_k["idx"], st_k["op"], st_k["prev"], c_env)
            else:
                corrupt_line = f"{st_k['idx']}> " + " ".join(f"{rk}={c_env[rk]}" for rk in reg_keys)
            nxt_env = dict(c_env)
            _exec_register_stmt(st_next["op"], nxt_env)
            if trace_fmt == "atomic":
                expected_next = _format_atomic_reg_line(st_next["idx"], st_next["op"], c_env, nxt_env)
            else:
                expected_next = f"{st_next['idx']}> " + " ".join(f"{rk}={nxt_env[rk]}" for rk in reg_keys)
            prefix_lines = raw_lines[: chosen_si + 1]

        elif sub == "stack_ops":
            parsed = _parse_and_replay_stack(it["prompt"])
            if parsed is None or len(parsed[3]) < 2:
                continue
            weights, _is, _ia, steps = parsed
            c_st, c_acc = _corrupt_stack_step(steps[0], rng)
            if trace_fmt == "atomic":
                corrupt_line = _format_atomic_stack_line(1, steps[0]["op"], steps[0]["prev_stack"], steps[0]["prev_acc"], c_st, c_acc, weights)
            else:
                corrupt_line = f"1> {''.join(c_st) if c_st else '-'} {c_acc}"
            n_st, n_acc, _, _ = _step_stack_op(c_st, c_acc, steps[1]["op"], weights)
            if trace_fmt == "atomic":
                expected_next = _format_atomic_stack_line(2, steps[1]["op"], c_st, c_acc, n_st, n_acc, weights)
            else:
                expected_next = f"2> {''.join(n_st) if n_st else '-'} {n_acc}"
            prefix_lines = raw_lines[:1]

        else:
            parsed = _parse_and_replay_fsm(it["prompt"])
            if parsed is None or len(parsed[5]) < 2:
                continue
            table, all_states, _is, _isc, watch, steps = parsed
            cs, cv, csc = _corrupt_fsm_step(steps[0], all_states, rng)
            dlt1 = table.get((steps[0]["prev_state"], steps[0]["tok"]), (cs, 0))[1]
            if trace_fmt == "atomic":
                corrupt_line = f"1{steps[0]['tok']}>{cs} {dlt1:+d} {cv} {csc}"
            else:
                corrupt_line = f"1{steps[0]['tok']}> {cs} {cv} {csc}"
            tok2 = steps[1]["tok"]
            ns, dlt2 = table.get((cs, tok2), (cs, 0))
            nv = cv + (1 if ns == watch else 0)
            nsc = csc + dlt2
            if trace_fmt == "atomic":
                expected_next = f"2{tok2}>{ns} {dlt2:+d} {nv} {nsc}"
            else:
                expected_next = f"2{tok2}> {ns} {nv} {nsc}"
            prefix_lines = raw_lines[:1]

        corrupt_prefix = base_prompt + "\n".join(prefix_lines) + "\n" + corrupt_line + "\n"
        gen, _ = greedy_generate_batch(model, tokenizer, [corrupt_prefix], device=device, max_new_tokens=max_new_tokens, batch_size=1, stop_on_hash=False)
        gen_line = gen[0].splitlines()[0].strip() if gen[0].strip() else ""
        ok = 1 if gen_line == expected_next else 0
        hits += ok
        total += 1
        by_sub.setdefault(sub, []).append(ok)

    return {
        "items": total,
        "state_faithfulness_acc": round(hits / max(1, total), 4),
        "by_subtype": {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_sub.items())},
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Wave-2 Experiment Runner
# ---------------------------------------------------------------------------
def get_wave2_arm_config(arm: str) -> dict[str, Any]:
    if arm == "W2-A":
        return {"fmt": "named_compact", "default_steps": 400, "sft_steps": 400, "dpo_steps": 0, "kl_w": 0.05}
    if arm == "W2-B":
        return {"fmt": "atomic", "default_steps": 400, "sft_steps": 400, "dpo_steps": 0, "kl_w": 0.05}
    if arm == "W2-C":
        return {"fmt": "atomic", "default_steps": 800, "sft_steps": 800, "dpo_steps": 0, "kl_w": 0.05}
    if arm == "W2-D":
        return {"fmt": "atomic", "default_steps": 400, "sft_steps": 300, "dpo_steps": 100, "kl_w": 0.05}
    raise ValueError(f"Unknown Wave-2 arm: {arm!r}; expected one of {WAVE2_ARMS}")


def run_wave2_arm(
    arm: str,
    model: nn.Module,
    tokenizer: Any,
    gate_pool: dict[str, Any],
    device: str | torch.device,
    steps: int | None = None,
    batch_size: int = 8,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    train_seed: int = 0,
    max_seq_len: int = 768,
    max_new_tokens: int = 320,
    eval_batch_size: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    probe_limit: int = 24,
    dpo_rollouts: int = 480,
    dpo_batch_size: int = 4,
    load_s: float = 0.0,
) -> dict[str, Any]:
    cfg = get_wave2_arm_config(arm)
    total_steps = int(steps) if (steps is not None and steps > 0) else int(cfg["default_steps"])
    if arm == "W2-D":
        sft_steps = max(1, int(round(total_steps * 0.75)))
        dpo_steps = max(1, total_steps - sft_steps)
    else:
        sft_steps = total_steps
        dpo_steps = 0

    t_ppl0 = time.monotonic()
    base_cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    base_ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = time.monotonic() - t_ppl0

    total_params = sum(p.numel() for p in model.parameters())
    kl_cache = CachedCalibrationKL(model, tokenizer, device=device)
    lora_mods = attach_lora_to_qwen(model, layer_indices=None, r=32, alpha=64.0, freeze_base=True)
    params = ensure_fp32_trainable_params(model.parameters())
    trainable_params_count = sum(p.numel() for p in params)
    optimizer = FP32MasterAdamW(params, lr=peak_lr, weight_decay=0.01)
    grad_scale = 64.0 if any(p.dtype == torch.float16 for p in params) else 1.0
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    forbidden = get_suite_prompts() | gate_pool["prompts"] | {_normalize_prompt(p) for p in CALIBRATION_PARAGRAPHS}
    base_seed = TRAIN_SEED_OFFSET + 20_000_000 + int(train_seed) * 1_000_000

    total_tokens = 0
    skipped_steps = 0
    ce_hist: list[float] = []
    dpo_hist: list[float] = []
    kl_hist: list[float] = []
    dpo_stats: dict[str, Any] = {}

    t_train = time.monotonic()
    model.train()

    def _sft_step_forward_backward(step_idx: int) -> float:
        nonlocal total_tokens
        batch = sample_wave2_batch(
            batch_size=batch_size,
            step_seed=step_idx,
            base_seed=base_seed,
            forbidden_prompts=forbidden,
            depth_choices=(2, 3, 5),
            trace_fmt=cfg["fmt"],
        )
        pairs = [encode_sft_example(it["prompt"], it["trace"], tokenizer, max_seq_len=max_seq_len) for it in batch]
        max_t = max(len(ids) for ids, _ in pairs)
        b_len = len(pairs)
        ids_mat = torch.full((b_len, max_t), int(pad_id), dtype=torch.long)
        lbs_mat = torch.full((b_len, max_t), -100, dtype=torch.long)
        attn_mat = torch.zeros((b_len, max_t), dtype=torch.long)
        for bi, (f_ids, f_lbs) in enumerate(pairs):
            tl = len(f_ids)
            ids_mat[bi, :tl] = torch.tensor(f_ids, dtype=torch.long)
            lbs_mat[bi, :tl] = torch.tensor(f_lbs, dtype=torch.long)
            attn_mat[bi, :tl] = 1
            total_tokens += tl
        ids_mat, lbs_mat, attn_mat = ids_mat.to(device), lbs_mat.to(device), attn_mat.to(device)
        out = backbone(input_ids=ids_mat[:, :-1], attention_mask=attn_mat[:, :-1], use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        ce = chunked_ce_loss(h, lbs_mat[:, 1:], lm_head_weight=lm_w, lm_head_bias=lm_b, chunk_size=chunk_size)
        (ce * grad_scale).backward()
        return float(ce.item())

    # Stage 1: SFT (400 / 800 / 300 steps)
    for step in range(sft_steps):
        optimizer.lr = cosine_warmup_lr(step, total_steps, peak_lr=peak_lr, min_lr=min_lr)
        optimizer.zero_grad()
        ce_v = _sft_step_forward_backward(step)
        kl_t = kl_cache.loss(model, step_idx=step, chunk_size=chunk_size)
        if cfg["kl_w"] > 0.0 and kl_t.requires_grad:
            (cfg["kl_w"] * kl_t * grad_scale).backward()
        if not optimizer.step(grad_scale=grad_scale, max_grad_norm=1.0):
            skipped_steps += 1
        ce_hist.append(ce_v)
        kl_hist.append(float(kl_t.item()))
        if (step + 1) % 25 == 0 or step == sft_steps - 1:
            print(
                f"[{arm}] step={step+1}/{total_steps} lr={optimizer.lr:.2e} ce={ce_v:.4f} "
                f"kl={float(kl_t.item()):.4f} skipped={skipped_steps} elapsed={time.monotonic()-t_train:.1f}s",
                flush=True,
            )

    # Stage 2 (W2-D only): On-Policy First-Error Step-DPO
    if dpo_steps > 0:
        dpo_pairs, dpo_stats = mine_step_dpo_pairs(
            model=model,
            tokenizer=tokenizer,
            forbidden_prompts=forbidden,
            base_seed=base_seed + 500_000,
            device=device,
            num_rollouts=dpo_rollouts,
            gen_batch_size=min(32, max(1, eval_batch_size * 2)),
            max_new_tokens=min(160, max_new_tokens),
            max_seq_len=max_seq_len,
            chunk_size=chunk_size,
        )
        dpo_stats["dpo_est_flops"] = int(2 * total_params * dpo_stats["dpo_rollout_tokens"])
        print(f"[{arm}] MINED Step-DPO: {json.dumps(dpo_stats)}", flush=True)
        dpo_rng = random.Random(base_seed + 777)
        model.train()
        for k_step in range(dpo_steps):
            g_step = sft_steps + k_step
            optimizer.lr = cosine_warmup_lr(g_step, total_steps, peak_lr=peak_lr, min_lr=min_lr)
            optimizer.zero_grad()
            ce_v = _sft_step_forward_backward(g_step)

            dpo_v = 0.0
            if dpo_pairs:
                mb = [dpo_pairs[dpo_rng.randrange(len(dpo_pairs))] for _ in range(min(dpo_batch_size, len(dpo_pairs)))]
                for pair in mb:
                    lp_w = _seq_completion_logprob(model, pair.w_ids, pair.w_start, device=device, chunk_size=chunk_size)
                    lp_l = _seq_completion_logprob(model, pair.l_ids, pair.l_start, device=device, chunk_size=chunk_size)
                    margin = 0.1 * ((lp_w - pair.ref_logp_w) - (lp_l - pair.ref_logp_l))
                    loss_p = (-F.logsigmoid(margin)) * (0.5 / float(len(mb)))
                    (loss_p * grad_scale).backward()
                    dpo_v += float((-F.logsigmoid(margin.detach())).item()) / float(len(mb))
                    total_tokens += len(pair.w_ids) + len(pair.l_ids)

            kl_t = kl_cache.loss(model, step_idx=g_step, chunk_size=chunk_size)
            if cfg["kl_w"] > 0.0 and kl_t.requires_grad:
                (cfg["kl_w"] * kl_t * grad_scale).backward()
            if not optimizer.step(grad_scale=grad_scale, max_grad_norm=1.0):
                skipped_steps += 1
            ce_hist.append(ce_v)
            dpo_hist.append(dpo_v)
            kl_hist.append(float(kl_t.item()))
            if (k_step + 1) % 25 == 0 or k_step == dpo_steps - 1:
                print(
                    f"[{arm}] step={g_step+1}/{total_steps} lr={optimizer.lr:.2e} ce={ce_v:.4f} "
                    f"dpo={dpo_v:.4f} kl={float(kl_t.item()):.4f} skipped={skipped_steps} elapsed={time.monotonic()-t_train:.1f}s",
                    flush=True,
                )

    for mod in lora_mods.values():
        mod.merge_delta()
    train_s = round(time.monotonic() - t_train, 3)

    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(ppl_s + (time.monotonic() - t_ppl1), 3)

    probe_res = run_wave2_state_faithfulness_probe(
        model, tokenizer, gate_pool["in_vocab"], device=device, trace_fmt=cfg["fmt"], limit=probe_limit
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
        "peak_lr": float(peak_lr),
        "min_lr": float(min_lr),
        "train_seed": int(train_seed),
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
            "sft_steps": sft_steps,
            "dpo_steps": dpo_steps,
            "batch_size": int(batch_size),
            "total_tokens": int(total_tokens),
            "tokens_per_step": round(total_tokens / max(1, total_steps), 1),
            "total_params": int(total_params),
            "trainable_params": int(trainable_params_count),
            "est_flops": int(6 * total_params * total_tokens) + int(dpo_stats.get("dpo_est_flops", 0)),
            "skipped_steps": int(skipped_steps),
            "skipped_step_rate": skipped_rate,
            "valid_run": skipped_rate <= 0.01,
        },
        "train_metrics": {
            "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "final_dpo": round(dpo_hist[-1], 4) if dpo_hist else 0.0,
            "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
        },
        "dpo_stats": dpo_stats,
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


# ---------------------------------------------------------------------------
# CPU Smoke Test & Real Qwen2.5 Tokenizer Verification
# ---------------------------------------------------------------------------
def run_cpu_smoke_test() -> dict[str, Any]:
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    gate_pool = build_private_gate_pool(items_per_depth=1, ood_items_per_depth=1)

    # Verify exact 3x3 Cartesian balance
    cart = sample_wave2_batch(9, step_seed=0, base_seed=TRAIN_SEED_OFFSET + 20_000_000, forbidden_prompts=gate_pool["prompts"])
    cells = {(it["subtype"], int(it["depth"])) for it in cart}
    assert cells == {(st, d) for st in ("registers", "stack_ops", "fsm") for d in (2, 3, 5)}

    arm_summaries: dict[str, Any] = {}
    for arm in WAVE2_ARMS:
        t_ld = time.monotonic()
        model, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
        ld_s = time.monotonic() - t_ld
        res = run_wave2_arm(
            arm=arm,
            model=model,
            tokenizer=tok,
            gate_pool=gate_pool,
            device="cpu",
            steps=4 if arm == "W2-D" else 2,
            batch_size=2,
            max_seq_len=192,
            max_new_tokens=8,
            eval_batch_size=4,
            chunk_size=16,
            probe_limit=3,
            dpo_rollouts=6,
            dpo_batch_size=2,
            load_s=ld_s,
        )
        assert math.isfinite(res["fluency"]["cal_ppl"])
        assert math.isfinite(res["fluency"]["heldout_ppl"])
        assert res["compute"]["valid_run"]
        if arm == "W2-D":
            assert res["dpo_stats"]["dpo_pairs_mined"] > 0, "W2-D smoke test must mine >=1 Step-DPO pair"
        arm_summaries[arm] = {
            "timings": res["timings"],
            "tokens": res["compute"]["total_tokens"],
            "dpo_stats": res["dpo_stats"],
            "cal_ppl_ratio": res["fluency"]["cal_ppl_ratio"],
            "heldout_ppl_ratio": res["fluency"]["heldout_ppl_ratio"],
        }

    # Check real models/base tokenizer d=20 trace lengths <= 290
    real_tok_check: dict[str, Any] = {"ran": False}
    local_base = ROOT / "models" / "base"
    if (local_base / "tokenizer.json").is_file() or (local_base / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        rtok = AutoTokenizer.from_pretrained(str(local_base), local_files_only=True)
        max_lens: dict[str, int] = {}
        for fmt in ("named_compact", "atomic"):
            b20 = sample_wave2_batch(9, step_seed=0, base_seed=TRAIN_SEED_OFFSET + 25_000_000, forbidden_prompts=gate_pool["prompts"], depth_choices=(20,), trace_fmt=fmt)
            ml = max(len(rtok(it["trace"], add_special_tokens=False)["input_ids"]) for it in b20)
            max_lens[fmt] = ml
            if fmt == "atomic":
                assert ml <= 290, f"atomic d=20 trace exceeded 290 tokens: {ml}"
            else:
                b16 = sample_wave2_batch(9, step_seed=0, base_seed=TRAIN_SEED_OFFSET + 25_000_000, forbidden_prompts=gate_pool["prompts"], depth_choices=(16,), trace_fmt=fmt)
                ml16 = max(len(rtok(it["trace"], add_special_tokens=False)["input_ids"]) for it in b16)
                assert ml16 <= 280, f"named_compact d=16 trace exceeded 280 tokens: {ml16}"
        # Verify Step-DPO pair extraction on real tokenizer
        sample_it = b20[0]
        fake_bad = sample_it["trace"].replace("1>", "1> BAD_STEP", 1)
        ext = extract_first_error_pair(sample_it["prompt"], sample_it["trace"], fake_bad, rtok, max_seq_len=1024)
        assert ext is not None, "Step-DPO extractor failed on synthetic divergence"
        real_tok_check = {"ran": True, "max_d20_trace_tokens": max_lens, "step_dpo_extract_ok": True}

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "arms_tested": list(WAVE2_ARMS),
        "arm_summaries": arm_summaries,
        "real_qwen_tokenizer_check": real_tok_check,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-2 Controlled A/B Harness (1-Hop Atomic Micro-Ops + Step-DPO).")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--arm", default="W2-B", choices=list(WAVE2_ARMS))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--steps", type=int, default=0, help="Override arm default steps (400 for A/B/D, 800 for C).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--peak-lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--items-per-depth", type=int, default=24)
    parser.add_argument("--ood-items-per-depth", type=int, default=12)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--probe-limit", type=int, default=24)
    parser.add_argument("--dpo-rollouts", type=int, default=480)
    parser.add_argument("--dpo-batch-size", type=int, default=4)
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
        gate_pool = build_private_gate_pool(
            items_per_depth=args.items_per_depth, ood_items_per_depth=args.ood_items_per_depth
        )
        out = run_wave2_arm(
            arm=args.arm,
            model=model,
            tokenizer=tok,
            gate_pool=gate_pool,
            device=device,
            steps=(args.steps if args.steps > 0 else None),
            batch_size=args.batch_size,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            train_seed=args.train_seed,
            max_seq_len=args.max_seq_len,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            probe_limit=args.probe_limit,
            dpo_rollouts=args.dpo_rollouts,
            dpo_batch_size=args.dpo_batch_size,
            load_s=load_s,
        )
        out["model_dir"] = args.model_dir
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
