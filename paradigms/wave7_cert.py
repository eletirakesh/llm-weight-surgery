"""Wave-7 Stage-2 Unified Certification Runner (H7-G + H7-R2 Equal-Compute Arms).

Compounds all Wave-7 verified atom representations on Qwen2.5-3B-Instruct:
  1. deep_state         : Checkpointed Delta-Atomic (Wave 3 winner)
  2. symbolic_logic     : 1-Hop Boolean DAG + Alphabetical Domain-Table CSP (`build_fixed_csp_trace`)
  3. algo_trace         : Named 1-Hop Arithmetic + Widened OOD-Disjoint Mod + raw<mod Elision (`_gen_algo_v2_fixed`)
  4. arc_rule_induction : Decoupled style/confuser + invariant sigs + restored E1 (`_gen_arc_v4`)
  + H7-G GSM8K recovery:
    - Calculator-tag stripped (`<<...>>` removed) disjoint `openai/gsm8k` TRAIN-only replay
    - `CachedMathKL` (`kl_math_w=0.15`): pre-LoRA base-model hidden states on 16 disjoint
      `gsm8k_train` prompts + base-generated gold-verified CoTs alongside `CachedCalibrationKL` (`kl_w=0.12`).

Equal-compute mix arms (`--steps 1200`, `eff_bs=8`, `9,600` items total):
  - ``--mix-mode uniform``  : 14 synth (equal 4-family split) + 2 `gsm8k_train` per 16 items
  - ``--mix-mode weighted`` : 6 `arc` / 4 `algo` / 2 `deep_state` / 2 `symbolic_logic` / 2 `gsm8k_train` per 16 items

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
    chunked_kl_loss,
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
from paradigms.wave3_deep_breakthrough import build_wave3_trace, merge_all_lora_layers, save_lora_adapter
from paradigms.wave4_full_suite import (
    _fetch_hf_rows,
    eval_external_benchmarks,
    eval_official_hard_5x_suite,
    eval_untouched_benchmark_py,
)
from paradigms.wave5b_atoms import _alpha_rename_symbolic_item, _encode_sft_with_masked_prefix
from paradigms.wave6a_atoms import build_fixed_csp_trace
from paradigms.wave7_atoms import _gen_arc_v4
from paradigms.wave7_diag import _extract_gsm8k_pair, _nums_match, load_and_merge_lora_adapter

ALL_CATEGORIES: tuple[str, ...] = ("deep_state", "symbolic_logic", "arc_rule_induction", "algo_trace")

# 16-item H7-R2 weighted cycle: 6 arc, 4 algo, 2 deep_state, 2 symbolic_logic, 2 gsm8k_train.
# Ordered so every 8-item optimizer step gets (3 arc, 2 algo, 1 deep, 1 sym, 1 gsm8k)
# and no micro_bs=2 pair repeats the same category.
WEIGHTED_16_SCHEDULE: tuple[str, ...] = (
    "arc_rule_induction",
    "algo_trace",
    "arc_rule_induction",
    "deep_state",
    "arc_rule_induction",
    "symbolic_logic",
    "algo_trace",
    "gsm8k_train",
    "arc_rule_induction",
    "algo_trace",
    "arc_rule_induction",
    "deep_state",
    "arc_rule_induction",
    "symbolic_logic",
    "algo_trace",
    "gsm8k_train",
)

_WEIGHTED_COUNTS_PER_CYCLE: dict[str, int] = {
    cat: sum(1 for c in WEIGHTED_16_SCHEDULE if c == cat)
    for cat in (*ALL_CATEGORIES, "gsm8k_train")
}
_WEIGHTED_PREFIX: dict[str, list[int]] = {}
for _cat in (*ALL_CATEGORIES, "gsm8k_train"):
    _pref: list[int] = [0]
    for _c in WEIGHTED_16_SCHEDULE:
        _pref.append(_pref[-1] + (1 if _c == _cat else 0))
    _WEIGHTED_PREFIX[_cat] = _pref


def strip_gsm8k_calc_tags(answer: str) -> str:
    """Strip HF `<<expr=val>>` calculator tags cleanly while preserving `#### <num>`."""
    cleaned = re.sub(r"<<[^>]*>>", "", str(answer))
    lines = [re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in cleaned.splitlines()]
    return "\n".join(lines).strip()


def _format_gsm8k_question(question: str) -> str:
    return f"Solve the following math problem step by step. End with `#### <number>`.\n\n{question}"


def load_disjoint_gsm8k_train_pool(
    forbidden_prompts: frozenset[str],
    limit: int = 800,
    gsm_train_rows: Sequence[dict[str, Any]] | None = None,
    gsm_test_rows: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Load `openai/gsm8k` TRAIN split only, strip `<<...>>` tags, and exclude all suite/test prompts."""
    train_rows = (
        list(gsm_train_rows)
        if gsm_train_rows is not None
        else _fetch_hf_rows("openai/gsm8k", "main", "train", limit=limit)
    )
    test_rows = (
        list(gsm_test_rows)
        if gsm_test_rows is not None
        else _fetch_hf_rows("openai/gsm8k", "main", "test", limit=1400)
    )

    test_questions = frozenset(_normalize_prompt(str(r.get("question", ""))) for r in test_rows if r.get("question"))
    test_prompts = frozenset(
        _normalize_prompt(_format_gsm8k_question(str(r.get("question", "")).strip()))
        for r in test_rows
        if r.get("question")
    )
    blocked = forbidden_prompts | test_prompts

    pool: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for r in train_rows:
        q = str(r.get("question", "")).strip()
        raw_a = str(r.get("answer", "")).strip()
        if not q or "####" not in raw_a:
            continue
        nq = _normalize_prompt(q)
        if nq in test_questions or nq in seen_q:
            continue
        prompt = _format_gsm8k_question(q)
        np = _normalize_prompt(prompt)
        if np in blocked:
            continue
        cleaned_a = strip_gsm8k_calc_tags(raw_a)
        if "<<" in cleaned_a or ">>" in cleaned_a or "####" not in cleaned_a:
            continue
        seen_q.add(nq)
        pool.append(
            {
                "category": "gsm8k_train",
                "subtype": "math_cot",
                "depth": 0,
                "question": q,
                "prompt": prompt,
                "expected": cleaned_a.split("####")[-1].strip(),
                "trace": cleaned_a,
                "masked_prefix": "",
            }
        )
    return pool


class CachedMathKL:
    """Caches pre-LoRA base hidden states on disjoint `gsm8k_train` prompts + base-generated gold CoTs."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        gsm_pool: Sequence[dict[str, Any]],
        device: str | torch.device,
        num_entries: int = 16,
        candidate_pool_size: int = 48,
        max_gen_tokens: int = 384,
        max_len: int = 512,
        batch_size: int = 16,
        allow_fallback: bool = False,
    ) -> None:
        self.device = device
        self.entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.stats: dict[str, int] = {
            "candidates_tried": 0,
            "verified_base_cots": 0,
            "fallback_cots": 0,
            "entries": 0,
        }
        if not gsm_pool or num_entries <= 0:
            return

        cands = list(gsm_pool[: max(num_entries, candidate_pool_size)])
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
        self.stats["candidates_tried"] = len(cands)

        selected: list[tuple[str, str, bool]] = []
        used_idx: set[int] = set()
        for idx, (it, cp, pred) in enumerate(zip(cands, cand_prompts, preds)):
            if len(selected) >= num_entries:
                break
            gold, _, got_hash = _extract_gsm8k_pair(f"#### {it['expected']}", pred)
            if _nums_match(gold, got_hash) and "<<" not in pred and ">>" not in pred:
                m_end = re.search(r"####\s*[+-]?[\d,\.]+", pred)
                clean_cot = pred[: m_end.end()].strip() if m_end else pred.strip()
                selected.append((cp, clean_cot, True))
                used_idx.add(idx)

        if allow_fallback and len(selected) < num_entries:
            for idx, (it, cp) in enumerate(zip(cands, cand_prompts)):
                if len(selected) >= num_entries:
                    break
                if idx in used_idx:
                    continue
                selected.append((cp, str(it["trace"]).strip(), False))

        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for cp, cot, is_verified in selected:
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
                start_pos = max(0, len(p_ids) - 1)
                resp_mask[:, start_pos:] = 1.0
                if float(resp_mask.sum().item()) <= 0.0:
                    continue
                self.entries.append((ids.detach().cpu(), h[:, :-1, :].detach().cpu(), resp_mask))
                if is_verified:
                    self.stats["verified_base_cots"] += 1
                else:
                    self.stats["fallback_cots"] += 1
        self.stats["entries"] = len(self.entries)
        if was_training:
            model.train()

    def loss(self, model: nn.Module, step_idx: int, chunk_size: int = DEFAULT_CHUNK_SIZE) -> torch.Tensor:
        if not self.entries:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        ids_cpu, ref_h_cpu, mask_cpu = self.entries[int(step_idx) % len(self.entries)]
        ids = ids_cpu.to(self.device)
        ref_h = ref_h_cpu.to(self.device)
        mask = mask_cpu.to(self.device)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        out = backbone(input_ids=ids, use_cache=False)
        stu_h = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[:, :-1, :]
        return chunked_kl_loss(stu_h, ref_h, lm_head_weight=lm_w, lm_head_bias=lm_b, chunk_size=chunk_size, mask=mask)


def _gen_algo_v2_fixed(rng: random.Random, depth: int, sub_idx: int, alpha_ren: bool) -> dict[str, Any]:
    """Named 1-hop algo_trace with OOD-disjoint widened moduli and raw<mod elision."""
    kind = sub_idx % 3
    widened_mods = (6, 8, 9, 10, 12, 14, 15, 16, 18, 20)
    if kind == 0:
        vx, vy, vacc = (
            rng.choice((("dx", "dy", "tot_v"), ("px", "qy", "sum_a"), ("vx0", "vy0", "acc_k")))
            if alpha_ren
            else ("x", "y", "acc")
        )
        mod = rng.choice(widened_mods) if alpha_ren else rng.choice((7, 11))
        m1, m2 = rng.choice((2, 3)), rng.choice((2, 3))
        c1, c2 = rng.randint(2, 5), rng.randint(2, 5)
        x0, y0, acc0 = rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 8)
        x, y, acc = x0, y0, acc0
        lines = [f"Init: {vx}={x0} {vy}={y0} {vacc}={acc0}"]
        for i in range(depth):
            is_ckpt = ((i + 1) % 4 == 0) or (i + 1 == depth)
            if (x + i) % m1 == 0:
                raw = x + c1
                nx = raw % mod
                nacc = acc + y
                op_s = f"{raw}%{mod}={nx}" if raw >= mod else str(nx)
                tail = f" {vy}={y}" if is_ckpt else ""
                lines.append(f"{i+1}>T {vx}={op_s}{tail} {vacc}={acc}+{y}={nacc}")
                x, acc = nx, nacc
            elif y % m2 == 0:
                raw = y + c2
                ny = raw % mod
                nacc = acc - x
                op_s = f"{raw}%{mod}={ny}" if raw >= mod else str(ny)
                tail = f" {vx}={x}" if is_ckpt else ""
                lines.append(f"{i+1}>E {vy}={op_s}{tail} {vacc}={acc}-{x}={nacc}")
                y, acc = ny, nacc
            else:
                nx = y
                raw = x + y + 1
                ny = raw % mod
                nacc = acc + i
                op_s = f"{raw}%{mod}={ny}" if raw >= mod else str(ny)
                lines.append(f"{i+1}>F {vx}={nx} {vy}={op_s} {vacc}={acc}+{i}={nacc}")
                x, y, acc = nx, ny, nacc
        code = (
            f"{vx} = {x0}\n{vy} = {y0}\n{vacc} = {acc0}\nfor i in range({depth}):\n"
            f"    if ({vx} + i) % {m1} == 0:\n        {vx} = ({vx} + {c1}) % {mod}\n        {vacc} = {vacc} + {vy}\n"
            f"    elif {vy} % {m2} == 0:\n        {vy} = ({vy} + {c2}) % {mod}\n        {vacc} = {vacc} - {vx}\n"
            f"    else:\n        {vx}, {vy} = {vy}, ({vx} + {vy} + 1) % {mod}\n        {vacc} = {vacc} + i"
        )
        expected = f"{vx}={x}, {vy}={y}, {vacc}={acc}"
        prompt = (
            f"Trace the exact final variable values after running this Python code:\n{code}\n"
            f"End with `####` followed by the final values (format example: `#### {vx}=4, {vy}=2, {vacc}=7`)."
        )
        lines.append(f"#### {expected}")
        return {
            "category": "algo_trace",
            "subtype": "loop_branch_acc",
            "depth": depth,
            "prompt": prompt,
            "expected": expected,
            "trace": "\n".join(lines),
            "masked_prefix": "",
        }

    if kind == 1:
        varr, vp, vs = (
            rng.choice((("qbuf", "cur_p", "sum_k"), ("vec_a", "idx_p", "res_s")))
            if alpha_ren
            else ("arr", "p", "s")
        )
        arr_len = rng.choice((3, 4, 5, 6)) if alpha_ren else 4
        mod = rng.choice(widened_mods) if alpha_ren else rng.choice((9, 11))
        arr0 = [rng.randint(1, mod - 1) for _ in range(arr_len)]
        p0, s0 = rng.randint(0, arr_len - 1), rng.randint(0, 5)
        c_add = rng.randint(2, 5)
        hop_even = rng.randint(1, arr_len - 1)
        hop_odd = rng.randint(1, arr_len - 1)
        if hop_even == hop_odd:
            hop_odd = (hop_even % (arr_len - 1)) + 1
        arr, p, s = list(arr0), p0, s0
        lines = [f"Init: {vp}={p0} {vs}={s0} [{','.join(str(v) for v in arr)}]"]
        for step in range(depth):
            val = arr[p]
            is_ckpt = ((step + 1) % 8 == 0) or (step + 1 == depth)
            if val % 2 == 0:
                ns = s + val
                nv = (val + c_add + step) % mod
                np = (p + hop_even) % arr_len
                arr[p] = nv
                snap = f" [{','.join(str(x) for x in arr)}]" if is_ckpt else ""
                lines.append(f"{step+1}>T{val} {vs}={ns} a{p}={nv} {vp}={np}{snap}")
                s, p = ns, np
            else:
                ns = s - (val // 2)
                nv = (val + 1) % mod
                np = (p + hop_odd) % arr_len
                arr[p] = nv
                snap = f" [{','.join(str(x) for x in arr)}]" if is_ckpt else ""
                lines.append(f"{step+1}>F{val} {vs}={ns} a{p}={nv} {vp}={np}{snap}")
                s, p = ns, np
        code = (
            f"{varr} = {arr0}\n{vp} = {p0}\n{vs} = {s0}\nfor step in range({depth}):\n"
            f"    val = {varr}[{vp}]\n    if val % 2 == 0:\n        {vs} = {vs} + val\n"
            f"        {varr}[{vp}] = (val + {c_add} + step) % {mod}\n        {vp} = ({vp} + {hop_even}) % {arr_len}\n"
            f"    else:\n        {vs} = {vs} - (val // 2)\n"
            f"        {varr}[{vp}] = (val + 1) % {mod}\n        {vp} = ({vp} + {hop_odd}) % {arr_len}"
        )
        expected = f"{vp}={p}, {vs}={s}, {varr}={arr}"
        ex_arr = list(range(1, arr_len + 1))
        prompt = (
            f"Trace this Python code to completion:\n{code}\n"
            f"End with `####` followed by the final values (format example: `#### {vp}=1, {vs}=8, {varr}={ex_arr}`)."
        )
        lines.append(f"#### {expected}")
        return {
            "category": "algo_trace",
            "subtype": "array_cursor_trace",
            "depth": depth,
            "prompt": prompt,
            "expected": expected,
            "trace": "\n".join(lines),
            "masked_prefix": "",
        }

    vm, vu, vv, vh = (
        rng.choice((("md_f", "ax", "ay", "chk_v"), ("st_m", "kx0", "ky0", "sig_h")))
        if alpha_ren
        else ("mode", "u", "v", "h")
    )
    mod = rng.choice(widened_mods) if alpha_ren else rng.choice((7, 11))
    m0, u0, v0, h0 = rng.randint(0, 1), rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 5)
    k1, k2 = rng.randint(1, 4), rng.randint(2, 5)
    mode, u, v, h = m0, u0, v0, h0
    lines = [f"Init: {vm}={m0} {vu}={u0} {vv}={v0} {vh}={h0}"]
    for t in range(depth):
        is_ckpt = ((t + 1) % 4 == 0) or (t + 1 == depth)
        if mode == 0:
            raw = u + v + k1
            nu = raw % mod
            nmode = 1 if (nu % 2 == 1) else 0
            nh = (h + nu) % 97
            op_s = f"{raw}%{mod}={nu}" if raw >= mod else str(nu)
            tail = f" {vv}={v}" if is_ckpt else ""
            lines.append(f"{t+1}>0 {vu}={op_s}{tail} {vm}={nmode} {vh}={nh}")
            u, mode, h = nu, nmode, nh
        else:
            raw = v + k2 + t
            nv = raw % mod
            nmode = 0 if (nv > u) else 1
            nh = (h * 2 + nv) % 97
            op_s = f"{raw}%{mod}={nv}" if raw >= mod else str(nv)
            tail = f" {vu}={u}" if is_ckpt else ""
            lines.append(f"{t+1}>1 {vv}={op_s}{tail} {vm}={nmode} {vh}={nh}")
            v, mode, h = nv, nmode, nh
    code = (
        f"{vm} = {m0}\n{vu} = {u0}\n{vv} = {v0}\n{vh} = {h0}\nfor t in range({depth}):\n"
        f"    if {vm} == 0:\n        {vu} = ({vu} + {vv} + {k1}) % {mod}\n        if {vu} % 2 == 1:\n            {vm} = 1\n        {vh} = ({vh} + {vu}) % 97\n"
        f"    else:\n        {vv} = ({vv} + {k2} + t) % {mod}\n        if {vv} > {vu}:\n            {vm} = 0\n        {vh} = ({vh} * 2 + {vv}) % 97"
    )
    expected = f"{vm}={mode}, {vu}={u}, {vv}={v}, {vh}={h}"
    prompt = (
        f"Trace the exact final values after executing this Python code:\n{code}\n"
        f"End with `####` followed by the final values (format example: `#### {vm}=1, {vu}=3, {vv}=2, {vh}=14`)."
    )
    lines.append(f"#### {expected}")
    return {
        "category": "algo_trace",
        "subtype": "dual_mode_loop",
        "depth": depth,
        "prompt": prompt,
        "expected": expected,
        "trace": "\n".join(lines),
        "masked_prefix": "",
    }


def _weighted_cat_and_sub_idx(item_idx: int) -> tuple[str, int]:
    pos = item_idx % 16
    cyc = item_idx // 16
    cat = WEIGHTED_16_SCHEDULE[pos]
    sub_idx = cyc * _WEIGHTED_COUNTS_PER_CYCLE[cat] + _WEIGHTED_PREFIX[cat][pos]
    return cat, sub_idx


def _build_synth_item(cat: str, sub_idx: int, item_idx: int, base_seed: int, forbidden_prompts: frozenset[str]) -> dict[str, Any]:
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
            if (sub_idx // 10) % 3 == 1:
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
            cand = _gen_algo_v2_fixed(rng, depth, sub_idx, alpha_ren=((sub_idx // 15) % 4 != 0))
        elif cat == "arc_rule_induction":
            depth = (1, 2, 3, 4, 5, 6)[(sub_idx // 2) % 6]
            cand = _gen_arc_v4(
                rng,
                depth,
                sub_idx,
                shift_ood_style=((sub_idx // 12) % 2 == 1),
                include_confuser=((sub_idx // 24) % 3 == 1),
            )
        else:
            raise ValueError(f"Unknown synthetic category: {cat}")

        if _normalize_prompt(cand["prompt"]) not in forbidden_prompts:
            return cand
    raise RuntimeError(f"Failed disjoint Wave-7 sample for {cat} at idx={item_idx}")


def sample_wave7_cert_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
    mix_mode: str = "weighted",
    gsm_pool: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Sample equal-compute Wave-7 batch (`uniform` or `weighted` H7-R2) + 12.5% clean GSM8K replay."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    if mix_mode not in ("uniform", "weighted"):
        raise ValueError(f"Unsupported mix_mode={mix_mode!r}")

    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        if mix_mode == "uniform":
            if gsm_pool and (item_idx % 8 == 7):
                out.append(dict(gsm_pool[(item_idx // 8) % len(gsm_pool)]))
                continue
            synth_idx = item_idx - (item_idx // 8) if gsm_pool else item_idx
            cat = ALL_CATEGORIES[synth_idx % 4]
            sub_idx = synth_idx // 4
        else:
            cat, sub_idx = _weighted_cat_and_sub_idx(item_idx)
            if cat == "gsm8k_train":
                if gsm_pool:
                    out.append(dict(gsm_pool[sub_idx % len(gsm_pool)]))
                    continue
                cat = ALL_CATEGORIES[sub_idx % 4]
        out.append(_build_synth_item(cat, sub_idx, item_idx, base_seed, forbidden_prompts))
    return out


def run_wave7_cert(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    mode: str = "train",
    mix_mode: str = "weighted",
    steps: int = 1200,
    micro_bs: int = 2,
    grad_accum: int = 4,
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    kl_w: float = 0.12,
    kl_math_w: float = 0.15,
    math_kl_entries: int = 16,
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
    math_kl_hist: list[float] = []
    adapter_info: dict[str, Any] = {}
    gsm_pool_len = 0
    math_kl_stats: dict[str, Any] = {}

    if mode == "train":
        gsm_pool = load_disjoint_gsm8k_train_pool(forbidden, limit=800)
        gsm_pool_len = len(gsm_pool)
        print(f"[W7-{mix_mode}] Loaded {gsm_pool_len} disjoint calc-stripped GSM8K-train items", flush=True)

        cal_kl = CachedCalibrationKL(model, tokenizer, device=device)
        math_kl = CachedMathKL(
            model,
            tokenizer,
            gsm_pool=gsm_pool,
            device=device,
            num_entries=math_kl_entries,
            allow_fallback=False,
        )
        math_kl_stats = dict(math_kl.stats)
        print(f"[W7-{mix_mode}] CachedMathKL stats: {math_kl_stats}", flush=True)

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
        base_train_seed = TRAIN_SEED_OFFSET + 10_000_000 + int(train_seed) * 200_000

        t_tr0 = time.monotonic()
        model.train()
        for step in range(steps):
            opt.lr = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=min_lr)
            opt.zero_grad()
            full_batch = sample_wave7_cert_batch(
                eff_bs, step, base_train_seed, forbidden, mix_mode=mix_mode, gsm_pool=gsm_pool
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
            if kl_math_w > 0.0 and math_kl.entries:
                mkl = math_kl.loss(model, step)
                (kl_math_w * mkl).backward()
                mkl_val = float(mkl.item())
            if not opt.step():
                skipped_steps += 1
            ce_hist.append(step_ce)
            kl_hist.append(float(kl.item()))
            math_kl_hist.append(mkl_val)
            if (step + 1) % 100 == 0 or step == steps - 1:
                print(
                    f"[W7-{mix_mode}] step={step+1}/{steps} lr={opt.lr:.2e} ce={step_ce:.4f} "
                    f"kl={float(kl.item()):.4f} mkl={mkl_val:.4f} skip={skipped_steps} elapsed={time.monotonic()-t_tr0:.1f}s",
                    flush=True,
                )
        train_s = round(time.monotonic() - t_tr0, 3)
        if save_adapter_dir:
            adapter_info = save_lora_adapter(model, save_adapter_dir)
        merge_all_lora_layers(model)
    elif load_adapter_dir:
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
        "mode": mode,
        "mix_mode": mix_mode,
        "steps": steps if mode == "train" else 0,
        "kl_w": kl_w,
        "kl_math_w": kl_math_w,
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
    """Offline CPU verification of H7-G stripping, test exclusion, uniform/weighted mixes, and MathKL."""
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())

    # 1. Verify <<...>> stripping and strict exclusion of any leaked test question
    assert strip_gsm8k_calc_tags("48/2 = <<48/2=24>>24\n#### 24") == "48/2 = 24\n#### 24"
    mock_train_rows = [
        {"question": "Leaked test question?", "answer": "1+1 = <<1+1=2>>2\n#### 2"},
        *[
            {"question": f"Train math problem #{i}?", "answer": f"Step: {i}+1 = <<{i}+1={i+1}>>{i+1}\n#### {i+1}"}
            for i in range(16)
        ],
    ]
    mock_test_rows = [{"question": "Leaked test question?", "answer": "#### 2"}]
    gsm_pool = load_disjoint_gsm8k_train_pool(
        forbidden, limit=32, gsm_train_rows=mock_train_rows, gsm_test_rows=mock_test_rows
    )
    assert len(gsm_pool) == 16, f"Expected test leak excluded (16 remaining), got {len(gsm_pool)}"
    for item in gsm_pool:
        assert "<<" not in item["trace"] and ">>" not in item["trace"]
        assert "Leaked" not in item["question"]

    # 2. Verify uniform and weighted 32-item batch proportions
    u_batch = sample_wave7_cert_batch(
        32, 0, TRAIN_SEED_OFFSET + 10_000_000, forbidden, mix_mode="uniform", gsm_pool=gsm_pool
    )
    u_counts: dict[str, int] = {}
    for it in u_batch:
        u_counts[it["category"]] = u_counts.get(it["category"], 0) + 1
        assert it["trace"].endswith(f"#### {it['expected']}")
    assert u_counts == {"deep_state": 7, "symbolic_logic": 7, "arc_rule_induction": 7, "algo_trace": 7, "gsm8k_train": 4}, u_counts

    w_batch = sample_wave7_cert_batch(
        192, 0, TRAIN_SEED_OFFSET + 10_000_000, forbidden, mix_mode="weighted", gsm_pool=gsm_pool
    )
    w_counts: dict[str, int] = {}
    arc_cells: dict[tuple[str, int, bool], int] = {}
    for it in w_batch[:32]:
        w_counts[it["category"]] = w_counts.get(it["category"], 0) + 1
        assert it["trace"].endswith(f"#### {it['expected']}")
    assert w_counts == {"arc_rule_induction": 12, "algo_trace": 8, "deep_state": 4, "symbolic_logic": 4, "gsm8k_train": 4}, w_counts
    for it in w_batch:
        if it["category"] == "arc_rule_induction":
            key = (it["subtype"], int(it["depth"]), bool(it["shift_ood_style"]))
            arc_cells[key] = arc_cells.get(key, 0) + 1
    assert len(arc_cells) == 24 and all(v == 3 for v in arc_cells.values()), f"Imbalanced weighted ARC cells: {arc_cells}"
    for it in w_batch:
        if it["category"] == "algo_trace":
            assert "% 13" not in it["prompt"] and "% 17" not in it["prompt"], f"OOD mod leaked: {it['prompt']}"
        elif it["category"] == "symbolic_logic" and it["subtype"] == "neg_chain_eval":
            assert any(":" in ln and "=" in ln for ln in it["trace"].splitlines()[1:-1]), "Expected 1-hop expr in CSP trace"

    # 3. Verify CachedCalibrationKL + CachedMathKL + tiny-Qwen SFT step on both mix modes
    m, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    cal_kl = CachedCalibrationKL(m, tok, device="cpu")
    math_kl = CachedMathKL(
        m, tok, gsm_pool=gsm_pool, device="cpu", num_entries=4, candidate_pool_size=8, max_gen_tokens=16, max_len=128, batch_size=4, allow_fallback=True
    )
    assert math_kl.stats["entries"] == 4, f"Expected 4 CachedMathKL entries, got {math_kl.stats}"
    for p in m.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(m, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    opt = FP32MasterAdamW(ensure_fp32_trainable_params(m.parameters()), lr=2e-4, weight_decay=0.01)
    lm_w, lm_b = get_lm_head_weight_and_bias(m)

    smoke_losses: dict[str, dict[str, float]] = {}
    for idx, (mode_name, batch) in enumerate((("uniform", u_batch[:4]), ("weighted", w_batch[:4]))):
        ids, mask, lbls = _encode_sft_with_masked_prefix(batch, tok, max_seq_len=256, device="cpu")
        out = m.model(input_ids=ids, attention_mask=mask, use_cache=False)
        ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b)
        kl = cal_kl.loss(m, idx)
        mkl = math_kl.loss(m, idx)
        (ce + 0.12 * kl + 0.15 * mkl).backward()
        assert opt.step()
        opt.zero_grad()
        smoke_losses[mode_name] = {
            "ce": round(float(ce.item()), 4),
            "cal_kl": round(float(kl.item()), 6),
            "math_kl": round(float(mkl.item()), 6),
        }
    post_step_mkl = float(math_kl.loss(m, 0).item())
    assert post_step_mkl > 0.0, f"Expected non-zero MathKL after LoRA update, got {post_step_mkl}"

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gsm_pool_filtered": len(gsm_pool),
        "uniform_32_counts": u_counts,
        "weighted_32_counts": w_counts,
        "math_kl_stats": math_kl.stats,
        "smoke_losses": smoke_losses,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-7 Stage-2 Unified Certification Runner (H7-G + H7-R2).")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--mode", default="train", choices=("base", "train"))
    parser.add_argument("--mix-mode", default="weighted", choices=("uniform", "weighted"))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--kl-w", type=float, default=0.12)
    parser.add_argument("--kl-math-w", type=float, default=0.15)
    parser.add_argument("--math-kl-entries", type=int, default=16)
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
        out = run_wave7_cert(
            model=model,
            tokenizer=tok,
            device=device,
            mode=args.mode,
            mix_mode=args.mix_mode,
            steps=args.steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            kl_w=args.kl_w,
            kl_math_w=args.kl_math_w,
            math_kl_entries=args.math_kl_entries,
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
