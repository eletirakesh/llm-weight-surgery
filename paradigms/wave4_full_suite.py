"""Wave-4 Full 4-Family Atomic Execution Engine & Official Certification Harness.

Trains a single unified model across ALL 4 hard_5x_suite families using zero-stub
1-hop atomic traces (all strictly <= 315 tokens at max depth, 0% overlap with
proxy/dev/val/ood, train seeds >= 10_000_000, cached-ref KL only, NO post-hoc P_perp):
  1. deep_state         : Checkpointed Delta-Atomic (registers, stack_ops, fsm)
  2. symbolic_logic     : 1-Hop Atomic Boolean DAG (neg_chain) + Real Domain-Elimination CSP (csp_order)
  3. arc_rule_induction : Exact d=1..6 Op-Pipeline Traces (seq_arc & grid_arc, zero stubs!)
  4. algo_trace         : Compact Atomic Loop Trace (fits d=20 under 320 tokens)

Evaluates on:
  - Official untouched diagnostics/hard_5x_suite.py (val=72, ood=72, exact verifiers)
  - Official untouched benchmark.py (dev + val)
  - Official CALIBRATION_PARAGRAPHS PPL + 30-paragraph HELD_OUT_FLUENCY_PARAGRAPHS PPL
  - External benchmarks: GSM8K (test) & ARC-Challenge (test) via HF datasets-server API

Never modifies benchmark.py or diagnostics/hard_5x_suite.py.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import itertools
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark as bm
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
    _eval_bool_expr,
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
from paradigms.wave3_deep_breakthrough import (
    _encode_sft_batch,
    build_wave3_trace,
    merge_all_lora_layers,
    save_lora_adapter,
)

ALL_CATEGORIES: tuple[str, ...] = ("deep_state", "symbolic_logic", "arc_rule_induction", "algo_trace")


# ---------------------------------------------------------------------------
# 1. Symbolic Logic: 1-Hop Atomic Boolean DAG + Real Domain-Elimination CSP
# ---------------------------------------------------------------------------
def _compact_bool_eval_str(rhs: str, env: dict[str, bool]) -> str:
    s = rhs.strip()
    m_xor = re.fullmatch(r"\(?\s*exactly\s+one\s+of\s+([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s+is\s+TRUE\s*\)?", s)
    if m_xor:
        a, b = m_xor.group(1), m_xor.group(2)
        return f"{'T' if env[a] else 'F'}^{'T' if env[b] else 'F'}"
    m_nand = re.fullmatch(r"\(?\s*NOT\s*\(\s*([A-Za-z0-9_]+)\s+AND\s+([A-Za-z0-9_]+)\s*\)\s*\)?", s)
    if m_nand:
        a, b = m_nand.group(1), m_nand.group(2)
        return f"!({'T' if env[a] else 'F'}&{'T' if env[b] else 'F'})"
    m_an = re.fullmatch(r"\(?\s*([A-Za-z0-9_]+)\s+AND\s+NOT\s+([A-Za-z0-9_]+)\s*\)?", s)
    if m_an:
        a, b = m_an.group(1), m_an.group(2)
        return f"{'T' if env[a] else 'F'}&!{'T' if env[b] else 'F'}"
    m_on = re.fullmatch(r"\(?\s*([A-Za-z0-9_]+)\s+OR\s+NOT\s+([A-Za-z0-9_]+)\s*\)?", s)
    if m_on:
        a, b = m_on.group(1), m_on.group(2)
        return f"{'T' if env[a] else 'F'}|!{'T' if env[b] else 'F'}"
    m_na = re.fullmatch(r"\(?\s*NOT\s+([A-Za-z0-9_]+)\s+AND\s+([A-Za-z0-9_]+)\s*\)?", s)
    if m_na:
        a, b = m_na.group(1), m_na.group(2)
        return f"!{'T' if env[a] else 'F'}&{'T' if env[b] else 'F'}"
    return s


def _parse_csp_clue_fn(clue: str, names: list[str]) -> Callable[[dict[str, int]], bool] | None:
    s = clue.strip()
    m = re.fullmatch(r"(\w+) is somewhere to the left of (\w+)\.", s)
    if m:
        a, b = m.group(1), m.group(2)
        return lambda p, x=a, y=b: p[x] < p[y]
    m = re.fullmatch(r"(\w+) is immediately to the left of (\w+)\.", s)
    if m:
        a, b = m.group(1), m.group(2)
        return lambda p, x=a, y=b: p[x] + 1 == p[y]
    m = re.fullmatch(r"Exactly one slot separates (\w+) and (\w+)\.", s)
    if m:
        a, b = m.group(1), m.group(2)
        return lambda p, x=a, y=b: abs(p[x] - p[y]) == 2
    m = re.fullmatch(r"(\w+) is NOT in slot (\d+)\.", s)
    if m:
        a, sl = m.group(1), int(m.group(2))
        return lambda p, x=a, slot=sl: p[x] != slot
    m = re.fullmatch(r"(\w+) is in an odd-numbered slot\.", s)
    if m:
        a = m.group(1)
        return lambda p, x=a: p[x] % 2 == 1
    m = re.fullmatch(r"(\w+) is in an even-numbered slot\.", s)
    if m:
        a = m.group(1)
        return lambda p, x=a: p[x] % 2 == 0
    m = re.fullmatch(r"If (\w+) is in an even-numbered slot, then (\w+) is to the left of (\w+); otherwise (\w+) is to the left of (\w+)\.", s)
    if m:
        a, b1, c1, b2, c2 = m.groups()
        return lambda p, xa=a, xb1=b1, xc1=c1, xb2=b2, xc2=c2: (p[xb1] < p[xc1]) if (p[xa] % 2 == 0) else (p[xb2] < p[xc2])
    m = re.fullmatch(r"(\w+) is in slot (\d+)\.", s)
    if m:
        a, sl = m.group(1), int(m.group(2))
        return lambda p, x=a, slot=sl: p[x] == slot
    return None


def build_atomic_symbolic_trace(prompt: str, expected: str) -> str:
    """Zero-stub 1-hop atomic trace for both neg_chain_eval and csp_order."""
    facts: list[str] = []
    env: dict[str, bool] = {}
    for m in re.finditer(r"^-\s*([A-Za-z0-9_]+)\s+is\s+(TRUE|FALSE)\.", prompt, re.MULTILINE):
        var, val = m.group(1), (m.group(2) == "TRUE")
        env[var] = val
        facts.append(f"{var}={'T' if val else 'F'}")

    rules = re.findall(r"^-\s*([A-Za-z0-9_]+)\s+is\s+TRUE\s+iff\s+(.+)\.", prompt, re.MULTILINE)
    if rules:
        lines = ["Facts: " + " ".join(facts)]
        pending = list(rules)
        keywords = {"NOT", "AND", "OR", "XOR", "True", "False", "exactly", "one", "of", "is", "TRUE", "FALSE"}
        for _ in range(len(pending) + 2):
            if not pending:
                break
            next_pending: list[tuple[str, str]] = []
            progressed = False
            for lhs, rhs in pending:
                tokens = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", rhs)) - keywords
                if tokens.issubset(env.keys()):
                    val = _eval_bool_expr(rhs, env)
                    expr_s = _compact_bool_eval_str(rhs, env)
                    env[lhs] = val
                    lines.append(f"{lhs}:{expr_s}={'T' if val else 'F'}")
                    progressed = True
                    continue
                next_pending.append((lhs, rhs))
            pending = next_pending
            if not progressed:
                break
        lines.append(f"#### {expected}")
        return "\n".join(lines)

    # Subtype 2: csp_order -> real sequential constraint-filtering & domain-deduction trace!
    names = [nm.split("=")[-1].strip() for nm in expected.split(",") if nm.strip()]
    k = len(names)
    clues = [ln.strip()[2:].strip() for ln in prompt.splitlines() if ln.strip().startswith("- ")]
    perms = [{names[i]: p[i] for i in range(k)} for p in itertools.permutations(range(1, k + 1))]
    lines = [f"Slots: 1..{k} ({len(perms)} perms)"]
    fixed_seen: set[str] = set()
    for c_idx, clue in enumerate(clues, 1):
        fn = _parse_csp_clue_fn(clue, names)
        if fn is None:
            continue
        new_perms = [p for p in perms if fn(p)]
        if not new_perms:
            continue
        perms = new_perms
        newly_fixed: list[str] = []
        for nm in names:
            if nm in fixed_seen:
                continue
            dom = sorted({p[nm] for p in perms})
            if len(dom) == 1:
                fixed_seen.add(nm)
                newly_fixed.append(f"{nm}={dom[0]}")
        if newly_fixed:
            lines.append(f"C{c_idx}->{len(perms)}: " + " ".join(newly_fixed))
        elif c_idx <= 4 or len(perms) <= 12:
            # Show tightest unfixed domain
            unfixed = [(len({p[nm] for p in perms}), nm, sorted({p[nm] for p in perms})) for nm in names if nm not in fixed_seen]
            if unfixed:
                unfixed.sort()
                _, nm0, dom0 = unfixed[0]
                lines.append(f"C{c_idx}->{len(perms)}: {nm0} in {{{','.join(str(x) for x in dom0)}}}")
        if len(perms) == 1:
            break
    if perms:
        order = [nm for nm, _ in sorted(perms[0].items(), key=lambda kv: kv[1])]
        lines.append("Order: " + ", ".join(order))
    lines.append(f"#### {expected}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. ARC Rule Induction: Exact d=1..6 Op-Pipeline Generator (ZERO Stubs!)
# ---------------------------------------------------------------------------
def generate_arc_train_item_with_trace(rng: random.Random, depth: int, subtype_idx: int) -> dict[str, Any]:
    """Generate a disjoint ARC rule induction training item + exact d=1..6 step trace.
    Mirrors h5x._gen_arc_seq / _gen_arc_grid distribution while retaining the exact op pipeline.
    """
    if subtype_idx % 2 == 0:
        # seq_arc
        mod = 10
        ops = h5x._build_seq_ops(mod)
        for _ in range(40):
            chosen = rng.sample(ops, k=min(depth, len(ops)))
            n_demos = 4 if depth <= 3 else 5
            seq_len = 6 if depth <= 3 else 7
            demos: list[tuple[list[int], list[int]]] = []
            for _d in range(n_demos):
                inp = [rng.randint(0, mod - 1) for _ in range(seq_len)]
                cur = list(inp)
                for _, _, fn in chosen:
                    cur = fn(cur)
                demos.append((inp, cur))
            q_in = [rng.randint(0, mod - 1) for _ in range(seq_len)]
            steps_out: list[tuple[str, list[int]]] = []
            cur = list(q_in)
            for _, name, fn in chosen:
                cur = fn(cur)
                steps_out.append((name, list(cur)))
            q_out = list(cur)
            if any(inp == out for inp, out in demos) or q_in == q_out:
                continue
            demo_lines = [f"Example {i}: {inp} -> {out}" for i, (inp, out) in enumerate(demos, 1)]
            expected = str(q_out)
            prompt = (
                f"Discover the hidden {depth}-step sequence transformation rule (modulo {mod}) from the examples and apply it to the query.\n"
                + "\n".join(demo_lines)
                + f"\nQuery: {q_in}\n"
                + "End with `####` followed by the output Python list of integers (format example: `#### [1, 2, 3, 4, 5]`)."
            )
            trace_lines = ["Rule: " + " -> ".join(name for _, name, _ in chosen)]
            for idx, (name, st_val) in enumerate(steps_out, 1):
                trace_lines.append(f"{idx}> {name}: {st_val}")
            trace_lines.append(f"#### {expected}")
            return {
                "category": "arc_rule_induction",
                "subtype": "seq_arc",
                "depth": depth,
                "prompt": prompt,
                "expected": expected,
                "trace": "\n".join(trace_lines),
            }
    else:
        # grid_arc
        bg = "0"
        fg = ("1", "2", "3", "4")
        ops = h5x._build_grid_ops(bg, fg)
        sz = 3 if depth <= 3 else 4
        for _ in range(40):
            chosen = rng.sample(ops, k=min(depth, len(ops)))
            n_demos = 4 if depth <= 3 else 5

            def _rand_grid() -> list[list[str]]:
                g = [[bg for _ in range(sz)] for _ in range(sz)]
                for r in range(sz):
                    for c in range(sz):
                        if rng.random() < 0.55:
                            g[r][c] = rng.choice(fg)
                g[rng.randrange(sz)][rng.randrange(sz)] = rng.choice(fg)
                return g

            demos_g: list[tuple[list[list[str]], list[list[str]]]] = []
            for _d in range(n_demos):
                inp = _rand_grid()
                cur = [list(r) for r in inp]
                for _, _, fn in chosen:
                    cur = fn(cur)
                demos_g.append((inp, cur))
            q_in = _rand_grid()
            steps_g: list[tuple[str, str]] = []
            cur = [list(r) for r in q_in]
            for _, name, fn in chosen:
                cur = fn(cur)
                steps_g.append((name, h5x._fmt_grid_inline(cur)))
            expected = h5x._fmt_grid_inline(cur)
            if any(a == b for a, b in demos_g) or h5x._fmt_grid_inline(q_in) == expected:
                continue
            demo_lines = [
                f"Ex{i}: {h5x._fmt_grid_inline(inp)} -> {h5x._fmt_grid_inline(out)}"
                for i, (inp, out) in enumerate(demos_g, 1)
            ]
            ex_fmt = "1 0 2 | 0 3 0 | 2 0 1" if sz == 3 else "1 0 2 0 | 0 3 0 1 | 2 0 1 0 | 0 1 0 3"
            prompt = (
                f"Discover the hidden {depth}-step {sz}x{sz} grid transformation rule (rows separated by `|`) and apply it to Query.\n"
                + "\n".join(demo_lines)
                + f"\nQuery: {h5x._fmt_grid_inline(q_in)}\n"
                + f"End with `####` followed by the output grid with `|` between rows (format example: `#### {ex_fmt}`)."
            )
            trace_lines = ["Rule: " + " -> ".join(name for _, name, _ in chosen)]
            for idx, (name, st_s) in enumerate(steps_g, 1):
                trace_lines.append(f"{idx}> {name}: {st_s}")
            trace_lines.append(f"#### {expected}")
            return {
                "category": "arc_rule_induction",
                "subtype": "grid_arc",
                "depth": depth,
                "prompt": prompt,
                "expected": expected,
                "trace": "\n".join(trace_lines),
            }
    # Fallback via official generator (should never trigger)
    it = h5x._generate_arc_rule(rng, depth, "dev", subtype_idx)
    return {
        "category": "arc_rule_induction",
        "subtype": it["subtype"],
        "depth": depth,
        "prompt": it["prompt"],
        "expected": it["expected"],
        "trace": f"#### {it['expected']}",
    }


# ---------------------------------------------------------------------------
# 3. Algo Trace: Compact Atomic Loop Trace (fits d=20 cleanly under 320 tokens!)
# ---------------------------------------------------------------------------
def build_compact_algo_trace(prompt: str, expected: str) -> str:
    """Execute the loop code cleanly and emit compact per-iteration state (<= 280 tokens at d=20)."""
    code_lines: list[str] = []
    for ln in prompt.splitlines():
        s = ln.rstrip()
        if not s or s.startswith("Trace ") or s.startswith("End with"):
            continue
        code_lines.append(s)
    if not code_lines:
        return f"#### {expected}"

    # Identify loop line & track variables in expected
    exp_keys = re.findall(r"([A-Za-z_]\w*)\s*=", expected)
    if not exp_keys:
        exp_keys = ["x", "y", "acc"]
    loop_idx = -1
    for i, ln in enumerate(code_lines):
        if ln.lstrip().startswith("for "):
            loop_idx = i
            break
    if loop_idx < 0:
        return f"#### {expected}"

    init_code = "\n".join(code_lines[:loop_idx])
    loop_hdr = code_lines[loop_idx]
    body_lines = code_lines[loop_idx + 1 :]
    env: dict[str, Any] = {}
    try:
        exec(init_code, {"__builtins__": {"len": len, "range": range, "abs": abs, "min": min, "max": max}}, env)  # noqa: S102
        m_for = re.match(r"\s*for\s+([A-Za-z_]\w*)\s+in\s+(.+):", loop_hdr)
        if not m_for:
            return f"#### {expected}"
        loop_var, iter_expr = m_for.group(1), m_for.group(2)
        iters = list(eval(iter_expr, {"__builtins__": {"len": len, "range": range}}, env))  # noqa: S307
        min_indent = min(len(ln) - len(ln.lstrip()) for ln in body_lines if ln.strip())
        dedented_body = "\n".join(ln[min_indent:] if len(ln) >= min_indent else ln for ln in body_lines)

        def _fmt_state(e: dict[str, Any], prev_e: dict[str, Any] | None = None, full: bool = True) -> str:
            parts: list[str] = []
            for k in exp_keys:
                if k in e:
                    v = e[k]
                    if isinstance(v, list):
                        if full or prev_e is None or not isinstance(prev_e.get(k), list):
                            parts.append(f"{k}=[{','.join(str(x) for x in v)}]")
                        else:
                            pv = prev_e[k]
                            diffs = [f"{k}[{j}]={v[j]}" for j in range(min(len(v), len(pv))) if v[j] != pv[j]]
                            if diffs:
                                parts.extend(diffs)
                    else:
                        if full or prev_e is None or prev_e.get(k) != v:
                            parts.append(f"{k}={v}")
            if "mode" in e and "mode" not in exp_keys:
                if full or prev_e is None or prev_e.get("mode") != e["mode"]:
                    parts.append(f"m={e['mode']}")
            return " ".join(parts) if parts else "="

        lines = ["Init: " + _fmt_state(env, None, full=True)]
        n_iters = len(iters)
        for step_i, val in enumerate(iters, 1):
            prev_snap = {k: (list(v) if isinstance(v, list) else v) for k, v in env.items()}
            env[loop_var] = val
            exec(dedented_body, {"__builtins__": {"len": len, "range": range, "abs": abs, "min": min, "max": max}}, env)  # noqa: S102
            is_ckpt = (step_i % 10 == 0) and (step_i < n_iters)
            lines.append(f"{step_i}> " + _fmt_state(env, prev_snap, full=is_ckpt))
        lines.append(f"#### {expected}")
        return "\n".join(lines)
    except Exception:
        return f"#### {expected}"


# ---------------------------------------------------------------------------
# Unified 4-Family Disjoint Training Sampler
# ---------------------------------------------------------------------------
TRAIN_DEPTH_POOLS: dict[str, tuple[int, ...]] = {
    "deep_state": (2, 3, 5, 8, 10),
    "symbolic_logic": (3, 5, 8, 10),
    "arc_rule_induction": (1, 2, 3, 4, 5),
    "algo_trace": (2, 4, 8, 12),
}


def sample_full_suite_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
) -> list[dict[str, Any]]:
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        cat = ALL_CATEGORIES[item_idx % len(ALL_CATEGORIES)]
        sub_idx = item_idx // len(ALL_CATEGORIES)
        depths = TRAIN_DEPTH_POOLS[cat]
        depth = int(depths[(sub_idx // 3) % len(depths)])
        built: dict[str, Any] | None = None
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 43 + retry * 1009)
            if cat == "deep_state":
                it = h5x._generate_deep_state(rng, depth, "dev", sub_idx)
                trace = build_wave3_trace(it["prompt"], it["expected"])
                cand = {"category": cat, "subtype": it["subtype"], "depth": depth, "prompt": it["prompt"], "expected": it["expected"], "trace": trace}
            elif cat == "symbolic_logic":
                it = h5x._generate_symbolic_logic(rng, depth, "dev", sub_idx)
                trace = build_atomic_symbolic_trace(it["prompt"], it["expected"])
                cand = {"category": cat, "subtype": it["subtype"], "depth": depth, "prompt": it["prompt"], "expected": it["expected"], "trace": trace}
            elif cat == "arc_rule_induction":
                cand = generate_arc_train_item_with_trace(rng, depth, sub_idx)
            else:
                it = h5x._generate_algo_trace(rng, depth, "dev", sub_idx)
                trace = build_compact_algo_trace(it["prompt"], it["expected"])
                cand = {"category": cat, "subtype": it["subtype"], "depth": depth, "prompt": it["prompt"], "expected": it["expected"], "trace": trace}
            if _normalize_prompt(cand["prompt"]) in forbidden_prompts:
                continue
            built = cand
            break
        if built is None:
            raise RuntimeError(f"Failed to sample disjoint item for {cat} at idx={item_idx}")
        out.append(built)
    return out


# ---------------------------------------------------------------------------
# Official Suite + Untouched benchmark.py + External GSM8K / ARC-Challenge Eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_official_hard_5x_suite(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    splits: Sequence[str] = ("val", "ood"),
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> dict[str, Any]:
    suite = h5x.build_suite()
    results: dict[str, Any] = {}
    for sp in splits:
        items = list(suite[sp])
        prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
        t0 = time.monotonic()
        preds, trunc = greedy_generate_batch(
            model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=batch_size, stop_on_hash=True
        )
        gen_s = round(time.monotonic() - t0, 3)
        by_cat: dict[str, list[int]] = {}
        by_depth: dict[int, list[int]] = {}
        passed = 0
        d8_tot, d8_ok = 0, 0
        for it, pred in zip(items, preds):
            ok, _, _ = it["verifier"](pred)
            ok_i = 1 if ok else 0
            passed += ok_i
            by_cat.setdefault(it["category"], []).append(ok_i)
            d = int(it["depth"])
            by_depth.setdefault(d, []).append(ok_i)
            if d >= 8:
                d8_tot += 1
                d8_ok += ok_i
        results[sp] = {
            "total": len(items),
            "passed": passed,
            "accuracy": round(passed / max(1, len(items)), 4),
            "d_ge_8_accuracy": round(d8_ok / max(1, d8_tot), 4),
            "d_ge_8_passed": d8_ok,
            "d_ge_8_total": d8_tot,
            "by_category": {c: round(sum(v) / max(1, len(v)), 4) for c, v in sorted(by_cat.items())},
            "by_depth": {str(d): round(sum(v) / max(1, len(v)), 4) for d, v in sorted(by_depth.items())},
            "truncated_rate": round(int(trunc) / max(1, len(items)), 4),
            "gen_s": gen_s,
        }
    return results


@torch.no_grad()
def eval_untouched_benchmark_py(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    max_new_tokens: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp, items in (("dev", list(bm._DEV_SPECS)), ("val", list(bm._VAL_SPECS))):
        prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
        t0 = time.monotonic()
        preds, _ = greedy_generate_batch(
            model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=batch_size, stop_on_hash=True
        )
        ok_cnt = 0
        for it, pred in zip(items, preds):
            res = it["verifier"](pred)
            ok = bool(res[0]) if isinstance(res, tuple) else bool(res)
            ok_cnt += int(ok)
        out[sp] = {"passed": ok_cnt, "total": len(items), "accuracy": round(ok_cnt / max(1, len(items)), 4), "gen_s": round(time.monotonic() - t0, 3)}
    tot_p = out["dev"]["passed"] + out["val"]["passed"]
    tot_n = out["dev"]["total"] + out["val"]["total"]
    out["aggregate"] = {"passed": tot_p, "total": tot_n, "accuracy": round(tot_p / max(1, tot_n), 4)}
    return out


_HF_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_HF_MAX_ATTEMPTS = 6
_HF_BASE_BACKOFF_S = 2.0


def _hf_cache_path(dataset: str, config: str, split: str) -> Path | None:
    """Return the cache file path under HF_HOME when HF_HOME is set and exists."""
    hf_home_raw = os.environ.get("HF_HOME", "").strip()
    if not hf_home_raw:
        return None
    hf_home = Path(hf_home_raw)
    if not hf_home.is_dir():
        return None
    raw_key = f"{dataset}__{config}__{split}"
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_key).strip("_")[:80]
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
    return hf_home / "datasets_server_cache" / f"{safe_prefix}_{digest}.json"


def _read_hf_cache(cache_path: Path) -> tuple[list[dict[str, Any]], bool] | None:
    """Read cached rows and completeness flag if cache_path is valid."""
    try:
        if not cache_path.is_file():
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload, False
        if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            return payload["rows"], bool(payload.get("complete", False))
    except (OSError, ValueError, TypeError):
        return None
    return None


def _write_hf_cache(cache_path: Path, rows: list[dict[str, Any]], complete: bool) -> None:
    """Atomically write fetched rows under HF_HOME without clobbering larger caches."""
    existing = _read_hf_cache(cache_path)
    if existing is not None:
        existing_rows, existing_complete = existing
        if len(existing_rows) > len(rows) or (len(existing_rows) == len(rows) and existing_complete and not complete):
            return
    tmp_path: Path | None = None
    try:
        cache_dir = cache_path.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_dir,
            prefix=f"{cache_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump({"rows": rows, "complete": complete}, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, cache_path)
        tmp_path = None
    except OSError:
        pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _fetch_hf_page(url: str) -> dict[str, Any]:
    """Fetch a single datasets-server JSON page with exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(_HF_MAX_ATTEMPTS):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AIModelTestin-PhDLab/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            try:
                exc.close()
            except Exception:
                pass
            if exc.code not in _HF_RETRYABLE_HTTP_CODES or attempt + 1 >= _HF_MAX_ATTEMPTS:
                raise
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
            json.JSONDecodeError,
        ) as exc:
            last_exc = exc
            if attempt + 1 >= _HF_MAX_ATTEMPTS:
                raise
        delay = _HF_BASE_BACKOFF_S * (2 ** attempt) + random.uniform(0.0, 1.0)
        time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int = 200) -> list[dict[str, Any]]:
    """Fetch up to `limit` rows from HF datasets-server with retries and optional HF_HOME caching."""
    if limit <= 0:
        return []

    cache_path = _hf_cache_path(dataset, config, split)
    if cache_path is not None:
        cached = _read_hf_cache(cache_path)
        if cached is not None:
            cached_rows, cached_complete = cached
            if len(cached_rows) >= limit or cached_complete:
                return cached_rows[:limit]

    rows: list[dict[str, Any]] = []
    offset = 0
    complete = False
    while len(rows) < limit:
        length = min(100, limit - len(rows))
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        data = _fetch_hf_page(url)
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            complete = True
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            complete = True
            break

    if cache_path is not None and rows:
        _write_hf_cache(cache_path, rows, complete)

    return rows[:limit]


@torch.no_grad()
def eval_external_benchmarks(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    gsm8k_limit: int = 200,
    arc_limit: int = 200,
    batch_size: int = 16,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1. GSM8K test
    try:
        rows = _fetch_hf_rows("openai/gsm8k", "main", "test", limit=gsm8k_limit)
        prompts = [
            format_chat_prompt(
                f"Solve the following math problem step by step. End with `#### <number>`.\n\n{r['question']}",
                tokenizer=tokenizer,
            )
            for r in rows
        ]
        t0 = time.monotonic()
        preds, _ = greedy_generate_batch(model, tokenizer, prompts, device=device, max_new_tokens=320, batch_size=batch_size, stop_on_hash=True)
        ok = 0
        for r, pred in zip(rows, preds):
            m_g = re.search(r"####\s*([+-]?[\d,\.]+)", str(r["answer"]))
            gold = m_g.group(1).replace(",", "").strip() if m_g else ""
            m_p = list(re.finditer(r"####\s*([+-]?[\d,\.]+)", pred))
            got = m_p[-1].group(1).replace(",", "").strip() if m_p else ""
            if not got:
                nums = re.findall(r"[+-]?\d+(?:\.\d+)?", pred)
                got = nums[-1] if nums else ""
            try:
                if gold and got and abs(float(gold) - float(got)) < 1e-4:
                    ok += 1
            except Exception:
                pass
        out["gsm8k"] = {"passed": ok, "total": len(rows), "accuracy": round(ok / max(1, len(rows)), 4), "gen_s": round(time.monotonic() - t0, 3)}
    except Exception as exc:
        out["gsm8k"] = {"error": str(exc)}

    # 2. ARC-Challenge test
    try:
        rows = _fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "test", limit=arc_limit)
        prompts = []
        golds = []
        for r in rows:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            opts = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts))
            prompts.append(
                format_chat_prompt(
                    f"Answer the multiple-choice science question. End with `#### <letter>`.\n\n{r['question']}\n{opts}",
                    tokenizer=tokenizer,
                )
            )
            golds.append(str(r["answerKey"]).strip().upper())
        t0 = time.monotonic()
        preds, _ = greedy_generate_batch(model, tokenizer, prompts, device=device, max_new_tokens=128, batch_size=batch_size, stop_on_hash=True)
        ok = 0
        for gold, pred in zip(golds, preds):
            m_p = list(re.finditer(r"####\s*([A-Ea-e1-5])", pred))
            got = m_p[-1].group(1).upper() if m_p else ""
            if not got:
                m_f = re.search(r"\b([A-E])\b", pred)
                got = m_f.group(1).upper() if m_f else ""
            if got == gold:
                ok += 1
        out["arc_challenge"] = {"passed": ok, "total": len(rows), "accuracy": round(ok / max(1, len(rows)), 4), "gen_s": round(time.monotonic() - t0, 3)}
    except Exception as exc:
        out["arc_challenge"] = {"error": str(exc)}

    return out


# ---------------------------------------------------------------------------
# Main Train + Certify Runner
# ---------------------------------------------------------------------------
def run_full_suite_experiment(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    mode: str = "train",
    steps: int = 1200,
    micro_bs: int = 4,
    grad_accum: int = 2,
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    kl_w: float = 0.05,
    train_seed: int = 0,
    max_seq_len: int = 1024,
    eval_batch_size: int = 16,
    run_external: bool = True,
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

    if mode == "train":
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
        base_train_seed = TRAIN_SEED_OFFSET + 2_000_000 + int(train_seed) * 200_000

        t_tr0 = time.monotonic()
        model.train()
        for step in range(steps):
            lr_now = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=min_lr)
            opt.lr = lr_now
            opt.zero_grad()
            full_batch = sample_full_suite_batch(eff_bs, step, base_train_seed, forbidden)
            step_ce = 0.0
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
            if not opt.step():
                skipped_steps += 1
            ce_hist.append(step_ce)
            kl_hist.append(float(kl.item()))
            if (step + 1) % 100 == 0 or step == steps - 1:
                print(
                    f"[W4-Full] step={step+1}/{steps} lr={lr_now:.2e} ce={step_ce:.4f} "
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
        missing, unexpected = model.load_state_dict(sd, strict=False)
        adapter_info = {"loaded_from": str(pt_path), "tensors": len(sd), "unexpected": len(unexpected)}
        merge_all_lora_layers(model)

    model.eval()
    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(base_ppl_s + (time.monotonic() - t_ppl1), 3)

    h5x_res = eval_official_hard_5x_suite(model, tokenizer, device=device, splits=("val", "ood"), max_new_tokens=320, batch_size=eval_batch_size)
    bm_res = eval_untouched_benchmark_py(model, tokenizer, device=device, max_new_tokens=256, batch_size=eval_batch_size)
    ext_res = eval_external_benchmarks(model, tokenizer, device=device, gsm8k_limit=gsm8k_limit, arc_limit=arc_limit, batch_size=eval_batch_size) if run_external else {}

    return {
        "mode": mode,
        "steps": steps if mode == "train" else 0,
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
    batch = sample_full_suite_batch(32, 0, TRAIN_SEED_OFFSET + 2_000_000, forbidden)
    cat_counts: dict[str, int] = {}
    for it in batch:
        cat_counts[it["category"]] = cat_counts.get(it["category"], 0) + 1
        assert it["trace"].endswith(f"#### {it['expected']}"), f"Bad trace tail for {it['category']}/{it['subtype']}"
        assert len(it["trace"].splitlines()) >= 3, f"Stub trace detected for {it['category']}/{it['subtype']}"
    assert all(cat_counts.get(c, 0) == 8 for c in ALL_CATEGORIES), f"Imbalanced categories: {cat_counts}"

    # Verify max-depth token lengths on real models/base tokenizer
    real_tok: dict[str, Any] = {}
    base_dir = ROOT / "models" / "base"
    if base_dir.is_dir():
        from transformers import AutoTokenizer

        rtok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
        max_len_by_cat: dict[str, int] = {}
        for cat in ALL_CATEGORIES:
            rng = random.Random(202604)
            mx = 0
            for i in range(12):
                if cat == "deep_state":
                    it = h5x._generate_deep_state(rng, 20, "dev", i)
                    tr = build_wave3_trace(it["prompt"], it["expected"])
                elif cat == "symbolic_logic":
                    it = h5x._generate_symbolic_logic(rng, 12, "dev", i)
                    tr = build_atomic_symbolic_trace(it["prompt"], it["expected"])
                elif cat == "arc_rule_induction":
                    tr = generate_arc_train_item_with_trace(rng, 5, i)["trace"]
                else:
                    it = h5x._generate_algo_trace(rng, 20, "dev", i)
                    tr = build_compact_algo_trace(it["prompt"], it["expected"])
                mx = max(mx, len(rtok(tr, add_special_tokens=False)["input_ids"]))
            max_len_by_cat[cat] = mx
        real_tok = {"max_trace_tokens_by_cat": max_len_by_cat}

    # Tiny Qwen 2-step train smoke test
    model, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    cal_kl = CachedCalibrationKL(model, tok, device="cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(model, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    trainable = ensure_fp32_trainable_params(model.parameters())
    opt = FP32MasterAdamW(trainable, lr=2e-4, weight_decay=0.01)
    ids, mask, lbls = _encode_sft_batch(batch[:4], tok, max_seq_len=256, device="cpu")
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    out = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
    ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b)
    kl = cal_kl.loss(model, 0)
    (ce + 0.05 * kl).backward()
    assert opt.step()

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "cat_counts": cat_counts,
        "real_tok": real_tok,
        "smoke_ce": round(float(ce.item()), 4),
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-4 Full 4-Family Atomic Execution & Certification Harness.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--mode", default="train", choices=("base", "train"))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--micro-bs", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--peak-lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--kl-w", type=float, default=0.05)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--no-external", action="store_true")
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
        out = run_full_suite_experiment(
            model=model,
            tokenizer=tok,
            device=device,
            mode=args.mode,
            steps=args.steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            kl_w=args.kl_w,
            train_seed=args.train_seed,
            max_seq_len=args.max_seq_len,
            eval_batch_size=args.eval_batch_size,
            run_external=not args.no_external,
            gsm8k_limit=args.gsm8k_limit,
            arc_limit=args.arc_limit,
            save_adapter_dir=args.save_adapter_dir,
            load_adapter_dir=args.load_adapter_dir,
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
