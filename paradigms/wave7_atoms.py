"""Wave-7 Stage-1 Atom Ablation Harness (H7-A & H7-R1 on Qwen2.5-3B-Instruct).

Implements Stage-1 equal-compute atom fixes for Modal L4 fan-out:
  1. ``--task algo`` (H7-A, 450 steps):
     - ``_gen_algo_v4``: 1-hop branch-check + 1-hop intermediate `raw/nx` in
       positional format anchored by ``Init:`` (zero ``alpha_ren`` prefix leaks),
       with ``d in (2, 4, 8, 12, 16, 20)`` and ``<= 305`` Qwen2.5 tokens at ``ood d=20``.
     - ``build_fixed_csp_trace_v2``: compact alphabetical CSP & pruned 1-hop
       ``neg_chain_eval`` (``<= 290`` Qwen2.5 tokens at ``d=15``).
  2. ``--task arc`` (H7-R1, 500 steps):
     - ``_gen_arc_v4``: decoupled ``shift_ood_style = ((sub_idx // 12) % 2 == 1)`` and
       ``include_confuser = ((sub_idx // 24) % 3 == 1)``, multi-op invariant signatures
       (``sorted_match``, ``sum_mod``, ``pal_eq``, ``row_fg``), and restored ``E1``
       verification across ``d=1..6`` (``<= 305`` Qwen2.5 tokens).

Never modifies ``benchmark.py`` or ``diagnostics/hard_5x_suite.py``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import subprocess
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
from paradigms.wave3_deep_breakthrough import merge_all_lora_layers, save_lora_adapter
from paradigms.wave4_full_suite import _compact_bool_eval_str, _parse_csp_clue_fn
from paradigms.wave5b_atoms import _alpha_rename_symbolic_item, _encode_sft_with_masked_prefix
from paradigms.wave6a_atoms import _signed_mod_diffs


# ---------------------------------------------------------------------------
# 1. H7-A: Compact 1-Hop `algo_trace` v4 (<= 305 tok at ood d=20)
# ---------------------------------------------------------------------------
def _gen_algo_v4(rng: random.Random, depth: int, sub_idx: int, alpha_ren: bool) -> dict[str, Any]:
    """Generate a disjoint algo_trace item with compact 1-hop positional trace."""
    kind = sub_idx % 3
    if kind == 0:
        vx, vy, vacc = (
            rng.choice((("dx", "dy", "tot_v"), ("px", "qy", "sum_a"), ("vx0", "vy0", "acc_k")))
            if alpha_ren
            else ("x", "y", "acc")
        )
        mod = rng.choice((6, 8, 9, 10, 12, 14, 15, 16, 18, 20)) if alpha_ren else rng.choice((7, 11))
        m1, m2 = rng.choice((2, 3)), rng.choice((2, 3))
        c1, c2 = rng.randint(2, 5), rng.randint(2, 5)
        x0, y0, acc0 = rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 8)
        x, y, acc = x0, y0, acc0
        lines = [f"Init:{vx}={x0} {vy}={y0} {vacc}={acc0}"]
        for i in range(depth):
            is_ckpt = (i + 1) % 8 == 0
            rem1 = (x + i) % m1
            if rem1 == 0:
                raw = x + c1
                nx = raw % mod
                nacc = acc + y
                op_s = f"{raw}/{nx}" if raw >= mod else str(nx)
                tail = f" {y}" if is_ckpt else ""
                lines.append(f"{i+1}>T {op_s}{tail} {nacc}")
                x, acc = nx, nacc
            elif y % m2 == 0:
                raw = y + c2
                ny = raw % mod
                nacc = acc - x
                op_s = f"{raw}/{ny}" if raw >= mod else str(ny)
                tail = f" {x}" if is_ckpt else ""
                lines.append(f"{i+1}>E{rem1} {op_s}{tail} {nacc}")
                y, acc = ny, nacc
            else:
                nx = y
                raw = x + y + 1
                ny = raw % mod
                nacc = acc + i
                op_s = f"{raw}/{ny}" if raw >= mod else str(ny)
                lines.append(f"{i+1}>F{rem1} {nx} {op_s} {nacc}")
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
        mod = rng.choice((6, 8, 9, 10, 12, 14, 15, 16, 18, 20)) if alpha_ren else rng.choice((9, 11))
        arr0 = [rng.randint(1, mod - 1) for _ in range(arr_len)]
        p0, s0 = rng.randint(0, arr_len - 1), rng.randint(0, 5)
        c_add = rng.randint(2, 5)
        hop_even = rng.randint(1, arr_len - 1)
        hop_odd = rng.randint(1, arr_len - 1)
        if hop_odd == hop_even:
            hop_odd = (hop_even % (arr_len - 1)) + 1
        arr, p, s = list(arr0), p0, s0
        lines = [f"Init:{vp}={p0} {vs}={s0} [{','.join(str(v) for v in arr)}]"]
        for step in range(depth):
            val = arr[p]
            if val % 2 == 0:
                ns = s + val
                raw = val + c_add + step
                nv = raw % mod
                np = (p + hop_even) % arr_len
                tag = "T"
                nv_s = f"{raw}/{nv}" if ((step + 1) % 6 == 0 and raw >= mod) else str(nv)
            else:
                ns = s - (val // 2)
                nv = (val + 1) % mod
                np = (p + hop_odd) % arr_len
                tag = "F"
                nv_s = str(nv)
            arr[p] = nv
            snap = f" [{','.join(str(x) for x in arr)}]" if (step + 1 == 10 and depth > 10) else ""
            lines.append(f"{step+1}>{tag} {ns} {nv_s} {np}{snap}")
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
    mod = rng.choice((6, 8, 9, 10, 12, 14, 15, 16, 18, 20)) if alpha_ren else rng.choice((7, 11))
    m0, u0, v0, h0 = rng.randint(0, 1), rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 5)
    k1, k2 = rng.randint(1, 4), rng.randint(2, 5)
    mode, u, v, h = m0, u0, v0, h0
    lines = [f"Init:{vm}={m0} {vu}={u0} {vv}={v0} {vh}={h0}"]
    for t in range(depth):
        ckpt = (t + 1) % 5 == 0
        if mode == 0:
            raw = u + v + k1
            nu = raw % mod
            nmode = 1 if (nu % 2 == 1) else 0
            nh = (h + nu) % 97
            op_s = f"{raw}/{nu}" if (ckpt and raw >= mod) else str(nu)
            tail = f" {v}" if ckpt else ""
            lines.append(f"{t+1}>A {op_s}{tail} {nmode} {nh}")
            u, mode, h = nu, nmode, nh
        else:
            raw = v + k2 + t
            nv = raw % mod
            nmode = 0 if (nv > u) else 1
            nh = (h * 2 + nv) % 97
            op_s = f"{raw}/{nv}" if (ckpt and raw >= mod) else str(nv)
            tail = f" {u}" if ckpt else ""
            lines.append(f"{t+1}>B {op_s}{tail} {nmode} {nh}")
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


# ---------------------------------------------------------------------------
# 2. H7-A: Compact Alphabetical CSP & Pruned neg_chain_eval (<= 290 tok d=15)
# ---------------------------------------------------------------------------
def build_fixed_csp_trace_v2(prompt: str, expected: str) -> str:
    """Build compact zero-leak trace for symbolic_logic (`neg_chain_eval` and `csp_order`)."""
    facts: list[str] = []
    env: dict[str, bool] = {}
    for m in re.finditer(r"^-\s*([A-Za-z0-9_]+)\s+is\s+(TRUE|FALSE)\.", prompt, re.MULTILINE):
        var, val = m.group(1), (m.group(2) == "TRUE")
        env[var] = val
        facts.append(f"{var}={'T' if val else 'F'}")
    rules = re.findall(r"^-\s*([A-Za-z0-9_]+)\s+is\s+TRUE\s+iff\s+(.+)\.", prompt, re.MULTILINE)
    if rules:
        keywords = {"NOT", "AND", "OR", "XOR", "True", "False", "exactly", "one", "of", "is", "TRUE", "FALSE"}
        targets = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=", expected))
        rule_deps = {
            lhs: set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", rhs)) - keywords
            for lhs, rhs in rules
        }
        needed = set(targets)
        stack = list(targets)
        while stack:
            cur = stack.pop()
            for dep in rule_deps.get(cur, ()):
                if dep not in needed and dep in rule_deps:
                    needed.add(dep)
                    stack.append(dep)
        pending = [(lhs, rhs) for lhs, rhs in rules if lhs in needed]
        compact_internal = len(pending) > 20
        lines = ["Facts: " + " ".join(facts)]
        for _ in range(len(pending) + 2):
            if not pending:
                break
            next_pending: list[tuple[str, str]] = []
            progressed = False
            for lhs, rhs in pending:
                if rule_deps[lhs].issubset(env.keys()):
                    val = _eval_bool_expr(rhs, env)
                    env[lhs] = val
                    if compact_internal and lhs not in targets:
                        lines.append(f"{lhs}={'T' if val else 'F'}")
                    else:
                        expr_s = _compact_bool_eval_str(rhs, env)
                        lines.append(f"{lhs}:{expr_s}={'T' if val else 'F'}")
                    progressed = True
                    continue
                next_pending.append((lhs, rhs))
            pending = next_pending
            if not progressed:
                break
        lines.append(f"#### {expected}")
        return "\n".join(lines)

    raw_names = [nm.split("=")[-1].strip() for nm in expected.split(",") if nm.strip()]
    names = sorted(raw_names)
    k = len(names)
    clues = [ln.strip()[2:].strip() for ln in prompt.splitlines() if ln.strip().startswith("- ")]
    perms = [{names[i]: p[i] for i in range(k)} for p in itertools.permutations(range(1, k + 1))]
    prev_map = {nm: "".join(str(x) for x in range(1, k + 1)) for nm in names}
    lines = ["D0: " + " ".join(f"{nm[0]}={prev_map[nm]}" for nm in names)]
    for c_idx, clue in enumerate(clues, 1):
        fn = _parse_csp_clue_fn(clue, names)
        if fn is None:
            continue
        new_perms = [p for p in perms if fn(p)]
        if not new_perms:
            continue
        perms = new_perms
        cur_map = {nm: "".join(str(x) for x in sorted({p[nm] for p in perms})) for nm in names}
        diffs = [f"{nm[0]}={cur_map[nm]}" for nm in names if cur_map[nm] != prev_map[nm]]
        if diffs or len(perms) == 1:
            if len(perms) == 1:
                lines.append(f"C{c_idx}: " + " ".join(f"{nm[0]}={cur_map[nm]}" for nm in names))
            else:
                lines.append(f"C{c_idx}: " + " ".join(diffs))
            prev_map = cur_map
        if len(perms) == 1:
            break
    if perms:
        sol = perms[0]
        inv = sorted((slot, nm) for nm, slot in sol.items())
        lines.append("Slots: " + " ".join(f"{s}={nm}" for s, nm in inv))
    lines.append(f"#### {expected}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. H7-R1: Decoupled ARC v4 (<= 305 tok across d=1..6)
# ---------------------------------------------------------------------------
def _compact_list(vals: list[int]) -> str:
    return "[" + ",".join(str(x) for x in vals) + "]"


def _seq_v4_sig(demos: list[tuple[list[int], list[int]]], mod_base: int) -> str:
    d0i, d0o = demos[0]
    d1i, d1o = demos[1]
    sd0 = _signed_mod_diffs(d0i, d0o, mod_base)
    sd1 = _signed_mod_diffs(d1i, d1o, mod_base)
    sorted_match = "Y" if (sorted(d0i) == sorted(d0o) and sorted(d1i) == sorted(d1o)) else "N"
    sum_mod = (sum(d0o) - sum(d0i)) % mod_base
    rev = "Y" if list(reversed(d0i)) == d0o else "N"
    agg_tag = ""
    if len(d0o) > len(d0i):
        body = d0o[:-1]
        if d0o[-1] == (sum(body) % mod_base):
            agg_tag = " agg=sum"
        elif d0o[-1] == sum(1 for x in body if x % 2 == 0):
            agg_tag = " agg=evens"
        else:
            agg_tag = f" agg={d0o[-1]}"
    return (
        f"Sig: len={len(d0i)}->{len(d0o)} mod={mod_base} sorted_match={sorted_match} "
        f"sum_mod={sum_mod} rev={rev} sd0={_compact_list(sd0)} sd1={_compact_list(sd1)}{agg_tag}"
    )


def _grid_v4_sig(demos: list[tuple[list[list[str]], list[list[str]]]], bg: str) -> str:
    d0i, d0o = demos[0]
    n = len(d0i)
    r0_h = "Y" if list(reversed(d0i[0])) == d0o[0] else "N"
    r0_v = "Y" if d0i[0] == d0o[-1] else "N"
    r0_tr = "Y" if d0i[0] == [d0o[r][0] for r in range(n)] else "N"
    r0_cw = "Y" if d0i[0] == [d0o[r][n - 1] for r in range(n)] else "N"
    flat_in = [v for r in d0i for v in r]
    flat_out = [v for r in d0o for v in r]
    pal_eq = "Y" if sorted(flat_in) == sorted(flat_out) else "N"
    row_fg = "".join(str(sum(v != bg for v in r)) for r in d0i) + "->" + "".join(str(sum(v != bg for v in r)) for r in d0o)
    return f"Sig: sz={n} bg={bg} pal_eq={pal_eq} row_fg={row_fg} h={r0_h} v={r0_v} tr={r0_tr} cw={r0_cw}"


def _gen_arc_v4(
    rng: random.Random,
    depth: int,
    sub_idx: int,
    shift_ood_style: bool,
    include_confuser: bool,
) -> dict[str, Any]:
    """Generate a disjoint ARC rule induction item with invariant signatures and E1 verification."""
    if sub_idx % 2 == 0:
        mod_base = rng.choice((6, 7, 9, 11, 12)) if shift_ood_style else 10
        seq_len = (7 if shift_ood_style else 6) if depth >= 2 else (6 if shift_ood_style else 5)
        all_ops = h5x._build_seq_ops(mod_base)
        by_group: dict[str, list[Any]] = {}
        for op in all_ops:
            if depth <= 1 and op[0] in {"nbr", "agg"}:
                continue
            by_group.setdefault(op[0], []).append(op)
        groups = list(by_group.keys())
        for _ in range(120):
            chosen_groups = rng.sample(groups, min(depth, len(groups)))
            if "agg" in chosen_groups:
                chosen_groups = [g for g in chosen_groups if g != "agg"] + ["agg"]
            ops = [rng.choice(by_group[g]) for g in chosen_groups]
            examples: list[tuple[list[int], list[int]]] = []
            seen: set[tuple[int, ...]] = set()
            for _ex in range(5):
                for _t in range(25):
                    inp = [rng.randint(0, mod_base - 1) for _ in range(seq_len)]
                    if tuple(inp) in seen:
                        continue
                    out = h5x._apply_pipeline(inp, ops)
                    if out != inp:
                        seen.add(tuple(inp))
                        examples.append((inp, out))
                        break
            if len(examples) < 5:
                continue
            demos, (q_in, q_out) = examples[:4], examples[4]
            identifiable = True
            for drop_i in range(len(ops)):
                ablated = [op for j, op in enumerate(ops) if j != drop_i]
                if sum(1 for di, do in demos if h5x._apply_pipeline(di, ablated) != do) < 2 or h5x._apply_pipeline(q_in, ablated) == q_out:
                    identifiable = False
                    break
            if not identifiable:
                continue

            demo_lines = [f"Example {i+1}: {di} -> {do}" for i, (di, do) in enumerate(demos)]
            ex_list = list(range(1, seq_len + 1))
            prompt = (
                f"Infer the exact {len(ops)}-step sequence transformation rule from the 4 examples and apply it to the query.\n"
                + "\n".join(demo_lines)
                + f"\nQuery: {q_in}\nEnd with `####` followed by the resulting list (format example: `#### {ex_list}`)."
            )
            sig = _seq_v4_sig(demos, mod_base)
            true_rule_str = " -> ".join(op[1] for op in ops)
            d0_in, d0_out = demos[0]

            def _stepwise_ex(op_list: list[Any], tag: str) -> list[str]:
                st = list(d0_in)
                out_l: list[str] = []
                for idx_o, (_, nm, fn) in enumerate(op_list, 1):
                    st = fn(st)
                    out_l.append(f"{tag}.{idx_o} {nm}: {_compact_list(st)}")
                return out_l

            masked_prefix = ""
            lines: list[str] = [sig]
            if include_confuser and len(ops) <= 4:
                rep_idx = rng.randrange(len(ops))
                cands = [op for op in all_ops if op[1] != ops[rep_idx][1] and not (len(ops) <= 1 and op[0] in {"nbr", "agg"})]
                if cands:
                    wrong_ops = list(ops)
                    wrong_ops[rep_idx] = rng.choice(cands)
                    w_out = h5x._apply_pipeline(d0_in, wrong_ops)
                    if w_out != d0_out:
                        masked_prefix = sig + f"\nT1: {' -> '.join(op[1] for op in wrong_ops)}\n"
                        lines = _stepwise_ex(wrong_ops, "E1") if len(ops) <= 3 else [f"E1: {_compact_list(w_out)}"]
                        lines.extend([f"Check1: != {_compact_list(d0_out)} NO", f"T2: {true_rule_str}"])
                        if len(ops) <= 2:
                            lines.extend(_stepwise_ex(ops, "E2"))
                        else:
                            lines.append(f"E2: {_compact_list(d0_out)}")
                        lines.append("Check2: OK")
            if not masked_prefix:
                lines.append(f"T1: {true_rule_str}")
                if len(ops) <= 3:
                    lines.extend(_stepwise_ex(ops, "E1"))
                else:
                    lines.append(f"E1: {_compact_list(d0_out)}")
                lines.append("Check1: OK")

            cur = list(q_in)
            for idx_op, (_, nm, fn) in enumerate(ops, 1):
                cur = fn(cur)
                lines.append(f"Q.{idx_op} {nm}: {_compact_list(cur)}")
            expected = str(q_out)
            lines.append(f"#### {expected}")
            return {
                "category": "arc_rule_induction",
                "subtype": "seq_arc",
                "depth": depth,
                "shift_ood_style": shift_ood_style,
                "include_confuser": include_confuser,
                "prompt": prompt,
                "expected": expected,
                "trace": "\n".join(lines),
                "masked_prefix": masked_prefix,
            }

    if shift_ood_style:
        size = 4 if depth <= 1 else rng.choice((4, 5))
        bg, fg = rng.choice((("_", ("K", "L", "M", "N")), ("*", ("W", "X", "Y", "Z")), ("#", ("A", "B", "C", "D"))))
    else:
        size = 3 if depth <= 1 else 4
        bg, fg = "0", ("1", "2", "3", "4")
    all_ops = h5x._build_grid_ops(bg, fg)
    by_group = {}
    for op in all_ops:
        if depth <= 1 and op[0] in {"sym", "fill", "row"}:
            continue
        by_group.setdefault(op[0], []).append(op)
    groups = list(by_group.keys())

    def _rg() -> list[list[str]]:
        g = [[bg] * size for _ in range(size)]
        num_fg = rng.randint(size + 1, size * 2 + 1)
        for r, c in rng.sample([(r, c) for r in range(size) for c in range(size)], num_fg):
            g[r][c] = rng.choice(fg)
        return g

    for _ in range(150):
        chosen_groups = rng.sample(groups, min(depth, len(groups)))
        ops = [rng.choice(by_group[g]) for g in chosen_groups]
        examples_g: list[tuple[list[list[str]], list[list[str]]]] = []
        seen_g: set[str] = set()
        for _ex in range(5):
            for _t in range(25):
                gi = _rg()
                key = h5x._fmt_grid_inline(gi)
                if key in seen_g:
                    continue
                go = h5x._apply_pipeline(gi, ops)
                if go != gi:
                    seen_g.add(key)
                    examples_g.append((gi, go))
                    break
        if len(examples_g) < 5:
            continue
        demos_g, (qg_in, qg_out) = examples_g[:4], examples_g[4]
        identifiable = True
        for drop_i in range(len(ops)):
            ablated = [op for j, op in enumerate(ops) if j != drop_i]
            if sum(1 for di, do in demos_g if h5x._apply_pipeline(di, ablated) != do) < 2 or h5x._apply_pipeline(qg_in, ablated) == qg_out:
                identifiable = False
                break
        if not identifiable:
            continue

        demo_lines = [f"Ex{i+1}: {h5x._fmt_grid_inline(di)} -> {h5x._fmt_grid_inline(do)}" for i, (di, do) in enumerate(demos_g)]
        ex_g = [[bg] * size for _ in range(size)]
        ex_g[0][0], ex_g[size - 1][size - 1] = fg[0], fg[1]
        expected_str = h5x._fmt_grid_inline(qg_out)
        prompt = (
            f"Each {size}x{size} grid is written row-by-row separated by ` | ` (background=`{bg}`).\n"
            f"Infer the {len(ops)}-step transformation rule from the 4 examples and apply it to the query.\n"
            + "\n".join(demo_lines)
            + f"\nQuery: {h5x._fmt_grid_inline(qg_in)}\nEnd with `####` followed by rows separated by ` | ` (format example: `#### {h5x._fmt_grid_inline(ex_g)}`)."
        )
        sig = _grid_v4_sig(demos_g, bg)
        true_rule_str = " -> ".join(op[1] for op in ops)
        compact_g = lambda g: "/".join("".join(row) for row in g)
        d0_in, d0_out = demos_g[0]
        masked_prefix = ""
        lines = [sig]
        if include_confuser and len(ops) <= 3:
            rep_idx = rng.randrange(len(ops))
            cands = [op for op in all_ops if op[1] != ops[rep_idx][1] and not (len(ops) <= 1 and op[0] in {"sym", "fill", "row"})]
            if cands:
                wrong_ops = list(ops)
                wrong_ops[rep_idx] = rng.choice(cands)
                w_out = h5x._apply_pipeline(d0_in, wrong_ops)
                if w_out != d0_out:
                    masked_prefix = sig + f"\nT1: {' -> '.join(op[1] for op in wrong_ops)}\n"
                    lines = [f"E1: {compact_g(w_out)} != {compact_g(d0_out)} NO", f"T2: {true_rule_str}", f"E2: {compact_g(d0_out)}", "Check2: OK"]
        if not masked_prefix:
            lines.append(f"T1: {true_rule_str}")
            if len(ops) <= 3:
                c1 = [list(r) for r in d0_in]
                for idx_o, (_, nm, fn) in enumerate(ops, 1):
                    c1 = fn(c1)
                    lines.append(f"E1.{idx_o} {nm}: {compact_g(c1)}")
            else:
                lines.append(f"E1: {compact_g(d0_out)}")
            lines.append("Check1: OK")
        cur = [list(r) for r in qg_in]
        for idx_op, (_, nm, fn) in enumerate(ops, 1):
            cur = fn(cur)
            lines.append(f"Q.{idx_op} {nm}: {compact_g(cur)}")
        lines.append(f"#### {expected_str}")
        return {
            "category": "arc_rule_induction",
            "subtype": "grid_arc",
            "depth": depth,
            "shift_ood_style": shift_ood_style,
            "include_confuser": include_confuser,
            "prompt": prompt,
            "expected": expected_str,
            "trace": "\n".join(lines),
            "masked_prefix": masked_prefix,
        }

    it = h5x._generate_arc_rule(rng, depth, "dev", sub_idx)
    return {
        "category": "arc_rule_induction",
        "subtype": it["subtype"],
        "depth": depth,
        "shift_ood_style": shift_ood_style,
        "include_confuser": include_confuser,
        "prompt": it["prompt"],
        "expected": it["expected"],
        "trace": f"#### {it['expected']}",
        "masked_prefix": "",
    }


# ---------------------------------------------------------------------------
# 4. Disjoint Batch Samplers & Stage-1 Equal-Compute Experiment Runner
# ---------------------------------------------------------------------------
def sample_wave7_algo_batch(batch_size: int, step_seed: int, base_seed: int, forbidden: frozenset[str]) -> list[dict[str, Any]]:
    """Sample disjoint Wave-7 algo_trace batch across d in (2,4,8,12,16,20)."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 59 + retry * 1009)
            depth = (2, 4, 8, 12, 16, 20)[(item_idx // 3) % 6]
            cand = _gen_algo_v4(rng, depth, item_idx, alpha_ren=((item_idx // 18) % 4 != 0))
            if _normalize_prompt(cand["prompt"]) not in forbidden:
                out.append(cand)
                break
        else:
            raise RuntimeError(f"Failed disjoint algo sample at {item_idx}")
    return out


def sample_wave7_arc_batch(batch_size: int, step_seed: int, base_seed: int, forbidden: frozenset[str]) -> list[dict[str, Any]]:
    """Sample balanced & decoupled Wave-7 ARC batch across subtype, depth, style, and confuser."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 61 + retry * 1009)
            depth = (1, 2, 3, 4, 5, 6)[(item_idx // 2) % 6]
            cand = _gen_arc_v4(
                rng,
                depth,
                item_idx,
                shift_ood_style=((item_idx // 12) % 2 == 1),
                include_confuser=((item_idx // 24) % 3 == 1),
            )
            if _normalize_prompt(cand["prompt"]) not in forbidden:
                out.append(cand)
                break
        else:
            raise RuntimeError(f"Failed disjoint arc sample at {item_idx}")
    return out


def sample_wave7_csp_batch(batch_size: int, step_seed: int, base_seed: int, forbidden: frozenset[str]) -> list[dict[str, Any]]:
    """Sample disjoint Wave-7 symbolic_logic batch with compact v2 trace."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 53 + retry * 1009)
            depth = (2, 3, 5, 8, 12)[(item_idx // 2) % 5]
            want_csp = (item_idx % 2 == 0)
            kind_idx = (1 if want_csp else 0) if depth <= 2 else (2 if want_csp else 0)
            it = h5x._generate_symbolic_logic(rng, depth, "dev", kind_idx)
            if (item_idx // 10) % 3 == 1:
                it = _alpha_rename_symbolic_item(it, rng)
            cand = {
                "category": "symbolic_logic",
                "subtype": it["subtype"],
                "depth": depth,
                "prompt": it["prompt"],
                "expected": it["expected"],
                "trace": build_fixed_csp_trace_v2(it["prompt"], it["expected"]),
                "masked_prefix": "",
            }
            if _normalize_prompt(cand["prompt"]) not in forbidden:
                out.append(cand)
                break
        else:
            raise RuntimeError(f"Failed disjoint csp sample at {item_idx}")
    return out


def sample_wave7_task_batch(task: str, batch_size: int, step_seed: int, base_seed: int, forbidden: frozenset[str]) -> list[dict[str, Any]]:
    if task == "algo":
        return sample_wave7_algo_batch(batch_size, step_seed, base_seed, forbidden)
    if task == "arc":
        return sample_wave7_arc_batch(batch_size, step_seed, base_seed, forbidden)
    if task == "csp":
        return sample_wave7_csp_batch(batch_size, step_seed, base_seed, forbidden)
    raise ValueError(f"Unknown task: {task}")


@torch.no_grad()
def eval_wave7_atom(
    model: nn.Module,
    tokenizer: Any,
    task: str,
    device: str | torch.device,
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> dict[str, Any]:
    suite = h5x.build_suite()
    cat = {"algo": "algo_trace", "arc": "arc_rule_induction", "csp": "symbolic_logic"}[task]
    res: dict[str, Any] = {}
    for sp in ("dev", "val", "ood"):
        items = [it for it in suite[sp] if it["category"] == cat]
        prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
        t0 = time.monotonic()
        preds, trunc = greedy_generate_batch(
            model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=batch_size, stop_on_hash=True
        )
        by_sub: dict[str, list[int]] = {}
        by_depth: dict[str, list[int]] = {}
        sample_fails: list[dict[str, Any]] = []
        tot_ok = 0
        for it, pred in zip(items, preds):
            ok, ext, _ = it["verifier"](pred)
            ok_i = 1 if ok else 0
            tot_ok += ok_i
            by_sub.setdefault(it["subtype"], []).append(ok_i)
            by_depth.setdefault(str(it["depth"]), []).append(ok_i)
            if not ok and len(sample_fails) < 6:
                sample_fails.append({"sub": it["subtype"], "d": it["depth"], "exp": it["expected"], "ext": ext, "pred": pred[:360]})
        res[sp] = {
            "passed": tot_ok,
            "total": len(items),
            "accuracy": round(tot_ok / max(1, len(items)), 4),
            "by_sub": {s: f"{sum(v)}/{len(v)} ({sum(v)/max(1,len(v))*100:.1f}%)" for s, v in sorted(by_sub.items())},
            "by_depth": {d: f"{sum(v)}/{len(v)}" for d, v in sorted(by_depth.items(), key=lambda kv: int(kv[0]))},
            "trunc": int(trunc),
            "gen_s": round(time.monotonic() - t0, 3),
            "sample_fails": sample_fails,
        }
    return res


def run_wave7_atom(
    task: str,
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    steps: int | None = None,
    micro_bs: int = 4,
    grad_accum: int = 2,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    kl_w: float = 0.08,
    max_seq_len: int = 1024,
    save_adapter_dir: str = "",
) -> dict[str, Any]:
    default_steps = {"algo": 450, "arc": 500, "csp": 450}[task]
    total_steps = int(steps) if steps is not None and steps > 0 else default_steps
    t0 = time.monotonic()
    base_cal = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    base_ho = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    cal_kl = CachedCalibrationKL(model, tokenizer, device=device)

    for p in model.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(model, layer_indices=None, r=32, alpha=64.0, freeze_base=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable = ensure_fp32_trainable_params(model.parameters())
    opt = FP32MasterAdamW(trainable, lr=peak_lr, weight_decay=0.01)
    backbone = model.model if hasattr(model, "model") else model
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())
    seed_off = {"algo": 9_100_000, "arc": 9_300_000, "csp": 9_500_000}[task]
    base_seed = TRAIN_SEED_OFFSET + seed_off

    eff_bs = micro_bs * grad_accum
    ce_hist, kl_hist = [], []
    skipped = 0
    model.train()
    for step in range(total_steps):
        opt.lr = cosine_warmup_lr(step, total_steps, peak_lr=peak_lr, min_lr=min_lr)
        opt.zero_grad()
        batch = sample_wave7_task_batch(task, eff_bs, step, base_seed, forbidden)
        step_ce = 0.0
        for ga in range(grad_accum):
            sub = batch[ga * micro_bs : (ga + 1) * micro_bs]
            ids, mask, lbls = _encode_sft_with_masked_prefix(sub, tokenizer, max_seq_len=max_seq_len, device=device)
            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
            ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b, chunk_size=DEFAULT_CHUNK_SIZE)
            (ce / float(grad_accum)).backward()
            step_ce += float(ce.item()) / float(grad_accum)
        kl = cal_kl.loss(model, step)
        (kl_w * kl).backward()
        if not opt.step():
            skipped += 1
        ce_hist.append(step_ce)
        kl_hist.append(float(kl.item()))
        if (step + 1) % 50 == 0 or step == total_steps - 1:
            print(
                f"[w7_{task}] step={step+1}/{total_steps} lr={opt.lr:.2e} ce={step_ce:.4f} "
                f"kl={float(kl.item()):.4f} skip={skipped} elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    train_s = round(time.monotonic() - t0, 3)
    adapter_info = save_lora_adapter(model, save_adapter_dir) if save_adapter_dir else {}
    merge_all_lora_layers(model)
    model.eval()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    eval_res = eval_wave7_atom(model, tokenizer, task, device=device, max_new_tokens=320)
    return {
        "task": f"w7_{task}",
        "steps": total_steps,
        "train_s": train_s,
        "skipped_steps": skipped,
        "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
        "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
        "cal_ppl_ratio": round(cal_ppl / max(base_cal, 1e-8), 5),
        "heldout_ppl_ratio": round(ho_ppl / max(base_ho, 1e-8), 5),
        "adapter_saved": adapter_info,
        "eval": eval_res,
    }


def _resolve_local_qwen_tokenizer_dir() -> Path:
    direct = ROOT / "models" / "base"
    if direct.is_dir():
        return direct
    try:
        common_dir = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if common_dir:
            cand = (ROOT / common_dir).resolve().parent / "models" / "base"
            if cand.is_dir():
                return cand
    except Exception:
        pass
    raise FileNotFoundError(f"Local Qwen2.5 tokenizer directory not found at {direct}")


def run_cpu_smoke_test() -> dict[str, Any]:
    """Verify Qwen2.5 token bounds, ARC decoupling, disjointness, and tiny-Qwen train+eval."""
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())

    from transformers import AutoTokenizer

    tok_dir = _resolve_local_qwen_tokenizer_dir()
    rtok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)

    # 1. Verify algo_v4 ood d=20 <= 305 tokens (n=60 per subtype = 180 total) & zero prefix/OOD leaks
    rng_algo = random.Random(20260701)
    algo_d20_max: dict[str, int] = {}
    for i in range(180):
        it = _gen_algo_v4(rng_algo, 20, i, alpha_ren=True)
        assert it["trace"].endswith(f"#### {it['expected']}")
        assert "% 13" not in it["prompt"] and "% 17" not in it["prompt"], f"OOD mod leak: {it['prompt']}"
        for ood_var in ("buf", "ptr", "sum_v", "flg", "rx", "ry", "chk", "kx", "qv", "tot"):
            assert not re.search(rf"\b{ood_var}\b", it["prompt"]), f"OOD var leak {ood_var}: {it['prompt']}"
        init_line = it["trace"].splitlines()[0]
        assert init_line.startswith("Init:")
        # Ensure zero hardcoded x=/y=/u=/v= leaks when alpha_ren=True
        for line in it["trace"].splitlines()[1:-1]:
            assert not re.search(r"\b[xyuv]=", line), f"Variable prefix leak in {it['subtype']}: {line}"
        n = len(rtok(it["trace"], add_special_tokens=False)["input_ids"])
        algo_d20_max[it["subtype"]] = max(algo_d20_max.get(it["subtype"], 0), n)
    assert max(algo_d20_max.values()) <= 305, f"algo_v4 ood d=20 exceeded 305 tokens: {algo_d20_max}"

    # 2. Verify build_fixed_csp_trace_v2 <= 290 tokens across all h5x d<=15 items
    suite = h5x.build_suite()
    csp_max: dict[str, int] = {}
    for sp in ("dev", "val", "ood"):
        for it in suite[sp]:
            if it["category"] == "symbolic_logic":
                tr = build_fixed_csp_trace_v2(it["prompt"], it["expected"])
                assert tr.endswith(f"#### {it['expected']}")
                if it["subtype"] == "csp_order":
                    d0 = tr.splitlines()[0]
                    initials = re.findall(r"([A-Za-z])=", d0)
                    assert initials == sorted(initials), f"Non-alphabetical CSP D0: {d0}"
                n = len(rtok(tr, add_special_tokens=False)["input_ids"])
                csp_max[it["subtype"]] = max(csp_max.get(it["subtype"], 0), n)
    assert max(csp_max.values()) <= 290, f"CSP v2 exceeded 290 tokens: {csp_max}"

    # 3. Verify arc_v4 balance/decoupling across 72 items & max tokens <= 305 across d=1..6 (144 items)
    arc_batch = sample_wave7_arc_batch(144, 0, TRAIN_SEED_OFFSET + 9_300_000, forbidden)
    arc_max: dict[str, int] = {}
    cells: dict[tuple[str, int, bool], int] = {}
    confuser_counts: dict[bool, int] = {False: 0, True: 0}
    for it in arc_batch:
        assert it["trace"].endswith(f"#### {it['expected']}")
        if it["depth"] <= 3:
            assert ("E1." in it["trace"]) or ("E1:" in it["trace"]) or ("Check1:" in it["trace"])
        else:
            assert ("E1:" in it["trace"]) or ("E1." in it["trace"])
        full_tr = str(it.get("masked_prefix", "")) + it["trace"]
        n = len(rtok(full_tr, add_special_tokens=False)["input_ids"])
        arc_max[it["subtype"]] = max(arc_max.get(it["subtype"], 0), n)
        key = (it["subtype"], int(it["depth"]), bool(it["shift_ood_style"]))
        cells[key] = cells.get(key, 0) + 1
        confuser_counts[bool(it["include_confuser"])] += 1
    assert len(cells) == 24 and all(v == 6 for v in cells.values()), f"Imbalanced ARC cells: {cells}"
    assert confuser_counts == {False: 96, True: 48}, f"Unexpected ARC confuser balance: {confuser_counts}"
    assert max(arc_max.values()) <= 305, f"arc_v4 exceeded 305 tokens: {arc_max}"

    # 4. Verify tiny-Qwen train + merge + eval smoke pass for algo, arc, and csp
    m, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    cal_kl = CachedCalibrationKL(m, tok, device="cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(m, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    opt = FP32MasterAdamW(ensure_fp32_trainable_params(m.parameters()), lr=2e-4, weight_decay=0.01)
    lm_w, lm_b = get_lm_head_weight_and_bias(m)
    for step_i, task_name in enumerate(("algo", "arc", "csp")):
        batch = sample_wave7_task_batch(task_name, 4, 0, TRAIN_SEED_OFFSET + 9_900_000, forbidden)
        ids, mask, lbls = _encode_sft_with_masked_prefix(batch, tok, max_seq_len=256, device="cpu")
        out = m.model(input_ids=ids, attention_mask=mask, use_cache=False)
        ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b)
        kl = cal_kl.loss(m, step_i)
        (ce + 0.08 * kl).backward()
        assert opt.step()
        opt.zero_grad()
    merged = merge_all_lora_layers(m)
    assert merged > 0
    smoke_prompts = [format_chat_prompt(it["prompt"], tokenizer=tok) for it in arc_batch[:2]]
    preds, _ = greedy_generate_batch(m, tok, smoke_prompts, device="cpu", max_new_tokens=16, batch_size=2, stop_on_hash=True)
    assert len(preds) == 2

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "algo_ood_d20_max_tokens": algo_d20_max,
        "csp_v2_max_tokens": csp_max,
        "arc_v4_max_tokens": arc_max,
        "arc_72_cells_count": len(cells),
        "arc_confuser_counts": confuser_counts,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-7 Stage-1 Atom Ablation Harness (H7-A & H7-R1).")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--task", default="algo", choices=("algo", "arc", "csp"))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--micro-bs", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--kl-w", type=float, default=0.08)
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
        model, tok = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        out = run_wave7_atom(
            task=args.task,
            model=model,
            tokenizer=tok,
            device=device,
            steps=(args.steps if args.steps > 0 else None),
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            kl_w=args.kl_w,
            save_adapter_dir=args.save_adapter_dir,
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
