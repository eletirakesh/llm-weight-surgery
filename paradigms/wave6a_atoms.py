"""Wave-6A Pre-Compounding Atom Verification (3 parallel arms on Qwen2.5-3B-Instruct):
  1. w6a_csp  : Fixed alphabetical D0: ordering (no answer-order leak!) + full constraint trace for csp_order + neg_chain_eval
  2. w6a_algo : Compact <=300-tok (at d=20) 1-hop branch-condition + arithmetic algo_trace + OOD-style var/mod/len diversity
  3. w6a_arc  : Signed Ex1+Ex2 diffs / structural sig + stepwise Ex1 verification (zero Ex1_out copying) + OOD-style mod/grid diversity

Never modifies benchmark.py or diagnostics/hard_5x_suite.py.
"""

from __future__ import annotations

import argparse
import itertools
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
from paradigms.wave5b_atoms import (
    _alpha_rename_symbolic_item,
    _encode_sft_with_masked_prefix,
)


# ---------------------------------------------------------------------------
# 1. Fixed Alphabetical Domain-Table CSP Trace (ZERO answer-order leak!)
# ---------------------------------------------------------------------------
def build_fixed_csp_trace(prompt: str, expected: str) -> str:
    # Check neg_chain_eval first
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

    # csp_order -> STRICTLY ALPHABETICAL variable order (never expected order!)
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
            if len(perms) == 1 or c_idx % 4 == 0:
                lines.append(f"C{c_idx}: " + " ".join(f"{nm[0]}={cur_map[nm]}" for nm in names))
            else:
                lines.append(f"C{c_idx}: " + " ".join(diffs))
            prev_map = cur_map
        if len(perms) == 1:
            break
    # Explicit inversion from person->slot to 1=Person, 2=Person, ...
    if perms:
        sol = perms[0]
        inv = sorted((slot, nm) for nm, slot in sol.items())
        lines.append("Slots: " + " ".join(f"{s}={nm}" for s, nm in inv))
    lines.append(f"#### {expected}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Compact (<=295 tok at d=20) + 1-Hop Branch-Check `algo_trace` v3
# ---------------------------------------------------------------------------
def _gen_algo_v3(rng: random.Random, depth: int, sub_idx: int, alpha_ren: bool) -> dict[str, Any]:
    kind = sub_idx % 3
    if kind == 0:
        vx, vy, vacc = (
            rng.choice((("dx", "dy", "tot_v"), ("px", "qy", "sum_a"), ("kx", "qv", "acc_k")))
            if alpha_ren
            else ("x", "y", "acc")
        )
        mod = rng.choice((8, 10, 12, 14, 16)) if alpha_ren else rng.choice((7, 11))
        m1, m2 = rng.choice((2, 3)), rng.choice((2, 3))
        c1, c2 = rng.randint(2, 5), rng.randint(2, 5)
        x0, y0, acc0 = rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 8)
        x, y, acc = x0, y0, acc0
        lines = [f"Init: {vx}={x0} {vy}={y0} {vacc}={acc0}"]
        for i in range(depth):
            is_ckpt = ((i + 1) % 6 == 0) or (i + 1 == depth)
            rem1 = (x + i) % m1
            if rem1 == 0:
                nx = (x + c1) % mod
                nacc = acc + y
                tail = f" y={y}" if is_ckpt else ""
                lines.append(f"{i+1}>T{rem1} {nx}{tail} {nacc}")
                x, acc = nx, nacc
            elif y % m2 == 0:
                ny = (y + c2) % mod
                nacc = acc - x
                tail = f" x={x}" if is_ckpt else ""
                lines.append(f"{i+1}>E{rem1} {ny}{tail} {nacc}")
                y, acc = ny, nacc
            else:
                nx, ny = y, (x + y + 1) % mod
                nacc = acc + i
                lines.append(f"{i+1}>F{rem1} {nx} {ny} {nacc}")
                x, y, acc = nx, ny, nacc
        code = (
            f"{vx} = {x0}\n{vy} = {y0}\n{vacc} = {acc0}\nfor i in range({depth}):\n"
            f"    if ({vx} + i) % {m1} == 0:\n        {vx} = ({vx} + {c1}) % {mod}\n        {vacc} = {vacc} + {vy}\n"
            f"    elif {vy} % {m2} == 0:\n        {vy} = ({vy} + {c2}) % {mod}\n        {vacc} = {vacc} - {vx}\n"
            f"    else:\n        {vx}, {vy} = {vy}, ({vx} + {vy} + 1) % {mod}\n        {vacc} = {vacc} + i"
        )
        expected = f"{vx}={x}, {vy}={y}, {vacc}={acc}"
        prompt = f"Trace the exact final variable values after running this Python code:\n{code}\nEnd with `####` followed by the final values (format example: `#### {vx}=4, {vy}=2, {vacc}=7`)."
        lines.append(f"#### {expected}")
        return {"category": "algo_trace", "subtype": "loop_branch_acc", "depth": depth, "prompt": prompt, "expected": expected, "trace": "\n".join(lines), "masked_prefix": ""}

    if kind == 1:
        varr, vp, vs = (
            rng.choice((("qbuf", "cur_p", "sum_k"), ("vec_a", "idx_p", "res_s")))
            if alpha_ren
            else ("arr", "p", "s")
        )
        arr_len = rng.choice((3, 4, 5, 6)) if alpha_ren else 4
        mod = rng.choice((10, 12, 14, 16)) if alpha_ren else rng.choice((9, 11))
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
            is_ckpt = (step + 1 == depth)
            if val % 2 == 0:
                ns = s + val
                nv = (val + c_add + step) % mod
                np = (p + hop_even) % arr_len
                arr[p] = nv
                snap = f" [{','.join(str(x) for x in arr)}]" if is_ckpt else ""
                lines.append(f"{step+1}>T{val} {ns} {nv} {np}{snap}")
                s, p = ns, np
            else:
                ns = s - (val // 2)
                nv = (val + 1) % mod
                np = (p + hop_odd) % arr_len
                arr[p] = nv
                snap = f" [{','.join(str(x) for x in arr)}]" if is_ckpt else ""
                lines.append(f"{step+1}>F{val} {ns} {nv} {np}{snap}")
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
        prompt = f"Trace this Python code to completion:\n{code}\nEnd with `####` followed by the final values (format example: `#### {vp}=1, {vs}=8, {varr}={ex_arr}`)."
        lines.append(f"#### {expected}")
        return {"category": "algo_trace", "subtype": "array_cursor_trace", "depth": depth, "prompt": prompt, "expected": expected, "trace": "\n".join(lines), "masked_prefix": ""}

    # dual_mode_loop (compact <= 265 toks at d=20)
    vm, vu, vv, vh = (
        rng.choice((("md_f", "ax", "ay", "chk_v"), ("st_m", "kx0", "ky0", "sig_h")))
        if alpha_ren
        else ("mode", "u", "v", "h")
    )
    mod = rng.choice((8, 10, 12, 14, 16)) if alpha_ren else rng.choice((7, 11))
    m0, u0, v0, h0 = rng.randint(0, 1), rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 5)
    k1, k2 = rng.randint(1, 4), rng.randint(2, 5)
    mode, u, v, h = m0, u0, v0, h0
    lines = [f"Init: {vm}={m0} {vu}={u0} {vv}={v0} {vh}={h0}"]
    for t in range(depth):
        is_ckpt = ((t + 1) % 6 == 0) or (t + 1 == depth)
        if mode == 0:
            nu = (u + v + k1) % mod
            nmode = 1 if (nu % 2 == 1) else 0
            nh = (h + nu) % 97
            tail = f" v={v}" if is_ckpt else ""
            lines.append(f"{t+1}>0 {nu}{tail} m{nmode} {nh}")
            u, mode, h = nu, nmode, nh
        else:
            nv = (v + k2 + t) % mod
            nmode = 0 if (nv > u) else 1
            nh = (h * 2 + nv) % 97
            tail = f" u={u}" if is_ckpt else ""
            lines.append(f"{t+1}>1 {nv}{tail} m{nmode} {nh}")
            v, mode, h = nv, nmode, nh
    code = (
        f"{vm} = {m0}\n{vu} = {u0}\n{vv} = {v0}\n{vh} = {h0}\nfor t in range({depth}):\n"
        f"    if {vm} == 0:\n        {vu} = ({vu} + {vv} + {k1}) % {mod}\n        if {vu} % 2 == 1:\n            {vm} = 1\n        {vh} = ({vh} + {vu}) % 97\n"
        f"    else:\n        {vv} = ({vv} + {k2} + t) % {mod}\n        if {vv} > {vu}:\n            {vm} = 0\n        {vh} = ({vh} * 2 + {vv}) % 97"
    )
    expected = f"{vm}={mode}, {vu}={u}, {vv}={v}, {vh}={h}"
    prompt = f"Trace the exact final values after executing this Python code:\n{code}\nEnd with `####` followed by the final values (format example: `#### {vm}=1, {vu}=3, {vv}=2, {vh}=14`)."
    lines.append(f"#### {expected}")
    return {"category": "algo_trace", "subtype": "dual_mode_loop", "depth": depth, "prompt": prompt, "expected": expected, "trace": "\n".join(lines), "masked_prefix": ""}


# ---------------------------------------------------------------------------
# 3. ARC v3: Signed Ex1+Ex2 Diffs + Stepwise Ex1 Execution (No Ex1_out Copy!)
# ---------------------------------------------------------------------------
def _signed_mod_diffs(a: list[int], b: list[int], mod_base: int) -> list[int]:
    out = []
    for x, y in zip(a, b):
        d = (y - x) % mod_base
        if d > mod_base // 2:
            d -= mod_base
        out.append(d)
    return out


def _seq_v3_sig(demos: list[tuple[list[int], list[int]]], mod_base: int) -> str:
    d0i, d0o = demos[0]
    d1i, d1o = demos[1]
    sd0 = _signed_mod_diffs(d0i, d0o, mod_base)
    sd1 = _signed_mod_diffs(d1i, d1o, mod_base)
    perm = "Y" if sorted(d0i) == sorted(d0o) else "N"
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
    return f"Sig: len={len(d0i)}->{len(d0o)} mod={mod_base} perm={perm} rev={rev} sd0={sd0} sd1={sd1}{agg_tag}"


def _grid_v3_sig(demos: list[tuple[list[list[str]], list[list[str]]]], bg: str) -> str:
    d0i, d0o = demos[0]
    n = len(d0i)
    r0_h = "Y" if list(reversed(d0i[0])) == d0o[0] else "N"
    r0_v = "Y" if d0i[0] == d0o[-1] else "N"
    r0_tr = "Y" if d0i[0] == [d0o[r][0] for r in range(n)] else "N"
    r0_cw = "Y" if d0i[0] == [d0o[r][n - 1] for r in range(n)] else "N"
    c_in = sum(v != bg for r in d0i for v in r)
    c_out = sum(v != bg for r in d0o for v in r)
    top_bg = sum(v == bg for v in d0o[0]) - sum(v == bg for v in d0i[0])
    bot_bg = sum(v != bg for v in d0o[-1]) - sum(v != bg for v in d0i[-1])
    return f"Sig: sz={n} bg={bg} fg={c_in}->{c_out} h={r0_h} v={r0_v} tr={r0_tr} cw={r0_cw} top0={top_bg:+d} bot={bot_bg:+d}"


def _gen_arc_v3(rng: random.Random, depth: int, sub_idx: int, shift_ood_style: bool, include_confuser: bool) -> dict[str, Any]:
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
            sig = _seq_v3_sig(demos, mod_base)
            true_rule_str = " -> ".join(op[1] for op in ops)
            d0_in, d0_out = demos[0]

            def _stepwise_ex1(op_list: list[Any], tag: str) -> list[str]:
                st = list(d0_in)
                out_l = []
                for idx_o, (_, nm, fn) in enumerate(op_list, 1):
                    st = fn(st)
                    out_l.append(f"{tag}.{idx_o} {nm}: {st}")
                return out_l

            masked_prefix = ""
            lines: list[str] = [sig]
            if include_confuser and len(ops) <= 3:
                rep_idx = rng.randrange(len(ops))
                cands = [op for op in all_ops if op[1] != ops[rep_idx][1] and not (len(ops) <= 1 and op[0] in {"nbr", "agg"})]
                if cands:
                    wrong_ops = list(ops)
                    wrong_ops[rep_idx] = rng.choice(cands)
                    w_out = h5x._apply_pipeline(d0_in, wrong_ops)
                    if w_out != d0_out:
                        masked_prefix = sig + f"\nT1: {' -> '.join(op[1] for op in wrong_ops)}\n"
                        lines = _stepwise_ex1(wrong_ops, "E1") + [f"Check1: {w_out} != {d0_out} NO", f"T2: {true_rule_str}"]
                        if len(ops) <= 2:
                            lines.extend(_stepwise_ex1(ops, "E2"))
                        lines.append("Check2: OK")
            if not masked_prefix:
                lines.append(f"T1: {true_rule_str}")
                if len(ops) <= 3:
                    lines.extend(_stepwise_ex1(ops, "E1"))
                lines.append("Check1: OK")

            cur = list(q_in)
            for idx_op, (_, nm, fn) in enumerate(ops, 1):
                cur = fn(cur)
                lines.append(f"Q.{idx_op} {nm}: {cur}")
            expected = str(q_out)
            lines.append(f"#### {expected}")
            return {"category": "arc_rule_induction", "subtype": "seq_arc", "depth": depth, "prompt": prompt, "expected": expected, "trace": "\n".join(lines), "masked_prefix": masked_prefix}

    # grid_arc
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
        sig = _grid_v3_sig(demos_g, bg)
        true_rule_str = " -> ".join(op[1] for op in ops)
        compact_g = lambda g: "/".join("".join(row) for row in g)
        d0_in, d0_out = demos_g[0]
        masked_prefix = ""
        lines = [sig]
        if include_confuser and len(ops) <= 2:
            rep_idx = rng.randrange(len(ops))
            cands = [op for op in all_ops if op[1] != ops[rep_idx][1] and not (len(ops) <= 1 and op[0] in {"sym", "fill", "row"})]
            if cands:
                wrong_ops = list(ops)
                wrong_ops[rep_idx] = rng.choice(cands)
                w_out = h5x._apply_pipeline(d0_in, wrong_ops)
                if w_out != d0_out:
                    masked_prefix = sig + f"\nT1: {' -> '.join(op[1] for op in wrong_ops)}\n"
                    lines = [f"E1: {compact_g(w_out)} != {compact_g(d0_out)} NO", f"T2: {true_rule_str}", f"Check2: OK"]
        if not masked_prefix:
            lines.append(f"T1: {true_rule_str}")
            if len(ops) <= 2:
                c1 = [list(r) for r in d0_in]
                for idx_o, (_, nm, fn) in enumerate(ops, 1):
                    c1 = fn(c1)
                    lines.append(f"E1.{idx_o} {nm}: {compact_g(c1)}")
            lines.append("Check1: OK")
        cur = [list(r) for r in qg_in]
        for idx_op, (_, nm, fn) in enumerate(ops, 1):
            cur = fn(cur)
            lines.append(f"Q.{idx_op} {nm}: {compact_g(cur)}")
        lines.append(f"#### {expected_str}")
        return {"category": "arc_rule_induction", "subtype": "grid_arc", "depth": depth, "prompt": prompt, "expected": expected_str, "trace": "\n".join(lines), "masked_prefix": masked_prefix}

    it = h5x._generate_arc_rule(rng, depth, "dev", sub_idx)
    return {"category": "arc_rule_induction", "subtype": it["subtype"], "depth": depth, "prompt": it["prompt"], "expected": it["expected"], "trace": f"#### {it['expected']}", "masked_prefix": ""}


# ---------------------------------------------------------------------------
# Sampler, Experiment Runner & Smoke Test
# ---------------------------------------------------------------------------
def sample_wave6a_batch(atom: str, batch_size: int, step_seed: int, base_seed: int, forbidden: frozenset[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 53 + retry * 1009)
            if atom == "w6a_csp":
                depth = (2, 3, 5, 8, 12)[(item_idx // 2) % 5]
                want_csp = (item_idx % 2 == 0)
                kind_idx = (1 if want_csp else 0) if depth <= 2 else (2 if want_csp else 0)
                it = h5x._generate_symbolic_logic(rng, depth, "dev", kind_idx)
                if item_idx % 3 == 1:
                    it = _alpha_rename_symbolic_item(it, rng)
                cand = {
                    "category": "symbolic_logic",
                    "subtype": it["subtype"],
                    "depth": depth,
                    "prompt": it["prompt"],
                    "expected": it["expected"],
                    "trace": build_fixed_csp_trace(it["prompt"], it["expected"]),
                    "masked_prefix": "",
                }
            elif atom == "w6a_algo":
                depth = (2, 4, 8, 12, 16)[(item_idx // 3) % 5]
                cand = _gen_algo_v3(rng, depth, item_idx, alpha_ren=(item_idx % 4 != 0))
            elif atom == "w6a_arc":
                depth = (1, 2, 3, 4, 5, 6)[(item_idx // 2) % 6]
                cand = _gen_arc_v3(rng, depth, item_idx, shift_ood_style=(item_idx % 2 == 1), include_confuser=(item_idx % 3 == 1))
            else:
                raise ValueError(f"Unknown atom: {atom}")
            if _normalize_prompt(cand["prompt"]) not in forbidden:
                out.append(cand)
                break
        else:
            raise RuntimeError(f"Failed disjoint sample for {atom} at {item_idx}")
    return out


@torch.no_grad()
def eval_wave6a_atom(model: nn.Module, tokenizer: Any, atom: str, device: str | torch.device, max_new_tokens: int = 320, batch_size: int = 16) -> dict[str, Any]:
    suite = h5x.build_suite()
    cat = {"w6a_algo": "algo_trace", "w6a_csp": "symbolic_logic", "w6a_arc": "arc_rule_induction"}[atom]
    res: dict[str, Any] = {}
    for sp in ("dev", "val", "ood"):
        items = [it for it in suite[sp] if it["category"] == cat]
        prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
        t0 = time.monotonic()
        preds, trunc = greedy_generate_batch(model, tokenizer, prompts, device=device, max_new_tokens=max_new_tokens, batch_size=batch_size, stop_on_hash=True)
        by_sub: dict[str, list[int]] = {}
        dev_fails: list[dict[str, Any]] = []
        tot_ok = 0
        for it, pred in zip(items, preds):
            ok, ext, _ = it["verifier"](pred)
            ok_i = 1 if ok else 0
            tot_ok += ok_i
            by_sub.setdefault(it["subtype"], []).append(ok_i)
            if sp == "dev" and not ok and len(dev_fails) < 4:
                dev_fails.append({"sub": it["subtype"], "d": it["depth"], "exp": it["expected"], "ext": ext, "pred": pred[:320]})
        res[sp] = {
            "passed": tot_ok,
            "total": len(items),
            "accuracy": round(tot_ok / max(1, len(items)), 4),
            "by_sub": {s: f"{sum(v)}/{len(v)} ({sum(v)/max(1,len(v))*100:.1f}%)" for s, v in sorted(by_sub.items())},
            "trunc": int(trunc),
            "gen_s": round(time.monotonic() - t0, 3),
        }
        if sp == "dev":
            res[sp]["sample_fails"] = dev_fails
    return res


def run_wave6a_atom(
    atom: str,
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    steps: int = 450,
    micro_bs: int = 4,
    grad_accum: int = 2,
    peak_lr: float = 2e-4,
    min_lr: float = 2e-5,
    kl_w: float = 0.08,
    max_seq_len: int = 1024,
    save_adapter_dir: str = "",
) -> dict[str, Any]:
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
    seed_off = {"w6a_csp": 7_100_000, "w6a_algo": 7_400_000, "w6a_arc": 7_700_000}[atom]
    base_seed = TRAIN_SEED_OFFSET + seed_off

    eff_bs = micro_bs * grad_accum
    ce_hist, kl_hist = [], []
    skipped = 0
    model.train()
    for step in range(steps):
        opt.lr = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=min_lr)
        opt.zero_grad()
        batch = sample_wave6a_batch(atom, eff_bs, step, base_seed, forbidden)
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
        if (step + 1) % 50 == 0 or step == steps - 1:
            print(f"[{atom}] step={step+1}/{steps} lr={opt.lr:.2e} ce={step_ce:.4f} kl={float(kl.item()):.4f} skip={skipped} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    train_s = round(time.monotonic() - t0, 3)
    adapter_info = save_lora_adapter(model, save_adapter_dir) if save_adapter_dir else {}
    merge_all_lora_layers(model)
    model.eval()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    eval_res = eval_wave6a_atom(model, tokenizer, atom, device=device, max_new_tokens=320)
    return {
        "atom": atom,
        "steps": steps,
        "train_s": train_s,
        "skipped_steps": skipped,
        "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
        "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
        "cal_ppl_ratio": round(cal_ppl / max(base_cal, 1e-8), 5),
        "heldout_ppl_ratio": round(ho_ppl / max(base_ho, 1e-8), 5),
        "adapter_saved": adapter_info,
        "eval": eval_res,
    }


def run_cpu_smoke_test() -> dict[str, Any]:
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())
    from transformers import AutoTokenizer

    rtok = AutoTokenizer.from_pretrained(str(ROOT / "models" / "base"), local_files_only=True)
    max_tok: dict[str, int] = {}
    for atom in ("w6a_csp", "w6a_algo", "w6a_arc"):
        batch = sample_wave6a_batch(atom, 24, 0, TRAIN_SEED_OFFSET + 9_700_000, forbidden)
        for it in batch:
            full_tr = str(it.get("masked_prefix", "")) + it["trace"]
            assert it["trace"].endswith(f"#### {it['expected']}")
            if it["subtype"] == "csp_order":
                # Verify strictly alphabetical D0: (no answer-order leak!)
                d0_line = it["trace"].splitlines()[0]
                initials = re.findall(r"([A-Za-z])=", d0_line)
                assert initials == sorted(initials), f"Non-alphabetical CSP D0: {d0_line}"
            n = len(rtok(full_tr, add_special_tokens=False)["input_ids"])
            key = f"{it['category']}:{it['subtype']}"
            max_tok[key] = max(max_tok.get(key, 0), n)
    # Also check d=20 algo_trace lengths across 18 items
    rng = random.Random(202606)
    d20_algo = {}
    for i in range(18):
        it = _gen_algo_v3(rng, 20, i, alpha_ren=(i % 2 == 1))
        n = len(rtok(it["trace"], add_special_tokens=False)["input_ids"])
        d20_algo[it["subtype"]] = max(d20_algo.get(it["subtype"], 0), n)
    assert max(d20_algo.values()) <= 310, f"d=20 algo trace exceeded 310 tokens: {d20_algo}"
    prot_after = verify_protected_hashes(prot_before)
    return {"status": "PASS", "elapsed_s": round(time.monotonic() - t0, 3), "max_trace_tokens": max_tok, "d20_algo_max": d20_algo, "protected_files": prot_after}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-6A Pre-Compounding Atom Verification.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--atom", default="w6a_csp", choices=("w6a_csp", "w6a_algo", "w6a_arc"))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=450)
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
        out = run_wave6a_atom(
            atom=args.atom, model=model, tokenizer=tok, device=device, steps=args.steps,
            micro_bs=args.micro_bs, grad_accum=args.grad_accum, kl_w=args.kl_w, save_adapter_dir=args.save_adapter_dir,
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
