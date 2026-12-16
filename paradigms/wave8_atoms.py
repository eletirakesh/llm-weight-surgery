"""Wave-8 Stage-1 Atom Ablation Harness (`_gen_algo_v5` on Qwen2.5-3B-Instruct).

Addresses the two mechanistic root causes exposed by `w8_diag_w7_weighted.json`
(`algo_trace ood = 0/18`, `val = 6/17 = 35.3%`) without dropping semantic
variable names (which caused `w6a_algo` and `w7_algo` regressions):
  1. `loop_branch_acc`: Explicit 1-hop condition grounding (`{s}%{m1}={r1}:T`,
     `{r1},{c2s}:E/F` -> `{c1s},{c2s}:E/F`) so branch selection never guesses.
  2. `array_cursor_trace`: Explicit 1-hop `a{p}={raw}%{mod}={nv}` when
     `raw >= mod` and `F{val}/{half}` integer-halving grounding.
  3. `dual_mode_loop`: Explicit `{h2}%97={nh}` when `h2 >= 97`.
  4. Widened OOD-disjoint moduli `(5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 19, 20)`
     (adds prime moduli `5, 19`, disjoint from `ood`'s `13, 17`) and
     underscore-free 2-4 char OOD-disjoint variable names.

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
    greedy_generate_batch,
    verify_protected_hashes,
)
from paradigms.wave2_atomic_lab import cosine_warmup_lr
from paradigms.wave3_deep_breakthrough import merge_all_lora_layers, save_lora_adapter
from paradigms.wave5b_atoms import _encode_sft_with_masked_prefix
from paradigms.wave7_atoms import _resolve_local_qwen_tokenizer_dir, eval_wave7_atom

ALGO_WIDENED_MODS: tuple[int, ...] = (5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 19, 20)


def _gen_algo_v5(rng: random.Random, depth: int, sub_idx: int, alpha_ren: bool) -> dict[str, Any]:
    """Generate a disjoint named 1-hop algo_trace item with branch/mod grounding."""
    kind = sub_idx % 3
    if kind == 0:
        vx, vy, vacc = (
            rng.choice((("dx", "dy", "totk"), ("px", "qy", "suma"), ("vx", "vy", "acck"), ("mx", "ny", "valz")))
            if alpha_ren
            else ("x", "y", "acc")
        )
        mod = rng.choice(ALGO_WIDENED_MODS) if alpha_ren else rng.choice((7, 11))
        m1, m2 = rng.choice((2, 3)), rng.choice((2, 3))
        c1, c2 = rng.randint(2, 5), rng.randint(2, 5)
        x0, y0, acc0 = rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 8)
        x, y, acc = x0, y0, acc0
        lines = [f"Init:{vx}={x0} {vy}={y0} {vacc}={acc0}"]
        for i in range(depth):
            is_ckpt = (i + 1) % 6 == 0
            s = x + i
            r1 = s % m1
            c1s = f"{s}%{m1}={r1}" if s >= m1 else str(r1)
            if r1 == 0:
                raw = x + c1
                nx = raw % mod
                nacc = acc + y
                op_s = f"{raw}%{mod}={nx}" if raw >= mod else str(nx)
                tail = f" {vy}={y}" if is_ckpt else ""
                lines.append(f"{i+1}>{c1s}:T {vx}={op_s}{tail} {vacc}={nacc}")
                x, acc = nx, nacc
            else:
                r2 = y % m2
                c2s = f"{y}%{m2}={r2}" if y >= m2 else str(r2)
                if r2 == 0:
                    raw = y + c2
                    ny = raw % mod
                    nacc = acc - x
                    op_s = f"{raw}%{mod}={ny}" if raw >= mod else str(ny)
                    tail = f" {vx}={x}" if is_ckpt else ""
                    lines.append(f"{i+1}>{c1s},{c2s}:E {vy}={op_s}{tail} {vacc}={nacc}")
                    y, acc = ny, nacc
                else:
                    nx = y
                    raw = x + y + 1
                    ny = raw % mod
                    nacc = acc + i
                    op_s = f"{raw}%{mod}={ny}" if raw >= mod else str(ny)
                    lines.append(f"{i+1}>{c1s},{c2s}:F {vx}={nx} {vy}={op_s} {vacc}={nacc}")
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
            rng.choice((("qbuf", "curp", "sumk"), ("veca", "idxp", "ress")))
            if alpha_ren
            else ("arr", "p", "s")
        )
        arr_len = rng.choice((3, 4, 5, 6)) if alpha_ren else 4
        mod = rng.choice(ALGO_WIDENED_MODS) if alpha_ren else rng.choice((9, 11))
        arr0 = [rng.randint(1, mod - 1) for _ in range(arr_len)]
        p0, s0 = rng.randint(0, arr_len - 1), rng.randint(0, 5)
        c_add = rng.randint(2, 5)
        hop_even = rng.randint(1, arr_len - 1)
        hop_odd = rng.randint(1, arr_len - 1)
        if hop_even == hop_odd:
            hop_odd = (hop_even % (arr_len - 1)) + 1
        arr, p, s = list(arr0), p0, s0
        lines = [f"Init:{vp}={p0} {vs}={s0} [{','.join(str(v) for v in arr)}]"]
        for step in range(depth):
            val = arr[p]
            is_ckpt = (step + 1) % 8 == 0
            if val % 2 == 0:
                ns = s + val
                raw = val + c_add + step
                nv = raw % mod
                np = (p + hop_even) % arr_len
                op_s = f"{raw}%{mod}={nv}" if raw >= mod else str(nv)
                arr[p] = nv
                snap = f" [{','.join(str(x) for x in arr)}]" if is_ckpt else ""
                lines.append(f"{step+1}>T{val} {vs}={ns} a{p}={op_s} {vp}={np}{snap}")
                s, p = ns, np
            else:
                half = val // 2
                ns = s - half
                raw = val + 1
                nv = raw % mod
                np = (p + hop_odd) % arr_len
                op_s = f"{raw}%{mod}={nv}" if raw >= mod else str(nv)
                arr[p] = nv
                snap = f" [{','.join(str(x) for x in arr)}]" if is_ckpt else ""
                lines.append(f"{step+1}>F{val}/{half} {vs}={ns} a{p}={op_s} {vp}={np}{snap}")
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
        rng.choice((("mdf", "ax", "ay", "chkv"), ("stm", "kx0", "ky0", "sigh")))
        if alpha_ren
        else ("mode", "u", "v", "h")
    )
    mod = rng.choice(ALGO_WIDENED_MODS) if alpha_ren else rng.choice((7, 11))
    m0, u0, v0, h0 = rng.randint(0, 1), rng.randint(1, mod - 1), rng.randint(1, mod - 1), rng.randint(0, 5)
    k1, k2 = rng.randint(1, 4), rng.randint(2, 5)
    mode, u, v, h = m0, u0, v0, h0
    lines = [f"Init:{vm}={m0} {vu}={u0} {vv}={v0} {vh}={h0}"]
    for t in range(depth):
        is_ckpt = (t + 1) % 6 == 0
        if mode == 0:
            raw = u + v + k1
            nu = raw % mod
            nmode = 1 if (nu % 2 == 1) else 0
            h2 = h + nu
            nh = h2 % 97
            op_s = f"{raw}%{mod}={nu}" if raw >= mod else str(nu)
            hs = f"{h2}%97={nh}" if h2 >= 97 else str(nh)
            tail = f" {vv}={v}" if is_ckpt else ""
            lines.append(f"{t+1}>0 {vu}={op_s}{tail} {vm}={nmode} {vh}={hs}")
            u, mode, h = nu, nmode, nh
        else:
            raw = v + k2 + t
            nv = raw % mod
            nmode = 0 if (nv > u) else 1
            h2 = h * 2 + nv
            nh = h2 % 97
            op_s = f"{raw}%{mod}={nv}" if raw >= mod else str(nv)
            hs = f"{h2}%97={nh}" if h2 >= 97 else str(nh)
            tail = f" {vu}={u}" if is_ckpt else ""
            lines.append(f"{t+1}>1 {vv}={op_s}{tail} {vm}={nmode} {vh}={hs}")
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


def sample_wave8_algo_batch(batch_size: int, step_seed: int, base_seed: int, forbidden: frozenset[str]) -> list[dict[str, Any]]:
    """Sample disjoint Wave-8 algo_trace batch across d in (2, 4, 8, 12, 16)."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        for retry in range(25):
            rng = random.Random(base_seed + item_idx * 59 + retry * 1009)
            depth = (2, 4, 8, 12, 16)[(item_idx // 3) % 5]
            cand = _gen_algo_v5(rng, depth, item_idx, alpha_ren=((item_idx // 15) % 4 != 0))
            if _normalize_prompt(cand["prompt"]) not in forbidden:
                out.append(cand)
                break
        else:
            raise RuntimeError(f"Failed disjoint Wave-8 algo sample at {item_idx}")
    return out


def run_wave8_algo(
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
    base_seed = TRAIN_SEED_OFFSET + 11_100_000

    eff_bs = micro_bs * grad_accum
    ce_hist, kl_hist = [], []
    skipped = 0
    model.train()
    for step in range(steps):
        opt.lr = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=min_lr)
        opt.zero_grad()
        batch = sample_wave8_algo_batch(eff_bs, step, base_seed, forbidden)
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
            print(
                f"[w8_algo] step={step+1}/{steps} lr={opt.lr:.2e} ce={step_ce:.4f} "
                f"kl={float(kl.item()):.4f} skip={skipped} elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    train_s = round(time.monotonic() - t0, 3)
    adapter_info = save_lora_adapter(model, save_adapter_dir) if save_adapter_dir else {}
    merge_all_lora_layers(model)
    model.eval()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    eval_res = eval_wave7_atom(model, tokenizer, "algo", device=device, max_new_tokens=320)
    return {
        "task": "w8_algo",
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
    """Verify Qwen2.5 token bounds, OOD disjointness, and tiny-Qwen train+eval."""
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    forbidden = frozenset(_normalize_prompt(p) for p in get_suite_prompts())

    from transformers import AutoTokenizer

    rtok = AutoTokenizer.from_pretrained(str(_resolve_local_qwen_tokenizer_dir()), local_files_only=True)
    rng = random.Random(20260801)
    d12_mean: dict[str, list[int]] = {}
    d16_max: dict[str, int] = {}
    for depth in (8, 12, 16):
        for i in range(60):
            it = _gen_algo_v5(rng, depth, i, alpha_ren=True)
            assert it["trace"].endswith(f"#### {it['expected']}")
            assert "% 13" not in it["prompt"] and "% 17" not in it["prompt"], f"OOD mod leak: {it['prompt']}"
            for ood_var in ("buf", "ptr", "sum_v", "flg", "rx", "ry", "chk", "kx", "qv", "tot"):
                assert not re.search(rf"\b{ood_var}\b", it["prompt"]), f"OOD var leak {ood_var}: {it['prompt']}"
            n = len(rtok(it["trace"], add_special_tokens=False)["input_ids"])
            if depth == 12:
                d12_mean.setdefault(it["subtype"], []).append(n)
            elif depth == 16:
                d16_max[it["subtype"]] = max(d16_max.get(it["subtype"], 0), n)
    d12_avgs = {k: round(sum(v) / len(v), 1) for k, v in d12_mean.items()}
    assert max(d12_avgs.values()) <= 325, f"algo_v5 d=12 mean exceeded 325 tokens: {d12_avgs}"
    assert max(d16_max.values()) <= 520, f"algo_v5 d=16 max exceeded 520 tokens: {d16_max}"

    m, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
    cal_kl = CachedCalibrationKL(m, tok, device="cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    attach_lora_to_qwen(m, layer_indices=None, r=4, alpha=8.0, freeze_base=True)
    opt = FP32MasterAdamW(ensure_fp32_trainable_params(m.parameters()), lr=2e-4, weight_decay=0.01)
    lm_w, lm_b = get_lm_head_weight_and_bias(m)
    batch = sample_wave8_algo_batch(4, 0, TRAIN_SEED_OFFSET + 11_100_000, forbidden)
    ids, mask, lbls = _encode_sft_with_masked_prefix(batch, tok, max_seq_len=512, device="cpu")
    out = m.model(input_ids=ids, attention_mask=mask, use_cache=False)
    ce = chunked_ce_loss(out.last_hidden_state[:, :-1, :], lbls[:, 1:], lm_w, lm_b)
    kl = cal_kl.loss(m, 0)
    (ce + 0.08 * kl).backward()
    assert opt.step()
    opt.zero_grad()
    assert merge_all_lora_layers(m) > 0
    preds, _ = greedy_generate_batch(
        m, tok, [format_chat_prompt(it["prompt"], tokenizer=tok) for it in batch[:2]], device="cpu", max_new_tokens=16, batch_size=2
    )
    assert len(preds) == 2

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "d12_mean_tokens": d12_avgs,
        "d16_max_tokens": d16_max,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-8 Stage-1 algo_trace v5 Isolation Runner.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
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
        out = run_wave8_algo(
            model=model,
            tokenizer=tok,
            device=device,
            steps=args.steps,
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
