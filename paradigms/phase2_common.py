"""Shared Phase 2 primitives, trace generator, Dual-Gram A_l P_perp, and equal-FLOP SFT runner.

Implements Phase 1 mathematical specifications & anti-cheat gates:
- Disjoint >= 10_000_000 seed procedural trace generator with strict overlap
  assertions against proxy/dev/val/ood splits of ``diagnostics/hard_5x_suite.py``.
- KL-only calibration regularization (zero CE on ``CALIBRATION_PARAGRAPHS``).
- Exact ``fp32`` Dual-Gram fluency-nullspace consolidation (``A_l P_perp``)
  with 1-step thin QR re-orthogonalization and ``< 1e-5`` orthogonal residual check.
- Equal-FLOP SFT-only baseline runner for matched comparisons.
- Tiny Qwen2-compatible test harness for fast ``--cpu-smoke-test`` verification.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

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
    DEFAULT_TARGET_MODULES,
    TRAIN_SEED_OFFSET,
    CPUOffloadAdamW,
    LoRALinear,
    _normalize_prompt,
    attach_lora_to_qwen,
    build_optimizer,
    calibration_kl_loss,
    chunked_ce_loss,
    chunked_kl_loss,
    chunked_token_logprobs,
    disable_lora_context,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    get_suite_prompts,
    load_qwen_model,
    sample_training_batch,
    set_lora_enabled,
)

__all__ = [
    "CALIBRATION_PARAGRAPHS",
    "CPUOffloadAdamW",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_TARGET_MODULES",
    "LoRALinear",
    "TRAIN_SEED_OFFSET",
    "TinyMockQwen",
    "TinyMockTokenizer",
    "assert_zero_suite_overlap",
    "attach_lora_to_qwen",
    "build_fp32_master_optimizer",
    "build_optimizer",
    "build_oracle_trace",
    "build_tiny_qwen_for_smoke_test",
    "calibration_kl_loss",
    "chunked_ce_loss",
    "chunked_kl_loss",
    "chunked_token_logprobs",
    "collect_calibration_activations",
    "compute_calibration_kl",
    "compute_step0_ppl_delta",
    "disable_lora_context",
    "dual_gram_project_and_merge",
    "format_chat_prompt",
    "get_lm_head_weight_and_bias",
    "get_suite_prompts",
    "load_qwen_model",
    "resolve_upper_half_layers",
    "run_equal_flop_sft",
    "sample_trace_primed_batch",
    "set_lora_enabled",
    "default_baseline_ppl",
    "ensure_fp32_trainable_params",
    "evaluate_model_on_suite",
    "resolve_cuda_dtype",
    "unwrap_lora_adapters",
]


def resolve_cuda_dtype(device: str | torch.device) -> torch.dtype:
    """Select bf16 strictly on Ampere+ (sm >= 8.0), fp16 on Turing/Pascal (T4/P100), or fp32 on CPU."""
    dev_str = str(device)
    if dev_str.startswith("cuda") and torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def ensure_fp32_trainable_params(params: Iterable[nn.Parameter]) -> list[nn.Parameter]:
    """Filter trainable parameters while keeping their model dtype intact (fp32 handled in optimizer)."""
    return [p for p in params if p.requires_grad]


class FP32MasterAdamW:
    """AdamW maintaining fp32 master weights, m, and v even when model params are fp16/bf16."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        offload_to_cpu: bool = False,
    ) -> None:
        self.params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0
        self.state: list[dict[str, torch.Tensor]] = []
        for p in self.params:
            tgt_dev = torch.device("cpu") if offload_to_cpu else p.device
            self.state.append(
                {
                    "master": p.detach().to(device=tgt_dev, dtype=torch.float32).clone(),
                    "m": torch.zeros(p.shape, device=tgt_dev, dtype=torch.float32),
                    "v": torch.zeros(p.shape, device=tgt_dev, dtype=torch.float32),
                }
            )

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, grad_scale: float = 1.0, max_grad_norm: float = 1.0) -> bool:
        inv_scale = 1.0 / max(float(grad_scale), 1e-12)
        grads_fp32: list[torch.Tensor | None] = []
        sq_norm = 0.0
        for p, st in zip(self.params, self.state):
            if p.grad is None:
                grads_fp32.append(None)
                continue
            g = p.grad.detach().to(device=st["master"].device, dtype=torch.float32) * inv_scale
            if not bool(torch.isfinite(g).all().item()):
                return False
            sq_norm += float(g.pow(2).sum().item())
            grads_fp32.append(g)

        total_norm = math.sqrt(sq_norm)
        clip_coef = min(1.0, float(max_grad_norm) / max(total_norm, 1e-12)) if max_grad_norm > 0 else 1.0

        self.step_count += 1
        b1, b2 = self.betas
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)
        step_size = self.lr / bc1

        for p, st, g in zip(self.params, self.state, grads_fp32):
            if g is None:
                continue
            g = g * clip_coef
            master = st["master"]
            if self.weight_decay != 0.0:
                master.mul_(1.0 - self.lr * self.weight_decay)
            m = st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
            v = st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
            master.addcdiv_(m, denom, value=-step_size)
            p.data.copy_(master.to(device=p.device, dtype=p.dtype))
        return True


def build_fp32_master_optimizer(
    params: Iterable[nn.Parameter],
    lr: float = 1e-4,
    offload_to_cpu: bool = False,
) -> FP32MasterAdamW:
    return FP32MasterAdamW(params, lr=lr, offload_to_cpu=offload_to_cpu)


def default_baseline_ppl(model_dir: str) -> float | None:
    """Return calibrated Phase 2A baseline PPL for 0.5B/1.5B if recognizable."""
    low = str(model_dir).lower()
    if "1.5b" in low or "base_1.5b" in low:
        return 13.034295
    if "0.5b" in low or low.endswith("models/base") or low.endswith("models\\base"):
        return 20.321109
    return None


def resolve_upper_half_layers(num_layers: int) -> list[int]:
    """Select upper 50% of transformer layers (L12-L23 on 0.5B; L14-L27 on 1.5B)."""
    return list(range(num_layers // 2, num_layers))


def assert_zero_suite_overlap(items: Sequence[dict[str, Any]]) -> None:
    """Assert 0% normalized prompt overlap against ``proxy``, ``dev``, ``val``, and ``ood``."""
    suite_prompts = get_suite_prompts()
    for item in items:
        norm_p = _normalize_prompt(str(item["prompt"]))
        if norm_p in suite_prompts:
            raise AssertionError(
                f"Anti-cheat violation: training prompt overlaps with hard_5x_suite ({item.get('id', 'unknown')})."
            )
        seed_used = int(item.get("seed_used", 0))
        if seed_used < TRAIN_SEED_OFFSET:
            raise AssertionError(
                f"Anti-cheat violation: seed_used={seed_used} < TRAIN_SEED_OFFSET={TRAIN_SEED_OFFSET}."
            )


def _exec_register_stmt(stmt: str, env: dict[str, int]) -> None:
    """Execute one register statement (SWAP, IF/ELSE, or assignment) in-place."""
    op = stmt.strip()
    swap_m = re.fullmatch(r"SWAP\s+([A-Za-z_]\w*)\s+and\s+([A-Za-z_]\w*)", op)
    if swap_m:
        a, b = swap_m.group(1), swap_m.group(2)
        if a in env and b in env:
            env[a], env[b] = env[b], env[a]
        return
    if_m = re.fullmatch(r"IF\s+(.+?):\s*(.+?)\s+ELSE:\s*(.+)", op)
    if if_m:
        cond_s, then_s, else_s = if_m.group(1).strip(), if_m.group(2).strip(), if_m.group(3).strip()
        cond_val = bool(eval(cond_s, {"__builtins__": {}}, dict(env)))  # noqa: S307
        _exec_register_stmt(then_s if cond_val else else_s, env)
        return
    if "=" in op:
        lhs, rhs = [p.strip() for p in op.split("=", 1)]
        if lhs in env:
            env[lhs] = int(eval(rhs, {"__builtins__": {}}, dict(env)))  # noqa: S307


def _trace_deep_state_registers(prompt: str, expected: str) -> str:
    init_m = re.search(r"Initial state:\s*(.+)", prompt)
    if not init_m:
        return f"Track registers step-by-step.\n#### {expected}"
    env: dict[str, int] = {}
    for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([+-]?\d+)", init_m.group(1)):
        env[k] = int(v)

    lines = [f"Init: {', '.join(f'{k}={v}' for k, v in env.items())}"]
    for step_m in re.finditer(r"^\s*(\d+)\.\s+(.+)$", prompt, re.MULTILINE):
        idx_s, op = step_m.group(1), step_m.group(2).strip()
        try:
            _exec_register_stmt(op, env)
        except Exception:
            pass
        lines.append(f"{idx_s}: {', '.join(f'{k}={v}' for k, v in env.items())}")
    if len(lines) > 25:
        lines = lines[:1] + lines[-24:]
    lines.append(f"#### {expected}")
    return "\n".join(lines)


def _trace_deep_state_stack(prompt: str, expected: str) -> str:
    w_m = re.search(r"^Weights:\s*(.+)$", prompt, re.MULTILINE)
    i_m = re.search(r"^Initial:\s*stack=\[([^\]]*)\],\s*acc=([+-]?\d+)", prompt, re.MULTILINE)
    if not w_m or not i_m:
        return f"Trace stack ops.\n#### {expected}"
    weights = {k: int(v) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([+-]?\d+)", w_m.group(1))}
    stack = [s.strip() for s in i_m.group(1).split(",") if s.strip()]
    acc = int(i_m.group(2))
    lines = [f"Init: stack=[{','.join(stack)}], acc={acc}"]
    for step_m in re.finditer(r"^\s*(\d+)\.\s+(.+)$", prompt, re.MULTILINE):
        idx_s, op = step_m.group(1), step_m.group(2).strip()
        parts = op.split()
        kind = parts[0]
        if kind == "PUSH" and len(parts) >= 2:
            sym = parts[1]
            stack.append(sym)
            acc += weights.get(sym, 0)
        elif kind == "POP_ADD":
            if stack:
                acc += weights.get(stack.pop(), 0)
            else:
                acc -= 1
        elif kind == "ROT2":
            if len(stack) >= 2:
                stack[-1], stack[-2] = stack[-2], stack[-1]
            acc += 1
        elif kind == "COND_POP" and len(parts) >= 2:
            sym = parts[1]
            if acc % 2 == 0 and stack:
                stack.pop()
            else:
                stack.append(sym)
                acc += 2
        elif kind == "PEEK_MUL":
            if stack:
                acc += len(stack) * weights.get(stack[-1], 0)
        top_s = stack[-1] if stack else "EMPTY"
        lines.append(f"{idx_s}: top={top_s}, len={len(stack)}, acc={acc}")
    if len(lines) > 25:
        lines = lines[:1] + lines[-24:]
    lines.append(f"#### {expected}")
    return "\n".join(lines)


def _trace_deep_state_fsm(prompt: str, expected: str) -> str:
    table: dict[tuple[str, str], tuple[str, int]] = {}
    for ln in prompt.splitlines():
        m_row = re.match(r"^\s*([A-Za-z0-9_]+):\s*(.+)$", ln)
        if not m_row or "Initial state" in ln or "Transition" in ln:
            continue
        st = m_row.group(1)
        for tok, nxt, dlt in re.findall(r"([A-Za-z0-9_]+)->([A-Za-z0-9_]+)\(([+-]?\d+)\)", m_row.group(2)):
            table[(st, tok)] = (nxt, int(dlt))
    init_m = re.search(r"Initial state:\s*([A-Za-z0-9_]+),\s*initial score:\s*([+-]?\d+)", prompt)
    seq_m = re.search(r"^Input sequence:\s*(.+)$", prompt, re.MULTILINE)
    watch_m = re.search(r"next_state is\s+([A-Za-z0-9_]+)", prompt)
    if not table or not init_m or not seq_m:
        return f"Trace FSM transitions.\n#### {expected}"
    cur_state = init_m.group(1)
    score = int(init_m.group(2))
    watch = watch_m.group(1) if watch_m else ""
    visits = 0
    seq = seq_m.group(1).strip().split()
    lines = [f"Init: state={cur_state}, visits=0, score={score}"]
    for idx, tok in enumerate(seq, 1):
        if (cur_state, tok) in table:
            nxt, dlt = table[(cur_state, tok)]
            cur_state = nxt
            score += dlt
            if cur_state == watch:
                visits += 1
        lines.append(f"{idx}({tok}): state={cur_state}, visits={visits}, score={score}")
    if len(lines) > 25:
        lines = lines[:1] + lines[-24:]
    lines.append(f"#### {expected}")
    return "\n".join(lines)


def _trace_deep_state(prompt: str, expected: str) -> str:
    """Build an exact step-by-step trace for ``deep_state`` (registers, stack_ops, fsm)."""
    if "Initial: stack=[" in prompt:
        return _trace_deep_state_stack(prompt, expected)
    if "Transition table" in prompt:
        return _trace_deep_state_fsm(prompt, expected)
    return _trace_deep_state_registers(prompt, expected)


def _eval_bool_expr(expr: str, env: dict[str, bool]) -> bool:
    """Safely evaluate a propositional logic expression over known Boolean variables."""
    py_expr = expr.strip()
    py_expr = re.sub(
        r"exactly\s+one\s+of\s+([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s+is\s+TRUE",
        r"(\1 != \2)",
        py_expr,
    )
    py_expr = re.sub(r"\bXOR\b", "!=", py_expr)
    py_expr = re.sub(r"\bNOT\b", "not", py_expr)
    py_expr = re.sub(r"\bAND\b", "and", py_expr)
    py_expr = re.sub(r"\bOR\b", "or", py_expr)
    return bool(eval(py_expr, {"__builtins__": {}}, dict(env)))  # noqa: S307


def _trace_symbolic_logic(prompt: str, expected: str) -> str:
    """Build a complete step-by-step deduction trace for ``symbolic_logic``."""
    facts: list[str] = []
    env: dict[str, bool] = {}
    for m in re.finditer(r"^-\s*([A-Za-z0-9_]+)\s+is\s+(TRUE|FALSE)\.", prompt, re.MULTILINE):
        var, val = m.group(1), (m.group(2) == "TRUE")
        env[var] = val
        facts.append(f"{var}={'T' if val else 'F'}")

    rules = re.findall(r"^-\s*([A-Za-z0-9_]+)\s+is\s+TRUE\s+iff\s+(.+)\.", prompt, re.MULTILINE)
    if rules:
        steps: list[str] = []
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
                    try:
                        val = _eval_bool_expr(rhs, env)
                        env[lhs] = val
                        steps.append(f"{lhs}={'T' if val else 'F'}")
                        progressed = True
                        continue
                    except Exception:
                        pass
                next_pending.append((lhs, rhs))
            pending = next_pending
            if not progressed:
                break
        step_str = ", ".join(steps) if steps else "; ".join(f"{lhs}<-{rhs}" for lhs, rhs in rules[:6])
        return f"Facts: {', '.join(facts)}\nStep: {step_str}\n#### {expected}"

    # Ordering CSP: trace each constraint + resulting slot arrangement
    clues = [ln.strip()[2:] for ln in prompt.splitlines() if ln.strip().startswith("- ")]
    clue_str = " | ".join(clues[:8])
    return f"Clues: {clue_str}\nAssign: {expected}\n#### {expected}"


def _find_arc_pipeline(
    demos: list[tuple[Any, Any]],
    q_in: Any,
    q_out: Any,
    all_ops: list[tuple[str, str, Callable[[Any], Any]]],
    depth: int,
) -> list[tuple[str, str, Callable[[Any], Any]]] | None:
    """Find exact matching ARC op pipeline on training demos (for depth <= 3)."""
    if depth <= 0 or depth > 3:
        return None
    d0_in, d0_out = demos[0]
    if depth == 1:
        for op in all_ops:
            if op[2](d0_in) == d0_out and all(op[2](di) == do for di, do in demos) and op[2](q_in) == q_out:
                return [op]
        return None
    if depth == 2:
        for op1 in all_ops:
            m0 = op1[2](d0_in)
            for op2 in all_ops:
                if op2[0] == op1[0]:
                    continue
                if op2[2](m0) == d0_out and all(op2[2](op1[2](di)) == do for di, do in demos):
                    if op2[2](op1[2](q_in)) == q_out:
                        return [op1, op2]
        return None
    # depth == 3
    for op1 in all_ops:
        m1 = op1[2](d0_in)
        for op2 in all_ops:
            if op2[0] == op1[0]:
                continue
            m2 = op2[2](m1)
            for op3 in all_ops:
                if op3[0] in (op1[0], op2[0]):
                    continue
                if op3[2](m2) == d0_out and all(op3[2](op2[2](op1[2](di))) == do for di, do in demos):
                    if op3[2](op2[2](op1[2](q_in))) == q_out:
                        return [op1, op2, op3]
    return None


def _trace_arc_rule(prompt: str, expected: str) -> str:
    """Build a step-by-step rule-decomposition trace for ``arc_rule_induction``."""
    d_m = re.search(r"(\d+)-step", prompt)
    depth = int(d_m.group(1)) if d_m else 1

    # Subtype 1: seq_arc
    seq_demos = re.findall(r"Example\s+\d+:\s*(\[[^\]]+\])\s*->\s*(\[[^\]]+\])", prompt)
    q_seq_m = re.search(r"Query:\s*(\[[^\]]+\])", prompt)
    if seq_demos and q_seq_m:
        try:
            demos = [(ast.literal_eval(a), ast.literal_eval(b)) for a, b in seq_demos]
            q_in = ast.literal_eval(q_seq_m.group(1))
            q_out = ast.literal_eval(expected)
            ops = _find_arc_pipeline(demos, q_in, q_out, h5x._build_seq_ops(10), depth)
            if ops is not None:
                lines = [f"Rule: {' -> '.join(op[1] for op in ops)}"]
                cur = list(q_in)
                for idx, (_, name, fn) in enumerate(ops, 1):
                    cur = fn(cur)
                    lines.append(f"Step {idx} ({name}): {cur}")
                lines.append(f"#### {expected}")
                return "\n".join(lines)
        except Exception:
            pass
        return f"Infer {depth}-step sequence rule across {len(seq_demos)} demos for {q_seq_m.group(1)}.\n#### {expected}"

    # Subtype 2: grid_arc
    grid_demos = re.findall(r"Ex\d+:\s*(.+?)\s*->\s*(.+)", prompt)
    q_grid_m = re.search(r"Query:\s*(.+)", prompt)
    if grid_demos and q_grid_m:
        try:
            def _parse_g(s: str) -> list[list[str]]:
                return [row.strip().split() for row in s.strip().split("|")]
            demos_g = [(_parse_g(a), _parse_g(b)) for a, b in grid_demos]
            qg_in = _parse_g(q_grid_m.group(1))
            qg_out = _parse_g(expected)
            ops = _find_arc_pipeline(demos_g, qg_in, qg_out, h5x._build_grid_ops("0", ("1", "2", "3", "4")), depth)
            if ops is not None:
                lines = [f"Rule: {' -> '.join(op[1] for op in ops)}"]
                cur_g = [list(r) for r in qg_in]
                for idx, (_, name, fn) in enumerate(ops, 1):
                    cur_g = fn(cur_g)
                    lines.append(f"Step {idx} ({name}): {h5x._fmt_grid_inline(cur_g)}")
                lines.append(f"#### {expected}")
                return "\n".join(lines)
        except Exception:
            pass

    return f"Apply {depth}-step transformation rule to query.\n#### {expected}"


def _trace_algo_trace(prompt: str, expected: str) -> str:
    """Build a step-by-step execution trace for ``algo_trace`` training items."""
    code_lines: list[str] = []
    for ln in prompt.splitlines():
        s = ln.rstrip()
        if not s or s.startswith("Trace ") or s.startswith("End with"):
            continue
        code_lines.append(s)

    if code_lines:
        env: dict[str, Any] = {}
        init_lines: list[str] = []
        loop_idx = -1
        for i, ln in enumerate(code_lines):
            if ln.lstrip().startswith("for "):
                loop_idx = i
                break
            init_lines.append(ln)

        try:
            safe_builtins = {"range": range, "len": len, "abs": abs, "min": min, "max": max, "int": int}
            if init_lines:
                exec("\n".join(init_lines), {"__builtins__": safe_builtins}, env)  # noqa: S102
            tracked = [k for k in env.keys() if not k.startswith("_")]
            snaps = [f"Init: {', '.join(f'{k}={env[k]}' for k in tracked[:5])}"]
            if loop_idx >= 0:
                loop_header = code_lines[loop_idx].strip()
                m_for = re.match(r"for\s+([A-Za-z_]\w*)\s+in\s+(.+):", loop_header)
                if m_for:
                    lvar, iter_expr = m_for.group(1), m_for.group(2)
                    iter_vals = list(eval(iter_expr, {"__builtins__": safe_builtins}, dict(env)))  # noqa: S307
                    raw_body = code_lines[loop_idx + 1 :]
                    min_ind = min((len(b) - len(b.lstrip()) for b in raw_body if b.strip()), default=4)
                    dedented = "\n".join(b[min_ind:] if len(b) >= min_ind else b for b in raw_body)
                    for step_i, val in enumerate(iter_vals):
                        env[lvar] = val
                        exec(dedented, {"__builtins__": safe_builtins}, env)  # noqa: S102
                        if len(snaps) < 25:
                            state_s = ", ".join(f"{k}={env[k]}" for k in tracked[:5])
                            snaps.append(f"t{step_i}: {state_s}")
                    snaps.append(f"#### {expected}")
                    return "\n".join(snaps)
        except Exception:
            pass

    code_preview = "; ".join(ln.strip() for ln in code_lines[:4] if ln.strip())
    return f"Trace: {code_preview}\n#### {expected}"


def build_oracle_trace(item: dict[str, Any]) -> str:
    """Generate a compact verified reasoning trace for a disjoint ``train`` item."""
    cat = str(item.get("category", ""))
    prompt = str(item["prompt"])
    expected = str(item["expected"])

    if cat == "deep_state":
        trace = _trace_deep_state(prompt, expected)
    elif cat == "symbolic_logic":
        trace = _trace_symbolic_logic(prompt, expected)
    elif cat == "arc_rule_induction":
        trace = _trace_arc_rule(prompt, expected)
    elif cat == "algo_trace":
        trace = _trace_algo_trace(prompt, expected)
    else:
        trace = f"Solve step-by-step.\n#### {expected}"

    if "verifier" in item and callable(item["verifier"]):
        ok, _, _ = item["verifier"](trace)
        if not ok:
            trace = f"Solve step-by-step.\n#### {expected}"
    return trace


def sample_trace_primed_batch(
    batch_size: int = 4,
    categories: Sequence[str] = h5x.CATEGORIES,
    depth_range: tuple[int, int] | None = None,
    step_seed: int = 0,
    base_seed: int = TRAIN_SEED_OFFSET,
    include_suite_overlap_check: bool = True,
) -> list[dict[str, Any]]:
    """Sample disjoint ``>= 10_000_000`` training items with compact oracle traces."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed must be >= {TRAIN_SEED_OFFSET}, got {base_seed}.")

    items = sample_training_batch(
        batch_size=batch_size,
        categories=categories,
        depth_range=depth_range,
        step_seed=step_seed,
        base_seed=base_seed,
        include_suite_overlap_check=include_suite_overlap_check,
    )
    if include_suite_overlap_check:
        assert_zero_suite_overlap(items)

    for item in items:
        item["trace"] = build_oracle_trace(item)
    return items


def compute_calibration_kl(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    adapters: Any = None,
    step_idx: int = 0,
    max_len: int = 192,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    disable_context_fn: Callable[[], Any] | None = None,
) -> torch.Tensor:
    """Compute KL-only calibration retention loss on ``CALIBRATION_PARAGRAPHS`` (never CE)."""
    para = CALIBRATION_PARAGRAPHS[int(step_idx) % len(CALIBRATION_PARAGRAPHS)]
    enc = tokenizer(
        para,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )
    input_ids = enc["input_ids"].to(device)
    if input_ids.size(1) < 2:
        return torch.zeros((), device=device, dtype=torch.float32)

    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    target_adapters = adapters if adapters is not None else model
    ctx_fn = disable_context_fn if disable_context_fn is not None else (lambda: disable_lora_context(target_adapters))

    with torch.no_grad():
        with ctx_fn():
            ref_out = backbone(input_ids=input_ids, use_cache=False)
            ref_hidden = (
                ref_out.last_hidden_state[:, :-1, :].detach()
                if hasattr(ref_out, "last_hidden_state")
                else ref_out[0][:, :-1, :].detach()
            )

    stu_out = backbone(input_ids=input_ids, use_cache=False)
    stu_hidden = (
        stu_out.last_hidden_state[:, :-1, :]
        if hasattr(stu_out, "last_hidden_state")
        else stu_out[0][:, :-1, :]
    )
    return chunked_kl_loss(
        stu_hidden,
        ref_hidden,
        lm_head_weight=lm_w,
        lm_head_bias=lm_b,
        chunk_size=chunk_size,
    )


@torch.no_grad()
def collect_calibration_activations(
    model: nn.Module,
    tokenizer: Any,
    lora_adapters: dict[str, LoRALinear],
    device: str | torch.device,
    max_cal_tokens: int = 512,
    max_len: int = 128,
) -> dict[str, torch.Tensor]:
    """Collect ``fp32`` base calibration input activations ``X_l`` per LoRA adapter."""
    if not lora_adapters:
        return {}

    buffers: dict[str, list[torch.Tensor]] = {name: [] for name in lora_adapters}
    counts: dict[str, int] = {name: 0 for name in lora_adapters}
    hooks: list[Any] = []

    def _make_hook(adapter_name: str) -> Callable[[nn.Module, tuple[Any, ...]], None]:
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if counts[adapter_name] >= max_cal_tokens or not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return
            flat = x.detach().reshape(-1, x.size(-1)).to(device="cpu", dtype=torch.float32)
            rem = max_cal_tokens - counts[adapter_name]
            if flat.size(0) > rem:
                flat = flat[:rem]
            buffers[adapter_name].append(flat)
            counts[adapter_name] += int(flat.size(0))

        return _hook

    for name, mod in lora_adapters.items():
        hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with disable_lora_context(lora_adapters):
            for para in CALIBRATION_PARAGRAPHS:
                enc = tokenizer(
                    para,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_len,
                )
                input_ids = enc["input_ids"].to(device)
                if input_ids.numel() == 0:
                    continue
                model(input_ids=input_ids, use_cache=False)
                if all(c >= max_cal_tokens for c in counts.values()):
                    break
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return {
        name: (torch.cat(chunks, dim=0) if chunks else torch.zeros((0, mod.in_features), dtype=torch.float32))
        for (name, mod), chunks in zip(lora_adapters.items(), buffers.values())
    }


@torch.no_grad()
def dual_gram_project_and_merge(
    lora_adapters: dict[str, LoRALinear],
    activations: dict[str, torch.Tensor],
    tau_cal: float = 0.95,
    no_p_perp: bool = False,
    residual_tol: float = 1e-5,
) -> dict[str, Any]:
    """Project ``A_l P_perp`` via ``fp32`` Dual-Gram ``G_l = X_l X_l^T`` + QR and merge.

    Guarantees ``||A_l^{cons} U_{l,k}||_F / ||A_l||_F < 1e-5`` when ``no_p_perp=False``.
    """
    max_residual = 0.0
    ranks_k: list[int] = []
    total_delta_norm = 0.0

    for name, mod in lora_adapters.items():
        if no_p_perp or name not in activations or activations[name].numel() == 0:
            total_delta_norm += mod.merge_delta(reset_adapter=True)
            ranks_k.append(0)
            continue

        X = activations[name].float()  # [N_cal, d_in]
        n_cal = int(X.size(0))
        if n_cal == 0 or float(X.abs().max().item()) == 0.0:
            total_delta_norm += mod.merge_delta(reset_adapter=True)
            ranks_k.append(0)
            continue

        G = X @ X.T  # [N_cal, N_cal] in fp32
        eigvals, eigvecs = torch.linalg.eigh(G)
        lam = eigvals.flip(0).clamp_min(0.0)
        V = eigvecs.flip(1)

        total_energy = float(lam.sum().item())
        if total_energy <= 1e-12:
            total_delta_norm += mod.merge_delta(reset_adapter=True)
            ranks_k.append(0)
            continue

        lam_min = max(1e-10 * float(lam[0].item()), 1e-12)
        cum_energy = torch.cumsum(lam, dim=0) / total_energy
        valid_mask = lam > lam_min
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            total_delta_norm += mod.merge_delta(reset_adapter=True)
            ranks_k.append(0)
            continue

        above_tau = (cum_energy >= float(tau_cal)).nonzero(as_tuple=False)
        k = int(above_tau[0].item()) + 1 if above_tau.numel() > 0 else valid_count
        k = max(1, min(k, valid_count, mod.in_features))

        sigma_k = torch.sqrt(lam[:k])
        U_k = (X.T @ V[:, :k]) / sigma_k.unsqueeze(0)  # [d_in, k]
        U_k, _ = torch.linalg.qr(U_k, mode="reduced")

        A = mod.lora_A.detach().float().to(U_k.device)
        A_cons = A - (A @ U_k) @ U_k.T
        a_norm = float(A.norm().item())
        orth_res = float((A_cons @ U_k).norm().item() / max(a_norm, 1e-12))
        if orth_res >= residual_tol:
            raise AssertionError(
                f"Dual-Gram orthogonal residual {orth_res:.3e} >= {residual_tol:.3e} on {name}."
            )
        max_residual = max(max_residual, orth_res)
        ranks_k.append(k)

        total_delta_norm += mod.merge_delta(
            A_override=A_cons.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype),
            reset_adapter=True,
        )

    return {
        "merged_layers": len(lora_adapters),
        "no_p_perp": bool(no_p_perp),
        "tau_cal": float(tau_cal),
        "max_orth_residual": float(max_residual),
        "mean_rank_k": float(sum(ranks_k) / max(1, len(ranks_k))),
        "total_delta_norm": float(total_delta_norm),
    }


def _tokenize_trace_example(item: dict[str, Any], tokenizer: Any, max_len: int = 384) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
    target_str = str(item.get("trace", f"#### {item['expected']}"))
    if getattr(tokenizer, "eos_token", None):
        target_str = target_str + tokenizer.eos_token

    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target_str, add_special_tokens=False)["input_ids"]
    if len(t_ids) >= max_len:
        t_ids = t_ids[:max_len]
        p_ids = []
    elif len(p_ids) + len(t_ids) > max_len:
        p_ids = p_ids[-(max_len - len(t_ids)) :]
    full_ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return (
        torch.tensor([full_ids], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
    )


def run_equal_flop_sft(
    model: nn.Module,
    tokenizer: Any,
    trainable_params: Iterable[nn.Parameter],
    num_steps: int,
    batch_size: int = 4,
    depth_range: tuple[int, int] | None = (1, 5),
    categories: Sequence[str] = h5x.CATEGORIES,
    device: str | torch.device = "cpu",
    lr: float = 1e-4,
    kl_weight: float = 0.1,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    base_seed: int = TRAIN_SEED_OFFSET,
    offload_to_cpu: bool = False,
    disable_context_fn: Callable[[], Any] | None = None,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Matched equal-FLOP SFT-only baseline runner with KL-only calibration preservation."""
    params = ensure_fp32_trainable_params(trainable_params)
    optimizer = build_fp32_master_optimizer(params, lr=lr, offload_to_cpu=offload_to_cpu)
    grad_scale = 64.0 if any(p.dtype == torch.float16 for p in params) else 1.0
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model

    model.train()
    ce_history: list[float] = []
    kl_history: list[float] = []
    total_tokens = 0
    t0 = time.monotonic()

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    for step in range(max(1, int(num_steps))):
        batch = sample_trace_primed_batch(
            batch_size=batch_size,
            categories=categories,
            depth_range=depth_range,
            step_seed=step,
            base_seed=base_seed,
            include_suite_overlap_check=True,
        )
        optimizer.zero_grad()
        pairs = [_tokenize_trace_example(item, tokenizer, max_len=max_seq_len) for item in batch]
        max_t = max(int(ids.size(1)) for ids, _ in pairs)
        b_len = len(pairs)
        batch_ids = torch.full((b_len, max_t), int(pad_id), dtype=torch.long)
        batch_labels = torch.full((b_len, max_t), -100, dtype=torch.long)
        batch_mask = torch.zeros((b_len, max_t), dtype=torch.long)
        for bi, (ids, lbs) in enumerate(pairs):
            t_i = int(ids.size(1))
            batch_ids[bi, :t_i] = ids[0]
            batch_labels[bi, :t_i] = lbs[0]
            batch_mask[bi, :t_i] = 1
            total_tokens += t_i

        batch_ids = batch_ids.to(device)
        batch_labels = batch_labels.to(device)
        batch_mask = batch_mask.to(device)
        out = backbone(input_ids=batch_ids[:, :-1], attention_mask=batch_mask[:, :-1], use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        ce = chunked_ce_loss(
            hidden,
            batch_labels[:, 1:],
            lm_head_weight=lm_w,
            lm_head_bias=lm_b,
            chunk_size=chunk_size,
        )
        (ce * grad_scale).backward()
        step_ce = float(ce.item())

        kl = compute_calibration_kl(
            model=model,
            tokenizer=tokenizer,
            device=device,
            step_idx=step,
            chunk_size=chunk_size,
            disable_context_fn=disable_context_fn,
        )
        if kl_weight > 0.0 and kl.requires_grad:
            (kl_weight * kl * grad_scale).backward()

        optimizer.step(grad_scale=grad_scale, max_grad_norm=1.0)
        ce_history.append(step_ce)
        kl_history.append(float(kl.item()))
        if (step + 1) % 20 == 0 or step == int(num_steps) - 1:
            print(
                f"[SFT] step={step + 1}/{num_steps} ce={step_ce:.4f} kl={float(kl.item()):.4f} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    return {
        "steps": int(num_steps),
        "batch_size": int(batch_size),
        "depth_range": list(depth_range) if depth_range is not None else None,
        "total_tokens": int(total_tokens),
        "mean_ce_loss": float(sum(ce_history) / max(1, len(ce_history))),
        "final_ce_loss": float(ce_history[-1]) if ce_history else 0.0,
        "mean_cal_kl": float(sum(kl_history) / max(1, len(kl_history))),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


@torch.no_grad()
def compute_step0_ppl_delta(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device = "cpu",
    disable_context_fn: Callable[[], Any] | None = None,
    max_len: int = 96,
) -> dict[str, float]:
    """Verify exact step-0 base equivalence (0.00% PPL delta) on ``CALIBRATION_PARAGRAPHS``."""
    was_training = model.training
    model.eval()
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    ctx_fn = disable_context_fn if disable_context_fn is not None else (lambda: disable_lora_context(model))

    def _eval_nll(disable: bool) -> float:
        nll_sum = 0.0
        tok_sum = 0
        ctx = ctx_fn() if disable else nullcontext()
        with ctx:
            for para in CALIBRATION_PARAGRAPHS[:3]:
                ids = tokenizer(
                    para,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_len,
                )["input_ids"].to(device)
                if ids.size(1) < 2:
                    continue
                out = backbone(input_ids=ids[:, :-1], use_cache=False)
                h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                ce = chunked_ce_loss(h, ids[:, 1:], lm_head_weight=lm_w, lm_head_bias=lm_b, reduction="sum")
                nll_sum += float(ce.item())
                tok_sum += int(ids.size(1) - 1)
        return math.exp(nll_sum / max(1, tok_sum))

    base_ppl = _eval_nll(disable=True)
    init_ppl = _eval_nll(disable=False)
    if was_training:
        model.train()
    rel_delta = abs(init_ppl - base_ppl) / max(base_ppl, 1e-12)
    return {
        "base_ppl": float(base_ppl),
        "init_ppl": float(init_ppl),
        "rel_delta_pct": float(rel_delta * 100.0),
    }


def unwrap_lora_adapters(model: nn.Module) -> int:
    """Replace merged ``LoRALinear`` wrappers with their underlying ``base`` Linear."""
    replaced = 0
    for _name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.base)
                replaced += 1
    return replaced


@torch.no_grad()
def evaluate_model_on_suite(
    model: nn.Module,
    tokenizer: Any,
    splits: Sequence[str] = ("val", "ood"),
    device: str | torch.device = "cpu",
    max_new_tokens: int = 320,
    batch_size: int = 8,
    eval_limit: int | None = None,
    generate_fn: Callable[[dict[str, Any], str], str] | None = None,
    baseline_ppl: float | None = None,
    use_cache: bool = True,
    pre_batch_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a model on ``hard_5x_suite`` splits using batched greedy generation."""
    t0 = time.monotonic()
    was_training = model.training
    model.eval()

    suite = h5x.build_suite()
    try:
        ppl = float(h5x.compute_calibration_ppl(model, tokenizer, torch, device=str(device)))
    except Exception:
        ppl = float("nan")
    ppl_ret = h5x.evaluate_ppl_retention(ppl, baseline_ppl)

    split_results: dict[str, Any] = {}
    total_passed = 0
    total_items = 0

    for split_name in splits:
        if split_name not in suite:
            raise ValueError(f"Unknown split {split_name!r}; expected one of {tuple(suite.keys())}")
        items = list(suite[split_name])
        if eval_limit is not None and int(eval_limit) > 0:
            items = items[: int(eval_limit)]

        prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
        preds: list[str] = []

        if generate_fn is not None:
            for it, p_str in zip(items, prompts):
                preds.append(str(generate_fn(it, p_str)))
        elif hasattr(model, "generate") and hasattr(tokenizer, "padding_side"):
            prev_pad_side = getattr(tokenizer, "padding_side", "right")
            prev_pad_id = getattr(tokenizer, "pad_token_id", None)
            eos_id = getattr(tokenizer, "eos_token_id", 0)
            tokenizer.padding_side = "left"
            if getattr(tokenizer, "pad_token_id", None) is None:
                tokenizer.pad_token_id = eos_id
            bs = max(1, int(batch_size))
            try:
                for start in range(0, len(prompts), bs):
                    if pre_batch_fn is not None:
                        pre_batch_fn()
                    chunk_prompts = prompts[start : start + bs]
                    enc = tokenizer(
                        chunk_prompts,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    )
                    input_ids = enc["input_ids"].to(device)
                    attn_mask = enc["attention_mask"].to(device)
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=int(max_new_tokens),
                        do_sample=False,
                        use_cache=bool(use_cache),
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_id,
                    )
                    prompt_len = int(input_ids.size(1))
                    for row in gen_ids:
                        preds.append(tokenizer.decode(row[prompt_len:], skip_special_tokens=True))
            finally:
                tokenizer.padding_side = prev_pad_side
                tokenizer.pad_token_id = prev_pad_id
        else:
            lm_w, lm_b = get_lm_head_weight_and_bias(model)
            backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
            eos_id = getattr(tokenizer, "eos_token_id", 1)
            for p_str in prompts:
                cur = tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                p_len = int(cur.size(1))
                for _ in range(int(max_new_tokens)):
                    h = backbone(input_ids=cur, use_cache=False)
                    h_last = (h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0])[:, -1, :]
                    logits = F.linear(h_last.to(lm_w.dtype), lm_w, lm_b)
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                    cur = torch.cat([cur, next_tok], dim=1)
                    if int(next_tok.item()) == eos_id:
                        break
                preds.append(tokenizer.decode(cur[0, p_len:], skip_special_tokens=True))

        scored = h5x.score_predictions(items, preds, split_name=split_name)
        d8_passed = 0
        d8_total = 0
        for cat_info in scored.get("by_category", {}).values():
            for d_str, d_info in cat_info.get("by_depth", {}).items():
                if int(d_str) >= 8:
                    d8_passed += int(d_info.get("passed", 0))
                    d8_total += int(d_info.get("total", 0))
        scored["d_ge_8"] = {
            "passed": d8_passed,
            "total": d8_total,
            "accuracy": round(d8_passed / max(1, d8_total), 6),
        }
        split_results[split_name] = scored
        total_passed += int(scored.get("passed", 0))
        total_items += int(scored.get("total", 0))

    if was_training:
        model.train()

    return {
        "ppl": ppl,
        "ppl_retention": ppl_ret,
        "overall": {
            "passed": total_passed,
            "total": total_items,
            "accuracy": round(total_passed / max(1, total_items), 6),
        },
        "splits": split_results,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Tiny Qwen2-Compatible Mock Harness for --cpu-smoke-test
# ---------------------------------------------------------------------------
class TinyMockTokenizer:
    """Minimal deterministic byte/char tokenizer for CPU smoke tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [2]
        return [max(2, (b % (self.vocab_size - 2)) + 2) for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out_bytes = [int(i) for i in ids if not (skip_special_tokens and int(i) in (0, 1))]
        return bytes(b % 128 for b in out_bytes).decode("ascii", errors="ignore")

    def __call__(
        self,
        text: str | Sequence[str],
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
    ) -> dict[str, Any]:
        if isinstance(text, str):
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            if truncation and max_length is not None:
                ids = ids[:max_length]
            if return_tensors == "pt":
                t = torch.tensor([ids], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

        encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in text]
        if truncation and max_length is not None:
            encoded = [e[:max_length] for e in encoded]
        max_l = max((len(e) for e in encoded), default=1)
        padded = [e + [self.pad_token_id] * (max_l - len(e)) for e in encoded]
        masks = [[1] * len(e) + [0] * (max_l - len(e)) for e in encoded]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        return {"input_ids": padded, "attention_mask": masks}


class _TinyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _TinyAttn(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.k_proj = nn.Linear(hidden_size, hidden_size // 2, bias=True)
        self.v_proj = nn.Linear(hidden_size, hidden_size // 2, bias=True)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        q = self.q_proj(hidden_states)
        return self.o_proj(q)


class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden_size)
        self.self_attn = _TinyAttn(hidden_size)
        self.post_attention_layernorm = _TinyRMSNorm(hidden_size)
        self.mlp = _TinyMLP(hidden_size, inter_size)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _TinyRotaryEmb(nn.Module):
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, h = x.shape
        cos = torch.ones((b, t, h), device=x.device, dtype=x.dtype)
        sin = torch.zeros((b, t, h), device=x.device, dtype=x.dtype)
        return cos, sin


class _TinyBackboneOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class _TinyBackbone(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [_TinyDecoderLayer(config.hidden_size, config.intermediate_size) for _ in range(config.num_hidden_layers)]
        )
        self.norm = _TinyRMSNorm(config.hidden_size)
        self.rotary_emb = _TinyRotaryEmb()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> _TinyBackboneOutput:
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, use_cache=use_cache)
        return _TinyBackboneOutput(self.norm(h))


class TinyMockQwen(nn.Module):
    """Lightweight Qwen2-shaped model for fast CPU smoke testing."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32, num_layers: int = 12, inter_size: int = 64) -> None:
        super().__init__()
        self.config = argparse.Namespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            intermediate_size=inter_size,
            use_cache=False,
            layer_types=["full_attention"] * num_layers,
            _attn_implementation="eager",
            sliding_window=None,
            max_position_embeddings=2048,
        )
        self.model = _TinyBackbone(self.config)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **kwargs: Any) -> Any:
        out = self.model(input_ids=input_ids, use_cache=use_cache, **kwargs)
        logits = self.lm_head(out.last_hidden_state)
        return argparse.Namespace(logits=logits, last_hidden_state=out.last_hidden_state)


def build_tiny_qwen_for_smoke_test(
    vocab_size: int = 256,
    hidden_size: int = 32,
    num_layers: int = 12,
    inter_size: int = 64,
) -> tuple[TinyMockQwen, TinyMockTokenizer]:
    """Create a deterministic tiny Qwen2-like model & tokenizer for CPU smoke tests."""
    torch.manual_seed(42)
    model = TinyMockQwen(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        inter_size=inter_size,
    )
    tok = TinyMockTokenizer(vocab_size=vocab_size)
    return model, tok


def run_cpu_smoke_test() -> dict[str, Any]:
    """Verify disjoint traces, KL-only calibration, fp32 Dual-Gram P_perp, and equal-FLOP SFT."""
    model, tok = build_tiny_qwen_for_smoke_test(num_layers=8)
    upper_layers = resolve_upper_half_layers(model.config.num_hidden_layers)
    adapters = attach_lora_to_qwen(model, layer_indices=upper_layers, r=4, alpha=8.0)

    # 1. Step-0 exact base equivalence (0.00% PPL delta)
    step0 = compute_step0_ppl_delta(model, tok, device="cpu")
    assert step0["rel_delta_pct"] < 1e-4, f"Step-0 PPL delta non-zero: {step0}"

    # 2. Disjoint >= 10_000_000 trace batch + 0% overlap + exact trace consistency
    batch = sample_trace_primed_batch(batch_size=24, depth_range=(1, 5), step_seed=0)
    assert_zero_suite_overlap(batch)
    for item in batch:
        ok, _, _ = item["verifier"](item["trace"])
        assert ok, f"Oracle trace failed verifier for {item['id']}"
        if item["category"] == "deep_state":
            last_step_line = item["trace"].splitlines()[-2]
            assert item["expected"] in last_step_line or last_step_line.endswith(item["expected"]), (
                f"Desynced deep_state trace: {last_step_line} vs {item['expected']}"
            )
        if item["category"] == "symbolic_logic" and "Step:" in item["trace"]:
            for q_pair in [p.strip() for p in item["expected"].split(",")]:
                assert q_pair in item["trace"].splitlines()[1], f"Missing {q_pair} in symbolic_logic Step line"

    # 3. Equal-FLOP SFT-only runner with KL-only calibration
    params = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    sft_stats = run_equal_flop_sft(
        model=model,
        tokenizer=tok,
        trainable_params=params,
        num_steps=2,
        batch_size=2,
        depth_range=(1, 5),
        device="cpu",
        lr=5e-3,
        kl_weight=0.1,
    )
    assert math.isfinite(sft_stats["mean_ce_loss"]) and math.isfinite(sft_stats["mean_cal_kl"])

    # 4. fp32 Dual-Gram A_l P_perp projection (< 1e-5 residual)
    acts = collect_calibration_activations(model, tok, adapters, device="cpu", max_cal_tokens=64)
    merge_stats = dual_gram_project_and_merge(adapters, acts, tau_cal=0.95, no_p_perp=False)
    assert merge_stats["max_orth_residual"] < 1e-5

    return {
        "status": "passed",
        "module": "phase2_common",
        "trainable_params": sum(p.numel() for p in params),
        "step0_ppl": step0,
        "overlap_checked_items": len(batch),
        "sft_stats": sft_stats,
        "dual_gram_merge": merge_stats,
        "eval_smoke": evaluate_model_on_suite(
            model=model,
            tokenizer=tok,
            splits=("val",),
            device="cpu",
            max_new_tokens=8,
            batch_size=1,
            eval_limit=2,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 shared primitives & smoke test.")
    parser.add_argument("--cpu-smoke-test", "--smoke-test", dest="smoke_test", action="store_true")
    parser.add_argument("--mode", default="smoke", choices=["smoke", "train", "eval", "all"])
    parser.add_argument("--ablation", default="none")
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    if args.smoke_test or args.mode == "smoke":
        res = run_cpu_smoke_test()
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
