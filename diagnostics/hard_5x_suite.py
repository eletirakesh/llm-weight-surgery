"""Hard, contamination-proof procedural benchmark suite for 5-10x scaling-law evaluation.

Calibrated so base Qwen2.5-0.5B-Instruct scores ~2%-10% overall while measuring
reasoning depth horizons up to depth 20 across four procedural families:
  1. deep_state         (depths: 2, 3, 5, 8, 12, 16, 20)
  2. symbolic_logic     (depths: 2, 3, 5, 8, 12, 15)
  3. arc_rule_induction (depths: 1, 2, 3, 4, 5, 6)
  4. algo_trace         (depths: 2, 4, 8, 12, 16, 20)

Strict contamination & leakage guarantees:
  - Disjoint seed partitions for ``dev``, ``val``, and ``ood``.
  - ``proxy`` is a deterministic 1-per-(family, depth) subset of ``dev``.
  - ``ood`` uses unseen variable/symbol vocabularies, moduli/grid sizes, and
    a higher-depth weighted distribution.
  - ``val`` and ``ood`` NEVER emit per-item traces (aggregate + depth curves only).
  - Read-only import of ``CALIBRATION_PARAGRAPHS``, ``SYSTEM_PROMPT``, and
    ``format_prompt`` from ``benchmark.py`` (never modifying ``benchmark.py``).
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import CALIBRATION_PARAGRAPHS, SYSTEM_PROMPT, format_prompt
from config import DEFAULT_EVAL_DEVICE, configure_cpu_env, get_ram_stats

# ---------------------------------------------------------------------------
# Constants & Depth Grids
# ---------------------------------------------------------------------------
CATEGORIES: tuple[str, ...] = (
    "deep_state",
    "symbolic_logic",
    "arc_rule_induction",
    "algo_trace",
)

DEPTH_GRIDS: dict[str, tuple[int, ...]] = {
    "deep_state": (2, 3, 5, 8, 12, 16, 20),
    "symbolic_logic": (2, 3, 5, 8, 12, 15),
    "arc_rule_induction": (1, 2, 3, 4, 5, 6),
    "algo_trace": (2, 4, 8, 12, 16, 20),
}

OOD_DEPTH_WEIGHTS: dict[str, dict[int, int]] = {
    "deep_state": {2: 1, 3: 2, 5: 3, 8: 3, 12: 3, 16: 4, 20: 4},
    "symbolic_logic": {2: 1, 3: 2, 5: 3, 8: 3, 12: 4, 15: 4},
    "arc_rule_induction": {1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 4},
    "algo_trace": {2: 1, 4: 2, 8: 3, 12: 4, 16: 4, 20: 4},
}

DEV_VAL_COUNT_OVERRIDES: dict[tuple[str, int], int] = {
    ("deep_state", 20): 2,
    ("symbolic_logic", 15): 2,
    ("algo_trace", 20): 2,
}

SPLIT_SALTS: dict[str, int] = {
    "dev": 100_003,
    "val": 200_003,
    "ood": 300_007,
}

PPL_MAX_RATIO: float = 1.05
DEFAULT_BASE_SEED: int = 20260510
DEFAULT_MAX_NEW_TOKENS: int = 320
DEFAULT_VRAM_LIMIT_GB: float = 3.6
DEFAULT_RAM_LIMIT_GB: float = 8.0
DEFAULT_BURST_MINUTES: float = 25.0
DEFAULT_MAX_TEMP_C: float = 80.0
DEFAULT_RESUME_TEMP_C: float = 70.0


# ---------------------------------------------------------------------------
# GPU Guard Integration (with clean fallback)
# ---------------------------------------------------------------------------
def _load_gpu_guard() -> dict[str, Any]:
    """Import ``diagnostics.gpu_guard`` when available, or supply safe fallbacks."""
    try:
        from diagnostics import gpu_guard as gg  # type: ignore

        return {
            "SingleGPULock": gg.SingleGPULock,
            "ThermalWatchdog": gg.ThermalWatchdog,
            "configure_cuda_memory": gg.configure_cuda_memory,
            "assert_vram_under": gg.assert_vram_under,
            "assert_ram_under": gg.assert_ram_under,
            "BurstTimer": gg.BurstTimer,
            "native": True,
        }
    except Exception:
        pass

    class _FallbackLock:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.lock_path = Path(__file__).resolve().parent / ".gpu.lock"
            self._owned = False

        def __enter__(self) -> "_FallbackLock":
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + 120.0
            while True:
                try:
                    fd = os.open(
                        str(self.lock_path),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        0o644,
                    )
                    os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
                    os.close(fd)
                    self._owned = True
                    return self
                except FileExistsError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for {self.lock_path}")
                    time.sleep(0.25)

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            if self._owned:
                try:
                    self.lock_path.unlink()
                except OSError:
                    pass
                self._owned = False

    class _FallbackThermal:
        def __init__(
            self,
            max_temp_c: float = DEFAULT_MAX_TEMP_C,
            resume_temp_c: float = DEFAULT_RESUME_TEMP_C,
            poll_s: float = 5.0,
            **kwargs: Any,
        ) -> None:
            self.max_temp_c = float(max_temp_c)
            self.resume_temp_c = float(resume_temp_c)
            self.poll_s = float(poll_s)
            self.cooldown_events = 0
            self.total_cooldown_s = 0.0

        @staticmethod
        def _read_temp() -> float | None:
            import subprocess

            try:
                proc = subprocess.run(
                    ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode != 0:
                    return None
                line = proc.stdout.strip().splitlines()[0].strip()
                return float(line)
            except Exception:
                return None

        def check_and_cool(self) -> dict[str, Any]:
            temp = self._read_temp()
            if temp is None or temp < self.max_temp_c:
                return {"temp_c": temp, "cooled": False, "wait_s": 0.0}
            t0 = time.monotonic()
            while temp is not None and temp > self.resume_temp_c:
                if time.monotonic() - t0 >= 600.0:
                    raise TimeoutError("GPU thermal cooldown timed out.")
                time.sleep(self.poll_s)
                temp = self._read_temp()
            wait_s = time.monotonic() - t0
            self.cooldown_events += 1
            self.total_cooldown_s += wait_s
            return {"temp_c": temp, "cooled": True, "wait_s": wait_s}

    def _fallback_configure_cuda_memory(**kwargs: Any) -> dict[str, Any]:
        existing = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
        if not existing:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        elif "expandable_segments" not in existing:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{existing},expandable_segments:True"
        return {"PYTORCH_CUDA_ALLOC_CONF": os.environ["PYTORCH_CUDA_ALLOC_CONF"]}

    def _fallback_assert_vram_under(limit_gb: float = DEFAULT_VRAM_LIMIT_GB, **kwargs: Any) -> dict[str, float]:
        gib = 1024 ** 3
        stats = {"limit_gb": float(limit_gb), "allocated_gb": 0.0, "reserved_gb": 0.0, "peak_allocated_gb": 0.0}
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                stats["allocated_gb"] = torch.cuda.memory_allocated(0) / gib
                stats["reserved_gb"] = torch.cuda.memory_reserved(0) / gib
                stats["peak_allocated_gb"] = torch.cuda.max_memory_allocated(0) / gib
        observed = max(stats["allocated_gb"], stats["peak_allocated_gb"], stats["reserved_gb"])
        if observed > limit_gb:
            raise MemoryError(f"VRAM {observed:.4f} GiB > limit {limit_gb:.4f} GiB")
        return stats

    def _fallback_assert_ram_under(limit_gb: float = DEFAULT_RAM_LIMIT_GB) -> dict[str, float]:
        ram = get_ram_stats()
        rss_gb = ram["rss_mb"] / 1024.0
        if rss_gb > limit_gb:
            raise MemoryError(f"Host RAM {rss_gb:.4f} GiB > limit {limit_gb:.4f} GiB")
        return {"limit_gb": float(limit_gb), "rss_gb": rss_gb, "peak_rss_gb": ram["peak_rss_mb"] / 1024.0}

    class _FallbackBurstTimer:
        def __init__(self, max_minutes: float = DEFAULT_BURST_MINUTES) -> None:
            self.max_seconds = float(max_minutes) * 60.0
            self._start = time.monotonic()

        def elapsed_s(self) -> float:
            return time.monotonic() - self._start

        def remaining_s(self) -> float:
            return max(0.0, self.max_seconds - self.elapsed_s())

        def check(self) -> float:
            rem = self.remaining_s()
            if rem <= 0.0:
                raise TimeoutError("BurstTimer limit exceeded.")
            return rem

    return {
        "SingleGPULock": _FallbackLock,
        "ThermalWatchdog": _FallbackThermal,
        "configure_cuda_memory": _fallback_configure_cuda_memory,
        "assert_vram_under": _fallback_assert_vram_under,
        "assert_ram_under": _fallback_assert_ram_under,
        "BurstTimer": _FallbackBurstTimer,
        "native": False,
    }


# ---------------------------------------------------------------------------
# Answer Extraction & Programmatic Verifiers
# ---------------------------------------------------------------------------
def extract_after_marker(response: str) -> tuple[str, str]:
    """Extract final answer clause using ``####`` first, then structured fallbacks."""
    text = response.strip()
    if not text:
        return "", "empty response"

    hash_matches = list(re.finditer(r"####\s*([^\n]+)", text))
    if hash_matches:
        return hash_matches[-1].group(1).strip(), "marker:####"

    ans_matches = list(
        re.finditer(r"(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
    )
    if ans_matches:
        return ans_matches[-1].group(1).strip(), "marker:answer"

    boxed_matches = list(re.finditer(r"\\boxed\{([^{}]+)\}", text))
    if boxed_matches:
        return boxed_matches[-1].group(1).strip(), "marker:boxed"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        return lines[-1], "fallback:last_line"
    return "", "no extractable line"


def _clean_clause(s: str, *, strip_period: bool = True) -> str:
    s = s.strip().strip("`").strip()
    s = re.sub(r"^\*+|\*+$", "", s).strip()
    if strip_period and s.endswith(".") and not re.fullmatch(r"-?\d+\.\d*", s):
        s = s[:-1].strip()
    return s


def _verify_kv_ints(expected_map: dict[str, int]) -> Callable[[str], tuple[bool, str, str]]:
    exp_lower = {k.lower(): int(v) for k, v in expected_map.items()}

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_clause(raw_ext)
        pairs = re.findall(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*([+-]?\d+)", cand)
        if not pairs:
            return False, cand, f"{src}; no key=int pairs in {cand!r}"
        got = {k.lower(): int(v) for k, v in pairs}
        ok = got == exp_lower
        return ok, cand, f"{src}; expected={exp_lower}, got={got}"

    return _fn


def _verify_kv_tokens(
    expected_map: dict[str, str],
    *,
    bool_alias: bool = False,
) -> Callable[[str], tuple[bool, str, str]]:
    def _norm(val: str) -> str:
        v = val.strip().upper()
        if v.startswith("+") and v[1:].isdigit():
            v = v[1:]
        if bool_alias:
            if v in {"T", "TRUE", "1"}:
                return "T"
            if v in {"F", "FALSE", "0"}:
                return "F"
        return v

    exp_norm = {k.lower(): _norm(v) for k, v in expected_map.items()}

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_clause(raw_ext)
        pairs = re.findall(r"([A-Za-z0-9_]+)\s*=\s*([+-]?[A-Za-z0-9_-]+)", cand)
        if not pairs:
            return False, cand, f"{src}; no key=val pairs in {cand!r}"
        got = {k.lower(): _norm(v) for k, v in pairs}
        ok = got == exp_norm
        return ok, cand, f"{src}; expected={exp_norm}, got={got}"

    return _fn


def _verify_mixed_kv_and_list(
    expected_scalars: dict[str, str | int],
    list_key: str,
    expected_list: list[int],
) -> Callable[[str], tuple[bool, str, str]]:
    exp_s = {k.lower(): str(v).strip().upper() for k, v in expected_scalars.items()}
    lk = list_key.lower()

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_clause(raw_ext)
        list_pat = re.search(
            rf"{re.escape(list_key)}\s*=\s*\[([^\[\]]*)\]", cand, re.IGNORECASE
        )
        if not list_pat:
            return False, cand, f"{src}; missing {list_key}=[...]"
        got_list = [int(x) for x in re.findall(r"-?\d+", list_pat.group(1))]
        stripped = cand[: list_pat.start()] + cand[list_pat.end() :]
        pairs = re.findall(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*([+-]?[A-Za-z0-9_-]+)", stripped)
        got_s = {k.lower(): (v[1:] if v.startswith("+") and v[1:].isdigit() else v).strip().upper() for k, v in pairs if k.lower() != lk}
        ok = got_s == exp_s and got_list == expected_list
        return ok, cand, f"{src}; expected=({exp_s}, {expected_list}), got=({got_s}, {got_list})"

    return _fn


def _verify_int_list(expected_list: list[int]) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_clause(raw_ext)
        matches = re.findall(r"\[([^\[\]]*)\]", cand)
        target = matches[-1] if matches else cand
        nums = re.findall(r"-?\d+", target)
        got = [int(x) for x in nums]
        ok = got == expected_list
        return ok, cand, f"{src}; expected={expected_list}, got={got}"

    return _fn


def _verify_grid(expected_grid: list[list[str]]) -> Callable[[str], tuple[bool, str, str]]:
    exp_norm = [[str(c).upper() for c in row] for row in expected_grid]

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_clause(raw_ext, strip_period=False)
        rows_raw = [r.strip() for r in cand.split("|") if r.strip()]
        if len(rows_raw) != len(exp_norm):
            return False, cand, f"{src}; expected {len(exp_norm)} rows, got {len(rows_raw)}"
        got: list[list[str]] = []
        for idx_r, row_s in enumerate(rows_raw):
            toks = re.findall(r"[A-Za-z0-9.]+", row_s)
            if idx_r == len(rows_raw) - 1 and len(toks) == len(exp_norm[idx_r]) + 1 and toks[-1] == ".":
                toks = toks[:-1]
            got.append([t.upper() for t in toks])
        ok = got == exp_norm
        return ok, cand, f"{src}; expected={exp_norm}, got={got}"

    return _fn


# ---------------------------------------------------------------------------
# Family 1: deep_state (depths: 3, 5, 8, 12, 16, 20)
# ---------------------------------------------------------------------------
def _gen_deep_state_registers(
    rng: random.Random, depth: int, split: str
) -> dict[str, Any]:
    if depth <= 2:
        regs: tuple[str, ...] = ("kx", "qm") if split == "ood" else ("a", "b")
        op_plan = ["add_c", "swap"] if rng.randint(0, 1) == 0 else ["add_c", "add_reg"]
        pool = ["add_c", "add_reg", "sub_reg", "swap"]
        ex_fmt = "kx=3, qm=-1" if split == "ood" else "a=3, b=-1"
    else:
        regs = ("kx", "qm", "vz") if split == "ood" else ("a", "b", "c")
        op_plan = ["cond_cmp", "swap"]
        pool = ["add_c", "add_reg", "sub_reg", "swap", "cond_cmp", "cond_parity"]
        ex_fmt = "kx=3, qm=-1, vz=5" if split == "ood" else "a=3, b=-1, c=5"

    state = {r: rng.randint(-6, 12) for r in regs}
    steps_txt: list[str] = []
    init_desc = ", ".join(f"{r}={state[r]}" for r in regs)

    while len(op_plan) < depth:
        op_plan.append(rng.choice(pool))
    rng.shuffle(op_plan)

    last_swap: tuple[str, str] | None = None
    for step_idx, kind in enumerate(op_plan, start=1):
        committed = False
        for _ in range(40):
            cand_state = dict(state)
            if kind == "swap":
                r1, r2 = rng.sample(regs, 2)
                pair = (min(r1, r2), max(r1, r2))
                if pair == last_swap:
                    kind = "add_c"
                else:
                    cand_state[r1], cand_state[r2] = cand_state[r2], cand_state[r1]
                    line = f"{step_idx}. SWAP {r1} and {r2}"
                    last_swap_next = pair
                    committed = True
            if not committed and kind == "add_c":
                r1 = rng.choice(regs)
                c = rng.choice([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6])
                cand_state[r1] += c
                sign_s = f"+ {c}" if c > 0 else f"- {-c}"
                line = f"{step_idx}. {r1} = {r1} {sign_s}"
                last_swap_next = None
                committed = True
            elif not committed and kind == "add_reg":
                r1, r2 = rng.sample(regs, 2)
                cand_state[r1] += cand_state[r2]
                line = f"{step_idx}. {r1} = {r1} + {r2}"
                last_swap_next = None
                committed = True
            elif not committed and kind == "sub_reg":
                r1, r2 = rng.sample(regs, 2)
                cand_state[r1] -= cand_state[r2]
                line = f"{step_idx}. {r1} = {r1} - {r2}"
                last_swap_next = None
                committed = True
            elif not committed and kind == "cond_cmp":
                r1, r2, r3 = rng.sample(regs, 3)
                c1 = rng.randint(1, 5)
                c2 = rng.randint(1, 5)
                if cand_state[r1] > cand_state[r2]:
                    cand_state[r3] += c1
                else:
                    cand_state[r3] -= c2
                line = f"{step_idx}. IF {r1} > {r2}: {r3} = {r3} + {c1} ELSE: {r3} = {r3} - {c2}"
                last_swap_next = None
                committed = True
            elif not committed and kind == "cond_parity":
                r1, r2 = rng.sample(regs, 2)
                c1 = rng.randint(2, 6)
                c2 = rng.randint(1, 5)
                if cand_state[r1] % 2 == 0:
                    cand_state[r1] += c1
                else:
                    cand_state[r2] -= c2
                line = f"{step_idx}. IF {r1} % 2 == 0: {r1} = {r1} + {c1} ELSE: {r2} = {r2} - {c2}"
                last_swap_next = None
                committed = True

            if committed and all(-150 <= v <= 150 for v in cand_state.values()):
                state = cand_state
                last_swap = last_swap_next
                steps_txt.append(line)
                break
            committed = False
            kind = "add_c"
        if not committed:
            # Safe fallback guaranteed within [-150, 150]
            r1 = regs[step_idx % len(regs)]
            delta = -2 if state[r1] > 0 else 2
            state[r1] += delta
            sign_s = f"+ {delta}" if delta > 0 else f"- {-delta}"
            steps_txt.append(f"{step_idx}. {r1} = {r1} {sign_s}")

    expected_str = ", ".join(f"{r}={state[r]}" for r in regs)
    prompt = (
        f"Execute these {depth} register instructions sequentially (all arithmetic is exact integer arithmetic).\n"
        f"Initial state: {init_desc}\n"
        + "\n".join(steps_txt)
        + f"\nEnd with `####` followed by the final register values (format example: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "registers",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_kv_ints(state),
    }


def _gen_deep_state_stack(
    rng: random.Random, depth: int, split: str
) -> dict[str, Any]:
    if split == "ood":
        weights = {"P": 3, "Q": 4, "W": 6, "X": 8, "Z": 9}
    else:
        weights = {"A": 2, "B": 3, "C": 5, "D": 7, "E": 11}
    vocab = list(weights.keys())
    init_stack = [rng.choice(vocab), rng.choice(vocab)]
    init_acc = rng.randint(1, 9)
    stack = list(init_stack)
    acc = init_acc
    weight_str = ", ".join(f"{k}={v}" for k, v in weights.items())

    ops = ("PUSH", "POP_ADD") if depth <= 2 else ("PUSH", "POP_ADD", "ROT2", "COND_POP", "PEEK_MUL")
    steps_txt: list[str] = []
    for step_idx in range(1, depth + 1):
        op = rng.choice(ops)
        if step_idx == depth and (len(stack) == 0 or (len(stack) == 1 and op in {"POP_ADD", "COND_POP"})):
            op = "PUSH"

        if op == "PUSH":
            sym = rng.choice(vocab)
            stack.append(sym)
            acc += weights[sym]
            steps_txt.append(f"{step_idx}. PUSH {sym}")
        elif op == "POP_ADD":
            if stack:
                acc += weights[stack.pop()]
            else:
                acc -= 1
            steps_txt.append(f"{step_idx}. POP_ADD")
        elif op == "ROT2":
            if len(stack) >= 2:
                stack[-1], stack[-2] = stack[-2], stack[-1]
            acc += 1
            steps_txt.append(f"{step_idx}. ROT2")
        elif op == "COND_POP":
            sym = rng.choice(vocab)
            if acc % 2 == 0 and stack:
                stack.pop()
            else:
                stack.append(sym)
                acc += 2
            steps_txt.append(f"{step_idx}. COND_POP {sym}")
        else:
            if stack:
                acc += len(stack) * weights[stack[-1]]
            steps_txt.append(f"{step_idx}. PEEK_MUL")

    assert len(stack) >= 1, "Stack must be non-empty at completion"
    top_sym = stack[-1]
    expected_map = {"top": top_sym, "len": str(len(stack)), "acc": str(acc)}
    expected_str = f"top={top_sym}, len={len(stack)}, acc={acc}"
    ex_fmt = "top=W, len=3, acc=12" if split == "ood" else "top=B, len=3, acc=12"
    prompt = (
        f"Trace a stack (left=bottom, right=top) and accumulator acc over {depth} operations.\n"
        f"Weights: {weight_str}\n"
        "Op rules:\n"
        "- PUSH X: push X onto top, acc += weight(X)\n"
        "- POP_ADD: if stack non-empty, pop top T and acc += weight(T); else acc -= 1\n"
        "- ROT2: if len(stack) >= 2, swap top two elements; always acc += 1\n"
        "- COND_POP X: if acc is even and stack non-empty, pop top; else push X and acc += 2\n"
        "- PEEK_MUL: if stack non-empty, acc += len(stack) * weight(top)\n"
        f"Initial: stack=[{', '.join(init_stack)}], acc={init_acc}\n"
        + "\n".join(steps_txt)
        + f"\nEnd with `####` followed by top, len, and acc (format example: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "stack_ops",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_kv_tokens(expected_map),
    }


def _gen_deep_state_fsm(
    rng: random.Random, depth: int, split: str
) -> dict[str, Any]:
    if split == "ood":
        states = ("N0", "N1", "N2") if depth <= 2 else ("N0", "N1", "N2", "N3")
        tokens = ("u", "v") if depth <= 2 else ("u", "v", "w")
        watch_state = states[-1]
        ex_fmt = "state=N1, visits=1, score=4"
    else:
        states = ("S0", "S1", "S2") if depth <= 2 else ("S0", "S1", "S2", "S3")
        tokens = ("x", "y") if depth <= 2 else ("x", "y", "z")
        watch_state = states[-1]
        ex_fmt = "state=S1, visits=1, score=4"

    # Build a cyclic base + random cross-edges so all 4 states are reachable.
    deltas = (-3, -2, -1, 1, 2, 3)
    table: dict[tuple[str, str], tuple[str, int]] = {}
    for i, st in enumerate(states):
        # Guarantee each state can advance cyclically on token 0 or 1
        next_cyc = states[(i + 1) % len(states)]
        tok_order = list(tokens)
        rng.shuffle(tok_order)
        table[(st, tok_order[0])] = (next_cyc, rng.choice(deltas))
        for tok in tok_order[1:]:
            nxt = rng.choice(states)
            table[(st, tok)] = (nxt, rng.choice(deltas))

    init_state = states[0]
    init_score = rng.randint(0, 5)
    seq = [rng.choice(tokens) for _ in range(depth)]

    cur_state = init_state
    score = init_score
    visits = 0
    for tok in seq:
        nxt, delta = table[(cur_state, tok)]
        cur_state = nxt
        score += delta
        if cur_state == watch_state:
            visits += 1

    table_lines = [
        f"  {st}: " + ", ".join(f"{tok}->{table[(st, tok)][0]}({table[(st, tok)][1]:+d})" for tok in tokens)
        for st in states
    ]
    expected_map = {"state": cur_state, "visits": str(visits), "score": str(score)}
    expected_str = f"state={cur_state}, visits={visits}, score={score}"
    prompt = (
        f"Trace a deterministic finite-state transducer over {depth} input tokens.\n"
        f"Transition table (input->next_state(score_delta)):\n"
        + "\n".join(table_lines)
        + f"\nInitial state: {init_state}, initial score: {init_score}.\n"
        f"Input sequence: {' '.join(seq)}\n"
        f"Let visits be the number of transitions whose next_state is {watch_state} (excluding initial state).\n"
        f"End with `####` followed by state, visits, and score (format example: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "fsm",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_kv_tokens(expected_map),
    }


def _generate_deep_state(rng: random.Random, depth: int, split: str, idx: int) -> dict[str, Any]:
    kind = idx % 3
    if kind == 0:
        return _gen_deep_state_registers(rng, depth, split)
    if kind == 1:
        return _gen_deep_state_stack(rng, depth, split)
    return _gen_deep_state_fsm(rng, depth, split)


# ---------------------------------------------------------------------------
# Family 2: symbolic_logic (depths: 3, 5, 8, 12, 15)
# ---------------------------------------------------------------------------
def _gen_symbolic_neg_chain(
    rng: random.Random, depth: int, split: str
) -> dict[str, Any]:
    """Depth-d layered Boolean DAG with shuffled iff rules and 7 query targets."""
    if split == "ood":
        prefix, q_prefix = "M", "K"
    else:
        prefix, q_prefix = "P", "Q"

    # Layer 0: 4 base facts
    values: dict[str, bool] = {}
    depths_map: dict[str, int] = {}
    fact_lines: list[str] = []
    layer_vars: list[list[str]] = []

    l0: list[str] = []
    for i in range(4):
        name = f"{prefix}{i}"
        val = bool(rng.randint(0, 1))
        values[name] = val
        depths_map[name] = 0
        l0.append(name)
        fact_lines.append(f"- {name} is {'TRUE' if val else 'FALSE'}.")
    layer_vars.append(l0)

    rule_lines: list[str] = []
    var_counter = 4

    def _eval_rule(a_name: str, b_name: str, op_kind: str) -> tuple[bool, str]:
        av, bv = values[a_name], values[b_name]
        if op_kind == "and_not":
            return (av and (not bv)), f"({a_name} AND NOT {b_name})"
        if op_kind == "or_not":
            return (av or (not bv)), f"({a_name} OR NOT {b_name})"
        if op_kind == "xor":
            return (av != bv), f"(exactly one of {a_name}, {b_name} is TRUE)"
        if op_kind == "nand":
            return (not (av and bv)), f"(NOT ({a_name} AND {b_name}))"
        return ((not av) and bv), f"(NOT {a_name} AND {b_name})"

    op_kinds = ("and_not", "or_not", "xor", "nand", "not_and")

    # Intermediate layers 1 .. depth - 1 (2 vars per layer)
    for lyr in range(1, depth):
        cur_layer: list[str] = []
        prev_layer = layer_vars[lyr - 1]
        earlier = [v for sub in layer_vars[:lyr] for v in sub]
        for j in range(2):
            vname = f"{prefix}{var_counter}"
            var_counter += 1
            a = prev_layer[j % len(prev_layer)]
            b_pool = [x for x in earlier if x != a]
            b = rng.choice(b_pool)
            op = rng.choice(op_kinds)
            val, expr = _eval_rule(a, b, op)
            values[vname] = val
            depths_map[vname] = 1 + max(depths_map[a], depths_map[b])
            rule_lines.append(f"- {vname} is TRUE iff {expr}.")
            cur_layer.append(vname)
        layer_vars.append(cur_layer)

    # Final layer at depth `depth`: single Q1 query at d=2; 7 queries for d>=3
    num_queries = 1 if depth <= 2 else 7
    queries: list[str] = []
    prev_layer = layer_vars[depth - 1]
    earlier = [v for sub in layer_vars for v in sub]
    for q_idx in range(1, num_queries + 1):
        qname = f"{q_prefix}{q_idx}"
        a = prev_layer[q_idx % len(prev_layer)]
        b_pool = [x for x in earlier if x != a]
        b = rng.choice(b_pool)
        op = rng.choice(op_kinds)
        val, expr = _eval_rule(a, b, op)
        values[qname] = val
        depths_map[qname] = 1 + max(depths_map[a], depths_map[b])
        rule_lines.append(f"- {qname} is TRUE iff {expr}.")
        queries.append(qname)

    assert all(depths_map[q] == depth for q in queries), "Query depth mismatch"

    # Shuffle rules so evaluation order cannot be read sequentially top-to-bottom.
    rng.shuffle(rule_lines)
    expected_map = {q: ("T" if values[q] else "F") for q in queries}
    expected_str = ", ".join(f"{q}={expected_map[q]}" for q in queries)
    ex_prefix = "Y" if split == "ood" else "X"
    ex_fmt = ", ".join(
        f"{ex_prefix}{i + 1}={'T' if i % 2 == 0 else 'F'}" for i in range(len(queries))
    )

    prompt = (
        f"Determine the exact truth values (T or F) of {', '.join(queries)} from the facts and biconditional (iff) rules.\n"
        "Base facts:\n"
        + "\n".join(fact_lines)
        + "\nRules (unordered):\n"
        + "\n".join(rule_lines)
        + f"\nEnd with `####` followed by `{queries[0]}=...` using T or F (example with dummy variables: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "neg_chain_eval",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_kv_tokens(expected_map, bool_alias=True),
    }


def _gen_symbolic_csp_order(
    rng: random.Random, depth: int, split: str
) -> dict[str, Any]:
    """Unique ordering CSP with multi-hop relational & conditional clues."""
    k = 4 if depth <= 2 else (5 if depth <= 5 else 6)
    if split == "ood":
        names = ["Kestrel", "Lynx", "Marten", "Newt", "Osprey", "Puma"][:k]
    else:
        names = ["Alice", "Ben", "Cara", "Dan", "Eva", "Finn"][:k]

    all_perms = list(itertools.permutations(range(k)))

    for _attempt in range(60):
        secret = list(range(k))
        rng.shuffle(secret)
        pos = {names[i]: secret[i] + 1 for i in range(k)}  # 1-indexed slots

        # Build rich candidate clue pool satisfied by `pos`
        candidates: list[tuple[str, Callable[[dict[str, int]], bool]]] = []
        for a, b in itertools.combinations(names, 2):
            if pos[a] < pos[b]:
                candidates.append(
                    (f"{a} is somewhere to the left of {b}.", lambda p, x=a, y=b: p[x] < p[y])
                )
            else:
                candidates.append(
                    (f"{b} is somewhere to the left of {a}.", lambda p, x=b, y=a: p[x] < p[y])
                )
            if pos[a] + 1 == pos[b]:
                candidates.append(
                    (f"{a} is immediately to the left of {b}.", lambda p, x=a, y=b: p[x] + 1 == p[y])
                )
            if pos[b] + 1 == pos[a]:
                candidates.append(
                    (f"{b} is immediately to the left of {a}.", lambda p, x=b, y=a: p[x] + 1 == p[y])
                )
            if abs(pos[a] - pos[b]) == 2:
                candidates.append(
                    (f"Exactly one slot separates {a} and {b}.", lambda p, x=a, y=b: abs(p[x] - p[y]) == 2)
                )

        for a in names:
            for s in range(1, k + 1):
                if pos[a] != s:
                    candidates.append(
                        (f"{a} is NOT in slot {s}.", lambda p, x=a, sl=s: p[x] != sl)
                    )
            if pos[a] % 2 == 1:
                candidates.append(
                    (f"{a} is in an odd-numbered slot.", lambda p, x=a: p[x] % 2 == 1)
                )
            else:
                candidates.append(
                    (f"{a} is in an even-numbered slot.", lambda p, x=a: p[x] % 2 == 0)
                )

        # Add conditional rules: If A is in an even slot then C < D else ...
        for _ in range(18):
            a, b, c = rng.sample(names, 3)
            cond_even = pos[a] % 2 == 0
            b_left_c = pos[b] < pos[c]
            b_slot = pos[b]
            if cond_even:
                if b_left_c:
                    txt = f"If {a} is in an even slot, then {b} is left of {c}; otherwise {b} is in slot {(b_slot % k) + 1}."
                    pred = lambda p, x=a, y=b, z=c, alt=(b_slot % k) + 1: (
                        (p[y] < p[z]) if (p[x] % 2 == 0) else (p[y] == alt)
                    )
                else:
                    txt = f"If {a} is in an even slot, then {c} is left of {b}; otherwise {b} is in slot {(b_slot % k) + 1}."
                    pred = lambda p, x=a, y=b, z=c, alt=(b_slot % k) + 1: (
                        (p[z] < p[y]) if (p[x] % 2 == 0) else (p[y] == alt)
                    )
            else:
                if b_left_c:
                    txt = f"If {a} is in an odd slot, then {b} is left of {c}; otherwise {b} is in slot {(b_slot % k) + 1}."
                    pred = lambda p, x=a, y=b, z=c, alt=(b_slot % k) + 1: (
                        (p[y] < p[z]) if (p[x] % 2 == 1) else (p[y] == alt)
                    )
                else:
                    txt = f"If {a} is in an odd slot, then {c} is left of {b}; otherwise {b} is in slot {(b_slot % k) + 1}."
                    pred = lambda p, x=a, y=b, z=c, alt=(b_slot % k) + 1: (
                        (p[z] < p[y]) if (p[x] % 2 == 1) else (p[y] == alt)
                    )
            candidates.append((txt, pred))

        rng.shuffle(candidates)
        # Select clues greedily so each added clue strictly reduces remaining solutions,
        # targeting near-depth clue count and exact uniqueness (=1).
        perm_dicts = [{names[i]: perm[i] + 1 for i in range(k)} for perm in all_perms]
        chosen: list[tuple[str, Callable[[dict[str, int]], bool]]] = []
        remaining = perm_dicts
        target_clues = min(depth, 10)
        for txt, pred in candidates:
            if len(remaining) == 1:
                break
            nxt = [p for p in remaining if pred(p)]
            # Prefer gradual narrowing for deeper chains
            if 1 <= len(nxt) < len(remaining):
                if len(chosen) < target_clues - 1 and len(nxt) == 1 and len(remaining) > 4:
                    continue
                chosen.append((txt, pred))
                remaining = nxt
        if len(remaining) != 1:
            continue

        # Prune redundant clues while maintaining uniqueness (=1)
        minimal = list(chosen)
        for idx_c in range(len(chosen) - 1, -1, -1):
            if idx_c >= len(minimal):
                continue
            trial = [c for j, c in enumerate(minimal) if j != idx_c]
            if not trial:
                continue
            sols = [p for p in perm_dicts if all(fn(p) for _, fn in trial)]
            if len(sols) == 1:
                minimal = trial
        if len(minimal) < min(depth, 5):
            if not (depth <= 2 and len(minimal) >= 2):
                continue

        slot_to_name = {str(v): name for name, v in pos.items()}
        ordered_slots = [str(s) for s in range(1, k + 1)]
        expected_str = ", ".join(f"{s}={slot_to_name[s]}" for s in ordered_slots)
        dummy_names = ["Zoe", "Max", "Leo", "Pia", "Sam", "Kai"][:k]
        ex_fmt = ", ".join(f"{s}={dummy_names[int(s) - 1]}" for s in ordered_slots)
        rng.shuffle(minimal)
        prompt = (
            f"Arrange {', '.join(names)} in slots 1 (leftmost) to {k} (rightmost), one per slot.\n"
            "Constraints:\n"
            + "\n".join(f"- {txt}" for txt, _ in minimal)
            + f"\nEnd with `####` followed by the 1..{k} slot assignment (example with dummy names: `#### {ex_fmt}`)."
        )
        return {
            "subtype": "csp_order",
            "prompt": prompt,
            "expected": expected_str,
            "verifier": _verify_kv_tokens(slot_to_name),
        }

    # Deterministic fallback if random attempts fail
    return _gen_symbolic_neg_chain(rng, depth, split)


def _generate_symbolic_logic(rng: random.Random, depth: int, split: str, idx: int) -> dict[str, Any]:
    if depth <= 2:
        if idx % 3 == 0:
            return _gen_symbolic_neg_chain(rng, depth, split)
        return _gen_symbolic_csp_order(rng, depth, split)
    if idx % 3 == 2:
        return _gen_symbolic_csp_order(rng, depth, split)
    return _gen_symbolic_neg_chain(rng, depth, split)


# ---------------------------------------------------------------------------
# Family 3: arc_rule_induction (depths: 2, 3, 4, 5, 6)
# ---------------------------------------------------------------------------
def _build_seq_ops(mod_base: int) -> list[tuple[str, str, Callable[[list[int]], list[int]]]]:
    """Return orthogonal sequence primitives grouped by structural family."""
    m = mod_base
    return [
        # Group 0: permutation / order
        ("perm", "reverse", lambda x: list(reversed(x))),
        ("perm", "rot_l1", lambda x: x[1:] + x[:1]),
        ("perm", "rot_l2", lambda x: x[2:] + x[:2]),
        ("perm", "swap_halves", lambda x: x[len(x) // 2 :] + x[: len(x) // 2]),
        # Group 1: elementwise modular arithmetic
        ("arith", "add1", lambda x: [(v + 1) % m for v in x]),
        ("arith", "add2", lambda x: [(v + 2) % m for v in x]),
        ("arith", "add_idx", lambda x: [(v + i) % m for i, v in enumerate(x)]),
        ("arith", "sub1", lambda x: [(v - 1) % m for v in x]),
        # Group 2: conditional element transform
        ("cond", "dbl_even", lambda x: [(2 * v) % m if v % 2 == 0 else v for v in x]),
        ("cond", "inc_odd", lambda x: [(v + 1) % m if v % 2 == 1 else v for v in x]),
        ("cond", "zero_lt3", lambda x: [0 if v < 3 else v for v in x]),
        # Group 3: subarray sorting / extremum move
        ("sub", "sort_first_half", lambda x: sorted(x[: len(x) // 2]) + x[len(x) // 2 :]),
        ("sub", "move_max_end", lambda x: [v for i, v in enumerate(x) if i != x.index(max(x))] + [max(x)]),
        ("sub", "move_min_front", lambda x: [min(x)] + [v for i, v in enumerate(x) if i != x.index(min(x))]),
        # Group 4: neighbor coupling
        ("nbr", "adj_sum", lambda x: [(x[i] + x[(i + 1) % len(x)]) % m for i in range(len(x))]),
        ("nbr", "diff_first", lambda x: [(v - x[0]) % m for v in x]),
        # Group 5: summary append
        ("agg", "append_sum", lambda x: x + [sum(x) % m]),
        ("agg", "append_evens", lambda x: x + [sum(1 for v in x if v % 2 == 0)]),
    ]


def _apply_pipeline(x: Any, ops: list[tuple[str, str, Callable[[Any], Any]]]) -> Any:
    cur = copy.deepcopy(x)
    for _, _, fn in ops:
        cur = fn(cur)
    return cur


def _gen_arc_seq(rng: random.Random, depth: int, split: str) -> dict[str, Any]:
    mod_base = 8 if split == "ood" else 10
    if depth <= 1:
        seq_len = 6 if split == "ood" else 5
    else:
        seq_len = 7 if split == "ood" else 6
    all_ops = _build_seq_ops(mod_base)
    by_group: dict[str, list[tuple[str, str, Callable[[list[int]], list[int]]]]] = {}
    for op in all_ops:
        if depth <= 1 and op[0] in {"nbr", "agg"}:
            continue
        by_group.setdefault(op[0], []).append(op)
    groups = list(by_group.keys())

    for _attempt in range(120):
        chosen_groups = rng.sample(groups, depth)
        # Keep agg step at the end if present so length-dependent ops behave cleanly
        if "agg" in chosen_groups:
            chosen_groups = [g for g in chosen_groups if g != "agg"] + ["agg"]
        ops = [rng.choice(by_group[g]) for g in chosen_groups]

        examples: list[tuple[list[int], list[int]]] = []
        seen_inputs: set[tuple[int, ...]] = set()
        for _ex in range(5):  # 4 examples + 1 query
            for _ in range(25):
                inp = [rng.randint(0, mod_base - 1) for _ in range(seq_len)]
                if tuple(inp) in seen_inputs:
                    continue
                out = _apply_pipeline(inp, ops)
                if out != inp:
                    seen_inputs.add(tuple(inp))
                    examples.append((inp, out))
                    break
        if len(examples) < 5:
            continue

        demos, (q_in, q_out) = examples[:4], examples[4]
        # Ablation identifiability check: every step must affect >= 2 demos AND the query
        identifiable = True
        for drop_i in range(depth):
            ablated = [op for j, op in enumerate(ops) if j != drop_i]
            demo_diffs = sum(1 for d_in, d_out in demos if _apply_pipeline(d_in, ablated) != d_out)
            q_diff = _apply_pipeline(q_in, ablated) != q_out
            if demo_diffs < 2 or not q_diff:
                identifiable = False
                break
        if not identifiable:
            continue

        # In OOD (mod 8), ensure mod 8 vs mod 10 is observable in demos whenever it affects query.
        if mod_base != 10:
            ops_m10 = {op[1]: op for op in _build_seq_ops(10)}
            alt_ops = [ops_m10[op[1]] for op in ops]
            if _apply_pipeline(q_in, alt_ops) != q_out:
                if not any(_apply_pipeline(d_in, alt_ops) != d_out for d_in, d_out in demos):
                    continue

        demo_lines = [f"Example {i+1}: {d_in} -> {d_out}" for i, (d_in, d_out) in enumerate(demos)]
        ex_list = list(range(1, seq_len + 1))
        prompt = (
            f"Infer the exact {depth}-step sequence transformation rule from the 4 examples and apply it to the query.\n"
            + "\n".join(demo_lines)
            + f"\nQuery: {q_in}\n"
            f"End with `####` followed by the resulting list (format example: `#### {ex_list}`)."
        )
        return {
            "subtype": "seq_arc",
            "prompt": prompt,
            "expected": str(q_out),
            "verifier": _verify_int_list(q_out),
        }

    raise RuntimeError(f"Failed to synthesize identifiable seq_arc at depth={depth}")


def _build_grid_ops(bg: str, fg: tuple[str, ...]) -> list[tuple[str, str, Callable[[list[list[str]]], list[list[str]]]]]:
    """Orthogonal 2D grid primitives operating identically on digit or symbol tokens."""
    t1, t2, t3, t4 = fg

    def rot90_cw(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        return [[g[n - 1 - c][r] for c in range(n)] for r in range(n)]

    def flip_h(g: list[list[str]]) -> list[list[str]]:
        return [list(reversed(row)) for row in g]

    def flip_v(g: list[list[str]]) -> list[list[str]]:
        return [list(row) for row in reversed(g)]

    def transpose(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        return [[g[c][r] for c in range(n)] for r in range(n)]

    def gravity_down(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        out = [[bg] * n for _ in range(n)]
        for c in range(n):
            col = [g[r][c] for r in range(n) if g[r][c] != bg]
            pad = [bg] * (n - len(col)) + col
            for r in range(n):
                out[r][c] = pad[r]
        return out

    def gravity_right(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        out = []
        for row in g:
            non_bg = [v for v in row if v != bg]
            out.append([bg] * (n - len(non_bg)) + non_bg)
        return out

    def gravity_left(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        out = []
        for row in g:
            non_bg = [v for v in row if v != bg]
            out.append(non_bg + [bg] * (n - len(non_bg)))
        return out

    def swap_t1_t2(g: list[list[str]]) -> list[list[str]]:
        return [[t2 if v == t1 else (t1 if v == t2 else v) for v in row] for row in g]

    def cycle_fg(g: list[list[str]]) -> list[list[str]]:
        nxt = {t1: t2, t2: t3, t3: t4, t4: t1}
        return [[nxt.get(v, v) for v in row] for row in g]

    def mirror_left_right(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        out = [list(r) for r in g]
        for r in range(n):
            for c in range(n // 2):
                if out[r][n - 1 - c] == bg:
                    out[r][n - 1 - c] = out[r][c]
        return out

    def fill_diag_bg(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        out = [list(r) for r in g]
        for i in range(n):
            if out[i][i] == bg:
                out[i][i] = t3
        return out

    def fill_corners_bg(g: list[list[str]]) -> list[list[str]]:
        n = len(g)
        out = [list(r) for r in g]
        for r, c in ((0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)):
            if out[r][c] == bg:
                out[r][c] = t4
        return out

    def sort_rows_count(g: list[list[str]]) -> list[list[str]]:
        return sorted([list(r) for r in g], key=lambda row: sum(1 for v in row if v != bg))

    def rev_even_rows(g: list[list[str]]) -> list[list[str]]:
        return [list(reversed(r)) if i % 2 == 0 else list(r) for i, r in enumerate(g)]

    return [
        ("geom", "rot90_cw", rot90_cw),
        ("geom", "flip_h", flip_h),
        ("geom", "flip_v", flip_v),
        ("geom", "transpose", transpose),
        ("grav", "gravity_down", gravity_down),
        ("grav", "gravity_right", gravity_right),
        ("grav", "gravity_left", gravity_left),
        ("color", "swap_t1_t2", swap_t1_t2),
        ("color", "cycle_fg", cycle_fg),
        ("sym", "mirror_lr", mirror_left_right),
        ("fill", "diag_bg", fill_diag_bg),
        ("fill", "corners_bg", fill_corners_bg),
        ("row", "sort_rows_count", sort_rows_count),
        ("row", "rev_even_rows", rev_even_rows),
    ]


def _fmt_grid_inline(grid: list[list[str]]) -> str:
    return " | ".join(" ".join(row) for row in grid)


def _gen_arc_grid(rng: random.Random, depth: int, split: str) -> dict[str, Any]:
    if split == "ood":
        size = 4 if depth <= 1 else 5
        bg = "."
        fg = ("P", "Q", "R", "S")
    else:
        size = 3 if depth <= 1 else 4
        bg = "0"
        fg = ("1", "2", "3", "4")

    all_ops = _build_grid_ops(bg, fg)
    by_group: dict[str, list[tuple[str, str, Callable[[list[list[str]]], list[list[str]]]]]] = {}
    for op in all_ops:
        if depth <= 1 and op[0] in {"sym", "fill", "row"}:
            continue
        by_group.setdefault(op[0], []).append(op)
    groups = list(by_group.keys())

    def _rand_grid() -> list[list[str]]:
        grid = [[bg] * size for _ in range(size)]
        num_fg = rng.randint(size + 1, size * 2 + 1)
        coords = [(r, c) for r in range(size) for c in range(size)]
        for r, c in rng.sample(coords, num_fg):
            grid[r][c] = rng.choice(fg)
        return grid

    for _attempt in range(150):
        chosen_groups = rng.sample(groups, depth)
        ops = [rng.choice(by_group[g]) for g in chosen_groups]
        examples: list[tuple[list[list[str]], list[list[str]]]] = []
        seen: set[str] = set()
        for _ in range(5):
            for _t in range(25):
                g_in = _rand_grid()
                key = _fmt_grid_inline(g_in)
                if key in seen:
                    continue
                g_out = _apply_pipeline(g_in, ops)
                if g_out != g_in:
                    seen.add(key)
                    examples.append((g_in, g_out))
                    break
        if len(examples) < 5:
            continue

        demos, (q_in, q_out) = examples[:4], examples[4]
        identifiable = True
        for drop_i in range(depth):
            ablated = [op for j, op in enumerate(ops) if j != drop_i]
            demo_diffs = sum(1 for d_in, d_out in demos if _apply_pipeline(d_in, ablated) != d_out)
            q_diff = _apply_pipeline(q_in, ablated) != q_out
            if demo_diffs < 2 or not q_diff:
                identifiable = False
                break
        if not identifiable:
            continue

        demo_lines = [
            f"Ex{i+1}: {_fmt_grid_inline(d_in)} -> {_fmt_grid_inline(d_out)}"
            for i, (d_in, d_out) in enumerate(demos)
        ]
        expected_str = _fmt_grid_inline(q_out)
        ex_grid = [[bg] * size for _ in range(size)]
        ex_grid[0][0] = fg[0]
        ex_grid[size - 1][size - 1] = fg[1]
        ex_fmt = _fmt_grid_inline(ex_grid)
        prompt = (
            f"Each {size}x{size} grid is written row-by-row separated by ` | ` (background=`{bg}`).\n"
            f"Infer the {depth}-step transformation rule from the 4 examples and apply it to the query.\n"
            + "\n".join(demo_lines)
            + f"\nQuery: {_fmt_grid_inline(q_in)}\n"
            f"End with `####` followed by rows separated by ` | ` (format example: `#### {ex_fmt}`)."
        )
        return {
            "subtype": "grid_arc",
            "prompt": prompt,
            "expected": expected_str,
            "verifier": _verify_grid(q_out),
        }

    raise RuntimeError(f"Failed to synthesize identifiable grid_arc at depth={depth}")


def _generate_arc_rule(rng: random.Random, depth: int, split: str, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        return _gen_arc_seq(rng, depth, split)
    return _gen_arc_grid(rng, depth, split)


# ---------------------------------------------------------------------------
# Family 4: algo_trace (depths: 4, 8, 12, 16, 20)
# ---------------------------------------------------------------------------
def _gen_algo_loop_branch(rng: random.Random, depth: int, split: str) -> dict[str, Any]:
    vx, vy, vacc = ("kx", "qv", "tot") if split == "ood" else ("x", "y", "acc")
    mod = rng.choice((13, 17)) if split == "ood" else rng.choice((7, 11))
    m1 = rng.choice((2, 3))
    m2 = rng.choice((2, 3))
    c1 = rng.randint(2, 5)
    c2 = rng.randint(2, 5)
    x0 = rng.randint(1, mod - 1)
    y0 = rng.randint(1, mod - 1)
    acc0 = rng.randint(0, 8)

    x, y, acc = x0, y0, acc0
    for i in range(depth):
        if (x + i) % m1 == 0:
            x = (x + c1) % mod
            acc = acc + y
        elif y % m2 == 0:
            y = (y + c2) % mod
            acc = acc - x
        else:
            x, y = y, (x + y + 1) % mod
            acc = acc + i

    code = (
        f"{vx} = {x0}\n"
        f"{vy} = {y0}\n"
        f"{vacc} = {acc0}\n"
        f"for i in range({depth}):\n"
        f"    if ({vx} + i) % {m1} == 0:\n"
        f"        {vx} = ({vx} + {c1}) % {mod}\n"
        f"        {vacc} = {vacc} + {vy}\n"
        f"    elif {vy} % {m2} == 0:\n"
        f"        {vy} = ({vy} + {c2}) % {mod}\n"
        f"        {vacc} = {vacc} - {vx}\n"
        f"    else:\n"
        f"        {vx}, {vy} = {vy}, ({vx} + {vy} + 1) % {mod}\n"
        f"        {vacc} = {vacc} + i"
    )
    expected_map = {vx: x, vy: y, vacc: acc}
    expected_str = f"{vx}={x}, {vy}={y}, {vacc}={acc}"
    ex_fmt = f"{vx}=4, {vy}=2, {vacc}=7"
    prompt = (
        "Trace the exact final variable values after running this Python code:\n"
        f"{code}\n"
        f"End with `####` followed by the final values (format example: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "loop_branch_acc",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_kv_ints(expected_map),
    }


def _gen_algo_array_cursor(rng: random.Random, depth: int, split: str) -> dict[str, Any]:
    varr, vp, vs = ("buf", "ptr", "sum_v") if split == "ood" else ("arr", "p", "s")
    arr_len = 5 if split == "ood" else 4
    mod = rng.choice((13, 17)) if split == "ood" else rng.choice((9, 11))
    arr0 = [rng.randint(1, mod - 1) for _ in range(arr_len)]
    p0 = rng.randint(0, arr_len - 1)
    s0 = rng.randint(0, 5)
    c_add = rng.randint(2, 5)
    hop_even = rng.randint(1, arr_len - 1)
    hop_odd = rng.randint(1, arr_len - 1)
    if hop_even == hop_odd:
        hop_odd = (hop_even % (arr_len - 1)) + 1

    arr = list(arr0)
    p = p0
    s = s0
    for step in range(depth):
        val = arr[p]
        if val % 2 == 0:
            s = s + val
            arr[p] = (val + c_add + step) % mod
            p = (p + hop_even) % arr_len
        else:
            s = s - (val // 2)
            arr[p] = (val + 1) % mod
            p = (p + hop_odd) % arr_len

    code = (
        f"{varr} = {arr0}\n"
        f"{vp} = {p0}\n"
        f"{vs} = {s0}\n"
        f"for step in range({depth}):\n"
        f"    val = {varr}[{vp}]\n"
        f"    if val % 2 == 0:\n"
        f"        {vs} = {vs} + val\n"
        f"        {varr}[{vp}] = (val + {c_add} + step) % {mod}\n"
        f"        {vp} = ({vp} + {hop_even}) % {arr_len}\n"
        f"    else:\n"
        f"        {vs} = {vs} - (val // 2)\n"
        f"        {varr}[{vp}] = (val + 1) % {mod}\n"
        f"        {vp} = ({vp} + {hop_odd}) % {arr_len}"
    )
    expected_str = f"{vp}={p}, {vs}={s}, {varr}={arr}"
    ex_arr = list(range(1, arr_len + 1))
    ex_fmt = f"{vp}=1, {vs}=8, {varr}={ex_arr}"
    prompt = (
        "Trace this Python code to completion:\n"
        f"{code}\n"
        f"End with `####` followed by the final values (format example: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "array_cursor_trace",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_mixed_kv_and_list({vp: p, vs: s}, varr, arr),
    }


def _gen_algo_dual_mode(rng: random.Random, depth: int, split: str) -> dict[str, Any]:
    vm, vu, vv, vh = ("flg", "rx", "ry", "chk") if split == "ood" else ("mode", "u", "v", "h")
    mod = rng.choice((13, 17)) if split == "ood" else rng.choice((7, 11))
    m0 = rng.randint(0, 1)
    u0 = rng.randint(1, mod - 1)
    v0 = rng.randint(1, mod - 1)
    h0 = rng.randint(0, 5)
    k1 = rng.randint(1, 4)
    k2 = rng.randint(2, 5)

    mode, u, v, h = m0, u0, v0, h0
    for t in range(depth):
        if mode == 0:
            u = (u + v + k1) % mod
            if u % 2 == 1:
                mode = 1
            h = (h + u) % 97
        else:
            v = (v + k2 + t) % mod
            if v > u:
                mode = 0
            h = (h * 2 + v) % 97

    code = (
        f"{vm} = {m0}\n"
        f"{vu} = {u0}\n"
        f"{vv} = {v0}\n"
        f"{vh} = {h0}\n"
        f"for t in range({depth}):\n"
        f"    if {vm} == 0:\n"
        f"        {vu} = ({vu} + {vv} + {k1}) % {mod}\n"
        f"        if {vu} % 2 == 1:\n"
        f"            {vm} = 1\n"
        f"        {vh} = ({vh} + {vu}) % 97\n"
        f"    else:\n"
        f"        {vv} = ({vv} + {k2} + t) % {mod}\n"
        f"        if {vv} > {vu}:\n"
        f"            {vm} = 0\n"
        f"        {vh} = ({vh} * 2 + {vv}) % 97"
    )
    expected_map = {vm: mode, vu: u, vv: v, vh: h}
    expected_str = f"{vm}={mode}, {vu}={u}, {vv}={v}, {vh}={h}"
    ex_fmt = f"{vm}=1, {vu}=3, {vv}=2, {vh}=14"
    prompt = (
        "Trace the exact final values after executing this Python code:\n"
        f"{code}\n"
        f"End with `####` followed by the final values (format example: `#### {ex_fmt}`)."
    )
    return {
        "subtype": "dual_mode_loop",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": _verify_kv_ints(expected_map),
    }


def _generate_algo_trace(rng: random.Random, depth: int, split: str, idx: int) -> dict[str, Any]:
    kind = idx % 3
    if kind == 0:
        return _gen_algo_loop_branch(rng, depth, split)
    if kind == 1:
        return _gen_algo_array_cursor(rng, depth, split)
    return _gen_algo_dual_mode(rng, depth, split)


_FAMILY_GENERATORS: dict[str, Callable[[random.Random, int, str, int], dict[str, Any]]] = {
    "deep_state": _generate_deep_state,
    "symbolic_logic": _generate_symbolic_logic,
    "arc_rule_induction": _generate_arc_rule,
    "algo_trace": _generate_algo_trace,
}


# ---------------------------------------------------------------------------
# Contamination-Proof Suite Builder
# ---------------------------------------------------------------------------
def _item_rng(base_seed: int, split: str, category: str, depth: int, idx: int, salt_extra: int = 0) -> random.Random:
    key = f"{base_seed}:{SPLIT_SALTS[split]}:{category}:d{depth}:i{idx}:r{salt_extra}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "big")
    return random.Random(seed_int)


def build_suite(
    base_seed: int = DEFAULT_BASE_SEED,
    items_per_depth: int = 3,
) -> dict[str, tuple[dict[str, Any], ...]]:
    """Build deterministic, zero-overlap ``dev``, ``val``, ``ood``, and ``proxy`` splits."""
    splits: dict[str, list[dict[str, Any]]] = {"dev": [], "val": [], "ood": []}
    seen_prompts: set[str] = set()

    for split_name in ("dev", "val", "ood"):
        for category in CATEGORIES:
            for depth in DEPTH_GRIDS[category]:
                if split_name == "ood":
                    count = OOD_DEPTH_WEIGHTS[category][depth]
                else:
                    count = DEV_VAL_COUNT_OVERRIDES.get((category, depth), items_per_depth)
                for idx in range(count):
                    built: dict[str, Any] | None = None
                    for retry in range(20):
                        rng = _item_rng(base_seed, split_name, category, depth, idx, salt_extra=retry)
                        cand = _FAMILY_GENERATORS[category](rng, depth, split_name, idx)
                        norm_p = re.sub(r"\s+", " ", cand["prompt"]).strip()
                        if norm_p not in seen_prompts:
                            seen_prompts.add(norm_p)
                            built = cand
                            break
                    if built is None:
                        raise RuntimeError(f"Could not generate unique item for {split_name}/{category}/d{depth}/{idx}")
                    splits[split_name].append(
                        {
                            "id": f"{split_name}_{category}_d{depth}_{idx}",
                            "split": split_name,
                            "category": category,
                            "subtype": built["subtype"],
                            "depth": depth,
                            "prompt": built["prompt"],
                            "expected": built["expected"],
                            "verifier": built["verifier"],
                        }
                    )

    # Proxy split: deterministic 1st item per (category, depth) from dev (never leaks val/ood).
    proxy_items: list[dict[str, Any]] = []
    seen_cells: set[tuple[str, int]] = set()
    for item in splits["dev"]:
        cell = (item["category"], int(item["depth"]))
        if cell not in seen_cells:
            seen_cells.add(cell)
            proxy_copy = dict(item)
            proxy_copy["split"] = "proxy"
            proxy_items.append(proxy_copy)

    return {
        "proxy": tuple(proxy_items),
        "dev": tuple(splits["dev"]),
        "val": tuple(splits["val"]),
        "ood": tuple(splits["ood"]),
    }


# ---------------------------------------------------------------------------
# Scaling-Law Metrics & Perplexity
# ---------------------------------------------------------------------------
def compute_depth_metrics(depth_rows: list[tuple[int, int, int]]) -> dict[str, Any]:
    """Compute per-depth curve, max_reliable_depth (>= 50%), and trapezoidal AUC."""
    by_depth: dict[str, dict[str, Any]] = {}
    pts: list[tuple[int, float]] = []
    for d, passed, total in sorted(depth_rows, key=lambda t: t[0]):
        acc = round(passed / total, 4) if total > 0 else 0.0
        by_depth[str(d)] = {"passed": passed, "total": total, "accuracy": acc}
        pts.append((d, acc))

    reliable = [d for d, acc in pts if acc >= 0.50]
    max_reliable_depth = max(reliable) if reliable else 0

    contiguous_reliable_depth = 0
    for d, acc in pts:
        if acc >= 0.50:
            contiguous_reliable_depth = d
        else:
            break

    raw_auc = 0.0
    if len(pts) >= 2:
        for i in range(len(pts) - 1):
            d0, a0 = pts[i]
            d1, a1 = pts[i + 1]
            raw_auc += 0.5 * (a0 + a1) * (d1 - d0)
        span = pts[-1][0] - pts[0][0]
        norm_auc = raw_auc / span if span > 0 else 0.0
    elif len(pts) == 1:
        norm_auc = pts[0][1]
    else:
        norm_auc = 0.0

    return {
        "by_depth": by_depth,
        "max_reliable_depth": max_reliable_depth,
        "contiguous_reliable_depth": contiguous_reliable_depth,
        "depth_auc": round(raw_auc, 4),
        "normalized_depth_auc": round(norm_auc, 4),
    }


def score_predictions(
    specs: tuple[dict[str, Any], ...],
    responses: list[str],
    *,
    split_name: str,
    include_dev_traces: bool = False,
    baseline_accuracy: float | None = None,
    baseline_max_depth: int | None = None,
    baseline_depth_auc: float | None = None,
    gen_tokens_list: list[int] | None = None,
    elapsed_list: list[float] | None = None,
) -> dict[str, Any]:
    """Score a batch of responses and enforce strict no-leakage trace policy."""
    if len(specs) != len(responses):
        raise ValueError(f"Expected {len(specs)} responses, got {len(responses)}")

    total_passed = 0
    cat_acc: dict[str, dict[int, list[int]]] = {c: {} for c in CATEGORIES}
    all_depth_counts: dict[int, list[int]] = {}

    # Leakage guard: NEVER retain per-item traces for val or ood.
    allow_traces = bool(include_dev_traces) and split_name in {"dev", "proxy"}
    traces: list[dict[str, Any]] = []

    for idx, (spec, resp) in enumerate(zip(specs, responses)):
        passed, extracted, detail = spec["verifier"](resp)
        cat = spec["category"]
        depth = int(spec["depth"])
        p_int = 1 if passed else 0
        total_passed += p_int

        cell = cat_acc[cat].setdefault(depth, [0, 0])
        cell[0] += p_int
        cell[1] += 1

        gcell = all_depth_counts.setdefault(depth, [0, 0])
        gcell[0] += p_int
        gcell[1] += 1

        if allow_traces:
            traces.append(
                {
                    "id": spec["id"],
                    "category": cat,
                    "subtype": spec["subtype"],
                    "depth": depth,
                    "prompt": spec["prompt"],
                    "expected": spec["expected"],
                    "response": resp,
                    "extracted": extracted,
                    "passed": bool(passed),
                    "detail": detail,
                    "gen_tokens": gen_tokens_list[idx] if gen_tokens_list else None,
                    "elapsed_s": elapsed_list[idx] if elapsed_list else None,
                }
            )

    by_category: dict[str, Any] = {}
    for cat in CATEGORIES:
        d_rows = [(d, cnt[0], cnt[1]) for d, cnt in cat_acc[cat].items()]
        c_passed = sum(r[1] for r in d_rows)
        c_total = sum(r[2] for r in d_rows)
        c_acc = round(c_passed / c_total, 4) if c_total else 0.0
        d_metrics = compute_depth_metrics(d_rows)
        by_category[cat] = {
            "passed": c_passed,
            "total": c_total,
            "accuracy": c_acc,
            **d_metrics,
        }

    overall_rows = [(d, cnt[0], cnt[1]) for d, cnt in all_depth_counts.items()]
    overall_depth = compute_depth_metrics(overall_rows)
    total_items = len(specs)
    overall_acc = round(total_passed / total_items, 4) if total_items else 0.0

    mult_acc = (
        round(overall_acc / baseline_accuracy, 4)
        if baseline_accuracy is not None and baseline_accuracy > 0.0
        else None
    )
    mult_depth = (
        round(overall_depth["max_reliable_depth"] / baseline_max_depth, 4)
        if baseline_max_depth is not None and baseline_max_depth > 0
        else None
    )
    mult_auc = (
        round(overall_depth["depth_auc"] / baseline_depth_auc, 4)
        if baseline_depth_auc is not None and baseline_depth_auc > 0.0
        else None
    )

    out: dict[str, Any] = {
        "split": split_name,
        "passed": total_passed,
        "total": total_items,
        "accuracy": overall_acc,
        "multiplier_over_base": mult_acc,
        "horizon_multiplier_over_base": mult_depth,
        "auc_multiplier_over_base": mult_auc,
        "by_category": by_category,
        "accuracy_vs_depth": overall_depth["by_depth"],
        "max_reliable_depth": overall_depth["max_reliable_depth"],
        "contiguous_reliable_depth": overall_depth["contiguous_reliable_depth"],
        "depth_auc": overall_depth["depth_auc"],
        "normalized_depth_auc": overall_depth["normalized_depth_auc"],
    }
    if allow_traces:
        out["traces"] = traces
    return out


def compute_calibration_ppl(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    device: str = "cpu",
) -> float:
    """Compute teacher-forced chunked NLL perplexity over ``benchmark.CALIBRATION_PARAGRAPHS``."""
    import torch.nn.functional as F

    total_nll = 0.0
    total_tokens = 0
    chunk_size = 256

    with torch_mod.inference_mode():
        for para in CALIBRATION_PARAGRAPHS:
            enc = tokenizer(para, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"]
            seq_len = int(input_ids.shape[1])
            if seq_len < 2:
                continue

            start = 0
            while start < seq_len - 1:
                end = min(start + chunk_size, seq_len)
                chunk_ids = input_ids[:, start:end].to(device)
                if chunk_ids.shape[1] < 2:
                    break
                outputs = model(input_ids=chunk_ids, use_cache=False)
                shift_logits = outputs.logits[:, :-1, :].float()
                shift_labels = chunk_ids[:, 1:]
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    reduction="sum",
                )
                nll_val = float(loss.item())
                if not math.isfinite(nll_val):
                    return float("inf")
                total_nll += nll_val
                total_tokens += int(shift_labels.numel())
                del outputs, shift_logits, shift_labels, loss
                if end == seq_len:
                    break
                start = end - 1

    if total_tokens == 0:
        return float("inf")
    mean_nll = total_nll / total_tokens
    if not math.isfinite(mean_nll) or mean_nll > 100.0:
        return float("inf")
    ppl = math.exp(mean_nll)
    return round(ppl, 6) if math.isfinite(ppl) else float("inf")


def evaluate_ppl_retention(ppl: float, baseline_ppl: float | None) -> dict[str, Any]:
    """Evaluate <= 5% perplexity retention gate (``ppl <= 1.05 * baseline_ppl``)."""
    if baseline_ppl is None or baseline_ppl <= 0.0 or not math.isfinite(baseline_ppl):
        return {
            "ppl": ppl,
            "baseline_ppl": baseline_ppl,
            "ppl_ratio": None,
            "ppl_degradation_pct": None,
            "ppl_pass": math.isfinite(ppl),
            "ppl_max_allowed": None,
        }
    if not math.isfinite(ppl):
        return {
            "ppl": ppl,
            "baseline_ppl": baseline_ppl,
            "ppl_ratio": float("inf"),
            "ppl_degradation_pct": float("inf"),
            "ppl_pass": False,
            "ppl_max_allowed": round(baseline_ppl * PPL_MAX_RATIO, 6),
        }
    ratio = ppl / baseline_ppl
    deg_pct = (ratio - 1.0) * 100.0
    return {
        "ppl": ppl,
        "baseline_ppl": baseline_ppl,
        "ppl_ratio": round(ratio, 6),
        "ppl_degradation_pct": round(deg_pct, 4),
        "ppl_pass": bool(ppl <= baseline_ppl * PPL_MAX_RATIO),
        "ppl_max_allowed": round(baseline_ppl * PPL_MAX_RATIO, 6),
    }


# ---------------------------------------------------------------------------
# Model Execution Harness (GPU-guarded)
# ---------------------------------------------------------------------------
def _resolve_device(device_spec: str, torch_mod: Any) -> str:
    spec = device_spec.strip().lower()
    if spec == "auto":
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    if spec == "cuda":
        if not torch_mod.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but torch.cuda.is_available() is False.")
        return "cuda"
    if spec == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device={device_spec!r}")


def _build_greedy_generation_config(model: Any, tokenizer: Any, generation_config_cls: Any) -> Any:
    base_cfg = getattr(model, "generation_config", None)
    gen_config = copy.deepcopy(base_cfg) if base_cfg is not None else generation_config_cls()
    gen_config.do_sample = False
    gen_config.num_beams = 1
    gen_config.use_cache = True
    for attr in (
        "temperature",
        "top_p",
        "top_k",
        "typical_p",
        "min_p",
        "epsilon_cutoff",
        "eta_cutoff",
        "penalty_alpha",
        "diversity_penalty",
    ):
        if hasattr(gen_config, attr):
            setattr(gen_config, attr, None)
    if tokenizer.pad_token_id is not None:
        gen_config.pad_token_id = tokenizer.pad_token_id
    elif tokenizer.eos_token_id is not None:
        gen_config.pad_token_id = tokenizer.eos_token_id
    return gen_config


def _extract_baseline_metrics(
    baseline_report: str | Path | None,
    split: str,
    baseline_ppl: float | None,
    baseline_score: float | None,
) -> tuple[float | None, float | None, dict[str, dict[str, Any]]]:
    """Extract baseline PPL, overall score, and per-split baseline metrics from a report."""
    split_baselines: dict[str, dict[str, Any]] = {}
    overall_score = baseline_score
    eff_ppl = baseline_ppl

    if not baseline_report:
        return eff_ppl, overall_score, split_baselines

    b_data = json.loads(Path(baseline_report).read_text(encoding="utf-8"))
    if eff_ppl is None:
        eff_ppl = b_data.get("ppl")

    b_splits = b_data.get("splits") or {}
    for sp_key, sp_info in b_splits.items():
        if isinstance(sp_info, dict):
            split_baselines[sp_key] = {
                "accuracy": sp_info.get("accuracy"),
                "max_reliable_depth": sp_info.get("max_reliable_depth"),
                "depth_auc": sp_info.get("depth_auc"),
            }

    if overall_score is None:
        b_overall = b_data.get("overall") or {}
        if split == "all":
            overall_score = b_overall.get("accuracy")
        elif split in split_baselines:
            overall_score = split_baselines[split].get("accuracy")
        else:
            overall_score = b_overall.get("accuracy")

    return eff_ppl, overall_score, split_baselines


def run_evaluation(
    *,
    model_dir: str | Path,
    split: str = "dev",
    device: str = DEFAULT_EVAL_DEVICE,
    dtype_str: str = "bfloat16",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    include_dev_traces: bool = False,
    baseline_ppl: float | None = None,
    baseline_score: float | None = None,
    baseline_report: str | Path | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    skip_ppl: bool = False,
) -> dict[str, Any]:
    """Run guarded evaluation on ``hard_5x_suite``."""
    t0 = time.perf_counter()
    guard = _load_gpu_guard()
    guard["configure_cuda_memory"]()
    configure_cpu_env(configure_torch=False)

    baseline_ppl, baseline_score, split_baselines = _extract_baseline_metrics(
        baseline_report, split, baseline_ppl, baseline_score
    )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    configure_cpu_env(configure_torch=True)
    target_device = _resolve_device(device, torch)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype={dtype_str!r}")
    torch_dtype = dtype_map[dtype_str]

    suite = build_suite(base_seed=base_seed)
    target_splits = ["dev", "val", "ood"] if split == "all" else [split]

    lock_ctx = (
        guard["SingleGPULock"](label="hard_5x_suite")
        if target_device == "cuda"
        else nullcontext()
    )
    watchdog = guard["ThermalWatchdog"](
        max_temp_c=DEFAULT_MAX_TEMP_C,
        resume_temp_c=DEFAULT_RESUME_TEMP_C,
    )
    timer = guard["BurstTimer"](max_minutes=DEFAULT_BURST_MINUTES)

    model = None
    tokenizer = None
    split_reports: dict[str, Any] = {}
    aborted = False
    abort_reason: str | None = None
    peak_reserved_vram_gb = 0.0
    peak_nvidia_smi_used_gb = 0.0
    max_temp_c: float | None = None

    def _record_temp(cool_res: dict[str, Any]) -> None:
        nonlocal max_temp_c
        for key in ("initial_temp_c", "temp_c"):
            val = cool_res.get(key)
            if isinstance(val, (int, float)):
                max_temp_c = float(val) if max_temp_c is None else max(max_temp_c, float(val))

    def _record_vram(v_stats: dict[str, Any]) -> None:
        nonlocal peak_reserved_vram_gb, peak_nvidia_smi_used_gb
        for key in ("reserved_gb", "peak_reserved_gb"):
            val = v_stats.get(key)
            if isinstance(val, (int, float)):
                peak_reserved_vram_gb = max(peak_reserved_vram_gb, float(val))
        smi_val = v_stats.get("nvidia_smi_used_gb")
        if isinstance(smi_val, (int, float)):
            peak_nvidia_smi_used_gb = max(peak_nvidia_smi_used_gb, float(smi_val))

    with lock_ctx:
        try:
            guard["assert_ram_under"](DEFAULT_RAM_LIMIT_GB)
            if target_device == "cuda":
                _record_temp(watchdog.check_and_cool())
                torch.cuda.reset_peak_memory_stats()

            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
            if target_device != "cpu":
                model = model.to(target_device)
            model.eval()
            gen_config = _build_greedy_generation_config(model, tokenizer, GenerationConfig)

            guard["assert_ram_under"](DEFAULT_RAM_LIMIT_GB)
            if target_device == "cuda":
                _record_vram(guard["assert_vram_under"](DEFAULT_VRAM_LIMIT_GB))

            if skip_ppl:
                ppl_val = float("nan")
                ppl_info = {"ppl": None, "baseline_ppl": baseline_ppl, "ppl_pass": None}
            else:
                ppl_val = compute_calibration_ppl(model, tokenizer, torch, device=target_device)
                ppl_info = evaluate_ppl_retention(ppl_val, baseline_ppl)

            has_chat_tmpl = bool(
                getattr(tokenizer, "chat_template", None)
                and hasattr(tokenizer, "apply_chat_template")
            )

            for sp_name in target_splits:
                specs = suite[sp_name]
                responses: list[str] = []
                gen_tokens_list: list[int] = []
                elapsed_list: list[float] = []

                for idx, spec in enumerate(specs):
                    timer.check()
                    guard["assert_ram_under"](DEFAULT_RAM_LIMIT_GB)
                    if target_device == "cuda":
                        if idx % 5 == 0:
                            _record_temp(watchdog.check_and_cool())
                        _record_vram(guard["assert_vram_under"](DEFAULT_VRAM_LIMIT_GB))

                    item_t0 = time.perf_counter()
                    prompt_text = format_prompt(tokenizer, spec)
                    inputs = tokenizer(
                        prompt_text,
                        return_tensors="pt",
                        add_special_tokens=not has_chat_tmpl,
                    )
                    input_len = int(inputs["input_ids"].shape[1])
                    inputs = {k: v.to(target_device) for k, v in inputs.items()}
                    with torch.inference_mode():
                        out_ids = model.generate(
                            **inputs,
                            generation_config=gen_config,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                        )
                    gen_ids = out_ids[0, input_len:].detach().cpu()
                    gen_tokens = int(gen_ids.shape[0])
                    resp = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
                    del inputs, out_ids, gen_ids

                    responses.append(resp)
                    gen_tokens_list.append(gen_tokens)
                    elapsed_list.append(round(time.perf_counter() - item_t0, 3))

                sp_base = split_baselines.get(sp_name, {})
                sp_base_acc = sp_base.get("accuracy")
                if sp_base_acc is None:
                    sp_base_acc = baseline_score
                split_reports[sp_name] = score_predictions(
                    specs,
                    responses,
                    split_name=sp_name,
                    include_dev_traces=include_dev_traces,
                    baseline_accuracy=sp_base_acc,
                    baseline_max_depth=sp_base.get("max_reliable_depth"),
                    baseline_depth_auc=sp_base.get("depth_auc"),
                    gen_tokens_list=gen_tokens_list,
                    elapsed_list=elapsed_list,
                )
        except Exception as exc:
            aborted = True
            abort_reason = f"{type(exc).__name__}: {exc}"
        finally:
            vram_peak_gb = 0.0
            if target_device == "cuda" and torch.cuda.is_available():
                vram_peak_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 4)
            del model
            del tokenizer
            gc.collect()
            if target_device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    ram = get_ram_stats()
    # Aggregate across evaluated splits when split == "all"
    overall_passed = sum(r["passed"] for r in split_reports.values())
    overall_total = sum(r["total"] for r in split_reports.values())
    overall_acc = round(overall_passed / overall_total, 4) if overall_total else 0.0
    mult = (
        round(overall_acc / baseline_score, 4)
        if baseline_score is not None and baseline_score > 0.0
        else None
    )

    return {
        "suite": "hard_5x_suite",
        "model_dir": str(model_dir),
        "device": target_device,
        "dtype": dtype_str,
        "split": split,
        "max_new_tokens": max_new_tokens,
        "base_seed": base_seed,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": ram["peak_rss_mb"],
        "peak_vram_gb": vram_peak_gb,
        "peak_reserved_vram_gb": round(peak_reserved_vram_gb, 4),
        "peak_nvidia_smi_used_gb": round(peak_nvidia_smi_used_gb, 4),
        "max_temp_c": round(max_temp_c, 1) if max_temp_c is not None else None,
        "pytorch_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "cooldown_events": watchdog.cooldown_events,
        "gpu_guard_native": guard["native"],
        **ppl_info,
        "overall": {
            "passed": overall_passed,
            "total": overall_total,
            "accuracy": overall_acc,
            "multiplier_over_base": mult,
        },
        "splits": split_reports,
    }


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------
def _make_trivial_predictors(base_seed: int) -> dict[str, Callable[[dict[str, Any]], str]]:
    rng = random.Random(base_seed + 999)

    def _empty(_item: dict[str, Any]) -> str:
        return ""

    def _const_zero(_item: dict[str, Any]) -> str:
        return "#### 0"

    def _const_yes(_item: dict[str, Any]) -> str:
        return "#### YES"

    def _const_q1_t(_item: dict[str, Any]) -> str:
        return "#### Q1=T"

    def _const_q1_f(_item: dict[str, Any]) -> str:
        return "#### Q1=F"

    def _echo_prompt(item: dict[str, Any]) -> str:
        return "#### " + item["prompt"].splitlines()[-1]

    def _random_valid_format(item: dict[str, Any]) -> str:
        cat = item["category"]
        sub = item["subtype"]
        if cat == "deep_state":
            if sub == "registers":
                if item["depth"] <= 2:
                    regs = ("kx", "qm") if item["split"] == "ood" else ("a", "b")
                else:
                    regs = ("kx", "qm", "vz") if item["split"] == "ood" else ("a", "b", "c")
                return "#### " + ", ".join(f"{r}={rng.randint(-40, 40)}" for r in regs)
            if sub == "stack_ops":
                syms = ("P", "Q", "W", "X", "Z") if item["split"] == "ood" else ("A", "B", "C", "D", "E")
                return f"#### top={rng.choice(syms)}, len={rng.randint(1, 10)}, acc={rng.randint(0, 60)}"
            states = ("N0", "N1", "N2") if item["depth"] <= 2 else ("N0", "N1", "N2", "N3")
            if item["split"] != "ood":
                states = ("S0", "S1", "S2") if item["depth"] <= 2 else ("S0", "S1", "S2", "S3")
            return f"#### state={rng.choice(states)}, visits={rng.randint(0, 8)}, score={rng.randint(-20, 20)}"
        if cat == "symbolic_logic":
            if sub == "neg_chain_eval":
                qp = "K" if item["split"] == "ood" else "Q"
                nq = 1 if item["depth"] <= 2 else 7
                return "#### " + ", ".join(f"{qp}{i}={rng.choice(('T', 'F'))}" for i in range(1, nq + 1))
            k = 4 if item["depth"] <= 2 else (5 if item["depth"] <= 5 else 6)
            names = (
                ["Kestrel", "Lynx", "Marten", "Newt", "Osprey", "Puma"][:k]
                if item["split"] == "ood"
                else ["Alice", "Ben", "Cara", "Dan", "Eva", "Finn"][:k]
            )
            perm = list(names)
            rng.shuffle(perm)
            return "#### " + ", ".join(f"{i+1}={nm}" for i, nm in enumerate(perm))
        if cat == "arc_rule_induction":
            if sub == "seq_arc":
                ln = (6 if item["split"] == "ood" else 5) if item["depth"] <= 1 else (7 if item["split"] == "ood" else 6)
                return "#### " + str([rng.randint(0, 9) for _ in range(ln)])
            sz = (4 if item["split"] == "ood" else 3) if item["depth"] <= 1 else (5 if item["split"] == "ood" else 4)
            toks = (".", "P", "Q", "R", "S") if item["split"] == "ood" else ("0", "1", "2", "3", "4")
            return "#### " + " | ".join(" ".join(rng.choice(toks) for _ in range(sz)) for _ in range(sz))
        # algo_trace
        if sub == "loop_branch_acc":
            vs = ("kx", "qv", "tot") if item["split"] == "ood" else ("x", "y", "acc")
            return "#### " + ", ".join(f"{v}={rng.randint(-15, 25)}" for v in vs)
        if sub == "array_cursor_trace":
            varr, vp, vs = ("buf", "ptr", "sum_v") if item["split"] == "ood" else ("arr", "p", "s")
            ln = 5 if item["split"] == "ood" else 4
            return f"#### {vp}={rng.randint(0, ln-1)}, {vs}={rng.randint(-10, 20)}, {varr}={[rng.randint(0, 10) for _ in range(ln)]}"
        vs = ("flg", "rx", "ry", "chk") if item["split"] == "ood" else ("mode", "u", "v", "h")
        return f"#### {vs[0]}={rng.randint(0,1)}, {vs[1]}={rng.randint(0,12)}, {vs[2]}={rng.randint(0,12)}, {vs[3]}={rng.randint(0,96)}"

    return {
        "empty": _empty,
        "const_zero": _const_zero,
        "const_yes": _const_yes,
        "const_q1_t": _const_q1_t,
        "const_q1_f": _const_q1_f,
        "echo_prompt": _echo_prompt,
        "random_valid_format": _random_valid_format,
    }


def run_self_test(base_seed: int = DEFAULT_BASE_SEED) -> dict[str, Any]:
    """Run comprehensive CPU-only self-test verifying all suite invariants."""
    t0 = time.perf_counter()

    # (a) Deterministic reproducibility across runs
    suite_a = build_suite(base_seed=base_seed)
    suite_b = build_suite(base_seed=base_seed)
    for sp in ("proxy", "dev", "val", "ood"):
        assert len(suite_a[sp]) == len(suite_b[sp]), f"Length mismatch on {sp}"
        for it_a, it_b in zip(suite_a[sp], suite_b[sp]):
            for key in ("id", "category", "subtype", "depth", "prompt", "expected"):
                assert it_a[key] == it_b[key], f"Non-deterministic {sp}/{it_a['id']}/{key}"
            assert not re.search(
                r"<(?:int|T\|F|SYM|STATE|name|row0)>", it_a["prompt"]
            ), f"Angle-bracket placeholder left in {it_a['id']}"

    # Check exact item counts & depth coverage
    dev_val_n = sum(
        DEV_VAL_COUNT_OVERRIDES.get((cat, d), 3)
        for cat in CATEGORIES
        for d in DEPTH_GRIDS[cat]
    )
    expected_counts = {
        "proxy": sum(len(v) for v in DEPTH_GRIDS.values()),  # 25
        "dev": dev_val_n,  # 72
        "val": dev_val_n,  # 72
        "ood": sum(sum(d.values()) for d in OOD_DEPTH_WEIGHTS.values()),  # 72
    }
    for sp, exp_n in expected_counts.items():
        assert len(suite_a[sp]) == exp_n, f"Split {sp}: expected {exp_n}, got {len(suite_a[sp])}"

    # (b) 0% prompt overlap across dev / val / ood
    norm_sets: dict[str, set[str]] = {}
    for sp in ("dev", "val", "ood"):
        prompts = [re.sub(r"\s+", " ", it["prompt"]).strip() for it in suite_a[sp]]
        assert len(prompts) == len(set(prompts)), f"Duplicate prompts inside {sp}"
        norm_sets[sp] = set(prompts)

    assert len(norm_sets["dev"] & norm_sets["val"]) == 0, "Prompt overlap dev vs val"
    assert len(norm_sets["dev"] & norm_sets["ood"]) == 0, "Prompt overlap dev vs ood"
    assert len(norm_sets["val"] & norm_sets["ood"]) == 0, "Prompt overlap val vs ood"

    # (c) Exact oracle verifier achieves 100.0% (both direct and noisy CoT)
    oracle_results: dict[str, float] = {}
    for sp in ("proxy", "dev", "val", "ood"):
        specs = suite_a[sp]
        direct_resps = [f"#### {it['expected']}" for it in specs]
        noisy_resps = [
            f"Reasoning step 1.\nIntermediate note.\n#### {it['expected']}" for it in specs
        ]
        rep_direct = score_predictions(specs, direct_resps, split_name=sp, include_dev_traces=True)
        rep_noisy = score_predictions(specs, noisy_resps, split_name=sp, include_dev_traces=False)
        assert rep_direct["accuracy"] == 1.0, f"Oracle direct failed on {sp}: {rep_direct['accuracy']}"
        assert rep_noisy["accuracy"] == 1.0, f"Oracle noisy failed on {sp}: {rep_noisy['accuracy']}"
        # Verify leakage rule: val/ood NEVER have traces even when include_dev_traces=True!
        if sp in {"val", "ood"}:
            assert "traces" not in rep_direct, f"Leakage: traces present on {sp}!"
        else:
            assert "traces" in rep_direct and len(rep_direct["traces"]) == len(specs)
        assert "traces" not in rep_noisy
        oracle_results[sp] = rep_direct["accuracy"]

    # (d) Naive / random / trivial predictors score < 2%
    trivial_scores: dict[str, float] = {}
    all_eval_specs = suite_a["dev"] + suite_a["val"] + suite_a["ood"]
    for name, pred_fn in _make_trivial_predictors(base_seed).items():
        resps = [pred_fn(it) for it in all_eval_specs]
        rep = score_predictions(all_eval_specs, resps, split_name="val", include_dev_traces=False)
        trivial_scores[name] = rep["accuracy"]
        assert rep["accuracy"] < 0.02, f"Trivial predictor {name!r} scored {rep['accuracy']} >= 2%!"

    # (e) Token lengths fit 4 GB VRAM context budget
    tokenizer = None
    base_tok_dir = ROOT / "models" / "base"
    if base_tok_dir.exists():
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(base_tok_dir), trust_remote_code=False)
        except Exception:
            tokenizer = None

    token_lengths: list[int] = []
    for sp in ("dev", "val", "ood"):
        for it in suite_a[sp]:
            formatted = format_prompt(tokenizer, it)
            if tokenizer is not None:
                toks = len(tokenizer(formatted, add_special_tokens=False)["input_ids"])
            else:
                toks = math.ceil(len(formatted) / 3.5)
            token_lengths.append(toks)
    max_prompt_tokens = max(token_lengths)
    mean_prompt_tokens = round(sum(token_lengths) / len(token_lengths), 2)
    # Must comfortably fit <= 4 GB VRAM budget alongside DEFAULT_MAX_NEW_TOKENS
    assert max_prompt_tokens <= 900, f"Max prompt tokens too large: {max_prompt_tokens}"

    # (f) Check PPL retention threshold & scaling-law metrics sanity
    ppl_ok = evaluate_ppl_retention(10.5, 10.0)
    ppl_fail = evaluate_ppl_retention(10.51, 10.0)
    assert ppl_ok["ppl_pass"] is True
    assert ppl_fail["ppl_pass"] is False

    # Check scaling-law curve on synthetic pass pattern (solve d <= 12, fail > 12)
    synth_specs = suite_a["dev"]
    synth_resps = [
        f"#### {it['expected']}" if it["depth"] <= 12 else "#### wrong"
        for it in synth_specs
    ]
    synth_rep = score_predictions(
        synth_specs,
        synth_resps,
        split_name="dev",
        baseline_accuracy=0.05,
        baseline_max_depth=3,
        baseline_depth_auc=10.0,
    )
    assert synth_rep["max_reliable_depth"] == 12
    assert synth_rep["multiplier_over_base"] is not None and synth_rep["multiplier_over_base"] > 10.0
    assert synth_rep["horizon_multiplier_over_base"] == 4.0
    assert synth_rep["auc_multiplier_over_base"] is not None and synth_rep["auc_multiplier_over_base"] > 0.0
    assert synth_rep["depth_auc"] > 0.0

    # Verify --baseline-report extraction across split="all" and single splits
    import tempfile

    mock_base = {
        "ppl": 14.5,
        "overall": {"accuracy": 0.06},
        "splits": {
            "dev": {"accuracy": 0.08, "max_reliable_depth": 3, "depth_auc": 1.2},
            "val": {"accuracy": 0.05, "max_reliable_depth": 2, "depth_auc": 0.9},
            "ood": {"accuracy": 0.05, "max_reliable_depth": 2, "depth_auc": 0.7},
        },
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(mock_base, tf)
        tf_path = Path(tf.name)
    try:
        ep_all, es_all, sb_all = _extract_baseline_metrics(tf_path, "all", None, None)
        assert ep_all == 14.5
        assert es_all == 0.06
        assert sb_all["val"]["max_reliable_depth"] == 2
        assert sb_all["ood"]["depth_auc"] == 0.7
        ep_val, es_val, _ = _extract_baseline_metrics(tf_path, "val", None, None)
        assert ep_val == 14.5 and es_val == 0.05
    finally:
        tf_path.unlink(missing_ok=True)

    # (g) Verify gpu_guard import & CALIBRATION_PARAGRAPHS read-only access
    guard = _load_gpu_guard()
    assert len(CALIBRATION_PARAGRAPHS) == 7
    assert isinstance(SYSTEM_PROMPT, str) and len(SYSTEM_PROMPT) > 20

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "counts": expected_counts,
        "depth_grid": {k: list(v) for k, v in DEPTH_GRIDS.items()},
        "oracle_accuracy": oracle_results,
        "trivial_predictor_accuracies": trivial_scores,
        "tokenizer_checked": tokenizer is not None,
        "max_prompt_tokens": max_prompt_tokens,
        "mean_prompt_tokens": mean_prompt_tokens,
        "max_total_ctx_budget": max_prompt_tokens + DEFAULT_MAX_NEW_TOKENS,
        "gpu_guard_native": guard["native"],
        "calibration_paragraphs_count": len(CALIBRATION_PARAGRAPHS),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hard, contamination-proof 5-10x reasoning & scaling-law benchmark suite."
    )
    parser.add_argument("--model-dir", default=None, help="Path to local HuggingFace model checkpoint.")
    parser.add_argument(
        "--device",
        default=DEFAULT_EVAL_DEVICE,
        choices=["auto", "cpu", "cuda"],
        help=f"Execution device (default: {DEFAULT_EVAL_DEVICE}).",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float32", "float16"],
        help="Inference dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--split",
        default="dev",
        choices=["proxy", "dev", "val", "ood", "all"],
        help="Evaluation split (default: dev).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"Max generated tokens per item (default: {DEFAULT_MAX_NEW_TOKENS}).",
    )
    parser.add_argument("--report-out", default=None, help="Optional JSON report output path.")
    parser.add_argument(
        "--include-dev-traces",
        action="store_true",
        help="Include per-item traces for dev/proxy only (never val/ood).",
    )
    parser.add_argument("--baseline-ppl", type=float, default=None, help="Baseline calibration PPL.")
    parser.add_argument("--baseline-score", type=float, default=None, help="Baseline overall accuracy (0..1).")
    parser.add_argument("--baseline-report", default=None, help="Optional baseline JSON report path.")
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="Base deterministic seed.")
    parser.add_argument("--skip-ppl", action="store_true", help="Skip calibration PPL computation.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only self-test verifying generators, splits, verifiers, and token budgets.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        result = run_self_test(base_seed=args.seed)
        if args.report_out:
            out_p = Path(args.report_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0

    if not args.model_dir:
        parser.error("--model-dir is required unless --self-test is specified.")

    report = run_evaluation(
        model_dir=args.model_dir,
        split=args.split,
        device=args.device,
        dtype_str=args.dtype,
        max_new_tokens=args.max_new_tokens,
        include_dev_traces=bool(args.include_dev_traces),
        baseline_ppl=args.baseline_ppl,
        baseline_score=args.baseline_score,
        baseline_report=args.baseline_report,
        base_seed=args.seed,
        skip_ppl=bool(args.skip_ppl),
    )
    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {
        "model_dir": report["model_dir"],
        "split": report["split"],
        "aborted": report["aborted"],
        "abort_reason": report["abort_reason"],
        "ppl": report.get("ppl"),
        "ppl_pass": report.get("ppl_pass"),
        "overall": report["overall"],
        "splits": {
            k: {
                "passed": v["passed"],
                "total": v["total"],
                "accuracy": v["accuracy"],
                "max_reliable_depth": v["max_reliable_depth"],
                "depth_auc": v["depth_auc"],
            }
            for k, v in report["splits"].items()
        },
        "elapsed_s": report["elapsed_s"],
        "peak_vram_gb": report["peak_vram_gb"],
    }
    print(json.dumps(summary, indent=2))
    return 1 if report["aborted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
