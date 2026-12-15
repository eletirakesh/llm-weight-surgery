"""Deterministic benchmark suite for 0.5B-scale reasoning & instruction evaluation.

Provides:
- Calibration perplexity over a fixed ~900-token multi-domain corpus.
- Stage 1 fast gate (PPL + 8 fast reasoning probes).
- Stage 2 full evaluation:
  - 24-item Dev Set (6 math, 6 logic, 6 state, 6 instruction) with full traces.
  - 16-item Held-Out Validation Set (4 per category) returning aggregate metrics ONLY.
- `get_dev_items()` and `format_prompt(tokenizer, item)` for dev-only diagnostics.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DEFAULT_EVAL_DEVICE,
    MAX_NEW_TOKENS_DEV,
    MAX_NEW_TOKENS_STAGE1,
    STAGE1_MAX_PPL_RATIO,
    configure_cpu_env,
    get_ram_stats,
)

CATEGORIES: tuple[str, ...] = ("math", "logic", "state", "instruction")

SYSTEM_PROMPT: str = (
    "You are a precise reasoning assistant. Be concise, write plain text "
    "without markdown headers or LaTeX, and follow the requested output format "
    "exactly."
)

# ---------------------------------------------------------------------------
# Fixed calibration perplexity corpus (~730 words / ~850-1000 tokens, 7 domains)
# ---------------------------------------------------------------------------
CALIBRATION_PARAGRAPHS: tuple[str, ...] = (
    # 1. Science / Thermodynamics
    (
        "In classical thermodynamics, the efficiency of an ideal Carnot heat engine "
        "depends strictly on the absolute temperatures of its hot and cold reservoirs, "
        "never on the specific working fluid chosen. Because real engines suffer from "
        "friction, turbulent mixing, and finite-rate heat conduction across nonzero "
        "temperature gradients, their entropy production is always positive. Statistical "
        "mechanics bridges this macroscopic irreversibility to microscopic dynamics by "
        "counting accessible phase-space microstates: macroscopic equilibrium corresponds "
        "to the overwhelmingly most probable macrostate, so spontaneous heat flow from a "
        "cooler body to a warmer one is not forbidden by time-symmetric equations of motion, "
        "merely suppressed by astronomical odds."
    ),
    # 2. Molecular Biology / Enzymology
    (
        "Enzymes accelerate biochemical reactions by stabilizing the high-energy "
        "transition state rather than altering the overall free-energy difference between "
        "substrates and products. Inside the active site, precisely positioned amino acid "
        "side chains donate or accept protons, shield partial charges, and exclude bulk "
        "water molecules that would otherwise raise the activation barrier. When a "
        "competitive inhibitor mimics the substrate geometry, it occupies the active site "
        "reversibly and increases the apparent Michaelis constant without changing the "
        "maximum catalytic turnover rate, whereas an allosteric regulator binds a distal "
        "pocket to shift the conformational equilibrium between tense and relaxed states."
    ),
    # 3. Mathematics Prose / Number Theory
    (
        "Euclid's proof of the infinitude of prime numbers proceeds by contradiction: "
        "multiplying any finite list of primes and adding one yields an integer whose "
        "smallest prime divisor cannot belong to the original list. While that argument "
        "guarantees that primes never run out, it reveals little about how thinly they "
        "are scattered along the number line. The prime number theorem refines this "
        "picture by showing that the count of primes up to a large threshold x grows "
        "asymptotically like x divided by the natural logarithm of x, linking discrete "
        "divisibility to the analytic behavior of the Riemann zeta function in the "
        "complex plane."
    ),
    # 4. Formal Logic & Epistemology
    (
        "Deductive validity concerns the structural relationship between premises and "
        "conclusion rather than the empirical truth of individual claims. An argument is "
        "valid if and only if no interpretation exists under which all premises hold "
        "while the conclusion fails. Consequently, a valid argument with a false premise "
        "can still yield a true conclusion by coincidence, whereas soundness requires both "
        "validity and true premises. In formal proof systems, contraposition transforms a "
        "conditional claim 'if P then Q' into the logically equivalent form 'if not Q then "
        "not P', whereas the converse 'if Q then P' is an invalid inference unless a "
        "biconditional holds."
    ),
    # 5. Code & Algorithm Reasoning
    (
        "Binary search achieves logarithmic lookup time on a sorted array by maintaining "
        "a closed or half-open interval invariant at every iteration. Setting mid equal to "
        "low plus (high - low) // 2 avoids integer overflow in fixed-width languages and "
        "ensures strict progress whenever the loop condition requires low < high. By "
        "contrast, an open-addressed hash table relies on a low load factor and a "
        "well-distributed probe sequence so that expected lookup remains constant time. "
        "When deletions occur in linear probing, marking vacated slots with tombstones "
        "prevents searches from terminating prematurely before reaching keys placed "
        "farther along the probe chain.\n"
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = lo + (hi - lo) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1"
    ),
    # 6. Distributed Systems & Networking
    (
        "Consensus protocols such as Raft separate leader election from log replication "
        "so that a cluster can tolerate crash failures without violating safety. Every "
        "term has at most one leader, elected only when a candidate's log is at least as "
        "up-to-date as a majority quorum of voters. Once a leader appends a client "
        "command to its local log and replicates that entry to a majority of followers, "
        "the entry becomes committed and can never be overwritten by future leaders. "
        "Network partitions may temporarily stall availability on the minority side, yet "
        "the quorum intersection property prevents split-brain divergent histories."
    ),
    # 7. Literary Narrative
    (
        "At dusk the mountain observatory smelled faintly of ozone, pine resin, and warm "
        "machine oil. Elena unlocked the control console while the steel shutter parted "
        "with a slow metallic groan, admitting a wedge of indigo sky already dusted with "
        "autumn stars. Beneath the dome, brass worm gears ticked steadily to counter the "
        "Earth's rotation, keeping the faint nebula centered on the spectrograph slit. "
        "She checked the barometer one last time, pulled her wool coat tighter around her "
        "shoulders, and began logging the first exposure of the long, cloudless night."
    ),
)


# ---------------------------------------------------------------------------
# Extraction & Programmatic Verifiers
# ---------------------------------------------------------------------------
def _extract_after_marker(response: str) -> tuple[str, str]:
    """Extract final answer token/clause using #### first, then explicit fallbacks."""
    text = response.strip()
    if not text:
        return "", "empty response"

    hash_matches = list(re.finditer(r"####\s*([^\n]+)", text))
    if hash_matches:
        extracted = hash_matches[-1].group(1).strip()
        return extracted, "marker:####"

    ans_matches = list(
        re.finditer(r"(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
    )
    if ans_matches:
        extracted = ans_matches[-1].group(1).strip()
        return extracted, "marker:answer"

    boxed_matches = list(re.finditer(r"\\boxed\{([^{}]+)\}", text))
    if boxed_matches:
        extracted = boxed_matches[-1].group(1).strip()
        return extracted, "marker:boxed"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        return lines[-1], "fallback:last_line"
    return "", "no extractable line"


def _clean_token(s: str) -> str:
    s = s.strip().strip("`").strip()
    s = re.sub(r"^\*+|\*+$", "", s).strip()
    if s.endswith(".") and not re.fullmatch(r"-?\d+\.\d*", s):
        s = s[:-1].strip()
    return s


def _verify_number(expected_val: float, tol: float = 1e-6) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        cand_clean = cand.replace(",", "").replace("$", "").replace("%", "").strip()
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", cand_clean)
        if not nums:
            return False, raw_ext, f"no numeric value in '{raw_ext}' ({src})"
        try:
            got = float(nums[-1])
        except ValueError:
            return False, raw_ext, f"unparseable float '{nums[-1]}' ({src})"
        ok = math.isfinite(got) and abs(got - expected_val) <= tol
        return ok, nums[-1], f"{src}; expected={expected_val}, got={got}"

    return _fn


def _verify_choice(
    expected: str,
    *,
    aliases: tuple[str, ...] = (),
    strip_parens: bool = True,
) -> Callable[[str], tuple[bool, str, str]]:
    allowed = {expected.lower(), *(a.lower() for a in aliases)}

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        if strip_parens:
            cand = re.sub(r"^[\(\[\'\"]+|[\)\]\'\"]+$", "", cand).strip()
        if len(expected) == 1 and expected.isalpha():
            cand_opt = re.sub(r"^(?:option|choice)\s+", "", cand, flags=re.IGNORECASE).strip()
            m = re.match(r"^\(?([A-Za-z])\)?(?:[\s:\.\-\)]|$)", cand_opt)
            if m:
                cand_norm = m.group(1).lower()
                ok = cand_norm in allowed
                return ok, m.group(1), f"{src}; expected={expected}, got={m.group(1)}"
        cand_norm = re.sub(r"\s+", " ", cand).lower()
        ok = cand_norm in allowed
        return ok, cand, f"{src}; expected={expected}, got={cand}"

    return _fn


def _verify_kv_ints(expected_map: dict[str, int]) -> Callable[[str], tuple[bool, str, str]]:
    exp_lower = {k.lower(): v for k, v in expected_map.items()}

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        pairs = re.findall(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*(-?\d+)", cand)
        if not pairs:
            return False, cand, f"{src}; no key=int pairs in '{cand}'"
        got = {k.lower(): int(v) for k, v in pairs}
        ok = got == exp_lower
        return ok, cand, f"{src}; expected={exp_lower}, got={got}"

    return _fn


def _verify_kv_strs(expected_map: dict[str, str]) -> Callable[[str], tuple[bool, str, str]]:
    exp_lower = {k.lower(): v.lower() for k, v in expected_map.items()}

    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        pairs = re.findall(r"([A-Za-z0-9_]+)\s*=\s*([A-Za-z]+)", cand)
        if not pairs:
            return False, cand, f"{src}; no key=str pairs in '{cand}'"
        got = {k.lower(): v.lower() for k, v in pairs}
        ok = got == exp_lower
        return ok, cand, f"{src}; expected={exp_lower}, got={got}"

    return _fn


def _verify_int_list(expected_list: list[int]) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        m = re.search(r"\[([^\[\]]*)\]", cand)
        target = m.group(1) if m else cand
        nums = re.findall(r"-?\d+", target)
        got = [int(x) for x in nums]
        ok = got == expected_list
        return ok, cand, f"{src}; expected={expected_list}, got={got}"

    return _fn


def _verify_stack_pair(expected_top: str, expected_count: int) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        m = re.search(r"([A-Za-z]+)\s*,\s*(\d+)", cand)
        if not m:
            return False, cand, f"{src}; expected '<top>,<count>', got '{cand}'"
        top, cnt = m.group(1).upper(), int(m.group(2))
        ok = top == expected_top.upper() and cnt == expected_count
        return ok, f"{top},{cnt}", f"{src}; expected=({expected_top},{expected_count}), got=({top},{cnt})"

    return _fn


def _verify_coord_dir(x: int, y: int, direction: str) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        m = re.search(
            r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*[,\s]+\s*(north|east|south|west)\b",
            cand,
            re.IGNORECASE,
        )
        if not m:
            return False, cand, f"{src}; could not parse '(x, y), Dir' from '{cand}'"
        gx, gy, gdir = int(m.group(1)), int(m.group(2)), m.group(3).lower()
        ok = gx == x and gy == y and gdir == direction.lower()
        return ok, m.group(0), f"{src}; expected=({x},{y},{direction}), got=({gx},{gy},{gdir})"

    return _fn


def _verify_money_books(money: int, books: int) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = _clean_token(raw_ext)
        m = re.search(r"\$?\s*(-?\d+)\s*,\s*(\d+)(?:\s*books?)?", cand, re.IGNORECASE)
        if not m:
            return False, cand, f"{src}; expected '$<money>, <books> books', got '{cand}'"
        gm, gb = int(m.group(1)), int(m.group(2))
        ok = gm == money and gb == books
        return ok, m.group(0), f"{src}; expected=({money},{books}), got=({gm},{gb})"

    return _fn


def _verify_exact_after_marker(expected_str: str) -> Callable[[str], tuple[bool, str, str]]:
    def _fn(response: str) -> tuple[bool, str, str]:
        raw_ext, src = _extract_after_marker(response)
        if not raw_ext:
            return False, "", f"missing answer ({src})"
        cand = raw_ext.strip().strip("`")
        if (cand.startswith('"') and cand.endswith('"')) or (
            cand.startswith("'") and cand.endswith("'")
        ):
            if len(cand) >= 2:
                cand = cand[1:-1]
        ok = cand == expected_str
        return ok, cand, f"{src}; expected={expected_str!r}, got={cand!r}"

    return _fn


# --- Strict Instruction-Following Verifiers (no #### fallback, check full response) ---

def _has_code_fence(text: str) -> bool:
    return "```" in text or "`" in text


def _verify_s1_inst_1(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    ok = raw == "APPLE, FIG, PEAR"
    return ok, raw[:120], f"expected='APPLE, FIG, PEAR', got={raw!r}"


def _verify_s1_inst_2(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, raw[:120], f"invalid JSON: {exc}"
    if not isinstance(obj, dict) or set(obj.keys()) != {"ok", "n"}:
        return False, raw[:120], f"wrong keys: {obj!r}"
    ok = type(obj["ok"]) is bool and obj["ok"] is True and type(obj["n"]) is int and obj["n"] == 3
    return ok, raw[:120], f"parsed={obj!r}"


def _verify_dev_inst_1(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, raw[:120], f"invalid JSON: {exc}"
    if not isinstance(obj, dict) or set(obj.keys()) != {"id", "ok", "tags"}:
        return False, raw[:120], f"wrong keys: {obj!r}"
    ok = (
        type(obj["id"]) is int
        and obj["id"] == 7
        and type(obj["ok"]) is bool
        and obj["ok"] is True
        and type(obj["tags"]) is list
        and obj["tags"] == ["a", "b"]
        and all(type(t) is str for t in obj["tags"])
    )
    return ok, raw[:120], f"parsed={obj!r}"


def _verify_dev_inst_2(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    ok = raw == "FIG, PEAR, PLUM"
    return ok, raw[:120], f"expected='FIG, PEAR, PLUM', got={raw!r}"


def _verify_dev_inst_3(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    lines = [ln.strip() for ln in raw.splitlines()]
    expected_lines = ["item,cost", "Bag,12", "Book,9", "Pen,3"]
    ok = lines == expected_lines
    return ok, raw[:120], f"lines={lines!r}"


def _verify_dev_inst_4(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw:
        return False, "", "empty response"
    if "\n" in raw or "\r" in raw:
        return False, raw[:120], "contains line breaks"
    if any(ch.isdigit() for ch in raw):
        return False, raw[:120], "contains digit"
    if "-" in raw:
        return False, raw[:120], "contains hyphen"
    words = raw.split()
    if len(words) != 6:
        return False, raw[:120], f"expected 6 words, got {len(words)}"
    ok = words[0] == "Green" and words[5] == "quietly."
    return ok, raw[:120], f"len={len(words)}, w1={words[0]!r}, w6={words[5]!r}"


def _verify_dev_inst_5(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    lines = raw.splitlines()
    expected = ["host=local", "mode=fast", "port=80"]
    ok = lines == expected
    return ok, raw[:120], f"lines={lines!r}"


def _verify_dev_inst_6(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw:
        return False, "", "empty response"
    if "e" in raw.lower():
        return False, raw[:120], "contains forbidden letter 'e'"
    lines = raw.splitlines()
    if len(lines) != 2:
        return False, raw[:120], f"expected 2 lines, got {len(lines)}"
    for idx, ln in enumerate(lines, start=1):
        if not ln.startswith("LOG: "):
            return False, raw[:120], f"line {idx} does not start with 'LOG: '"
        if not ln.endswith("."):
            return False, raw[:120], f"line {idx} does not end with '.'"
        body_words = ln[5:].strip().split()
        if len(body_words) < 2:
            return False, raw[:120], f"line {idx} has <2 words after 'LOG: '"
    return True, raw[:120], "both LOG lines valid and free of 'e'"


def _verify_val_inst_1(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, raw[:120], f"invalid JSON: {exc}"
    if not isinstance(obj, dict) or set(obj.keys()) != {"course", "units", "active"}:
        return False, raw[:120], f"wrong keys: {obj!r}"
    ok = (
        type(obj["course"]) is str
        and obj["course"] == "AI"
        and type(obj["units"]) is int
        and obj["units"] == 4
        and type(obj["active"]) is bool
        and obj["active"] is False
    )
    return ok, raw[:120], f"parsed={obj!r}"


def _verify_val_inst_2(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw or _has_code_fence(raw):
        return False, raw[:120], "empty or contains backticks"
    expected = "WEST | NORTH | EAST"
    ok = raw == expected
    return ok, raw[:120], f"expected={expected!r}, got={raw!r}"


def _verify_val_inst_3(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw:
        return False, "", "empty response"
    lines = raw.splitlines()
    if len(lines) != 2:
        return False, raw[:120], f"expected 2 lines, got {len(lines)}"
    for idx, ln in enumerate(lines, start=1):
        if not ln.startswith("- "):
            return False, raw[:120], f"line {idx} missing '- ' prefix"
        words = ln[2:].split()
        if len(words) != 4:
            return False, raw[:120], f"line {idx} expected 4 words, got {len(words)}"
        first_clean = re.sub(r"[^A-Za-z]", "", words[0])
        if not (len(first_clean) >= 2 and first_clean.isalpha() and first_clean.isupper() and words[0] == first_clean):
            return False, raw[:120], f"line {idx} first word '{words[0]}' not ALL UPPERCASE letters"
    return True, raw[:120], "both bullet lines valid"


def _verify_val_inst_4(response: str) -> tuple[bool, str, str]:
    raw = response.strip()
    if not raw:
        return False, "", "empty response"
    if "\n" in raw or "\r" in raw:
        return False, raw[:120], "contains line breaks"
    if re.search(r"\bboats?\b", raw, re.IGNORECASE):
        return False, raw[:120], "contains forbidden word 'boat'/'boats'"
    if not re.search(r"[.!?]$", raw):
        return False, raw[:120], "missing ending sentence punctuation"
    sentences = [s.strip() for s in re.split(r"[.!?]+", raw) if s.strip()]
    if len(sentences) != 2:
        return False, raw[:120], f"expected 2 sentences, got {len(sentences)}"
    has_3 = bool(re.search(r"(?<!\d)3(?!\d)", sentences[0]))
    has_9 = bool(re.search(r"(?<!\d)9(?!\d)", sentences[1]))
    ok = has_3 and has_9
    return ok, raw[:120], f"sentences=2, s1_has_3={has_3}, s2_has_9={has_9}"


# ---------------------------------------------------------------------------
# Item Definitions: Stage 1 (8), Dev (24), Held-Out Validation (16)
# ---------------------------------------------------------------------------
_STAGE1_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "s1_math_1",
        "category": "math",
        "prompt": (
            "A baker packs 6 muffins per box. He bakes 24 muffins in the morning and "
            "18 in the afternoon. How many full boxes can he pack? Write 2 short lines "
            "and end with `#### <number>`."
        ),
        "expected": "7",
        "verifier": _verify_number(7.0),
    },
    {
        "id": "s1_math_2",
        "category": "math",
        "prompt": (
            "A shirt costs $40. It is discounted by 25%, and then $5 tax is added. "
            "What is the final price in dollars? Write 2 short lines and end with `#### <number>`."
        ),
        "expected": "35",
        "verifier": _verify_number(35.0),
    },
    {
        "id": "s1_logic_1",
        "category": "logic",
        "prompt": (
            "Rule: If the alarm rings, the door is locked. Today the door is NOT locked. "
            "Did the alarm ring? Answer briefly and end with `#### YES` or `#### NO`."
        ),
        "expected": "NO",
        "verifier": _verify_choice("NO"),
    },
    {
        "id": "s1_logic_2",
        "category": "logic",
        "prompt": (
            "Three runners (Ana, Ben, Cleo) finish a race with no ties. Ben finishes "
            "before Cleo. Ana finishes before Ben. Who finished first? Answer briefly "
            "and end with `#### <name>`."
        ),
        "expected": "Ana",
        "verifier": _verify_choice("Ana"),
    },
    {
        "id": "s1_state_1",
        "category": "state",
        "prompt": (
            "Start with x = 5, y = 2.\n"
            "Step 1: x = x + y.\n"
            "Step 2: y = x * 2.\n"
            "Step 3: x = y - x.\n"
            "What are the final values of x and y? End with `#### x=<int>, y=<int>`."
        ),
        "expected": "x=7, y=14",
        "verifier": _verify_kv_ints({"x": 7, "y": 14}),
    },
    {
        "id": "s1_state_2",
        "category": "state",
        "prompt": (
            "A stack starts empty. Execute: PUSH A, PUSH B, POP, PUSH C. What is the top "
            "item on the stack, and how many items are in it? End with `#### <top>,<count>`."
        ),
        "expected": "C,2",
        "verifier": _verify_stack_pair("C", 2),
    },
    {
        "id": "s1_inst_1",
        "category": "instruction",
        "prompt": (
            "Convert these words to UPPERCASE and sort them alphabetically: `pear, apple, fig`. "
            "Output ONLY the sorted uppercase words separated by `, ` (comma and space), "
            "with no other text."
        ),
        "expected": "APPLE, FIG, PEAR",
        "verifier": _verify_s1_inst_1,
    },
    {
        "id": "s1_inst_2",
        "category": "instruction",
        "prompt": (
            'Output ONLY a single-line JSON object with NO backticks and NO extra text: '
            'keys "ok" (boolean true) and "n" (integer 3).'
        ),
        "expected": '{"ok": true, "n": 3}',
        "verifier": _verify_s1_inst_2,
    },
)

_DEV_SPECS: tuple[dict[str, Any], ...] = (
    # --- Dev Math (6) ---
    {
        "id": "dev_math_1",
        "category": "math",
        "prompt": (
            "A pump fills 12 liters per minute into a 180-liter tank. After running for "
            "5 minutes, how many more minutes are needed to fill the rest of the tank? "
            "Write 2-3 short lines and end with `#### <number>`."
        ),
        "expected": "10",
        "verifier": _verify_number(10.0),
    },
    {
        "id": "dev_math_2",
        "category": "math",
        "prompt": (
            "A $80 jacket is discounted by 20%, and then a coupon takes $6 off the sale "
            "price. What is the final price in dollars? Write 2-3 short lines and end with "
            "`#### <number>`."
        ),
        "expected": "58",
        "verifier": _verify_number(58.0),
    },
    {
        "id": "dev_math_3",
        "category": "math",
        "prompt": (
            "A class has 10 boys with an average score of 70 and 15 girls with an average "
            "score of 80. What is the average score of all 25 students? Write 2-3 short "
            "lines and end with `#### <number>`."
        ),
        "expected": "76",
        "verifier": _verify_number(76.0),
    },
    {
        "id": "dev_math_4",
        "category": "math",
        "prompt": (
            "Maya is 3 times as old as Leo. In 6 years, Maya will be twice as old as Leo. "
            "How old is Leo now? Write 2-3 short lines and end with `#### <number>`."
        ),
        "expected": "6",
        "verifier": _verify_number(6.0),
    },
    {
        "id": "dev_math_5",
        "category": "math",
        "prompt": (
            "A train travels 150 km at 60 km/h and then 90 km at 45 km/h. What is the total "
            "travel time in hours (exact decimal)? Write 2-3 short lines and end with "
            "`#### <number>`."
        ),
        "expected": "4.5",
        "verifier": _verify_number(4.5),
    },
    {
        "id": "dev_math_6",
        "category": "math",
        "prompt": (
            "Red and blue marbles are in a 3:5 ratio. There are 40 marbles in total. If 5 "
            "more red marbles are added, how many red marbles are there now? Write 2-3 short "
            "lines and end with `#### <number>`."
        ),
        "expected": "20",
        "verifier": _verify_number(20.0),
    },
    # --- Dev Logic (6) ---
    {
        "id": "dev_logic_1",
        "category": "logic",
        "prompt": (
            "On an island, Knights always tell the truth and Knaves always lie. Alice says: "
            "'Both Bob and I are Knaves.' Is Alice a Knight or a Knave, and what is Bob? "
            "Write 2 short lines and end with `#### Alice=<Knight|Knave>, Bob=<Knight|Knave>`."
        ),
        "expected": "Alice=Knave, Bob=Knight",
        "verifier": _verify_kv_strs({"Alice": "Knave", "Bob": "Knight"}),
    },
    {
        "id": "dev_logic_2",
        "category": "logic",
        "prompt": (
            "If the server restarts, the cache clears. If the cache clears, users are logged "
            "out. Today, users were NOT logged out. Did the server restart? Reason in 2 "
            "short lines and end with `#### YES` or `#### NO`."
        ),
        "expected": "NO",
        "verifier": _verify_choice("NO"),
    },
    {
        "id": "dev_logic_3",
        "category": "logic",
        "prompt": (
            "Four books (Art, Bio, Chem, Math) sit on a shelf from slot 1 (left) to 4 (right):\n"
            "- Math is at slot 4.\n"
            "- Bio is immediately to the left of Chem.\n"
            "- Art is at slot 1.\n"
            "Which book is at slot 3? Reason in 2 short lines and end with `#### <book>`."
        ),
        "expected": "Chem",
        "verifier": _verify_choice("Chem"),
    },
    {
        "id": "dev_logic_4",
        "category": "logic",
        "prompt": (
            "A prize is in one of Box 1, Box 2, or Box 3. Exactly ONE label is TRUE:\n"
            "- Box 1 label: 'The prize is in Box 2.'\n"
            "- Box 2 label: 'The prize is NOT in Box 2.'\n"
            "- Box 3 label: 'The prize is NOT in Box 1.'\n"
            "Which box holds the prize? Reason in 2 short lines and end with `#### Box <1|2|3>`."
        ),
        "expected": "Box 1",
        "verifier": _verify_choice("Box 1", aliases=("1",)),
    },
    {
        "id": "dev_logic_5",
        "category": "logic",
        "prompt": (
            "All oaks are trees. No tree has metal leaves. Which MUST be true?\n"
            "(A) Some oaks have metal leaves.\n"
            "(B) No oak has metal leaves.\n"
            "(C) All trees are oaks.\n"
            "(D) Some metal leaves are trees.\n"
            "End with `#### <A|B|C|D>`."
        ),
        "expected": "B",
        "verifier": _verify_choice("B"),
    },
    {
        "id": "dev_logic_6",
        "category": "logic",
        "prompt": (
            "Two switches (A, B) follow two rules:\n"
            "- If A is ON, then B is OFF.\n"
            "- At least one of A or B is ON.\n"
            "If B is ON today, can A be ON? End with `#### YES` or `#### NO`."
        ),
        "expected": "NO",
        "verifier": _verify_choice("NO"),
    },
    # --- Dev State Tracking (6) ---
    {
        "id": "dev_state_1",
        "category": "state",
        "prompt": (
            "Start with a = 4, b = 7.\n"
            "Step 1: a = a + 3.\n"
            "Step 2: If a >= b, set b = b * 2; else set b = b + 1.\n"
            "Step 3: Swap a and b.\n"
            "What are the final values? End with `#### a=<int>, b=<int>`."
        ),
        "expected": "a=14, b=7",
        "verifier": _verify_kv_ints({"a": 14, "b": 7}),
    },
    {
        "id": "dev_state_2",
        "category": "state",
        "prompt": (
            "A queue starts as [1, 2] (1 is front). Execute in order:\n"
            "1. ENQUEUE 3\n"
            "2. DEQUEUE (remove front)\n"
            "3. ENQUEUE 4\n"
            "4. DEQUEUE (remove front)\n"
            "What is the final queue? End with `#### [item1, item2, ...]`."
        ),
        "expected": "[3, 4]",
        "verifier": _verify_int_list([3, 4]),
    },
    {
        "id": "dev_state_3",
        "category": "state",
        "prompt": (
            "A robot starts at (0, 0) facing North (+y). East is +x. Execute:\n"
            "1. Move forward 3\n"
            "2. Turn right 90 degrees\n"
            "3. Move forward 5\n"
            "What are the final coordinates (x, y) and direction? "
            "End with `#### (<x>, <y>), <North|East|South|West>`."
        ),
        "expected": "(5, 3), East",
        "verifier": _verify_coord_dir(5, 3, "East"),
    },
    {
        "id": "dev_state_4",
        "category": "state",
        "prompt": (
            "Sam has $30 and 0 books.\n"
            "1. Buys 2 books for $7 each.\n"
            "2. Returns 1 book for a $7 refund.\n"
            "3. Buys 1 bookmark for $3 (not a book).\n"
            "How much money and how many books does Sam have now? "
            "End with `#### $<money>, <books> books`."
        ),
        "expected": "$20, 1 books",
        "verifier": _verify_money_books(20, 1),
    },
    {
        "id": "dev_state_5",
        "category": "state",
        "prompt": (
            "Three cups sit at positions 1, 2, 3: initially 1=Red, 2=Blue, 3=Green.\n"
            "1. Swap positions 1 and 2.\n"
            "2. Swap positions 2 and 3.\n"
            "3. Swap positions 1 and 3.\n"
            "What color is at each position? End with `#### 1=<color>, 2=<color>, 3=<color>`."
        ),
        "expected": "1=Red, 2=Green, 3=Blue",
        "verifier": _verify_kv_strs({"1": "Red", "2": "Green", "3": "Blue"}),
    },
    {
        "id": "dev_state_6",
        "category": "state",
        "prompt": (
            'Start with word "cat". Step 1: Append "s" to the end. Step 2: Prepend "my " to '
            'the start. Step 3: Replace "cat" with "dog". What is the final string? '
            "End with `#### <string>`."
        ),
        "expected": "my dogs",
        "verifier": _verify_exact_after_marker("my dogs"),
    },
    # --- Dev Instruction-Following (6) ---
    {
        "id": "dev_inst_1",
        "category": "instruction",
        "prompt": (
            'Output ONLY a single-line valid JSON object with NO backticks, NO markdown, '
            'and NO extra text. Keys: "id" (integer 7), "ok" (boolean true), "tags" (array ["a", "b"]).'
        ),
        "expected": '{"id": 7, "ok": true, "tags": ["a", "b"]}',
        "verifier": _verify_dev_inst_1,
    },
    {
        "id": "dev_inst_2",
        "category": "instruction",
        "prompt": (
            'Given the list: "pear, fig, apple, plum". Keep only words with 4 or fewer '
            "letters, convert to UPPERCASE, and sort alphabetically. Output ONLY the result "
            "as comma-space separated words (e.g. X, Y)."
        ),
        "expected": "FIG, PEAR, PLUM",
        "verifier": _verify_dev_inst_2,
    },
    {
        "id": "dev_inst_3",
        "category": "instruction",
        "prompt": (
            "Convert to plain CSV (NO backticks, NO extra text):\n"
            "Header: item,cost\n"
            "Rows sorted alphabetically by item:\n"
            "- Pen: 3\n"
            "- Book: 9\n"
            "- Bag: 12"
        ),
        "expected": "item,cost\nBag,12\nBook,9\nPen,3",
        "verifier": _verify_dev_inst_3,
    },
    {
        "id": "dev_inst_4",
        "category": "instruction",
        "prompt": (
            "Write a single sentence of EXACTLY 6 words (no digits, no hyphens, no line breaks).\n"
            "- Word 1 must be `Green` (exact case).\n"
            "- Word 6 must be `quietly.` (lowercase with a trailing period).\n"
            "Output ONLY that 6-word sentence."
        ),
        "expected": "<6 words: w1=Green, w6=quietly.>",
        "verifier": _verify_dev_inst_4,
    },
    {
        "id": "dev_inst_5",
        "category": "instruction",
        "prompt": (
            "Format into EXACTLY 3 plain lines `KEY=VALUE` (no spaces around `=`, "
            "no backticks, sorted alphabetically by KEY):\n"
            "- port: 80\n"
            "- host: local\n"
            "- mode: fast"
        ),
        "expected": "host=local\nmode=fast\nport=80",
        "verifier": _verify_dev_inst_5,
    },
    {
        "id": "dev_inst_6",
        "category": "instruction",
        "prompt": (
            "Write EXACTLY 2 lines.\n"
            "- Each line must start with `LOG: `\n"
            "- Each line must contain at least 2 words after `LOG: `.\n"
            "- Each line must end with a period `.`\n"
            "- Do NOT use the letter `e` or `E` anywhere in your response.\n"
            "Output ONLY those 2 lines."
        ),
        "expected": "<2 'LOG: ' lines (>=2 words each) ending with '.', no 'e'>",
        "verifier": _verify_dev_inst_6,
    },
)

_VAL_SPECS: tuple[dict[str, Any], ...] = (
    # --- Held-Out Val Math (4) ---
    {
        "id": "val_math_1",
        "category": "math",
        "prompt": (
            "An account starts with $500 and earns 10% interest each year, compounded once "
            "per year. What is the balance after 2 years? Write 2-3 short lines and end "
            "with `#### <number>`."
        ),
        "expected": "605",
        "verifier": _verify_number(605.0),
    },
    {
        "id": "val_math_2",
        "category": "math",
        "prompt": (
            "Printer A prints 30 pages per minute and Printer B prints 20 pages per minute. "
            "Working together, how many minutes do they need to print 250 pages? Write 2-3 "
            "short lines and end with `#### <number>`."
        ),
        "expected": "5",
        "verifier": _verify_number(5.0),
    },
    {
        "id": "val_math_3",
        "category": "math",
        "prompt": (
            "Among 30 students, 18 play soccer, 14 play tennis, and 5 play neither sport. "
            "How many students play BOTH sports? Write 2-3 short lines and end with `#### <number>`."
        ),
        "expected": "7",
        "verifier": _verify_number(7.0),
    },
    {
        "id": "val_math_4",
        "category": "math",
        "prompt": (
            "A rectangle has length equal to twice its width, and its perimeter is 36 cm. "
            "What is its area in square cm? Write 2-3 short lines and end with `#### <number>`."
        ),
        "expected": "72",
        "verifier": _verify_number(72.0),
    },
    # --- Held-Out Val Logic (4) ---
    {
        "id": "val_logic_1",
        "category": "logic",
        "prompt": (
            "Liam, Noah, and Owen each drink a different beverage (tea, coffee, juice):\n"
            "- Owen drinks tea.\n"
            "- Liam does not drink coffee.\n"
            "What does Noah drink? Answer briefly and end with `#### <tea|coffee|juice>`."
        ),
        "expected": "coffee",
        "verifier": _verify_choice("coffee"),
    },
    {
        "id": "val_logic_2",
        "category": "logic",
        "prompt": (
            "The claim 'Every package arrived intact' is FALSE. Which statement MUST be TRUE?\n"
            "(A) No package arrived intact.\n"
            "(B) At least one package did not arrive intact.\n"
            "(C) All packages were lost.\n"
            "(D) Exactly one package was damaged.\n"
            "End with `#### <A|B|C|D>`."
        ),
        "expected": "B",
        "verifier": _verify_choice("B"),
    },
    {
        "id": "val_logic_3",
        "category": "logic",
        "prompt": (
            "To unlock Task C, you need Task A. To unlock Task D, you need Task B and Task C. "
            "You have completed ONLY Task A and Task B. Which task can you unlock next right "
            "now? End with `#### <A|B|C|D>`."
        ),
        "expected": "C",
        "verifier": _verify_choice("C"),
    },
    {
        "id": "val_logic_4",
        "category": "logic",
        "prompt": (
            "Exactly one of three suspects (P, Q, R) took the key, and ONLY the thief is lying:\n"
            "- P says: 'Q took it.'\n"
            "- Q says: 'R did not take it.'\n"
            "- R says: 'I did not take it.'\n"
            "Who took the key? Reason in 2 short lines and end with `#### <P|Q|R>`."
        ),
        "expected": "P",
        "verifier": _verify_choice("P"),
    },
    # --- Held-Out Val State Tracking (4) ---
    {
        "id": "val_state_1",
        "category": "state",
        "prompt": (
            "Start with R1 = 3, R2 = 5.\n"
            "Step 1: R1 = R1 * 2.\n"
            "Step 2: R2 = R1 + R2.\n"
            "Step 3: R1 = R2 - 4.\n"
            "What are the final values? End with `#### R1=<int>, R2=<int>`."
        ),
        "expected": "R1=7, R2=11",
        "verifier": _verify_kv_ints({"R1": 7, "R2": 11}),
    },
    {
        "id": "val_state_2",
        "category": "state",
        "prompt": (
            "A light cycles GREEN -> YELLOW -> RED -> GREEN -> ... Starting at GREEN, "
            "advance 1 step, then 2 steps, then 1 step. What color is it now? "
            "End with `#### <GREEN|YELLOW|RED>`."
        ),
        "expected": "YELLOW",
        "verifier": _verify_choice("YELLOW"),
    },
    {
        "id": "val_state_3",
        "category": "state",
        "prompt": (
            "A list starts as [5]. Execute in order:\n"
            "1. APPEND_RIGHT 8\n"
            "2. APPEND_LEFT 2\n"
            "3. POP_RIGHT\n"
            "4. APPEND_RIGHT 4\n"
            "What is the final list? End with `#### [item1, item2, ...]`."
        ),
        "expected": "[2, 5, 4]",
        "verifier": _verify_int_list([2, 5, 4]),
    },
    {
        "id": "val_state_4",
        "category": "state",
        "prompt": (
            "An account starts at $50.\n"
            "1. Withdraw $30\n"
            "2. Withdraw $35 (if balance becomes negative, also subtract a $10 fee)\n"
            "3. Deposit $40\n"
            "What is the final balance in dollars? End with `#### $<int>` or `#### <int>`."
        ),
        "expected": "15",
        "verifier": _verify_number(15.0),
    },
    # --- Held-Out Val Instruction-Following (4) ---
    {
        "id": "val_inst_1",
        "category": "instruction",
        "prompt": (
            'Output ONLY a single-line valid JSON object with NO backticks, NO markdown, '
            'and NO extra text. Keys: "course" (string "AI"), "units" (integer 4), "active" (boolean false).'
        ),
        "expected": '{"course": "AI", "units": 4, "active": false}',
        "verifier": _verify_val_inst_1,
    },
    {
        "id": "val_inst_2",
        "category": "instruction",
        "prompt": (
            "Reverse the order of these three words and convert each to UPPERCASE: "
            "`east, north, west`. Output ONLY a single line with the three words separated "
            "by ` | ` (space, pipe, space), with no extra text."
        ),
        "expected": "WEST | NORTH | EAST",
        "verifier": _verify_val_inst_2,
    },
    {
        "id": "val_inst_3",
        "category": "instruction",
        "prompt": (
            "Write EXACTLY 2 bullet lines.\n"
            "- Each line must start with `- `\n"
            "- Each line must have EXACTLY 4 words after `- `.\n"
            "- The first word after `- ` on each line must be ALL UPPERCASE (at least 2 letters).\n"
            "Output ONLY those 2 lines."
        ),
        "expected": "<2 '- ' bullets, 4 words each, first word ALL CAPS>",
        "verifier": _verify_val_inst_3,
    },
    {
        "id": "val_inst_4",
        "category": "instruction",
        "prompt": (
            "Write EXACTLY 2 sentences on a single line about a harbor.\n"
            "- Sentence 1 must contain the digit `3`.\n"
            "- Sentence 2 must contain the digit `9`.\n"
            "- Do NOT use the word `boat` or `boats` (case-insensitive).\n"
            "Output ONLY those 2 sentences."
        ),
        "expected": "<2 sentences on 1 line, '3' in s1, '9' in s2, no 'boat'/'boats'>",
        "verifier": _verify_val_inst_4,
    },
)


# ---------------------------------------------------------------------------
# Public Helpers & Prompt Formatting
# ---------------------------------------------------------------------------
def get_dev_items() -> list[dict[str, Any]]:
    """Return a deep copy of ONLY the 24 Dev items (never validation items)."""
    return [
        {
            "id": spec["id"],
            "category": spec["category"],
            "prompt": spec["prompt"],
            "expected": spec["expected"],
        }
        for spec in _DEV_SPECS
    ]


def format_prompt(tokenizer: Any, item: dict[str, Any]) -> str:
    """Format an item prompt using the tokenizer's chat template when available."""
    user_prompt = str(item["prompt"])
    if (
        tokenizer is not None
        and getattr(tokenizer, "chat_template", None)
        and hasattr(tokenizer, "apply_chat_template")
    ):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"{SYSTEM_PROMPT}\n\n{user_prompt}\n\nResponse:\n"


# ---------------------------------------------------------------------------
# Evaluation Internals
# ---------------------------------------------------------------------------
def _init_by_category(specs: tuple[dict[str, Any], ...]) -> dict[str, dict[str, Any]]:
    counts: dict[str, int] = {}
    for spec in specs:
        cat = spec["category"]
        counts[cat] = counts.get(cat, 0) + 1
    return {
        cat: {"passed": 0, "total": total, "score": 0.0}
        for cat, total in counts.items()
    }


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
    raise ValueError(f"Unsupported device={device_spec!r}; expected one of ['auto', 'cpu', 'cuda']")


def _compute_calibration_ppl(model: Any, tokenizer: Any, torch_mod: Any, device: str = "cpu") -> float:
    """Compute teacher-forced chunked NLL perplexity across CALIBRATION_PARAGRAPHS."""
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
    if not math.isfinite(ppl):
        return float("inf")
    return round(ppl, 6)


def _generate_one(
    model: Any,
    tokenizer: Any,
    gen_config: Any,
    item: dict[str, Any],
    max_new_tokens: int,
    torch_mod: Any,
    device: str = "cpu",
) -> tuple[str, int]:
    prompt_text = format_prompt(tokenizer, item)
    has_chat_tmpl = bool(
        getattr(tokenizer, "chat_template", None)
        and hasattr(tokenizer, "apply_chat_template")
    )
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=not has_chat_tmpl,
    )
    input_len = int(inputs["input_ids"].shape[1])
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch_mod.inference_mode():
        output_ids = model.generate(
            **inputs,
            generation_config=gen_config,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    gen_ids = output_ids[0, input_len:].detach().cpu()
    gen_tokens = int(gen_ids.shape[0])
    response = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
    del inputs, output_ids, gen_ids
    return response, gen_tokens


def _evaluate_split(
    specs: tuple[dict[str, Any], ...],
    model: Any,
    tokenizer: Any,
    gen_config: Any,
    max_new_tokens: int,
    torch_mod: Any,
    *,
    capture_traces: bool,
    is_validation: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    split_t0 = time.perf_counter()
    by_category = _init_by_category(specs)
    total_passed = 0
    traces: list[dict[str, Any]] = []

    for spec in specs:
        item_t0 = time.perf_counter()
        response, gen_tokens = _generate_one(
            model, tokenizer, gen_config, spec, max_new_tokens, torch_mod, device=device
        )
        passed, extracted, detail = spec["verifier"](response)
        item_elapsed = round(time.perf_counter() - item_t0, 3)

        cat = spec["category"]
        if passed:
            total_passed += 1
            by_category[cat]["passed"] += 1

        if capture_traces and not is_validation:
            traces.append(
                {
                    "id": spec["id"],
                    "category": cat,
                    "prompt": spec["prompt"],
                    "expected": spec["expected"],
                    "response": response,
                    "extracted": extracted,
                    "passed": bool(passed),
                    "detail": detail,
                    "gen_tokens": gen_tokens,
                    "elapsed_s": item_elapsed,
                }
            )

    for cat_stats in by_category.values():
        cat_total = cat_stats["total"]
        cat_stats["score"] = round(cat_stats["passed"] / cat_total, 4) if cat_total else 0.0

    total_items = len(specs)
    result: dict[str, Any] = {
        "passed": total_passed,
        "total": total_items,
        "score": round(total_passed / total_items, 4) if total_items else 0.0,
        "by_category": by_category,
        "elapsed_s": round(time.perf_counter() - split_t0, 3),
    }
    if not is_validation:
        result["traces"] = traces
    return result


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


def run_benchmark(
    model_dir: str | Path,
    dtype_str: str = "float32",
    stage1_only: bool = False,
    baseline_ppl: float | None = None,
    baseline_stage1_passed: int | None = None,
    capture_dev_traces: bool = True,
    device: str = DEFAULT_EVAL_DEVICE,
) -> dict[str, Any]:
    """Run deterministic Stage 1 + Stage 2 benchmark on a local HuggingFace checkpoint."""
    run_t0 = time.perf_counter()
    configure_cpu_env(configure_torch=False)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    configure_cpu_env(configure_torch=True)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype_str={dtype_str!r}; expected one of {sorted(dtype_map)}")
    torch_dtype = dtype_map[dtype_str]
    target_device = _resolve_device(device, torch)
    model_path = str(model_dir)

    model = None
    tokenizer = None
    peak_rss_mb = get_ram_stats()["peak_rss_mb"]

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        if target_device != "cpu":
            model = model.to(target_device)
        model.eval()
        gen_config = _build_greedy_generation_config(model, tokenizer, GenerationConfig)
        peak_rss_mb = max(peak_rss_mb, get_ram_stats()["peak_rss_mb"])

        # --- Stage 1: Calibration PPL + Fast Probes ---
        ppl = _compute_calibration_ppl(model, tokenizer, torch, device=target_device)
        peak_rss_mb = max(peak_rss_mb, get_ram_stats()["peak_rss_mb"])

        aborted = False
        abort_reason: str | None = None

        if baseline_ppl is not None and not math.isfinite(ppl):
            aborted = True
            abort_reason = "Calibration PPL is non-finite (NaN/Inf)"
        elif baseline_ppl is not None and ppl > baseline_ppl * STAGE1_MAX_PPL_RATIO:
            aborted = True
            abort_reason = (
                f"Calibration PPL {ppl:.4f} exceeded limit "
                f"{baseline_ppl * STAGE1_MAX_PPL_RATIO:.4f} "
                f"(baseline={baseline_ppl:.4f}, ratio={STAGE1_MAX_PPL_RATIO})"
            )

        if aborted:
            stage1_res: dict[str, Any] = {
                "passed": 0,
                "total": len(_STAGE1_SPECS),
                "score": 0.0,
                "by_category": _init_by_category(_STAGE1_SPECS),
                "elapsed_s": 0.0,
                "traces": [],
            }
            return {
                "model_dir": model_path,
                "dtype": dtype_str,
                "device": target_device,
                "elapsed_s": round(time.perf_counter() - run_t0, 3),
                "peak_rss_mb": round(max(peak_rss_mb, get_ram_stats()["peak_rss_mb"]), 2),
                "aborted": True,
                "abort_reason": abort_reason,
                "ppl": ppl,
                "stage1": stage1_res,
                "dev": None,
                "val": None,
            }

        stage1_res = _evaluate_split(
            _STAGE1_SPECS,
            model,
            tokenizer,
            gen_config,
            MAX_NEW_TOKENS_STAGE1,
            torch,
            capture_traces=capture_dev_traces,
            is_validation=False,
            device=target_device,
        )
        peak_rss_mb = max(peak_rss_mb, get_ram_stats()["peak_rss_mb"])

        if (
            baseline_ppl is not None
            and baseline_stage1_passed is not None
            and baseline_stage1_passed >= 3
            and stage1_res["passed"] == 0
        ):
            aborted = True
            abort_reason = (
                f"Stage 1 passed 0/{stage1_res['total']} probes "
                f"(baseline passed {baseline_stage1_passed})"
            )

        if aborted or stage1_only:
            return {
                "model_dir": model_path,
                "dtype": dtype_str,
                "device": target_device,
                "elapsed_s": round(time.perf_counter() - run_t0, 3),
                "peak_rss_mb": round(max(peak_rss_mb, get_ram_stats()["peak_rss_mb"]), 2),
                "aborted": aborted,
                "abort_reason": abort_reason,
                "ppl": ppl,
                "stage1": stage1_res,
                "dev": None,
                "val": None,
            }

        # --- Stage 2: Dev (24) + Held-Out Validation (16, aggregate only) ---
        dev_res = _evaluate_split(
            _DEV_SPECS,
            model,
            tokenizer,
            gen_config,
            MAX_NEW_TOKENS_DEV,
            torch,
            capture_traces=capture_dev_traces,
            is_validation=False,
            device=target_device,
        )
        peak_rss_mb = max(peak_rss_mb, get_ram_stats()["peak_rss_mb"])

        val_res = _evaluate_split(
            _VAL_SPECS,
            model,
            tokenizer,
            gen_config,
            MAX_NEW_TOKENS_DEV,
            torch,
            capture_traces=False,
            is_validation=True,
            device=target_device,
        )
        peak_rss_mb = max(peak_rss_mb, get_ram_stats()["peak_rss_mb"])

        return {
            "model_dir": model_path,
            "dtype": dtype_str,
            "device": target_device,
            "elapsed_s": round(time.perf_counter() - run_t0, 3),
            "peak_rss_mb": round(max(peak_rss_mb, get_ram_stats()["peak_rss_mb"]), 2),
            "aborted": False,
            "abort_reason": None,
            "ppl": ppl,
            "stage1": stage1_res,
            "dev": dev_res,
            "val": val_res,
        }
    finally:
        del model
        del tokenizer
        gc.collect()
        if target_device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run deterministic benchmark suite on a local HuggingFace checkpoint."
    )
    parser.add_argument("--model-dir", required=True, help="Path to the model checkpoint directory.")
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="Inference dtype (default: float32).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_EVAL_DEVICE,
        choices=["auto", "cpu", "cuda"],
        help=f"Execution device (default: {DEFAULT_EVAL_DEVICE}).",
    )
    parser.add_argument("--stage1-only", action="store_true", help="Run only calibration PPL + Stage 1 probes.")
    parser.add_argument("--baseline-ppl", type=float, default=None, help="Baseline PPL for fast-abort gate.")
    parser.add_argument("--baseline-stage1", type=int, default=None, help="Baseline Stage 1 passed count.")
    parser.add_argument("--no-dev-traces", action="store_true", help="Disable capturing per-item dev traces.")
    parser.add_argument("--report-out", default=None, help="Optional JSON report output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_benchmark(
        model_dir=args.model_dir,
        dtype_str=args.dtype,
        stage1_only=bool(args.stage1_only),
        baseline_ppl=args.baseline_ppl,
        baseline_stage1_passed=args.baseline_stage1,
        capture_dev_traces=not bool(args.no_dev_traces),
        device=args.device,
    )
    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        "model_dir": report.get("model_dir"),
        "dtype": report.get("dtype"),
        "device": report.get("device"),
        "aborted": report.get("aborted"),
        "ppl": report.get("ppl"),
        "stage1": (report.get("stage1") or {}).get("passed"),
        "dev": (report.get("dev") or {}).get("passed") if report.get("dev") else None,
        "val": (report.get("val") or {}).get("passed") if report.get("val") else None,
        "elapsed_s": report.get("elapsed_s"),
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
