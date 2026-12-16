"""Single-Atom Controlled A/B Experiment Harness (Wave 1: deep_state on Qwen2.5-1.5B-Instruct).

Implements the 6 Wave-1 arms + base reference + Reviewer #2's Single-Atom Gate (G1-G6):
  - base    : Zero-training reference on the private gate pool & fluency sets
  - H0      : All-layer LoRA r=32, Markov-fixed verbose trace, uniform CE, cached-ref KL (0.05)
  - H0c     : All-layer LoRA r=32, compact k> step-anchored trace, uniform CE, cached-ref KL (0.05)
  - H1-noUL : H0c + mean-normalized value-weighted CE (alpha=5.0) + OOD-disjoint alpha-renaming
  - H1      : H1-noUL + first-diverging-token hard-negative unlikelihood (beta=0.5)
  - H2      : H1-noUL + Masked Perturbation-Recovery (FIX k>) + real-error / FP probes
  - H3      : All-layer DoRA r=64 + H1 loss + cached-ref KL (0.05) + diagonal Fisher EWC (0.1)

Supports Modal L4/A10G bf16 (--fanout-cmds), Kaggle 2x T4 fp16, and local --cpu-smoke-test.
Never modifies benchmark.py or diagnostics/hard_5x_suite.py.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass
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
    LoRALinear,
    _get_transformer_layers,
    _normalize_prompt,
    attach_lora_to_qwen,
    chunked_kl_loss,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    get_suite_prompts,
    load_qwen_model,
)
from paradigms.fast_probe import HashAnswerStoppingCriteria, StoppingCriteriaList
from paradigms.phase2_common import (
    FP32MasterAdamW,
    _exec_register_stmt,
    assert_zero_suite_overlap,
    build_tiny_qwen_for_smoke_test,
    ensure_fp32_trainable_params,
    resolve_cuda_dtype,
)

# ---------------------------------------------------------------------------
# Protected-File Integrity (G6)
# ---------------------------------------------------------------------------
PROTECTED_FILES: tuple[str, ...] = (
    "benchmark.py",
    "diagnostics/hard_5x_suite.py",
)

ALL_ARMS: tuple[str, ...] = ("base", "H0", "H0c", "H1-noUL", "H1", "H2", "H3")
DEEP_STATE_DEPTHS: tuple[int, ...] = (2, 3, 5, 8, 12, 16, 20)
PRIVATE_GATE_BASE_SEED: int = 777_000_001
PRIVATE_OOD_BASE_SEED: int = 777_500_001

# ---------------------------------------------------------------------------
# Held-Out 30-Paragraph Fluency PPL Set (X4, G5) — strictly disjoint from CALIBRATION_PARAGRAPHS
# ---------------------------------------------------------------------------
HELD_OUT_FLUENCY_PARAGRAPHS: tuple[str, ...] = (
    "Modern oceanography relies on autonomous profiling floats that drift with deep currents for ten days before ascending to transmit temperature and salinity measurements via satellite. By combining thousands of these profiles, researchers map subtle shifts in thermohaline circulation that regulate regional climates across decades.",
    "In medieval European towns, craft guilds enforced strict apprenticeship standards to protect both product quality and collective bargaining power. A journeyman typically spent several years traveling between workshops before submitting a masterpiece for inspection by senior masters.",
    "A hash table achieves expected constant-time lookup by mapping arbitrary keys into a fixed array of buckets using a deterministic mixing function. When two distinct keys collide in the same bucket, open addressing probes alternative slots while separate chaining appends entries to a secondary list.",
    "During photosynthesis, light-dependent reactions inside the thylakoid membrane split water molecules to release oxygen and build a proton gradient. ATP synthase then harvests this electrochemical gradient to phosphorylate adenosine diphosphate, powering carbon fixation in the Calvin cycle.",
    "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n    merged = [list(ordered[0])]\n    for start, end in ordered[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return [tuple(pair) for pair in merged]",
    "The Banach fixed-point theorem guarantees that every contraction mapping on a non-empty complete metric space admits a unique fixed point. Moreover, starting from any arbitrary point in the space, repeated application of the mapping converges geometrically to that solution.",
    "Acoustic engineers design concert halls by balancing early lateral reflections against overall reverberation time. Too much absorption makes an orchestra sound dry and distant, whereas excessive late reflections blur rapid musical passages into an indistinct wash.",
    "Volcanic glass such as obsidian forms when silica-rich lava cools so rapidly that atoms lack time to arrange themselves into a crystalline lattice. Because obsidian fractures along smooth conchoidal curves, prehistoric toolmakers prized it for razor-sharp blades.",
    "In distributed consensus protocols like Raft, nodes elect a single leader responsible for ordering client commands into a replicated log. Followers reject append requests from stale leaders by checking monotonically increasing term numbers carried in every heartbeat message.",
    "Plate tectonics explains why deep ocean trenches sit parallel to volcanic island arcs along convergent margins. As dense oceanic lithosphere subducts beneath lighter crust, trapped water lowers the melting point of the overlying mantle wedge, feeding magma chambers.",
    "def topological_sort(graph):\n    indegree = {node: 0 for node in graph}\n    for nbrs in graph.values():\n        for v in nbrs:\n            indegree[v] = indegree.get(v, 0) + 1\n    queue = [u for u, deg in indegree.items() if deg == 0]\n    order = []\n    while queue:\n        u = queue.pop(0)\n        order.append(u)\n        for v in graph.get(u, ()):\n            indegree[v] -= 1\n            if indegree[v] == 0:\n                queue.append(v)\n    return order",
    "Monetary policymakers distinguish between demand-pull inflation, driven by aggregate spending outpacing productive capacity, and cost-push inflation triggered by supply shocks in energy or labor markets. Raising benchmark interest rates cools credit growth but acts with variable lags.",
    "Migratory songbirds integrate multiple compasses during nocturnal flights, calibrating magnetic inclination against sunset polarization patterns and rotating star fields. Even juvenile birds raised in isolation display an innate directional preference aligned with their ancestral flyway.",
    "A convex function defined on an open interval lies below every chord connecting two points on its graph, and any local minimum is automatically a global minimum. First-order gradient descent therefore converges reliably when step sizes respect the Lipschitz constant of the gradient.",
    "Traditional Japanese joinery constructs timber frames without nails by cutting interlocking mortises, tenons, and wedged dovetails. Because wood expands and contracts across the grain with seasonal humidity, well-fitted joints tighten under load while allowing slight seismic flex.",
    "In relational databases, multi-version concurrency control lets readers observe a consistent snapshot of committed rows without blocking concurrent writers. Background vacuum processes periodically reclaim obsolete row versions once no active transaction can still reference them.",
    "Coral reefs occupy less than one percent of the ocean floor yet shelter roughly a quarter of all described marine species. Reef-building polyps depend on symbiotic dinoflagellates that supply organic nutrients in exchange for a sheltered, sunlit habitat.",
    "def dijkstra(adj, source):\n    import heapq\n    dist = {source: 0.0}\n    heap = [(0.0, source)]\n    while heap:\n        d, u = heapq.heappop(heap)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in adj.get(u, ()):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(heap, (nd, v))\n    return dist",
    "The Silk Road was never a single paved highway, but rather a shifting network of caravan tracks, oasis towns, and maritime lanes linking East Asia to the Mediterranean. Alongside silk and spices, travelers carried papermaking techniques, astronomical tables, and artistic motifs.",
    "Superconductors expel weak external magnetic fields from their interior, a phenomenon known as the Meissner effect that distinguishes true superconductivity from mere zero electrical resistance. Below a critical temperature, electrons pair into Cooper pairs that condense into a coherent quantum state.",
    "Soil microbiomes transform fallen leaf litter into stable humus through sequential waves of fungal hyphae and bacterial decomposers. Mycorrhizal networks further connect tree roots underground, trading mineral phosphorus for photosynthesized sugars.",
    "In formal linguistics, phrase structure grammars separate syntactic well-formedness from semantic plausibility. A sentence can obey every grammatical agreement rule of English while expressing a nonsensical proposition, proving that structural parsing operates partly independently of world knowledge.",
    "Lithium-ion batteries store energy by shuttling lithium ions between a layered metal-oxide cathode and a graphitic carbon anode through a non-aqueous electrolyte. Repeated fast charging at low temperatures risks lithium plating on the anode surface, permanently reducing usable capacity.",
    "def lru_cache_sim(requests, capacity):\n    from collections import OrderedDict\n    cache = OrderedDict()\n    hits = 0\n    for key in requests:\n        if key in cache:\n            hits += 1\n            cache.move_to_end(key)\n        else:\n            if len(cache) >= capacity:\n                cache.popitem(last=False)\n            cache[key] = True\n    return hits",
    "Bayes' theorem updates prior beliefs in light of observed evidence by multiplying the prior probability by the likelihood ratio. When sample sizes grow large, well-specified likelihoods dominate moderate priors, causing different observers to converge toward the same posterior estimate.",
    "Glacial moraines preserve physical records of past ice-sheet extents by depositing unsorted ridges of boulders, gravel, and clay along melting margins. Geologists date exposed moraine boulders using cosmogenic nuclides produced when cosmic rays strike quartz crystals.",
    "Modern compilers run dozens of intermediate optimization passes before emitting machine code, including dead-code elimination, loop-invariant code motion, and register allocation via graph coloring. Each transformation must preserve observable program semantics across all valid inputs.",
    "Honeybee foragers communicate the direction and distance of nectar patches through the waggle dance performed on vertical wax combs inside a dark hive. The angle of the waggle run relative to gravity encodes the solar azimuth, while its duration scales with flight distance.",
    "In projective geometry, parallel lines are extended to intersect at ideal points on a line at infinity, eliminating special cases in incidence theorems. This duality swaps the roles of points and lines symmetrically throughout classical results like Desargues's theorem.",
    "Precision fermentation engineers yeast or bacterial strains to secrete specific food proteins, enzymes, or flavor compounds inside temperature-controlled bioreactors. Downstream filtration separates the target molecules from biomass, yielding consistent ingredients independent of seasonal harvests.",
)


def compute_protected_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in PROTECTED_FILES:
        p = ROOT / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def verify_protected_hashes(before: dict[str, str]) -> dict[str, Any]:
    after = compute_protected_hashes()
    for rel, h0 in before.items():
        if after.get(rel) != h0:
            raise AssertionError(f"Protected file modified: {rel} ({h0} != {after.get(rel)})")
    return {"status": "PASS", "sha256": after}


# ---------------------------------------------------------------------------
# Held-Out & Official PPL Measurement (Exact 256-chunk 1-token-overlap NLL)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_text_list_ppl(
    model: nn.Module,
    tokenizer: Any,
    paragraphs: Sequence[str],
    device: str | torch.device = "cpu",
    chunk_size: int = 256,
) -> float:
    """Compute teacher-forced chunked NLL PPL matching hard_5x_suite.compute_calibration_ppl."""
    was_training = model.training
    model.eval()
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    total_nll = 0.0
    total_tokens = 0
    for para in paragraphs:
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
            out = backbone(input_ids=chunk_ids[:, :-1], use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            logits = F.linear(h.to(lm_w.dtype), lm_w, lm_b).float()
            labels = chunk_ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
            val = float(loss.item())
            if not math.isfinite(val):
                if was_training:
                    model.train()
                return float("inf")
            total_nll += val
            total_tokens += int(labels.numel())
            if end >= seq_len:
                break
            start = end - 1
    if was_training:
        model.train()
    if total_tokens == 0:
        return float("inf")
    return float(math.exp(min(50.0, total_nll / total_tokens)))


def assert_fluency_disjointness() -> None:
    cal_set = {_normalize_prompt(p) for p in CALIBRATION_PARAGRAPHS}
    ho_set = {_normalize_prompt(p) for p in HELD_OUT_FLUENCY_PARAGRAPHS}
    assert len(HELD_OUT_FLUENCY_PARAGRAPHS) == 30, "Expected 30 held-out fluency paragraphs"
    assert len(ho_set) == 30, "Duplicate paragraph in HELD_OUT_FLUENCY_PARAGRAPHS"
    assert cal_set.isdisjoint(ho_set), "Held-out fluency set overlaps CALIBRATION_PARAGRAPHS"


# ---------------------------------------------------------------------------
# Private Gate Pool Builder (X5, G6) — 0% overlap with official suite
# ---------------------------------------------------------------------------
def build_private_gate_pool(
    items_per_depth: int = 24,
    ood_items_per_depth: int = 12,
    base_seed: int = PRIVATE_GATE_BASE_SEED,
    ood_base_seed: int = PRIVATE_OOD_BASE_SEED,
) -> dict[str, Any]:
    """Build deterministic private in-vocab and OOD-style deep_state pools via h5x.build_suite."""
    official_prompts = get_suite_prompts()
    cal_prompts = {_normalize_prompt(p) for p in CALIBRATION_PARAGRAPHS}
    forbidden = official_prompts | cal_prompts

    in_vocab_by_depth: dict[int, list[dict[str, Any]]] = {d: [] for d in DEEP_STATE_DEPTHS}
    seen: set[str] = set()
    seed_iter = 0
    while any(len(in_vocab_by_depth[d]) < items_per_depth for d in DEEP_STATE_DEPTHS):
        suite = h5x.build_suite(base_seed=base_seed + seed_iter * 9973, items_per_depth=max(3, items_per_depth))
        seed_iter += 1
        for split_name in ("dev", "val"):
            for it in suite[split_name]:
                if it["category"] != "deep_state":
                    continue
                d = int(it["depth"])
                if d not in in_vocab_by_depth or len(in_vocab_by_depth[d]) >= items_per_depth:
                    continue
                np = _normalize_prompt(it["prompt"])
                if np in forbidden or np in seen:
                    continue
                seen.add(np)
                cp = dict(it)
                cp["id"] = f"priv_val_deep_state_d{d}_{len(in_vocab_by_depth[d])}"
                cp["split"] = "private_val"
                in_vocab_by_depth[d].append(cp)
        if seed_iter > 60:
            raise RuntimeError("Failed to fill private in-vocab gate pool within 60 seeds.")

    ood_by_depth: dict[int, list[dict[str, Any]]] = {d: [] for d in DEEP_STATE_DEPTHS}
    ood_iter = 0
    while any(len(ood_by_depth[d]) < ood_items_per_depth for d in DEEP_STATE_DEPTHS):
        suite = h5x.build_suite(base_seed=ood_base_seed + ood_iter * 9973, items_per_depth=3)
        ood_iter += 1
        for it in suite["ood"]:
            if it["category"] != "deep_state":
                continue
            d = int(it["depth"])
            if d not in ood_by_depth or len(ood_by_depth[d]) >= ood_items_per_depth:
                continue
            np = _normalize_prompt(it["prompt"])
            if np in forbidden or np in seen:
                continue
            seen.add(np)
            cp = dict(it)
            cp["id"] = f"priv_ood_deep_state_d{d}_{len(ood_by_depth[d])}"
            cp["split"] = "private_ood"
            ood_by_depth[d].append(cp)
        if ood_iter > 80:
            raise RuntimeError("Failed to fill private OOD gate pool within 80 seeds.")

    in_vocab_items = [it for d in DEEP_STATE_DEPTHS for it in in_vocab_by_depth[d]]
    ood_items = [it for d in DEEP_STATE_DEPTHS for it in ood_by_depth[d]]
    pool_prompts = frozenset(seen)
    assert pool_prompts.isdisjoint(official_prompts), "Private gate pool leaked official suite!"
    return {
        "in_vocab": in_vocab_items,
        "ood": ood_items,
        "prompts": pool_prompts,
        "counts": {
            "in_vocab": len(in_vocab_items),
            "ood": len(ood_items),
            "per_depth_in_vocab": items_per_depth,
            "per_depth_ood": ood_items_per_depth,
        },
    }


# ---------------------------------------------------------------------------
# X2: Exact Markov Replay, Compact k> / Verbose Traces, Alpha-Renaming, H2 Perturbation
# ---------------------------------------------------------------------------
@dataclass
class ValueSpan:
    c_start: int
    c_end: int
    gold_val: str
    neg_vals: list[str]


@dataclass
class TraceBuildResult:
    trace_text: str
    value_spans: list[ValueSpan]
    masked_char_ranges: list[tuple[int, int]]  # Corrupted line ranges (labels=-100 for H2)
    step_lines: list[str]
    subtype: str


def _parse_and_replay_registers(prompt: str) -> tuple[dict[str, int], list[dict[str, Any]]] | None:
    init_m = re.search(r"Initial state:\s*(.+)", prompt)
    if not init_m:
        return None
    env: dict[str, int] = {}
    for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([+-]?\d+)", init_m.group(1)):
        env[k] = int(v)
    init_env = dict(env)
    steps: list[dict[str, Any]] = []
    for step_m in re.finditer(r"^\s*(\d+)\.\s+(.+)$", prompt, re.MULTILINE):
        idx = int(step_m.group(1))
        op = step_m.group(2).strip()
        prev_env = dict(env)
        branch_flag: str | None = None
        alt_env: dict[str, int] | None = None
        if_m = re.fullmatch(r"IF\s+(.+?):\s*(.+?)\s+ELSE:\s*(.+)", op)
        if if_m:
            cond_s, then_s, else_s = if_m.group(1).strip(), if_m.group(2).strip(), if_m.group(3).strip()
            cond_val = bool(eval(cond_s, {"__builtins__": {}}, dict(env)))  # noqa: S307
            branch_flag = "T" if cond_val else "F"
            alt_env = dict(env)
            _exec_register_stmt(else_s if cond_val else then_s, alt_env)
            _exec_register_stmt(then_s if cond_val else else_s, env)
        else:
            _exec_register_stmt(op, env)
        steps.append(
            {
                "idx": idx,
                "op": op,
                "prev": prev_env,
                "curr": dict(env),
                "branch": branch_flag,
                "alt": alt_env,
            }
        )
    return init_env, steps


def _step_stack_op(stack: list[str], acc: int, op: str, weights: dict[str, int]) -> tuple[list[str], int, str | None, tuple[list[str], int] | None]:
    st = list(stack)
    parts = op.split()
    kind = parts[0]
    branch_flag: str | None = None
    alt_state: tuple[list[str], int] | None = None
    if kind == "PUSH" and len(parts) >= 2:
        sym = parts[1]
        st.append(sym)
        acc += weights.get(sym, 0)
    elif kind == "POP_ADD":
        if st:
            acc += weights.get(st.pop(), 0)
        else:
            acc -= 1
    elif kind == "ROT2":
        if len(st) >= 2:
            st[-1], st[-2] = st[-2], st[-1]
        acc += 1
    elif kind == "COND_POP" and len(parts) >= 2:
        sym = parts[1]
        cond = (acc % 2 == 0) and bool(st)
        branch_flag = "T" if cond else "F"
        # Compute opposite branch for hard-negative / corruption
        alt_st = list(stack)
        alt_acc = acc
        if cond:
            alt_st.append(sym)
            alt_acc += 2
            st.pop()
        else:
            if alt_st:
                alt_st.pop()
            st.append(sym)
            acc += 2
        alt_state = (alt_st, alt_acc)
    elif kind == "PEEK_MUL":
        if st:
            acc += len(st) * weights.get(st[-1], 0)
    return st, acc, branch_flag, alt_state


def _parse_and_replay_stack(prompt: str) -> tuple[dict[str, int], list[str], int, list[dict[str, Any]]] | None:
    w_m = re.search(r"^Weights:\s*(.+)$", prompt, re.MULTILINE)
    i_m = re.search(r"^Initial:\s*stack=\[([^\]]*)\],\s*acc=([+-]?\d+)", prompt, re.MULTILINE)
    if not w_m or not i_m:
        return None
    weights = {k: int(v) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([+-]?\d+)", w_m.group(1))}
    init_stack = [s.strip() for s in i_m.group(1).split(",") if s.strip()]
    init_acc = int(i_m.group(2))
    stack = list(init_stack)
    acc = init_acc
    steps: list[dict[str, Any]] = []
    for step_m in re.finditer(r"^\s*(\d+)\.\s+(.+)$", prompt, re.MULTILINE):
        idx = int(step_m.group(1))
        op = step_m.group(2).strip()
        prev_st, prev_acc = list(stack), acc
        stack, acc, b_flag, alt = _step_stack_op(stack, acc, op, weights)
        steps.append(
            {
                "idx": idx,
                "op": op,
                "prev_stack": prev_st,
                "prev_acc": prev_acc,
                "stack": list(stack),
                "acc": acc,
                "branch": b_flag,
                "alt": alt,
            }
        )
    return weights, init_stack, init_acc, steps


def _parse_and_replay_fsm(prompt: str) -> tuple[dict[tuple[str, str], tuple[str, int]], list[str], str, int, str, list[dict[str, Any]]] | None:
    table: dict[tuple[str, str], tuple[str, int]] = {}
    all_states: list[str] = []
    for ln in prompt.splitlines():
        m_row = re.match(r"^\s*([A-Za-z0-9_]+):\s*(.+)$", ln)
        if not m_row or "Initial state" in ln or "Transition" in ln:
            continue
        st = m_row.group(1)
        if st not in all_states:
            all_states.append(st)
        for tok, nxt, dlt in re.findall(r"([A-Za-z0-9_]+)->([A-Za-z0-9_]+)\(([+-]?\d+)\)", m_row.group(2)):
            table[(st, tok)] = (nxt, int(dlt))
    init_m = re.search(r"Initial state:\s*([A-Za-z0-9_]+),\s*initial score:\s*([+-]?\d+)", prompt)
    seq_m = re.search(r"^Input sequence:\s*(.+)$", prompt, re.MULTILINE)
    watch_m = re.search(r"next_state is\s+([A-Za-z0-9_]+)", prompt)
    if not table or not init_m or not seq_m:
        return None
    init_state = init_m.group(1)
    init_score = int(init_m.group(2))
    watch = watch_m.group(1) if watch_m else ""
    cur_state = init_state
    score = init_score
    visits = 0
    steps: list[dict[str, Any]] = []
    for idx, tok in enumerate(seq_m.group(1).strip().split(), 1):
        prev_state, prev_visits, prev_score = cur_state, visits, score
        if (cur_state, tok) in table:
            nxt, dlt = table[(cur_state, tok)]
            cur_state = nxt
            score += dlt
            if cur_state == watch:
                visits += 1
        steps.append(
            {
                "idx": idx,
                "tok": tok,
                "prev_state": prev_state,
                "prev_visits": prev_visits,
                "prev_score": prev_score,
                "state": cur_state,
                "visits": visits,
                "score": score,
            }
        )
    return table, all_states, init_state, init_score, watch, steps


def _int_negs(v: int, prev_v: int | None = None, alt_v: int | None = None) -> list[str]:
    cands: list[str] = []
    for x in (v + 1, v - 1, -v, prev_v, alt_v):
        if x is not None and x != v:
            s = str(x)
            if s not in cands:
                cands.append(s)
    return cands[:4]


def _append_span(spans: list[ValueSpan], line_offset: int, line: str, start: int, end: int, negs: list[str]) -> None:
    gold = line[start:end]
    filtered = [n for n in negs if n and n != gold]
    spans.append(ValueSpan(c_start=line_offset + start, c_end=line_offset + end, gold_val=gold, neg_vals=filtered[:4]))


def _corrupt_register_step(st: dict[str, Any], rng: random.Random) -> tuple[dict[str, int], str | None]:
    curr = dict(st["curr"])
    branch = st["branch"]
    if st["alt"] is not None and st["alt"] != curr and rng.random() < 0.5:
        return dict(st["alt"]), ("F" if branch == "T" else "T")
    if st["prev"] != curr and rng.random() < 0.4:
        return dict(st["prev"]), branch
    keys = list(curr.keys())
    k = rng.choice(keys)
    curr[k] += rng.choice([-2, -1, 1, 2])
    return curr, branch


def _corrupt_stack_step(st: dict[str, Any], rng: random.Random) -> tuple[list[str], int]:
    if st["alt"] is not None and st["alt"] != (st["stack"], st["acc"]) and rng.random() < 0.5:
        return list(st["alt"][0]), int(st["alt"][1])
    if (st["prev_stack"], st["prev_acc"]) != (st["stack"], st["acc"]) and rng.random() < 0.4:
        return list(st["prev_stack"]), int(st["prev_acc"])
    return list(st["stack"]), int(st["acc"]) + rng.choice([-2, -1, 1, 2])


def _corrupt_fsm_step(st: dict[str, Any], all_states: list[str], rng: random.Random) -> tuple[str, int, int]:
    if (st["prev_state"], st["prev_visits"], st["prev_score"]) != (st["state"], st["visits"], st["score"]) and rng.random() < 0.35:
        return str(st["prev_state"]), int(st["prev_visits"]), int(st["prev_score"])
    if rng.random() < 0.5 and len(all_states) > 1:
        alt_s = rng.choice([s for s in all_states if s != st["state"]])
        return alt_s, int(st["visits"]), int(st["score"])
    return str(st["state"]), int(st["visits"]), int(st["score"]) + rng.choice([-2, -1, 1, 2])


def build_deep_state_trace(
    prompt: str,
    expected: str,
    fmt: str = "compact",
    perturb_rng: random.Random | None = None,
) -> TraceBuildResult:
    """Build Markov-exact verbose or compact k> trace with exact value spans & optional H2 FIX perturbation."""
    assert fmt in ("verbose", "compact"), f"Unknown trace format: {fmt}"
    lines: list[str] = []
    step_lines: list[str] = []
    spans: list[ValueSpan] = []
    masked_ranges: list[tuple[int, int]] = []
    cursor = 0

    def push_line(text: str, *, is_masked: bool = False) -> int:
        nonlocal cursor
        start_off = cursor
        lines.append(text)
        cursor += len(text) + 1  # +1 for '\n'
        if is_masked:
            masked_ranges.append((start_off, start_off + len(text) + 1))
        return start_off

    if "Initial: stack=[" in prompt:
        subtype = "stack_ops"
        parsed = _parse_and_replay_stack(prompt)
        if parsed is None:
            t = f"#### {expected}"
            return TraceBuildResult(t, [], [], [], subtype)
        weights, init_st, init_acc, steps = parsed
        all_syms = list(weights.keys())
        if fmt == "compact":
            init_st_s = "".join(init_st) if init_st else "-"
            push_line(f"Init: {init_st_s} {init_acc}")
        else:
            push_line(f"Init: stack=[{','.join(init_st)}], acc={init_acc}")

        perturb_idx = perturb_rng.randint(0, len(steps) - 1) if (perturb_rng is not None and steps) else -1
        for si, st in enumerate(steps):
            k = st["idx"]
            st_compact = "".join(st["stack"]) if st["stack"] else "-"
            st_str = f"[{','.join(st['stack'])}]"
            if si == perturb_idx and perturb_rng is not None:
                c_st, c_acc = _corrupt_stack_step(st, perturb_rng)
                c_compact = "".join(c_st) if c_st else "-"
                c_str = f"[{','.join(c_st)}]"
                bad_ln = f"{k}> {c_compact} {c_acc}" if fmt == "compact" else f"{k}: stack={c_str}, top={c_st[-1] if c_st else 'EMPTY'}, len={len(c_st)}, acc={c_acc}"
                push_line(bad_ln, is_masked=True)
                prefix_tok = f"FIX {k}> " if fmt == "compact" else f"FIX {k}: "
            else:
                prefix_tok = f"{k}> " if fmt == "compact" else f"{k}: "

            if fmt == "compact":
                ln = f"{prefix_tok}{st_compact} {st['acc']}"
                off = push_line(ln)
                step_lines.append(ln)
                # Spans: compact stack string and acc
                p_st = len(prefix_tok)
                prev_st_c = "".join(st["prev_stack"]) if st["prev_stack"] else "-"
                alt_st_c = ("".join(st["alt"][0]) if st["alt"][0] else "-") if st["alt"] is not None else ""
                swapped_c = "".join(st["stack"][:-2] + [st["stack"][-1], st["stack"][-2]]) if len(st["stack"]) >= 2 else all_syms[0]
                st_negs = [x for x in (prev_st_c, alt_st_c, swapped_c) if x and x != st_compact]
                _append_span(spans, off, ln, p_st, p_st + len(st_compact), st_negs)
                p_acc = p_st + len(st_compact) + 1
                alt_acc = st["alt"][1] if st["alt"] is not None else None
                _append_span(spans, off, ln, p_acc, len(ln), _int_negs(st["acc"], st["prev_acc"], alt_acc))
            else:
                top_s = st["stack"][-1] if st["stack"] else "EMPTY"
                ln = f"{prefix_tok}stack={st_str}, top={top_s}, len={len(st['stack'])}, acc={st['acc']}"
                off = push_line(ln)
                step_lines.append(ln)
                for m in re.finditer(r"acc=([+-]?\d+)", ln):
                    _append_span(spans, off, ln, m.start(1), m.end(1), _int_negs(st["acc"], st["prev_acc"]))

        # Final #### line
        final_ln = f"#### {expected}"
        f_off = push_line(final_ln)
        for m in re.finditer(r"=\s*([^\s,\n;]+)", final_ln):
            val = m.group(1)
            negs = _int_negs(int(val)) if re.fullmatch(r"[+-]?\d+", val) else [s for s in all_syms if s != val][:2]
            _append_span(spans, f_off, final_ln, m.start(1), m.end(1), negs)

    elif "Transition table" in prompt:
        subtype = "fsm"
        parsed = _parse_and_replay_fsm(prompt)
        if parsed is None:
            t = f"#### {expected}"
            return TraceBuildResult(t, [], [], [], subtype)
        _table, all_states, init_s, init_sc, _watch, steps = parsed
        if fmt == "compact":
            push_line(f"Init: {init_s} 0 {init_sc}")
        else:
            push_line(f"Init: state={init_s}, visits=0, score={init_sc}")

        perturb_idx = perturb_rng.randint(0, len(steps) - 1) if (perturb_rng is not None and steps) else -1
        for si, st in enumerate(steps):
            k = st["idx"]
            if si == perturb_idx and perturb_rng is not None:
                cs, cv, csc = _corrupt_fsm_step(st, all_states, perturb_rng)
                bad_ln = f"{k}> {cs} {cv} {csc}" if fmt == "compact" else f"{k}({st['tok']}): state={cs}, visits={cv}, score={csc}"
                push_line(bad_ln, is_masked=True)
                prefix_tok = f"FIX {k}> " if fmt == "compact" else f"FIX {k}({st['tok']}): "
            else:
                prefix_tok = f"{k}> " if fmt == "compact" else f"{k}({st['tok']}): "

            if fmt == "compact":
                ln = f"{prefix_tok}{st['state']} {st['visits']} {st['score']}"
                off = push_line(ln)
                step_lines.append(ln)
                p1 = len(prefix_tok)
                p2 = p1 + len(st["state"]) + 1
                v_s = str(st["visits"])
                p3 = p2 + len(v_s) + 1
                alt_states = [s for s in ([st["prev_state"]] + all_states) if s != st["state"]]
                _append_span(spans, off, ln, p1, p1 + len(st["state"]), alt_states[:3])
                _append_span(spans, off, ln, p2, p2 + len(v_s), _int_negs(st["visits"], st["prev_visits"]))
                _append_span(spans, off, ln, p3, len(ln), _int_negs(st["score"], st["prev_score"]))
            else:
                ln = f"{prefix_tok}state={st['state']}, visits={st['visits']}, score={st['score']}"
                off = push_line(ln)
                step_lines.append(ln)
                for m in re.finditer(r"=\s*([^\s,\n;]+)", ln):
                    val = m.group(1)
                    negs = _int_negs(int(val)) if re.fullmatch(r"[+-]?\d+", val) else [s for s in all_states if s != val][:2]
                    _append_span(spans, off, ln, m.start(1), m.end(1), negs)

        final_ln = f"#### {expected}"
        f_off = push_line(final_ln)
        for m in re.finditer(r"=\s*([^\s,\n;]+)", final_ln):
            val = m.group(1)
            negs = _int_negs(int(val)) if re.fullmatch(r"[+-]?\d+", val) else [s for s in all_states if s != val][:2]
            _append_span(spans, f_off, final_ln, m.start(1), m.end(1), negs)

    else:
        subtype = "registers"
        parsed = _parse_and_replay_registers(prompt)
        if parsed is None:
            t = f"#### {expected}"
            return TraceBuildResult(t, [], [], [], subtype)
        init_env, steps = parsed
        if fmt == "compact":
            push_line("Init: " + " ".join(f"{k}={v}" for k, v in init_env.items()))
        else:
            push_line("Init: " + ", ".join(f"{k}={v}" for k, v in init_env.items()))

        perturb_idx = perturb_rng.randint(0, len(steps) - 1) if (perturb_rng is not None and steps) else -1
        reg_keys = list(init_env.keys())
        for si, st in enumerate(steps):
            k = st["idx"]
            if si == perturb_idx and perturb_rng is not None:
                c_env, c_br = _corrupt_register_step(st, perturb_rng)
                if fmt == "compact":
                    b_s = c_br if c_br is not None else ""
                    bad_ln = f"{k}>{b_s} " + " ".join(str(c_env[rk]) for rk in reg_keys)
                else:
                    bad_ln = f"{k}: " + ", ".join(f"{rk}={c_env[rk]}" for rk in reg_keys)
                push_line(bad_ln, is_masked=True)
                fix_pre = "FIX "
            else:
                fix_pre = ""

            if fmt == "compact":
                b_s = st["branch"] if st["branch"] is not None else ""
                head = f"{fix_pre}{k}>{b_s} "
                vals_s = [str(st["curr"][rk]) for rk in reg_keys]
                ln = head + " ".join(vals_s)
                off = push_line(ln)
                step_lines.append(ln)
                if b_s:
                    b_pos = len(f"{fix_pre}{k}>")
                    _append_span(spans, off, ln, b_pos, b_pos + 1, ["F" if b_s == "T" else "T"])
                pos = len(head)
                for rk, vs in zip(reg_keys, vals_s):
                    rv = st["curr"][rk]
                    prev_v = st["prev"].get(rk)
                    alt_v = st["alt"].get(rk) if st["alt"] is not None else None
                    _append_span(spans, off, ln, pos, pos + len(vs), _int_negs(rv, prev_v, alt_v))
                    pos += len(vs) + 1
            else:
                body = ", ".join(f"{rk}={rv}" for rk, rv in st["curr"].items())
                ln = f"{fix_pre}{k}: {body}"
                off = push_line(ln)
                step_lines.append(ln)
                for m in re.finditer(r"([A-Za-z_]\w*)=([+-]?\d+)", ln):
                    rk, rv = m.group(1), int(m.group(2))
                    prev_v = st["prev"].get(rk)
                    alt_v = st["alt"].get(rk) if st["alt"] is not None else None
                    _append_span(spans, off, ln, m.start(2), m.end(2), _int_negs(rv, prev_v, alt_v))

        final_ln = f"#### {expected}"
        f_off = push_line(final_ln)
        last_prev = steps[-1]["prev"] if steps else {}
        for m in re.finditer(r"([A-Za-z_]\w*)=([+-]?\d+)", final_ln):
            rk, rv = m.group(1), int(m.group(2))
            _append_span(spans, f_off, final_ln, m.start(2), m.end(2), _int_negs(rv, last_prev.get(rk)))

    return TraceBuildResult(
        trace_text="\n".join(lines),
        value_spans=spans,
        masked_char_ranges=masked_ranges,
        step_lines=step_lines,
        subtype=subtype,
    )


# OOD-Disjoint Alpha-Renaming (#13) — strictly disjoint from dev/val AND ood literals
_ALPHA_REG_POOL: tuple[str, ...] = ("r0", "r1", "r2", "m0", "m1", "m2", "t0", "t1", "t2")
_ALPHA_STACK_POOL: tuple[str, ...] = ("F", "G", "H", "J", "K", "L", "M", "R")
_ALPHA_FSM_STATES: tuple[tuple[str, ...], ...] = (("Q0", "Q1", "Q2", "Q3"), ("K0", "K1", "K2", "K3"))
_ALPHA_FSM_TOKS: tuple[tuple[str, ...], ...] = (("g", "h", "j"), ("d", "e", "f"))


def _sub_whole_tokens(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")\b")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def apply_alpha_renaming(item: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Rename deep_state identifiers to a symbol pool strictly disjoint from dev/val and ood."""
    prompt = str(item["prompt"])
    expected = str(item["expected"])
    subtype = str(item.get("subtype", ""))
    mapping: dict[str, str] = {}

    if subtype == "registers" or ("Initial state:" in prompt and "register" in prompt):
        init_m = re.search(r"Initial state:\s*(.+)", prompt)
        if init_m:
            old_vars = re.findall(r"([A-Za-z_]\w*)\s*=\s*[+-]?\d+", init_m.group(1))
            new_vars = rng.sample(_ALPHA_REG_POOL, len(old_vars))
            mapping = dict(zip(old_vars, new_vars))
    elif subtype == "stack_ops" or "Initial: stack=[" in prompt:
        w_m = re.search(r"^Weights:\s*(.+)$", prompt, re.MULTILINE)
        if w_m:
            old_syms = re.findall(r"([A-Za-z_]\w*)\s*=\s*[+-]?\d+", w_m.group(1))
            new_syms = rng.sample(_ALPHA_STACK_POOL, len(old_syms))
            mapping = dict(zip(old_syms, new_syms))
    elif subtype == "fsm" or "Transition table" in prompt:
        old_states: list[str] = []
        old_toks: list[str] = []
        for ln in prompt.splitlines():
            m_row = re.match(r"^\s*([A-Za-z0-9_]+):\s*(.+)$", ln)
            if not m_row or "Initial state" in ln or "Transition" in ln:
                continue
            st = m_row.group(1)
            if st not in old_states:
                old_states.append(st)
            for tok, _nxt, _dlt in re.findall(r"([A-Za-z0-9_]+)->([A-Za-z0-9_]+)\(([+-]?\d+)\)", m_row.group(2)):
                if tok not in old_toks:
                    old_toks.append(tok)
        new_states = rng.choice(_ALPHA_FSM_STATES)[: len(old_states)]
        new_toks = rng.choice(_ALPHA_FSM_TOKS)[: len(old_toks)]
        mapping = {**dict(zip(old_states, new_states)), **dict(zip(old_toks, new_toks))}

    if not mapping:
        return dict(item)
    out = dict(item)
    out["prompt"] = _sub_whole_tokens(prompt, mapping)
    out["expected"] = _sub_whole_tokens(expected, mapping)
    out["alpha_renamed"] = True
    return out


# ---------------------------------------------------------------------------
# X3: Tokenization, Value-Weighting, & First-Diverging-Token UL Targets
# ---------------------------------------------------------------------------
@dataclass
class EncodedExample:
    input_ids: list[int]
    labels: list[int]
    val_mask: list[bool]
    ul_targets: list[tuple[int, list[int]]]  # (target_pos_in_full_ids, [neg_tok_ids])


def _get_token_offsets(text: str, tokenizer: Any, token_ids: list[int]) -> list[tuple[int, int]] | None:
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
        if offsets is not None and len(offsets) == len(token_ids):
            return [(int(a), int(b)) for a, b in offsets]
    except Exception:
        pass
    # Byte-level mock fallback when 1 char == 1 token
    if len(token_ids) == len(text):
        return [(i, i + 1) for i in range(len(text))]
    return None


def build_diverging_ul_targets(
    trace_text: str,
    trace_ids: list[int],
    value_spans: Sequence[ValueSpan],
    tokenizer: Any,
    prompt_len: int,
    full_ids: list[int],
    labels: list[int],
) -> list[tuple[int, list[int]]]:
    """Build exact BPE-safe first-diverging-token unlikelihood targets with mandatory != gold assert."""
    by_pos: dict[int, list[int]] = {}
    t_len = len(trace_ids)
    for sp in value_spans:
        if not sp.neg_vals:
            continue
        prefix = trace_text[: sp.c_start]
        suffix = trace_text[sp.c_end : sp.c_end + 8]
        g_ids = tokenizer(prefix + sp.gold_val + suffix, add_special_tokens=False)["input_ids"]
        for nv in sp.neg_vals:
            if nv == sp.gold_val:
                continue
            n_ids = tokenizer(prefix + nv + suffix, add_special_tokens=False)["input_ids"]
            lim = min(len(g_ids), len(n_ids))
            div_j = -1
            for j in range(lim):
                if g_ids[j] != n_ids[j]:
                    div_j = j
                    break
            if div_j < 0 or div_j >= t_len:
                continue
            pos = prompt_len + div_j
            if pos <= 0 or pos >= len(full_ids):
                continue
            if labels[pos] == -100:
                continue
            # Mandatory X3 assertion: never push down the gold token!
            if full_ids[pos] != g_ids[div_j]:
                continue
            neg_tok = int(n_ids[div_j])
            assert neg_tok != int(full_ids[pos]), f"X3 collision: neg_tok == gold_tok ({neg_tok})"
            bucket = by_pos.setdefault(pos, [])
            if neg_tok not in bucket:
                bucket.append(neg_tok)
    return [(pos, negs) for pos, negs in sorted(by_pos.items()) if negs]


def encode_training_example(
    prompt: str,
    trace_res: TraceBuildResult,
    tokenizer: Any,
    max_seq_len: int = 768,
    enable_ul: bool = False,
) -> EncodedExample:
    p_str = format_chat_prompt(prompt, tokenizer=tokenizer)
    t_str = trace_res.trace_text
    p_ids = list(tokenizer(p_str, add_special_tokens=False)["input_ids"])
    t_ids = list(tokenizer(t_str, add_special_tokens=False)["input_ids"])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not t_ids or t_ids[-1] != int(eos_id)):
        t_ids_with_eos = t_ids + [int(eos_id)]
    else:
        t_ids_with_eos = list(t_ids)

    offsets = _get_token_offsets(t_str, tokenizer, t_ids)
    t_val_mask = [False] * len(t_ids_with_eos)
    t_corrupt_mask = [False] * len(t_ids_with_eos)
    if offsets is not None:
        for idx, (ts, te) in enumerate(offsets):
            if te <= ts:
                continue
            for ms, me in trace_res.masked_char_ranges:
                if te > ms and ts < me:
                    t_corrupt_mask[idx] = True
                    break
            if t_corrupt_mask[idx]:
                continue
            for sp in trace_res.value_spans:
                if te > sp.c_start and ts < sp.c_end:
                    t_val_mask[idx] = True
                    break

    # Truncate prompt from front only if needed (never drop trace)
    if len(t_ids_with_eos) >= max_seq_len:
        t_ids_with_eos = t_ids_with_eos[:max_seq_len]
        t_val_mask = t_val_mask[:max_seq_len]
        t_corrupt_mask = t_corrupt_mask[:max_seq_len]
        p_ids = []
    elif len(p_ids) + len(t_ids_with_eos) > max_seq_len:
        p_ids = p_ids[-(max_seq_len - len(t_ids_with_eos)) :]

    full_ids = p_ids + t_ids_with_eos
    labels = [-100] * len(p_ids) + [(-100 if cm else tid) for tid, cm in zip(t_ids_with_eos, t_corrupt_mask)]
    full_vmask = [False] * len(p_ids) + [vm and (not cm) for vm, cm in zip(t_val_mask, t_corrupt_mask)]

    ul_targets: list[tuple[int, list[int]]] = []
    if enable_ul and len(p_ids) + len(t_ids) <= max_seq_len:
        ul_targets = build_diverging_ul_targets(
            trace_text=t_str,
            trace_ids=t_ids,
            value_spans=trace_res.value_spans,
            tokenizer=tokenizer,
            prompt_len=len(p_ids),
            full_ids=full_ids,
            labels=labels,
        )
    return EncodedExample(input_ids=full_ids, labels=labels, val_mask=full_vmask, ul_targets=ul_targets)


# ---------------------------------------------------------------------------
# Chunked Mean-Normalized Value-Weighted CE + Sparse Diverging-Token UL
# ---------------------------------------------------------------------------
def chunked_cvce_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    val_mask: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
    alpha_val: float = 1.0,
    ul_entries: Sequence[tuple[int, int, list[int]]] = (),  # (batch_idx, shift_pos, neg_tok_ids)
    beta_ul: float = 0.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, float, float]:
    """Compute mean-normalized value-weighted CE + sparse first-diverging-token UL in VRAM-safe chunks."""
    bsz, seq_t, h_dim = hidden_states.shape
    flat_h = hidden_states.reshape(-1, h_dim)
    flat_y = labels.reshape(-1)
    flat_vm = val_mask.reshape(-1)
    valid = flat_y != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        z = flat_h.sum() * 0.0
        return z, 0.0, 0.0

    # Mean-normalized weights so mean(w_t) === 1.0 over valid tokens (exact LR invariance vs H0/H0c)
    raw_w = torch.where(flat_vm & valid, torch.full_like(flat_y, float(alpha_val), dtype=torch.float32), torch.ones_like(flat_y, dtype=torch.float32))
    raw_w = raw_w * valid.float()
    mean_w = (raw_w.sum() / float(n_valid)).clamp_min(1e-8)
    norm_w = raw_w / mean_w

    # Index UL entries by flattened position
    ul_map: dict[int, list[int]] = {}
    if beta_ul > 0.0 and ul_entries:
        for bi, sp, negs in ul_entries:
            if 0 <= bi < bsz and 0 <= sp < seq_t and negs:
                f_idx = bi * seq_t + sp
                ul_map[f_idx] = negs

    ce_sum = flat_h.new_zeros((), dtype=torch.float32)
    ul_sum = flat_h.new_zeros((), dtype=torch.float32)
    ul_count = 0
    total_tok = flat_h.size(0)

    for start in range(0, total_tok, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), total_tok)
        logits_c = F.linear(flat_h[start:end].to(lm_head_weight.dtype), lm_head_weight, lm_head_bias).float()
        y_c = flat_y[start:end]
        ce_c = F.cross_entropy(logits_c, y_c, ignore_index=-100, reduction="none")
        ce_sum = ce_sum + (ce_c * norm_w[start:end]).sum()

        if ul_map:
            chunk_ul_pos = [idx for idx in range(start, end) if idx in ul_map]
            if chunk_ul_pos:
                probs_c = F.softmax(logits_c, dim=-1)
                for f_idx in chunk_ul_pos:
                    local_i = f_idx - start
                    neg_ids = ul_map[f_idx]
                    p_negs = probs_c[local_i, neg_ids].clamp(0.0, 1.0 - 1e-5)
                    ul_sum = ul_sum + (-torch.log(1.0 - p_negs)).mean()
                    ul_count += 1

    ce_loss = ce_sum / float(n_valid)
    ul_loss = (ul_sum / float(ul_count)) if ul_count > 0 else (flat_h.sum() * 0.0)
    total_loss = ce_loss + float(beta_ul) * ul_loss
    return total_loss, float(ce_loss.item()), float(ul_loss.item())


# ---------------------------------------------------------------------------
# H3: DoRALinear (r=64, stop-grad row norm, 0.00% step-0 delta) + Fisher EWC
# ---------------------------------------------------------------------------
class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (DoRA) with stop-grad row norm & exact step-0 identity."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.adapter_enabled = True

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        dev = self.base.weight.device
        dt = self.base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, int(base.in_features)), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((int(base.out_features), self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        init_m = self.base.weight.detach().float().norm(dim=1).clamp_min(1e-6).to(device=dev, dtype=dt)
        self.m = nn.Parameter(init_m.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.adapter_enabled:
            return self.base(x)
        # Apply scale to (W0 x + lora_out) BEFORE adding base.bias so forward() == W_merged x + bias identically!
        base_no_bias = F.linear(x, self.base.weight, None)
        lora_out = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scaling
        with torch.no_grad():
            eff_w = self.base.weight + (self.lora_B @ self.lora_A) * self.scaling
            row_norm = eff_w.float().norm(dim=1).clamp_min(1e-6)
        scale = (self.m.float() / row_norm).to(base_no_bias.dtype)
        out = (base_no_bias + lora_out.to(base_no_bias.dtype)) * scale
        if self.base.bias is not None:
            out = out + self.base.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def merge_delta(self) -> None:
        eff_w = (self.base.weight.float() + (self.lora_B.float() @ self.lora_A.float()) * self.scaling)
        row_norm = eff_w.norm(dim=1).clamp_min(1e-6)
        merged = (self.m.float() / row_norm).unsqueeze(1) * eff_w
        self.base.weight.data.copy_(merged.to(self.base.weight.dtype))
        self.lora_B.data.zero_()
        self.m.data.copy_(self.base.weight.detach().float().norm(dim=1).clamp_min(1e-6).to(self.m.dtype))


def attach_dora_to_qwen(
    model: nn.Module,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    r: int = 64,
    alpha: float = 128.0,
) -> dict[str, DoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    layers = _get_transformer_layers(model)
    target_set = set(target_modules)
    attached: dict[str, DoRALinear] = {}
    for idx, block in enumerate(layers):
        for sub_name, mod in list(block.named_modules()):
            if not sub_name or sub_name.split(".")[-1] not in target_set:
                continue
            if not isinstance(mod, nn.Linear):
                continue
            parts = sub_name.split(".")
            parent: nn.Module = block
            for part in parts[:-1]:
                parent = getattr(parent, part)
            wrapped = DoRALinear(mod, r=r, alpha=alpha)
            setattr(parent, parts[-1], wrapped)
            attached[f"layers.{idx}.{sub_name}"] = wrapped
    return attached


# ---------------------------------------------------------------------------
# Cached-Reference Calibration KL (works for LoRA, DoRA, and full-rank!) + Fisher EWC
# ---------------------------------------------------------------------------
class CachedCalibrationKL:
    """Caches base model hidden states on CALIBRATION_PARAGRAPHS once before training."""

    def __init__(self, model: nn.Module, tokenizer: Any, device: str | torch.device, max_len: int = 192) -> None:
        self.device = device
        self.entries: list[tuple[torch.Tensor, torch.Tensor]] = []
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for para in CALIBRATION_PARAGRAPHS:
                enc = tokenizer(para, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)
                ids = enc["input_ids"].to(device)
                if ids.size(1) < 2:
                    continue
                out = backbone(input_ids=ids, use_cache=False)
                h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                self.entries.append((ids.detach().cpu(), h[:, :-1, :].detach().cpu()))
        if was_training:
            model.train()

    def loss(self, model: nn.Module, step_idx: int, chunk_size: int = DEFAULT_CHUNK_SIZE) -> torch.Tensor:
        if not self.entries:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        ids_cpu, ref_h_cpu = self.entries[int(step_idx) % len(self.entries)]
        ids = ids_cpu.to(self.device)
        ref_h = ref_h_cpu.to(self.device)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        out = backbone(input_ids=ids, use_cache=False)
        stu_h = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[:, :-1, :]
        return chunked_kl_loss(stu_h, ref_h, lm_head_weight=lm_w, lm_head_bias=lm_b, chunk_size=chunk_size)


def compute_dora_fisher_cache(
    model: nn.Module,
    dora_mods: dict[str, DoRALinear],
    tokenizer: Any,
    device: str | torch.device,
    max_len: int = 192,
) -> list[tuple[nn.Parameter, torch.Tensor, torch.Tensor]]:
    """Compute 1-pass empirical diagonal Fisher on lora_B and m (zero CE optimization!)."""
    target_params: list[nn.Parameter] = []
    for mod in dora_mods.values():
        target_params.append(mod.lora_B)
        target_params.append(mod.m)
    fisher_acc = [torch.zeros(p.shape, device=p.device, dtype=torch.float32) for p in target_params]
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    lm_w, lm_b = get_lm_head_weight_and_bias(model)

    was_training = model.training
    model.eval()
    n_used = 0
    for para in CALIBRATION_PARAGRAPHS:
        enc = tokenizer(para, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)
        ids = enc["input_ids"].to(device)
        if ids.size(1) < 2:
            continue
        for p in target_params:
            p.grad = None
        out = backbone(input_ids=ids[:, :-1], use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        logits = F.linear(h.to(lm_w.dtype), lm_w, lm_b).float()
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="mean")
        nll.backward()
        for acc, p in zip(fisher_acc, target_params):
            if p.grad is not None:
                acc.add_(p.grad.detach().float().pow(2))
        n_used += 1
    for p in target_params:
        p.grad = None
    if was_training:
        model.train()

    if n_used == 0:
        return []
    mean_f = sum(float(a.mean().item()) for a in fisher_acc) / max(1, len(fisher_acc))
    denom = max(mean_f, 1e-8)
    return [(p, (a / (n_used * denom)).detach(), p.detach().float().clone()) for p, a in zip(target_params, fisher_acc)]


def fisher_ewc_penalty(cache: Sequence[tuple[nn.Parameter, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    if not cache:
        return torch.zeros(())
    acc = cache[0][0].new_zeros((), dtype=torch.float32)
    for p, f_norm, p0 in cache:
        acc = acc + (f_norm * (p.float() - p0).pow(2)).sum()
    return 0.5 * acc / max(1, len(cache))


# ---------------------------------------------------------------------------
# Training Batch Sampler (0% overlap with Official Suite + Private Gate Pool)
# ---------------------------------------------------------------------------
def sample_deep_state_train_batch(
    batch_size: int,
    step_seed: int,
    base_seed: int,
    forbidden_prompts: frozenset[str],
    depth_choices: Sequence[int] = (2, 3, 5),
    trace_fmt: str = "compact",
    alpha_rename_prob: float = 0.0,
    perturb_prob: float = 0.0,
) -> list[tuple[dict[str, Any], TraceBuildResult]]:
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed={base_seed} must be >= {TRAIN_SEED_OFFSET}")
    out: list[tuple[dict[str, Any], TraceBuildResult]] = []
    for b_idx in range(batch_size):
        item_idx = step_seed * batch_size + b_idx
        # h5x._generate_deep_state selects subtype via item_idx % 3, so divide by 3
        # to guarantee exact 3x3 Cartesian balance across (subtype, depth).
        depth = int(depth_choices[(item_idx // 3) % len(depth_choices)])
        built: dict[str, Any] | None = None
        for retry in range(25):
            seed_used = base_seed + item_idx * 97 + retry * 7919
            rng = random.Random(seed_used)
            cand = h5x._generate_deep_state(rng, depth, "train", item_idx)
            np = _normalize_prompt(cand["prompt"])
            if np not in forbidden_prompts:
                built = {
                    "id": f"train_deep_state_d{depth}_{item_idx}",
                    "category": "deep_state",
                    "subtype": cand["subtype"],
                    "depth": depth,
                    "prompt": cand["prompt"],
                    "expected": cand["expected"],
                    "verifier": cand["verifier"],
                    "seed_used": seed_used,
                }
                break
        if built is None:
            raise RuntimeError(f"Could not sample disjoint train item at step={step_seed}, b={b_idx}")
        assert_zero_suite_overlap([built])
        aug_rng = random.Random(int(built["seed_used"]) ^ 0x5A5A5A)
        if alpha_rename_prob > 0.0 and aug_rng.random() < alpha_rename_prob:
            built = apply_alpha_renaming(built, aug_rng)
            # Re-verify renamed prompt also has 0% overlap
            assert _normalize_prompt(built["prompt"]) not in forbidden_prompts
        p_rng = random.Random(int(built["seed_used"]) ^ 0xA5A5A5) if (perturb_prob > 0.0 and aug_rng.random() < perturb_prob) else None
        tr = build_deep_state_trace(built["prompt"], built["expected"], fmt=trace_fmt, perturb_rng=p_rng)
        out.append((built, tr))
    return out


# ---------------------------------------------------------------------------
# Batched Greedy Generation & G1-G4 Evaluation + G3 State-Faithfulness / H2 FIX Probes
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_generate_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str | torch.device,
    max_new_tokens: int = 320,
    batch_size: int = 16,
    stop_on_hash: bool = True,
) -> tuple[list[str], int]:
    """Length-sorted batched greedy generation returning (predictions, truncated_count)."""
    was_training = model.training
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    preds = [""] * len(prompts)
    truncated = 0

    if hasattr(model, "generate") and hasattr(tokenizer, "padding_side"):
        prev_pad_side = getattr(tokenizer, "padding_side", "right")
        prev_pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", 0)
        tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = eos_id
        bs = max(1, int(batch_size))
        try:
            for start in range(0, len(order), bs):
                idx_chunk = order[start : start + bs]
                p_chunk = [prompts[i] for i in idx_chunk]
                enc = tokenizer(p_chunk, return_tensors="pt", padding=True, add_special_tokens=False)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                p_len = int(input_ids.size(1))
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": eos_id,
                }
                if stop_on_hash:
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList([HashAnswerStoppingCriteria(tokenizer, prompt_len=p_len)])
                gen_ids = model.generate(**gen_kwargs)
                for li, oi in enumerate(idx_chunk):
                    gen_slice = gen_ids[li, p_len:]
                    if int(gen_slice.numel()) >= int(max_new_tokens) and not bool((gen_slice == int(eos_id)).any().item()):
                        truncated += 1
                    preds[oi] = tokenizer.decode(gen_slice, skip_special_tokens=True)
        finally:
            tokenizer.padding_side = prev_pad_side
            tokenizer.pad_token_id = prev_pad_id
    else:
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        eos_id = getattr(tokenizer, "eos_token_id", 1)
        for oi in order:
            cur = tokenizer(prompts[oi], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            p_len = int(cur.size(1))
            hit_eos = False
            for _ in range(int(max_new_tokens)):
                h = backbone(input_ids=cur, use_cache=False)
                h_last = (h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0])[:, -1, :]
                nxt = F.linear(h_last.to(lm_w.dtype), lm_w, lm_b).argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
                if int(nxt.item()) == eos_id:
                    hit_eos = True
                    break
            if not hit_eos:
                truncated += 1
            preds[oi] = tokenizer.decode(cur[0, p_len:], skip_special_tokens=True)

    if was_training:
        model.train()
    return preds, truncated


def _extract_dummy_example(prompt: str) -> str:
    m = re.search(r"format example:\s*`####\s*([^`]+)`", prompt)
    return m.group(1).strip() if m else ""


def _count_state_lines(pred: str) -> tuple[int, int]:
    """Return (non_fix_step_lines, fix_lines) so H2 self-corrections aren't penalized as extra steps."""
    step_count = 0
    fix_count = 0
    for ln in pred.splitlines():
        s = ln.strip()
        if re.match(r"^FIX\s+\d+(?:>[TF]?|\([^)]+\):|:)\s+", s):
            fix_count += 1
        elif re.match(r"^\d+(?:>[TF]?|\([^)]+\):|:)\s+", s):
            step_count += 1
    return step_count, fix_count


def evaluate_gate_pool(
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
    by_subtype_d8: dict[str, list[int]] = {}
    d8_plus_total = 0
    d8_plus_exact_lines = 0
    d8_plus_with_fix = 0
    dummy_copies = 0
    trunc_d16_le = 0
    total_d16_le = 0

    for it, pred in zip(items, preds):
        ok, extracted, _detail = it["verifier"](pred)
        ok_i = 1 if ok else 0
        per_item_ok.append(ok_i)
        d = int(it["depth"])
        by_depth.setdefault(d, []).append(ok_i)
        if d == 8:
            by_subtype_d8.setdefault(str(it.get("subtype", "unknown")), []).append(ok_i)
        if d >= 8:
            d8_plus_total += 1
            n_steps, n_fix = _count_state_lines(pred)
            if n_steps == d:
                d8_plus_exact_lines += 1
            if n_fix > 0:
                d8_plus_with_fix += 1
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
        "by_subtype_d8": {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_subtype_d8.items())},
        "d8_plus_exact_line_rate": round(d8_plus_exact_lines / max(1, d8_plus_total), 4),
        "d8_plus_fix_line_rate": round(d8_plus_with_fix / max(1, d8_plus_total), 4),
        "dummy_copy_rate": round(dummy_copies / max(1, len(items)), 4),
        "truncated_count": int(truncated),
        "truncated_rate": round(truncated / max(1, len(items)), 4),
        "truncated_rate_d16_le": round(trunc_d16_le / max(1, total_d16_le), 4),
        "per_item_ok": per_item_ok,
        "gen_s": gen_s,
        "eval_s": eval_s,
    }


@torch.no_grad()
def run_state_faithfulness_and_fix_probe(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device,
    trace_fmt: str = "compact",
    is_h2: bool = False,
    limit: int = 16,
    max_new_tokens: int = 36,
) -> dict[str, Any]:
    """G3 State-Faithfulness Probe (corrupt step k, check step k+1 follows corrupted state) + H2 FIX probes."""
    t0 = time.monotonic()
    subset = [it for it in items if int(it["depth"]) >= 3][: int(limit)]
    if not subset:
        return {"items": 0, "elapsed_s": 0.0}

    rng = random.Random(20261215)
    faithful_hits = 0
    faithful_total = 0
    fix_triggered = 0
    fix_recovered = 0
    fp_clean_fix = 0
    clean_total = 0

    for it in subset:
        tr = build_deep_state_trace(it["prompt"], it["expected"], fmt=trace_fmt, perturb_rng=None)
        raw_lines = tr.trace_text.splitlines()
        if len(raw_lines) < 4:
            continue
        # Step k=1 (index 1 in raw_lines after Init:), check successor at step k+1=2 (index 2)
        base_prompt = format_chat_prompt(it["prompt"], tokenizer=tokenizer)

        # Clean prefix -> check H2 false-positive FIX rate
        clean_prefix = base_prompt + "\n".join(raw_lines[:2]) + "\n"
        clean_gen, _ = greedy_generate_batch(model, tokenizer, [clean_prefix], device=device, max_new_tokens=max_new_tokens, batch_size=1, stop_on_hash=False)
        clean_line = clean_gen[0].splitlines()[0].strip() if clean_gen[0].strip() else ""
        clean_total += 1
        if clean_line.startswith("FIX "):
            fp_clean_fix += 1

        # Corrupted step 1 -> compute exact successor of the corrupted state on step 2!
        corrupt_line = ""
        expected_successor = ""
        true_step1 = raw_lines[1].strip()
        if it["subtype"] == "registers":
            parsed = _parse_and_replay_registers(it["prompt"])
            if parsed is None or len(parsed[1]) < 2:
                continue
            _init_env, steps = parsed
            reg_keys = list(_init_env.keys())
            c_env, c_br = _corrupt_register_step(steps[0], rng)
            if trace_fmt == "compact":
                corrupt_line = f"1>{c_br or ''} " + " ".join(str(c_env[k]) for k in reg_keys)
            else:
                corrupt_line = "1: " + ", ".join(f"{k}={c_env[k]}" for k in reg_keys)
            nxt_env = dict(c_env)
            op2 = steps[1]["op"]
            if_m = re.fullmatch(r"IF\s+(.+?):\s*(.+?)\s+ELSE:\s*(.+)", op2)
            b2 = ""
            if if_m:
                cv = bool(eval(if_m.group(1).strip(), {"__builtins__": {}}, dict(nxt_env)))  # noqa: S307
                b2 = "T" if cv else "F"
                _exec_register_stmt(if_m.group(2).strip() if cv else if_m.group(3).strip(), nxt_env)
            else:
                _exec_register_stmt(op2, nxt_env)
            expected_successor = (
                f"2>{b2} " + " ".join(str(nxt_env[k]) for k in reg_keys)
                if trace_fmt == "compact"
                else "2: " + ", ".join(f"{k}={nxt_env[k]}" for k in reg_keys)
            )
        elif it["subtype"] == "stack_ops":
            parsed = _parse_and_replay_stack(it["prompt"])
            if parsed is None or len(parsed[3]) < 2:
                continue
            weights, _is, _ia, steps = parsed
            c_st, c_acc = _corrupt_stack_step(steps[0], rng)
            c_compact = "".join(c_st) if c_st else "-"
            c_str = f"[{','.join(c_st)}]"
            corrupt_line = (
                f"1> {c_compact} {c_acc}"
                if trace_fmt == "compact"
                else f"1: stack={c_str}, top={c_st[-1] if c_st else 'EMPTY'}, len={len(c_st)}, acc={c_acc}"
            )
            n_st, n_acc, _, _ = _step_stack_op(c_st, c_acc, steps[1]["op"], weights)
            n_compact = "".join(n_st) if n_st else "-"
            n_str = f"[{','.join(n_st)}]"
            expected_successor = (
                f"2> {n_compact} {n_acc}"
                if trace_fmt == "compact"
                else f"2: stack={n_str}, top={n_st[-1] if n_st else 'EMPTY'}, len={len(n_st)}, acc={n_acc}"
            )
        else:
            parsed = _parse_and_replay_fsm(it["prompt"])
            if parsed is None or len(parsed[5]) < 2:
                continue
            table, all_states, _is, _isc, watch, steps = parsed
            cs, cv, csc = _corrupt_fsm_step(steps[0], all_states, rng)
            corrupt_line = f"1> {cs} {cv} {csc}" if trace_fmt == "compact" else f"1({steps[0]['tok']}): state={cs}, visits={cv}, score={csc}"
            tok2 = steps[1]["tok"]
            ns, dlt = table.get((cs, tok2), (cs, 0))
            nv = cv + (1 if ns == watch else 0)
            nsc = csc + dlt
            expected_successor = f"2> {ns} {nv} {nsc}" if trace_fmt == "compact" else f"2({tok2}): state={ns}, visits={nv}, score={nsc}"

        corrupt_prefix = base_prompt + raw_lines[0] + "\n" + corrupt_line + "\n"
        gen, _ = greedy_generate_batch(model, tokenizer, [corrupt_prefix], device=device, max_new_tokens=max_new_tokens, batch_size=1, stop_on_hash=False)
        gen_line = gen[0].splitlines()[0].strip() if gen[0].strip() else ""
        faithful_total += 1
        if gen_line == expected_successor:
            faithful_hits += 1
        if gen_line.startswith("FIX "):
            fix_triggered += 1
            if gen_line == f"FIX {true_step1}":
                fix_recovered += 1

    return {
        "items": faithful_total,
        "state_faithfulness_acc": round(faithful_hits / max(1, faithful_total), 4),
        "fix_trigger_rate": round(fix_triggered / max(1, faithful_total), 4),
        "fix_recovery_rate": round(fix_recovered / max(1, faithful_total), 4),
        "fix_false_positive_rate": round(fp_clean_fix / max(1, clean_total), 4),
        "is_h2": bool(is_h2),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Arm Configs & Main Training/Eval Runner
# ---------------------------------------------------------------------------
def get_arm_config(arm: str) -> dict[str, Any]:
    if arm == "base":
        return {"adapter": "none", "fmt": "compact", "alpha_val": 1.0, "beta_ul": 0.0, "alpha_rename": 0.0, "perturb": 0.0, "kl_w": 0.0, "fisher_w": 0.0}
    if arm == "H0":
        return {"adapter": "lora32", "fmt": "verbose", "alpha_val": 1.0, "beta_ul": 0.0, "alpha_rename": 0.0, "perturb": 0.0, "kl_w": 0.05, "fisher_w": 0.0}
    if arm == "H0c":
        return {"adapter": "lora32", "fmt": "compact", "alpha_val": 1.0, "beta_ul": 0.0, "alpha_rename": 0.0, "perturb": 0.0, "kl_w": 0.05, "fisher_w": 0.0}
    if arm == "H1-noUL":
        return {"adapter": "lora32", "fmt": "compact", "alpha_val": 5.0, "beta_ul": 0.0, "alpha_rename": 0.5, "perturb": 0.0, "kl_w": 0.05, "fisher_w": 0.0}
    if arm == "H1":
        return {"adapter": "lora32", "fmt": "compact", "alpha_val": 5.0, "beta_ul": 0.5, "alpha_rename": 0.5, "perturb": 0.0, "kl_w": 0.05, "fisher_w": 0.0}
    if arm == "H2":
        return {"adapter": "lora32", "fmt": "compact", "alpha_val": 5.0, "beta_ul": 0.0, "alpha_rename": 0.5, "perturb": 0.5, "kl_w": 0.05, "fisher_w": 0.0}
    if arm == "H3":
        return {"adapter": "dora64", "fmt": "compact", "alpha_val": 5.0, "beta_ul": 0.5, "alpha_rename": 0.5, "perturb": 0.0, "kl_w": 0.05, "fisher_w": 0.1}
    raise ValueError(f"Unknown arm: {arm!r}. Expected one of {ALL_ARMS}")


def run_arm_experiment(
    arm: str,
    model: nn.Module,
    tokenizer: Any,
    gate_pool: dict[str, Any],
    device: str | torch.device,
    steps: int = 400,
    batch_size: int = 8,
    lr: float = 2e-4,
    train_seed: int = 0,
    max_seq_len: int = 768,
    max_new_tokens: int = 320,
    eval_batch_size: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    probe_limit: int = 16,
    load_s: float = 0.0,
) -> dict[str, Any]:
    cfg = get_arm_config(arm)
    t_ppl0 = time.monotonic()
    base_cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    base_ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = time.monotonic() - t_ppl0

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = 0
    total_tokens = 0
    skipped_steps = 0
    ce_hist: list[float] = []
    ul_hist: list[float] = []
    kl_hist: list[float] = []
    train_s = 0.0

    if arm != "base" and steps > 0:
        t_train = time.monotonic()
        kl_cache = CachedCalibrationKL(model, tokenizer, device=device)
        lora_mods: dict[str, LoRALinear] = {}
        dora_mods: dict[str, DoRALinear] = {}
        if cfg["adapter"] == "lora32":
            lora_mods = attach_lora_to_qwen(model, layer_indices=None, r=32, alpha=64.0, freeze_base=True)
        elif cfg["adapter"] == "dora64":
            dora_mods = attach_dora_to_qwen(model, r=64, alpha=128.0)

        fisher_cache = compute_dora_fisher_cache(model, dora_mods, tokenizer, device=device) if cfg["fisher_w"] > 0.0 else []
        params = ensure_fp32_trainable_params(model.parameters())
        trainable_params_count = sum(p.numel() for p in params)
        optimizer = FP32MasterAdamW(params, lr=lr, weight_decay=0.01)
        grad_scale = 64.0 if any(p.dtype == torch.float16 for p in params) else 1.0
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

        forbidden = get_suite_prompts() | gate_pool["prompts"] | {_normalize_prompt(p) for p in CALIBRATION_PARAGRAPHS}
        base_seed = TRAIN_SEED_OFFSET + int(train_seed) * 1_000_000

        model.train()
        for step in range(int(steps)):
            batch = sample_deep_state_train_batch(
                batch_size=batch_size,
                step_seed=step,
                base_seed=base_seed,
                forbidden_prompts=forbidden,
                depth_choices=(2, 3, 5),
                trace_fmt=cfg["fmt"],
                alpha_rename_prob=cfg["alpha_rename"],
                perturb_prob=cfg["perturb"],
            )
            encoded = [
                encode_training_example(
                    it["prompt"], tr, tokenizer, max_seq_len=max_seq_len, enable_ul=(cfg["beta_ul"] > 0.0)
                )
                for it, tr in batch
            ]
            max_t = max(len(e.input_ids) for e in encoded)
            b_len = len(encoded)
            ids_mat = torch.full((b_len, max_t), int(pad_id), dtype=torch.long)
            lbs_mat = torch.full((b_len, max_t), -100, dtype=torch.long)
            attn_mat = torch.zeros((b_len, max_t), dtype=torch.long)
            vm_mat = torch.zeros((b_len, max_t), dtype=torch.bool)
            ul_entries: list[tuple[int, int, list[int]]] = []
            for bi, e in enumerate(encoded):
                tl = len(e.input_ids)
                ids_mat[bi, :tl] = torch.tensor(e.input_ids, dtype=torch.long)
                lbs_mat[bi, :tl] = torch.tensor(e.labels, dtype=torch.long)
                attn_mat[bi, :tl] = 1
                vm_mat[bi, :tl] = torch.tensor(e.val_mask, dtype=torch.bool)
                total_tokens += tl
                for pos, negs in e.ul_targets:
                    if pos >= 1:
                        ul_entries.append((bi, pos - 1, negs))

            ids_mat = ids_mat.to(device)
            lbs_mat = lbs_mat.to(device)
            attn_mat = attn_mat.to(device)
            vm_mat = vm_mat.to(device)

            optimizer.zero_grad()
            out = backbone(input_ids=ids_mat[:, :-1], attention_mask=attn_mat[:, :-1], use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            task_loss, ce_v, ul_v = chunked_cvce_loss(
                h,
                lbs_mat[:, 1:],
                vm_mat[:, 1:],
                lm_head_weight=lm_w,
                lm_head_bias=lm_b,
                alpha_val=cfg["alpha_val"],
                ul_entries=ul_entries,
                beta_ul=cfg["beta_ul"],
                chunk_size=chunk_size,
            )
            (task_loss * grad_scale).backward()

            kl_v = 0.0
            if cfg["kl_w"] > 0.0:
                kl_t = kl_cache.loss(model, step_idx=step, chunk_size=chunk_size)
                if kl_t.requires_grad:
                    (cfg["kl_w"] * kl_t * grad_scale).backward()
                kl_v = float(kl_t.item())

            if cfg["fisher_w"] > 0.0 and fisher_cache:
                ewc_t = fisher_ewc_penalty(fisher_cache)
                if ewc_t.requires_grad:
                    (cfg["fisher_w"] * ewc_t * grad_scale).backward()

            stepped = optimizer.step(grad_scale=grad_scale, max_grad_norm=1.0)
            if not stepped:
                skipped_steps += 1
            ce_hist.append(ce_v)
            ul_hist.append(ul_v)
            kl_hist.append(kl_v)
            if (step + 1) % 25 == 0 or step == int(steps) - 1:
                print(
                    f"[{arm}] step={step+1}/{steps} ce={ce_v:.4f} ul={ul_v:.4f} kl={kl_v:.4f} "
                    f"skipped={skipped_steps} elapsed={time.monotonic()-t_train:.1f}s",
                    flush=True,
                )

        # Merge LoRA & DoRA weights before eval for uniform zero-overhead inference
        for mod in lora_mods.values():
            mod.merge_delta()
        for mod in dora_mods.values():
            mod.merge_delta()
        train_s = round(time.monotonic() - t_train, 3)

    t_ppl1 = time.monotonic()
    cal_ppl = compute_text_list_ppl(model, tokenizer, CALIBRATION_PARAGRAPHS, device=device)
    ho_ppl = compute_text_list_ppl(model, tokenizer, HELD_OUT_FLUENCY_PARAGRAPHS, device=device)
    ppl_s = round(ppl_s + (time.monotonic() - t_ppl1), 3)

    # Probe: G3 State-Faithfulness & H2 FIX trigger/FP
    probe_res = run_state_faithfulness_and_fix_probe(
        model, tokenizer, gate_pool["in_vocab"], device=device, trace_fmt=cfg["fmt"], is_h2=(arm == "H2"), limit=probe_limit
    )

    # Evaluate on private in-vocab + OOD-style gate pools
    in_vocab_res = evaluate_gate_pool(
        model, tokenizer, gate_pool["in_vocab"], device=device, split_name="private_val", max_new_tokens=max_new_tokens, batch_size=eval_batch_size
    )
    ood_res = evaluate_gate_pool(
        model, tokenizer, gate_pool["ood"], device=device, split_name="private_ood", max_new_tokens=max_new_tokens, batch_size=eval_batch_size
    )

    skipped_rate = round(skipped_steps / max(1, int(steps)), 4) if arm != "base" else 0.0
    return {
        "arm": arm,
        "config": cfg,
        "lr": float(lr),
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
            "steps": int(steps) if arm != "base" else 0,
            "batch_size": int(batch_size),
            "total_tokens": int(total_tokens),
            "tokens_per_step": round(total_tokens / max(1, int(steps)), 1) if arm != "base" else 0.0,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params_count),
            "est_flops": int(6 * total_params * total_tokens),
            "skipped_steps": int(skipped_steps),
            "skipped_step_rate": skipped_rate,
            "valid_run": skipped_rate <= 0.01,
        },
        "train_metrics": {
            "final_ce": round(ce_hist[-1], 4) if ce_hist else 0.0,
            "final_ul": round(ul_hist[-1], 4) if ul_hist else 0.0,
            "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 4) if kl_hist else 0.0,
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
        "mechanism_probe": probe_res,
        "private_val": in_vocab_res,
        "private_ood": ood_res,
    }


# ---------------------------------------------------------------------------
# CPU Smoke Test & Real Qwen2.5 Tokenizer Unit Tests
# ---------------------------------------------------------------------------
def run_cpu_smoke_test() -> dict[str, Any]:
    t0 = time.monotonic()
    prot_before = compute_protected_hashes()
    assert_fluency_disjointness()
    # Unit-test DoRALinear merge drift == 0.00% even with non-None base.bias
    lin = nn.Linear(16, 12, bias=True)
    dora = DoRALinear(lin, r=4, alpha=8.0)
    with torch.no_grad():
        dora.lora_B.normal_(0.0, 0.05)
        dora.m.mul_(1.15)
    x_test = torch.randn(3, 16)
    y_before = dora(x_test).detach().clone()
    dora.merge_delta()
    y_after = dora(x_test).detach().clone()
    assert float((y_before - y_after).abs().max().item()) < 1e-5, "DoRALinear bias merge drift!"
    gate_pool = build_private_gate_pool(items_per_depth=1, ood_items_per_depth=1)
    # Verify S1 fix: exact 3x3 Cartesian balance across (subtype, depth) in 9 consecutive train items
    cart_batch = sample_deep_state_train_batch(
        batch_size=9, step_seed=0, base_seed=TRAIN_SEED_OFFSET + 999, forbidden_prompts=gate_pool["prompts"], depth_choices=(2, 3, 5)
    )
    cells = {(it["subtype"], int(it["depth"])) for it, _ in cart_batch}
    expected_cells = {(st, d) for st in ("registers", "stack_ops", "fsm") for d in (2, 3, 5)}
    assert cells == expected_cells, f"Cartesian (subtype, depth) imbalance: {cells} != {expected_cells}"

    arm_summaries: dict[str, Any] = {}
    for arm in ALL_ARMS:
        t_ld = time.monotonic()
        model, tok = build_tiny_qwen_for_smoke_test(num_layers=2, hidden_size=32, inter_size=64)
        ld_s = time.monotonic() - t_ld
        res = run_arm_experiment(
            arm=arm,
            model=model,
            tokenizer=tok,
            gate_pool=gate_pool,
            device="cpu",
            steps=2 if arm != "base" else 0,
            batch_size=2,
            lr=2e-4,
            max_seq_len=192,
            max_new_tokens=6,
            eval_batch_size=4,
            chunk_size=16,
            probe_limit=2,
            load_s=ld_s,
        )
        assert math.isfinite(res["fluency"]["cal_ppl"])
        assert math.isfinite(res["fluency"]["heldout_ppl"])
        assert res["compute"]["valid_run"]
        arm_summaries[arm] = {
            "timings": res["timings"],
            "tokens": res["compute"]["total_tokens"],
            "trainable_params": res["compute"]["trainable_params"],
            "cal_ppl_ratio": res["fluency"]["cal_ppl_ratio"],
            "heldout_ppl_ratio": res["fluency"]["heldout_ppl_ratio"],
        }

    # If local models/base tokenizer exists, also verify X3 0% gold-token collision & d=20 length!
    real_tok_check: dict[str, Any] = {"ran": False}
    local_base = ROOT / "models" / "base"
    if (local_base / "tokenizer.json").is_file() or (local_base / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        rtok = AutoTokenizer.from_pretrained(str(local_base), local_files_only=True)
        ul_checked = 0
        max_d20_toks = 0
        for d in (3, 5, 20):
            batch = sample_deep_state_train_batch(
                batch_size=3, step_seed=d, base_seed=TRAIN_SEED_OFFSET + 500, forbidden_prompts=gate_pool["prompts"], depth_choices=(d,), trace_fmt="compact", alpha_rename_prob=0.5
            )
            for it, tr in batch:
                enc = encode_training_example(it["prompt"], tr, rtok, max_seq_len=1024, enable_ul=True)
                ul_checked += sum(len(negs) for _, negs in enc.ul_targets)
                if d == 20:
                    t_toks = len(rtok(tr.trace_text, add_special_tokens=False)["input_ids"])
                    max_d20_toks = max(max_d20_toks, t_toks)
        assert ul_checked > 0, "Expected >0 UL targets on real Qwen tokenizer"
        assert max_d20_toks <= 260, f"d=20 compact trace exceeded 260 tokens: {max_d20_toks}"
        real_tok_check = {"ran": True, "ul_negatives_verified_0_collisions": ul_checked, "max_d20_trace_tokens": max_d20_toks}

    prot_after = verify_protected_hashes(prot_before)
    return {
        "status": "PASS",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "arms_tested": list(ALL_ARMS),
        "arm_summaries": arm_summaries,
        "real_qwen_tokenizer_check": real_tok_check,
        "protected_files": prot_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-Atom Controlled A/B Experiment Harness (deep_state).")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--arm", default="H0c", choices=list(ALL_ARMS))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--items-per-depth", type=int, default=24)
    parser.add_argument("--ood-items-per-depth", type=int, default=12)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--probe-limit", type=int, default=16)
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
        out = run_arm_experiment(
            arm=args.arm,
            model=model,
            tokenizer=tok,
            gate_pool=gate_pool,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            train_seed=args.train_seed,
            max_seq_len=args.max_seq_len,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            probe_limit=args.probe_limit,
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
