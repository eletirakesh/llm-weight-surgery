"""Fast 5-second teacher-forced probe, #### early-stop generation, and decoded failure autopsy.

Works identically on Modal (L4/A10G bf16), Kaggle (2x T4 fp16), and local CPU (--cpu-smoke-test).
Never modifies benchmark.py or diagnostics/hard_5x_suite.py.
"""

from __future__ import annotations

import argparse
import json
import math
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

from diagnostics import hard_5x_suite as h5x
from paradigms.phase2_common import (
    DEFAULT_CHUNK_SIZE,
    TRAIN_SEED_OFFSET,
    build_tiny_qwen_for_smoke_test,
    chunked_ce_loss,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    load_qwen_model,
    resolve_cuda_dtype,
    sample_trace_primed_batch,
)

try:
    from transformers import StoppingCriteria, StoppingCriteriaList
except Exception:  # pragma: no cover - fallback for minimal mock environments
    class StoppingCriteria:  # type: ignore[no-redef]
        pass

    class StoppingCriteriaList(list):  # type: ignore[no-redef]
        pass


class HashAnswerStoppingCriteria(StoppingCriteria):
    """Stop batched generation once every row has emitted ``#### <answer>\\n`` or EOS."""

    def __init__(
        self,
        tokenizer: Any,
        prompt_len: int,
        check_every: int = 4,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.check_every = max(1, int(check_every))
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        self._step = 0
        self._done: list[bool] | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        self._step += 1
        if self._step % self.check_every != 0:
            return False
        bsz = int(input_ids.size(0))
        if self._done is None or len(self._done) != bsz:
            self._done = [False] * bsz
        for i in range(bsz):
            if self._done[i]:
                continue
            gen_slice = input_ids[i, self.prompt_len :]
            if self.eos_id is not None and bool((gen_slice == int(self.eos_id)).any().item()):
                self._done[i] = True
                continue
            txt = self.tokenizer.decode(gen_slice, skip_special_tokens=True)
            m = re.search(r"####\s*([^\n]+)\n", txt)
            if m and m.group(1).strip():
                self._done[i] = True
        return all(self._done)


def _critical_value_spans(trace_text: str) -> list[tuple[int, int]]:
    """Return character spans of computed values across all 4 hard_5x_suite categories.

    Skips prompt-copied initial lines (``Init:`` / ``Facts:``) so critical-value accuracy
    strictly measures computed transitions and final answers.
    """
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in trace_text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("Init:", "Facts:")):
            offset += len(line)
            continue
        # 1. Key=value assignments (deep_state, symbolic_logic, algo_trace)
        for m in re.finditer(r"=\s*([^\s,\n;]+)", line):
            spans.append((offset + m.start(1), offset + m.end(1)))
        # 2. Step array values like "Step 1 (rot_l2): [1, 4, 9, 0, 9, 0]" (arc_rule_induction)
        for m in re.finditer(r":\s*\[([^\]]+)\]", line):
            arr_start = offset + m.start(1)
            for nm in re.finditer(r"-?\d+", m.group(1)):
                spans.append((arr_start + nm.start(), arr_start + nm.end()))
        # 3. Final #### answer line when it does not use key=value syntax (e.g. ARC list or scalar)
        for m in re.finditer(r"####\s*([^\n]+)", line):
            tail = m.group(1)
            if "=" not in tail:
                tail_start = offset + m.start(1)
                for nm in re.finditer(r"-?\d+|[A-Za-z0-9_]+", tail):
                    spans.append((tail_start + nm.start(), tail_start + nm.end()))
        offset += len(line)
    return spans


def _critical_value_mask(trace_text: str, tokenizer: Any, token_ids: list[int]) -> list[bool]:
    """Identify tokens belonging to computed values using exact BPE offset_mapping when available."""
    spans = _critical_value_spans(trace_text)
    mask = [False] * len(token_ids)
    if not spans or not token_ids:
        return mask

    # Prefer exact character-offset mapping (avoids BPE merged-token off-by-one bugs like '=F', '=-').
    try:
        enc = tokenizer(trace_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
        if offsets is not None and len(offsets) == len(token_ids):
            for idx, (t_start, t_end) in enumerate(offsets):
                if t_end <= t_start:
                    continue
                for c_start, c_end in spans:
                    if t_end > c_start and t_start < c_end:
                        mask[idx] = True
                        break
            return mask
    except Exception:
        pass

    # Fallback for minimal/non-fast tokenizers (e.g. byte-level mock tokenizer in --cpu-smoke-test).
    for c_start, c_end in spans:
        t_start = len(tokenizer(trace_text[:c_start], add_special_tokens=False)["input_ids"])
        t_end = len(tokenizer(trace_text[:c_end], add_special_tokens=False)["input_ids"])
        if t_end <= t_start and t_start > 0:
            t_start = t_start - 1
            t_end = t_start + 1
        for idx in range(max(0, t_start), min(len(token_ids), max(t_start + 1, t_end))):
            mask[idx] = True
    return mask


@torch.no_grad()
def teacher_forced_step_probe(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str | torch.device = "cpu",
    max_seq_len: int = 768,
    batch_size: int = 8,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """5-second single-forward-pass probe measuring overall trace CE + critical value-token accuracy."""
    t0 = time.monotonic()
    was_training = model.training
    model.eval()

    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    ce_sum = 0.0
    tok_total = 0
    tok_correct = 0
    val_total = 0
    val_correct = 0

    prepared: list[tuple[list[int], list[int], list[bool]]] = []
    for it in items:
        p_str = format_chat_prompt(it["prompt"], tokenizer=tokenizer)
        t_str = str(it.get("trace", f"#### {it['expected']}"))
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(t_str, add_special_tokens=False)["input_ids"]
        v_mask = _critical_value_mask(t_str, tokenizer, t_ids)
        if len(t_ids) >= max_seq_len:
            t_ids = t_ids[:max_seq_len]
            v_mask = v_mask[:max_seq_len]
            p_ids = []
        elif len(p_ids) + len(t_ids) > max_seq_len:
            p_ids = p_ids[-(max_seq_len - len(t_ids)) :]
        full_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        full_vmask = [False] * len(p_ids) + v_mask
        if len(full_ids) >= 2:
            prepared.append((full_ids, labels, full_vmask))

    bs = max(1, int(batch_size))
    for start in range(0, len(prepared), bs):
        chunk = prepared[start : start + bs]
        max_t = max(len(x[0]) for x in chunk)
        b_len = len(chunk)
        ids_mat = torch.full((b_len, max_t), int(pad_id), dtype=torch.long, device=device)
        lbs_mat = torch.full((b_len, max_t), -100, dtype=torch.long, device=device)
        attn_mat = torch.zeros((b_len, max_t), dtype=torch.long, device=device)
        vmask_mat = torch.zeros((b_len, max_t), dtype=torch.bool, device=device)
        for bi, (f_ids, f_lbs, f_vm) in enumerate(chunk):
            tl = len(f_ids)
            ids_mat[bi, :tl] = torch.tensor(f_ids, dtype=torch.long, device=device)
            lbs_mat[bi, :tl] = torch.tensor(f_lbs, dtype=torch.long, device=device)
            attn_mat[bi, :tl] = 1
            vmask_mat[bi, :tl] = torch.tensor(f_vm, dtype=torch.bool, device=device)

        out = backbone(input_ids=ids_mat[:, :-1], attention_mask=attn_mat[:, :-1], use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        tgt = lbs_mat[:, 1:]
        vm = vmask_mat[:, 1:]

        ce = chunked_ce_loss(h, tgt, lm_head_weight=lm_w, lm_head_bias=lm_b, chunk_size=chunk_size, reduction="sum")
        ce_sum += float(ce.item())

        # Compute exact top-1 accuracy on valid target tokens & critical value tokens
        flat_h = h.reshape(-1, h.size(-1))
        flat_y = tgt.reshape(-1)
        flat_vm = vm.reshape(-1)
        valid_idx = (flat_y != -100).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() > 0:
            for c0 in range(0, int(valid_idx.numel()), max(1, int(chunk_size))):
                sub_idx = valid_idx[c0 : c0 + max(1, int(chunk_size))]
                logits = torch.nn.functional.linear(flat_h[sub_idx].to(lm_w.dtype), lm_w, lm_b)
                preds = logits.argmax(dim=-1)
                gold = flat_y[sub_idx]
                hits = preds == gold
                tok_total += int(gold.numel())
                tok_correct += int(hits.sum().item())
                v_sub = flat_vm[sub_idx]
                if bool(v_sub.any().item()):
                    val_total += int(v_sub.sum().item())
                    val_correct += int((hits & v_sub).sum().item())

    if was_training:
        model.train()

    return {
        "items": len(prepared),
        "mean_trace_ce": round(ce_sum / max(1, tok_total), 4),
        "token_acc": round(tok_correct / max(1, tok_total), 4),
        "critical_value_acc": round(val_correct / max(1, val_total), 4),
        "critical_value_tokens": int(val_total),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _stratified_subsample(items: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deterministic round-robin stratified sampling across (category, depth) buckets."""
    if limit <= 0 or limit >= len(items):
        return list(items)
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for it in items:
        key = (str(it.get("category", "")), int(it.get("depth", 0)))
        buckets.setdefault(key, []).append(it)
    # Order depth-major so all categories are interleaved before moving to deeper buckets.
    keys = sorted(buckets.keys(), key=lambda k: (k[1], k[0]))
    selected: list[dict[str, Any]] = []
    pos = {k: 0 for k in keys}
    while len(selected) < limit:
        progressed = False
        for k in keys:
            idx = pos[k]
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                pos[k] = idx + 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


@torch.no_grad()
def fast_eval_probe(
    model: nn.Module,
    tokenizer: Any,
    split: str = "dev",
    category: str | None = None,
    limit: int = 16,
    device: str | torch.device = "cpu",
    max_new_tokens: int = 320,
    batch_size: int = 16,
    sample_failures: int = 8,
    stop_on_hash: bool = True,
) -> dict[str, Any]:
    """Length-sorted batched fast probe with optional ``####`` early-stop and anti-leakage failure autopsy."""
    t0 = time.monotonic()
    was_training = model.training
    model.eval()

    suite = h5x.build_suite()
    items = list(suite[split])
    if category:
        items = [it for it in items if it.get("category") == category]
    if limit > 0:
        items = _stratified_subsample(items, int(limit))

    prompts = [format_chat_prompt(it["prompt"], tokenizer=tokenizer) for it in items]
    # Length-sort prompts to minimize left-padding waste inside batches
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    preds: list[str] = [""] * len(items)

    t_gen = time.monotonic()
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
                stop_list = (
                    StoppingCriteriaList([HashAnswerStoppingCriteria(tokenizer, prompt_len=p_len)])
                    if stop_on_hash
                    else None
                )
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": eos_id,
                }
                if stop_list is not None:
                    gen_kwargs["stopping_criteria"] = stop_list
                gen_ids = model.generate(**gen_kwargs)
                for local_i, orig_i in enumerate(idx_chunk):
                    preds[orig_i] = tokenizer.decode(gen_ids[local_i, p_len:], skip_special_tokens=True)
        finally:
            tokenizer.padding_side = prev_pad_side
            tokenizer.pad_token_id = prev_pad_id
    else:
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        eos_id = getattr(tokenizer, "eos_token_id", 1)
        for orig_i in order:
            cur = tokenizer(prompts[orig_i], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            p_len = int(cur.size(1))
            for _ in range(int(max_new_tokens)):
                h = backbone(input_ids=cur, use_cache=False)
                h_last = (h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0])[:, -1, :]
                next_tok = torch.nn.functional.linear(h_last.to(lm_w.dtype), lm_w, lm_b).argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=1)
                if int(next_tok.item()) == eos_id:
                    break
            preds[orig_i] = tokenizer.decode(cur[0, p_len:], skip_special_tokens=True)
    gen_s = round(time.monotonic() - t_gen, 3)

    t_eval = time.monotonic()
    scored = h5x.score_predictions(items, preds, split_name=split)
    # Anti-leakage guard: never dump per-item expected/pred traces for val or ood.
    allow_failure_dump = split in ("dev", "proxy")
    failures: list[dict[str, Any]] = []
    if allow_failure_dump:
        for it, pred in zip(items, preds):
            ok, extracted, detail = it["verifier"](pred)
            if not ok and len(failures) < int(sample_failures):
                failures.append(
                    {
                        "id": it.get("id"),
                        "category": it.get("category"),
                        "depth": it.get("depth"),
                        "expected": it.get("expected"),
                        "extracted": extracted,
                        "detail": detail,
                        "pred_len_chars": len(pred),
                        "pred_tail": pred[-280:],
                    }
                )
    eval_s = round(time.monotonic() - t_eval, 3)

    if was_training:
        model.train()

    return {
        "split": split,
        "category": category or "all",
        "passed": int(scored.get("passed", 0)),
        "total": int(scored.get("total", 0)),
        "accuracy": float(scored.get("accuracy", 0.0)),
        "by_category": scored.get("by_category", {}),
        "sample_failures": failures,
        "gen_s": gen_s,
        "eval_s": eval_s,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def run_cpu_smoke_test() -> dict[str, Any]:
    t_load = time.monotonic()
    model, tok = build_tiny_qwen_for_smoke_test(num_layers=4, hidden_size=32, inter_size=64)
    load_s = round(time.monotonic() - t_load, 3)
    tf_items = sample_trace_primed_batch(batch_size=4, depth_range=(1, 4), step_seed=0)
    tf_res = teacher_forced_step_probe(model, tok, tf_items, device="cpu", max_seq_len=192, batch_size=2, chunk_size=16)
    gen_res = fast_eval_probe(model, tok, split="val", category="deep_state", limit=2, device="cpu", max_new_tokens=6, batch_size=2)
    assert math.isfinite(tf_res["mean_trace_ce"])
    assert tf_res["critical_value_tokens"] > 0
    assert gen_res["sample_failures"] == [], "val split must never dump per-item failures"
    # Verify stratified sampling spans multiple depths on deep_state
    suite = h5x.build_suite()
    ds_val = [it for it in suite["val"] if it["category"] == "deep_state"]
    sub = _stratified_subsample(ds_val, 6)
    assert len({it["depth"] for it in sub}) >= 4, "stratified subsample must span depths"
    return {
        "status": "passed",
        "timings": {
            "load_s": load_s,
            "train_s": 0.0,
            "probe_tf_s": tf_res["elapsed_s"],
            "gen_s": gen_res["gen_s"],
            "eval_s": gen_res["eval_s"],
        },
        "teacher_forced_probe": tf_res,
        "fast_eval_probe": gen_res,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast 5-second teacher-forced probe & decoded failure autopsy.")
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--split", default="dev", choices=["proxy", "dev", "val", "ood"])
    parser.add_argument("--category", default="")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--tf-items", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--no-stop-on-hash", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    if args.cpu_smoke_test:
        out = run_cpu_smoke_test()
    else:
        t_load = time.monotonic()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_cuda_dtype(device)
        model, tok = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        load_s = round(time.monotonic() - t_load, 3)

        cats = (args.category,) if args.category else h5x.CATEGORIES
        tf_batch = sample_trace_primed_batch(
            batch_size=max(1, int(args.tf_items)),
            categories=cats,
            depth_range=(2, 8),
            step_seed=777,
            base_seed=TRAIN_SEED_OFFSET + 900_000,
        )
        tf_res = teacher_forced_step_probe(
            model, tok, tf_batch, device=device, batch_size=min(8, max(1, int(args.batch_size)))
        )
        gen_res = fast_eval_probe(
            model,
            tok,
            split=args.split,
            category=(args.category or None),
            limit=args.limit,
            device=device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            stop_on_hash=not args.no_stop_on_hash,
        )
        out = {
            "model_dir": args.model_dir,
            "device": device,
            "dtype": str(dtype),
            "load_s": load_s,
            "timings": {
                "load_s": load_s,
                "train_s": 0.0,
                "probe_tf_s": tf_res["elapsed_s"],
                "gen_s": gen_res["gen_s"],
                "eval_s": gen_res["eval_s"],
            },
            "teacher_forced_probe": tf_res,
            "fast_eval_probe": gen_res,
        }

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
