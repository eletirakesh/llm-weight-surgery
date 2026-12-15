"""Track 3: SympSoliton (Volume-Preserving tanh-Quadratic Hamiltonian Leapfrog + Causal fp32 Modern Hopfield).

Implements Phase 1 specifications & skeptic gates:
- Closed-form 2nd-order Symplectic Leapfrog Integrator (no autograd.grad in forward)
  with tanh-quadratic separable Hamiltonian H_l(q, p) = V_l(q) + T_l(p) and exact
  Liouville volume preservation (det J === 1.0).
- Causal fp32 Modern Hopfield Readout over dynamic per-sequence (q, p) states with
  learnable inverse temperature beta_hop = clamp(exp(gamma_hop), 1.0, 32.0).
- Zero-init W_symp_out = 0 guaranteeing exact 0.00% step-0 PPL delta.
- Mandatory ablations:
  - ``none``: Full SympSoliton
  - ``sft_only``: Equal-FLOP LoRA SFT-only
  - ``non_symplectic_mlp``: Unconstrained residual MLP of matched parameter count
  - ``soft_hopfield``: Fixed beta_hop === 1.0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics import hard_5x_suite as h5x
from paradigms.phase2_common import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TARGET_MODULES,
    TRAIN_SEED_OFFSET,
    attach_lora_to_qwen,
    build_tiny_qwen_for_smoke_test,
    compute_step0_ppl_delta,
    default_baseline_ppl,
    disable_lora_context,
    ensure_fp32_trainable_params,
    evaluate_model_on_suite,
    load_qwen_model,
    resolve_cuda_dtype,
    resolve_upper_half_layers,
    run_equal_flop_sft,
)

ABLATIONS: tuple[str, ...] = ("none", "sft_only", "non_symplectic_mlp", "soft_hopfield")


class _RMSNormSymp(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, device: Any = None, dtype: Any = None) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SympSolitonLayerBranch(nn.Module):
    """One layer's 2nd-order symplectic leapfrog + causal fp32 Modern Hopfield readout."""

    def __init__(
        self,
        hidden_size: int,
        d_s: int = 64,
        eps_step: float = 0.25,
        soft_hopfield: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_s = int(d_s)
        self.eps_step = float(eps_step)
        self.soft_hopfield = bool(soft_hopfield)
        self.enabled = True
        self.persistent_state = False
        self._hist_q: torch.Tensor | None = None
        self._hist_p: torch.Tensor | None = None

        # Separable Hamiltonian parameters: V(q) and T(p)
        # Initialize orthogonal matrices in fp32 because CUDA geqrf/qr does not support Half
        self.W_V = nn.Parameter(torch.empty((self.d_s, self.d_s), device=device, dtype=dtype))
        self.W_T = nn.Parameter(torch.empty((self.d_s, self.d_s), device=device, dtype=dtype))
        with torch.no_grad():
            wv_init = torch.empty((self.d_s, self.d_s), dtype=torch.float32)
            wt_init = torch.empty((self.d_s, self.d_s), dtype=torch.float32)
            nn.init.orthogonal_(wv_init, gain=0.5)
            nn.init.orthogonal_(wt_init, gain=0.5)
            self.W_V.copy_(wv_init.to(device=self.W_V.device, dtype=self.W_V.dtype))
            self.W_T.copy_(wt_init.to(device=self.W_T.device, dtype=self.W_T.dtype))
        self.mu_q = nn.Parameter(torch.full((self.d_s,), 0.1, device=device, dtype=torch.float32))
        self.mu_p = nn.Parameter(torch.full((self.d_s,), 0.1, device=device, dtype=torch.float32))

        # Hopfield inverse temperature: beta_hop = clamp(exp(gamma_hop), 1.0, 32.0)
        init_gamma = 0.0 if self.soft_hopfield else math.log(8.0)
        self.gamma_hop = nn.Parameter(
            torch.tensor(init_gamma, device=device, dtype=torch.float32),
            requires_grad=not self.soft_hopfield,
        )

        # Zero-init output projection -> 0.00% step-0 PPL delta
        self.w_symp_out = nn.Linear(2 * self.d_s, self.hidden_size, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.w_symp_out.weight)

    def grad_V(self, q: torch.Tensor) -> torch.Tensor:
        """f_l(q) = W_V^T tanh(W_V q) + mu_q * q (in fp32)."""
        qf = q.float()
        wv = self.W_V.float()
        return F.linear(torch.tanh(F.linear(qf, wv)), wv.t()) + self.mu_q.float() * qf

    def grad_T(self, p: torch.Tensor) -> torch.Tensor:
        """g_l(p) = W_T^T tanh(W_T p) + mu_p * p (in fp32)."""
        pf = p.float()
        wt = self.W_T.float()
        return F.linear(torch.tanh(F.linear(pf, wt)), wt.t()) + self.mu_p.float() * pf

    def leapfrog_step(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one volume-preserving (det J === 1.0) Stormer-Verlet leapfrog step."""
        h = self.eps_step
        p_half = p.float() - 0.5 * h * self.grad_V(q)
        q_next = q.float() + h * self.grad_T(p_half)
        p_next = p_half - 0.5 * h * self.grad_V(q_next)
        return q_next, p_next

    def reset_state(self) -> None:
        self._hist_q = None
        self._hist_p = None

    def causal_hopfield_readout(self, q_next: torch.Tensor, p_next: torch.Tensor) -> torch.Tensor:
        """Causal fp32 Modern Hopfield attention over past/current (q, p) states."""
        # q_next, p_next: [B, T, d_s] in fp32
        B, T, d_s = q_next.shape
        beta = 1.0 if self.soft_hopfield else torch.clamp(torch.exp(self.gamma_hop.float()), 1.0, 32.0)
        if self.persistent_state:
            if self._hist_q is None or self._hist_p is None:
                q_all = q_next
                p_all = p_next
            else:
                q_all = torch.cat([self._hist_q, q_next], dim=1)
                p_all = torch.cat([self._hist_p, p_next], dim=1)
            self._hist_q = q_all.detach()
            self._hist_p = p_all.detach()
            t_all = int(q_all.size(1))
            scores = (beta / math.sqrt(float(d_s))) * torch.matmul(q_next, q_all.transpose(-1, -2))  # [B, T, T_all]
            if T > 1:
                # Mask future within the trailing T x T block (history cols [0..t_all-T-1] are strictly past)
                causal_block = torch.triu(torch.ones((T, T), device=q_next.device, dtype=torch.bool), diagonal=1)
                scores[..., t_all - T :] = scores[..., t_all - T :].masked_fill(causal_block.unsqueeze(0), -1e9)
            attn = torch.softmax(scores, dim=-1)
            return torch.matmul(attn, p_all)

        scores = (beta / math.sqrt(float(d_s))) * torch.matmul(q_next, q_next.transpose(-1, -2))  # [B, T, T]
        causal_mask = torch.triu(torch.ones((T, T), device=q_next.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), -1e9)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, p_next)  # [B, T, d_s]

    def forward(self, h: torch.Tensor, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_next, p_next = self.leapfrog_step(q, p)
        if not self.enabled:
            return h, q_next, p_next
        xi = self.causal_hopfield_readout(q_next, p_next)
        feat = torch.cat([xi, p_next], dim=-1).to(self.w_symp_out.weight.dtype)
        return h + self.w_symp_out(feat).to(h.dtype), q_next, p_next


class NonSymplecticMLPBranch(nn.Module):
    """Unconstrained residual MLP of matched parameter count for mandatory ablation."""

    def __init__(self, hidden_size: int, d_s: int = 64, device: Any = None, dtype: Any = None) -> None:
        super().__init__()
        self.enabled = True
        self.persistent_state = False
        self.fc1 = nn.Linear(2 * d_s, d_s, bias=True, device=device, dtype=dtype)
        self.fc2 = nn.Linear(d_s, 2 * d_s, bias=True, device=device, dtype=dtype)
        self.w_out = nn.Linear(2 * d_s, hidden_size, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.w_out.weight)

    def reset_state(self) -> None:
        return None

    def forward(self, h: torch.Tensor, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qp = torch.cat([q, p], dim=-1).to(self.fc1.weight.dtype)
        hid = torch.tanh(self.fc1(qp))
        qp_next = qp + self.fc2(hid)
        d_s = q.size(-1)
        q_next, p_next = qp_next[..., :d_s].float(), qp_next[..., d_s:].float()
        if not self.enabled:
            return h, q_next, p_next
        return h + self.w_out(qp_next).to(h.dtype), q_next, p_next


class SympSolitonController(nn.Module):
    """Attaches SympSoliton (or NonSymplecticMLP) across layers [l_start .. l_end]."""

    def __init__(
        self,
        model: nn.Module,
        d_s: int = 64,
        ablation: str = "none",
    ) -> None:
        super().__init__()
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        num_layers = int(model.config.num_hidden_layers)
        hidden_size = int(model.config.hidden_size)
        first_p = next(backbone.parameters())
        device, dtype = first_p.device, first_p.dtype

        if num_layers >= 12:
            self.layer_indices = list(range(4, num_layers - 1))
        else:
            self.layer_indices = list(range(1, max(2, num_layers - 1)))

        self.d_s = int(d_s)
        self.ablation = ablation
        self.enabled = True

        self.init_norm = _RMSNormSymp(hidden_size, device=device, dtype=dtype)
        self.p_symp = nn.Linear(hidden_size, 2 * self.d_s, bias=False, device=device, dtype=dtype)

        self.branches = nn.ModuleDict()
        for idx in self.layer_indices:
            if ablation == "non_symplectic_mlp":
                self.branches[str(idx)] = NonSymplecticMLPBranch(hidden_size, d_s=self.d_s, device=device, dtype=dtype)
            else:
                self.branches[str(idx)] = SympSolitonLayerBranch(
                    hidden_size,
                    d_s=self.d_s,
                    soft_hopfield=(ablation == "soft_hopfield"),
                    device=device,
                    dtype=dtype,
                )

        backbone.sympsoliton_ctrl = self
        self._state_q: torch.Tensor | None = None
        self._state_p: torch.Tensor | None = None
        self._hooks: list[Any] = []
        self._install_hooks(backbone)

    def _install_hooks(self, backbone: nn.Module) -> None:
        first_idx = self.layer_indices[0]
        ctrl = self

        for idx in self.layer_indices:
            layer = backbone.layers[idx]

            def _make_hook(layer_idx: int):
                def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
                    h_out = output[0] if isinstance(output, tuple) else output
                    if layer_idx == first_idx:
                        h_in = inputs[0] if inputs else h_out
                        qp0 = ctrl.p_symp(ctrl.init_norm(h_in)).float()
                        ctrl._state_q = qp0[..., : ctrl.d_s]
                        ctrl._state_p = qp0[..., ctrl.d_s :]

                    branch = ctrl.branches[str(layer_idx)]
                    branch.enabled = ctrl.enabled
                    assert ctrl._state_q is not None and ctrl._state_p is not None
                    h_new, q_next, p_next = branch(h_out, ctrl._state_q, ctrl._state_p)
                    ctrl._state_q, ctrl._state_p = q_next, p_next
                    if isinstance(output, tuple):
                        return (h_new, *output[1:])
                    return h_new

                return _hook

            self._hooks.append(layer.register_forward_hook(_make_hook(idx)))

    @contextmanager
    def disabled(self) -> Iterator[None]:
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    def set_persistent_state(self, enabled: bool) -> None:
        for br in self.branches.values():
            br.persistent_state = bool(enabled)
            if not enabled:
                br.reset_state()

    def reset_state(self) -> None:
        self._state_q = None
        self._state_p = None
        for br in self.branches.values():
            br.reset_state()

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


def run_sympsoliton_train(
    model: nn.Module,
    tokenizer: Any,
    ablation: str = "none",
    device: str = "cpu",
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 1e-4,
    kl_weight: float = 0.1,
    d_s: int = 64,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    offload_to_cpu: bool = False,
) -> dict[str, Any]:
    """Train SympSoliton or one of its mandatory ablations on >= 10M trace seeds."""
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}; expected {ABLATIONS}.")

    for p in model.parameters():
        p.requires_grad_(False)

    if ablation == "sft_only":
        upper = resolve_upper_half_layers(int(model.config.num_hidden_layers))
        adapters = attach_lora_to_qwen(model, layer_indices=upper, target_modules=DEFAULT_TARGET_MODULES, r=16, alpha=32.0)
        params = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
        disable_fn = lambda: disable_lora_context(adapters)
        extra_info: dict[str, Any] = {"lora_layers": upper}
    else:
        ctrl = SympSolitonController(model, d_s=d_s, ablation=ablation)
        params = ensure_fp32_trainable_params([p for p in ctrl.parameters() if p.requires_grad])
        disable_fn = ctrl.disabled
        extra_info = {"symp_layers": ctrl.layer_indices, "d_s": d_s}

    step0 = compute_step0_ppl_delta(model, tokenizer, device=device, disable_context_fn=disable_fn)
    train_stats = run_equal_flop_sft(
        model=model,
        tokenizer=tokenizer,
        trainable_params=params,
        num_steps=steps,
        batch_size=batch_size,
        depth_range=(1, 12),
        device=device,
        lr=lr,
        kl_weight=kl_weight,
        chunk_size=chunk_size,
        base_seed=TRAIN_SEED_OFFSET + 400_000,
        offload_to_cpu=offload_to_cpu,
        disable_context_fn=disable_fn,
    )

    return {
        "paradigm": "SympSoliton",
        "ablation": ablation,
        "trainable_params": sum(p.numel() for p in params),
        **extra_info,
        "step0_ppl": step0,
        "train_stats": train_stats,
    }


def verify_liouville_volume_preservation(d_s: int = 8) -> float:
    """Numerically verify det(J) === 1.0 for the 2nd-order symplectic leapfrog step."""
    torch.manual_seed(0)
    branch = SympSolitonLayerBranch(hidden_size=16, d_s=d_s)
    qp = torch.randn(2 * d_s, dtype=torch.float32)

    def _step_flat(x: torch.Tensor) -> torch.Tensor:
        qn, pn = branch.leapfrog_step(x[:d_s].unsqueeze(0), x[d_s:].unsqueeze(0))
        return torch.cat([qn.squeeze(0), pn.squeeze(0)], dim=0)

    jac = torch.autograd.functional.jacobian(_step_flat, qp)
    det_j = float(torch.linalg.det(jac).item())
    assert abs(det_j - 1.0) < 1e-4, f"Symplectic Jacobian det={det_j} != 1.0"
    return det_j


def run_cpu_smoke_test(ablation: str = "none") -> dict[str, Any]:
    """Verify SympSoliton leapfrog det(J)=1.0, 0% step-0 PPL, and all ablations."""
    t0 = time.monotonic()
    det_j = verify_liouville_volume_preservation(d_s=8)
    to_run = ABLATIONS if ablation == "none" else (ablation,)
    results: dict[str, Any] = {}
    for abl in to_run:
        model, tok = build_tiny_qwen_for_smoke_test(num_layers=8, hidden_size=32, inter_size=64)
        res = run_sympsoliton_train(
            model=model,
            tokenizer=tok,
            ablation=abl,
            device="cpu",
            steps=1,
            batch_size=2,
            d_s=16,
            chunk_size=8,
        )
        assert res["step0_ppl"]["rel_delta_pct"] < 1e-4
        assert math.isfinite(res["train_stats"]["mean_ce_loss"])
        results[abl] = res

    return {
        "status": "passed",
        "module": "phase2_sympsoliton",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "leapfrog_jacobian_det": round(det_j, 7),
        "ablations_verified": list(to_run),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 3: SympSoliton Cloud Runner & Smoke Test.")
    parser.add_argument("--cpu-smoke-test", "--smoke-test", dest="smoke_test", action="store_true")
    parser.add_argument("--mode", default="smoke", choices=["smoke", "train", "eval", "all"])
    parser.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d-s", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-splits", default="val,ood")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=72)
    parser.add_argument("--baseline-ppl", type=float, default=None)
    args = parser.parse_args(argv)

    if args.smoke_test or args.mode == "smoke":
        out = run_cpu_smoke_test(ablation=args.ablation)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_cuda_dtype(device)
        model, tok = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        out: dict[str, Any] = {"model_dir": args.model_dir, "mode": args.mode, "ablation": args.ablation, "dtype": str(dtype)}
        if args.mode in ("train", "all"):
            out["train"] = run_sympsoliton_train(
                model=model,
                tokenizer=tok,
                ablation=args.ablation,
                device=device,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                d_s=args.d_s,
            )
        if args.mode in ("eval", "all"):
            splits = tuple(s.strip() for s in str(args.eval_splits).split(",") if s.strip())
            b_ppl = args.baseline_ppl if args.baseline_ppl is not None else default_baseline_ppl(args.model_dir)
            backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
            symp_ctrl = getattr(backbone, "sympsoliton_ctrl", None)

            def _prep_symp_batch() -> None:
                if symp_ctrl is not None:
                    symp_ctrl.set_persistent_state(True)
                    symp_ctrl.reset_state()

            try:
                out["eval"] = evaluate_model_on_suite(
                    model=model,
                    tokenizer=tok,
                    splits=splits,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch_size,
                    eval_limit=args.eval_limit,
                    baseline_ppl=b_ppl,
                    use_cache=True,
                    pre_batch_fn=_prep_symp_batch if symp_ctrl is not None else None,
                )
            finally:
                if symp_ctrl is not None:
                    symp_ctrl.set_persistent_state(False)
                    symp_ctrl.reset_state()

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
