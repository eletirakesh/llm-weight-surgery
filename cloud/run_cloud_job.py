"""Unified Cloud GPU Runner for 16-30 GB+ Free Cloud Backends.

Features:
1. Auto-detects GPU count, per-GPU VRAM, total VRAM, and CUDA compute capability
   (Ampere+ sm >= 8.0 unlocks native ``bfloat16``; Turing/Pascal sm < 8.0 uses
   ``float16`` tensor cores).
2. Computes optimal throughput hyperparameters for ``0.5B``, ``1.5B``, ``3B``,
   and ``7B`` models: ``batch_size=8..32``, parallel GRPO rollouts ``G=8..16``,
   ``sdpa`` / ``flash_attention_2``, and optional ``torch.compile``.
3. Step-level resumable checkpointing (``CheckpointSyncManager``) with atomic
   writes and optional sync to a persistent directory (Drive/Kaggle/Modal Volume)
   or Hugging Face Hub repo.
4. 2-minute smoke benchmark (``--smoke-benchmark``) that runs
   ``diagnostics/hard_5x_suite.py`` on cloud GPU and compares throughput against
   local baselines (477.89s for 0.5B all; 455.84s for 1.5B val).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Reference local baselines from paradigm_ledger.md Section 6.1
LOCAL_BASELINES: dict[str, dict[str, Any]] = {
    "0.5b_all": {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "split": "all",
        "items": 216,
        "elapsed_s": 477.89,
        "s_per_item": round(477.89 / 216.0, 3),
        "accuracy": 0.0,
        "ppl": 20.321109,
    },
    "1.5b_val": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "split": "val",
        "items": 72,
        "elapsed_s": 455.84,
        "s_per_item": round(455.84 / 72.0, 3),
        "accuracy": 2.0 / 72.0,
        "ppl": 13.034295,
    },
}

MODEL_ALIASES: dict[str, tuple[str, float]] = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 0.5),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 1.5),
    "3b": ("Qwen/Qwen2.5-3B-Instruct", 3.0),
    "7b": ("Qwen/Qwen2.5-7B-Instruct", 7.0),
}


@dataclasses.dataclass(frozen=True)
class HardwareInfo:
    device: str
    gpu_count: int
    gpu_name: str
    per_gpu_vram_gb: float
    total_vram_gb: float
    cc_major: int
    cc_minor: int
    supports_bf16: bool
    has_flash_attn: bool


@dataclasses.dataclass(frozen=True)
class ExecutionProfile:
    tier_name: str
    model_id: str
    model_size_b: float
    dtype: str
    attn_implementation: str
    batch_size: int
    grpo_num_generations: int
    chunk_size: int
    gradient_checkpointing: bool
    cpu_offload_adam: bool
    use_torch_compile: bool
    device_map: str | None


def _has_flash_attn_pkg() -> bool:
    try:
        import flash_attn  # type: ignore # noqa: F401

        return True
    except Exception:
        return False


def detect_hardware(
    simulate_vram_gb: float | None = None,
    simulate_gpus: int = 1,
    simulate_sm: tuple[int, int] | None = None,
) -> HardwareInfo:
    """Detect local or cloud GPU hardware (or return a simulated profile for tests)."""
    if simulate_vram_gb is not None:
        vram = float(simulate_vram_gb)
        gpus = max(1, int(simulate_gpus)) if vram > 0 else 0
        if vram <= 0:
            return HardwareInfo(
                device="cpu",
                gpu_count=0,
                gpu_name="CPU-Simulated",
                per_gpu_vram_gb=0.0,
                total_vram_gb=0.0,
                cc_major=0,
                cc_minor=0,
                supports_bf16=False,
                has_flash_attn=False,
            )
        sm = simulate_sm or (8, 9)
        return HardwareInfo(
            device="cuda",
            gpu_count=gpus,
            gpu_name=f"Simulated-GPU-{vram:.0f}GB",
            per_gpu_vram_gb=round(vram, 2),
            total_vram_gb=round(vram * gpus, 2),
            cc_major=sm[0],
            cc_minor=sm[1],
            supports_bf16=(sm[0] >= 8),
            has_flash_attn=False,
        )

    try:
        import torch

        if not torch.cuda.is_available():
            return HardwareInfo(
                device="cpu",
                gpu_count=0,
                gpu_name="CPU",
                per_gpu_vram_gb=0.0,
                total_vram_gb=0.0,
                cc_major=0,
                cc_minor=0,
                supports_bf16=False,
                has_flash_attn=False,
            )

        count = int(torch.cuda.device_count())
        props = torch.cuda.get_device_properties(0)
        per_gpu_gb = round(props.total_memory / (1024**3), 2)
        total_gb = round(
            sum(torch.cuda.get_device_properties(i).total_memory for i in range(count)) / (1024**3),
            2,
        )
        cc_major, cc_minor = int(props.major), int(props.minor)
        supports_bf16 = cc_major >= 8 and bool(torch.cuda.is_bf16_supported())
        return HardwareInfo(
            device="cuda",
            gpu_count=count,
            gpu_name=str(props.name),
            per_gpu_vram_gb=per_gpu_gb,
            total_vram_gb=total_gb,
            cc_major=cc_major,
            cc_minor=cc_minor,
            supports_bf16=supports_bf16,
            has_flash_attn=_has_flash_attn_pkg(),
        )
    except Exception:
        return HardwareInfo(
            device="cpu",
            gpu_count=0,
            gpu_name="CPU-Fallback",
            per_gpu_vram_gb=0.0,
            total_vram_gb=0.0,
            cc_major=0,
            cc_minor=0,
            supports_bf16=False,
            has_flash_attn=False,
        )


def resolve_model_spec(model: str) -> tuple[str, float]:
    """Resolve model alias (0.5b, 1.5b, 3b, 7b) or HF/local path to (model_id, size_b)."""
    key = model.strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    if "7b" in key:
        return model, 7.0
    if "3b" in key:
        return model, 3.0
    if "1.5b" in key or "1p5b" in key:
        return model, 1.5
    return model, 0.5


def resolve_execution_profile(hw: HardwareInfo, model: str = "0.5b") -> ExecutionProfile:
    """Choose precision, batch size, GRPO rollouts, attention, and offload settings."""
    model_id, size_b = resolve_model_spec(model)

    if hw.device == "cpu" or hw.per_gpu_vram_gb <= 0.0:
        return ExecutionProfile(
            tier_name="cpu_fallback",
            model_id=model_id,
            model_size_b=size_b,
            dtype="float32",
            attn_implementation="eager",
            batch_size=1,
            grpo_num_generations=2,
            chunk_size=32,
            gradient_checkpointing=True,
            cpu_offload_adam=True,
            use_torch_compile=False,
            device_map=None,
        )

    dtype = "bfloat16" if hw.supports_bf16 else "float16"
    attn = "flash_attention_2" if (hw.has_flash_attn and hw.cc_major >= 8) else "sdpa"

    # Tier 1: Local 4 GB envelope
    if hw.per_gpu_vram_gb < 10.0:
        return ExecutionProfile(
            tier_name="local_4gb",
            model_id=model_id,
            model_size_b=size_b,
            dtype=dtype,
            attn_implementation="sdpa",
            batch_size=1,
            grpo_num_generations=4 if size_b >= 1.5 else 6,
            chunk_size=32,
            gradient_checkpointing=True,
            cpu_offload_adam=(size_b >= 1.5),
            use_torch_compile=False,
            device_map=None,
        )

    # Tier 2: 16 GB Cloud GPU (e.g. T4 15-16 GB, P100 16 GB, or 2x T4 30 GB total)
    if hw.per_gpu_vram_gb < 22.0:
        if size_b <= 0.6:
            batch_size, grpo_g, offload, dmap = 16, 12, False, None
        elif size_b <= 1.6:
            batch_size, grpo_g, offload, dmap = 8, 8, False, None
        elif size_b <= 3.5:
            batch_size, grpo_g, offload, dmap = 4, 8, True, ("auto" if hw.gpu_count > 1 else None)
        else:
            batch_size, grpo_g, offload, dmap = 2, 4, True, ("auto" if hw.gpu_count > 1 else None)
        tier = "cloud_2x16gb" if hw.total_vram_gb >= 28.0 else "cloud_16gb"
        return ExecutionProfile(
            tier_name=tier,
            model_id=model_id,
            model_size_b=size_b,
            dtype=dtype,
            attn_implementation=attn,
            batch_size=batch_size,
            grpo_num_generations=grpo_g,
            chunk_size=64,
            gradient_checkpointing=(size_b >= 3.0),
            cpu_offload_adam=offload,
            use_torch_compile=True,
            device_map=dmap,
        )

    # Tier 3: 24-30 GB+ Cloud GPU (L4 24 GB, A10G 24 GB, A100 40/80 GB)
    if size_b <= 0.6:
        batch_size, grpo_g, offload = 32, 16, False
    elif size_b <= 1.6:
        batch_size, grpo_g, offload = 16, 12, False
    elif size_b <= 3.5:
        batch_size, grpo_g, offload = 8, 8, False
    else:
        batch_size, grpo_g, offload = 4, 8, True

    return ExecutionProfile(
        tier_name="cloud_24gb_plus",
        model_id=model_id,
        model_size_b=size_b,
        dtype=dtype,
        attn_implementation=attn,
        batch_size=batch_size,
        grpo_num_generations=grpo_g,
        chunk_size=128,
        gradient_checkpointing=(size_b >= 7.0),
        cpu_offload_adam=offload,
        use_torch_compile=True,
        device_map=("auto" if hw.gpu_count > 1 and size_b >= 7.0 else None),
    )


class CheckpointSyncManager:
    """Atomic step-level checkpoint manager with optional persistent sync."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        sync_dir: str | Path | None = None,
        hf_repo: str | None = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.ckpt_dir / "checkpoint_state.json"
        self.sync_dir = Path(sync_dir) if sync_dir else None
        if self.sync_dir is not None:
            self.sync_dir.mkdir(parents=True, exist_ok=True)
        self.hf_repo = hf_repo

    @staticmethod
    def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def save_step(
        self,
        step: int,
        payload: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> Path:
        """Persist step checkpoint atomically and sync to persistent storage."""
        step_dir = self.ckpt_dir / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        payload_path = step_dir / "payload.json"
        self._atomic_write_json(payload_path, payload or {"step": step})

        state = {
            "latest_step": int(step),
            "latest_dir": step_dir.name,
            "updated_unix": round(time.time(), 3),
            "metrics": metrics or {},
        }
        self._atomic_write_json(self.state_file, state)
        self.sync_to_remote(step_dir)
        return step_dir

    def sync_to_remote(self, step_dir: Path) -> dict[str, Any]:
        """Copy latest state and step directory to sync_dir (and HF Hub if configured)."""
        synced: dict[str, Any] = {"sync_dir": None, "hf_repo": None}
        if self.sync_dir is not None:
            dst_step = self.sync_dir / step_dir.name
            shutil.copytree(step_dir, dst_step, dirs_exist_ok=True)
            shutil.copy2(self.state_file, self.sync_dir / self.state_file.name)
            synced["sync_dir"] = str(dst_step)

        if self.hf_repo and os.environ.get("HF_TOKEN"):
            try:
                from huggingface_hub import HfApi

                api = HfApi(token=os.environ["HF_TOKEN"])
                api.upload_folder(
                    folder_path=str(self.ckpt_dir),
                    repo_id=self.hf_repo,
                    repo_type="model",
                    commit_message=f"Checkpoint sync {step_dir.name}",
                )
                synced["hf_repo"] = self.hf_repo
            except Exception as exc:
                synced["hf_error"] = str(exc)

        return synced

    def load_latest(self) -> dict[str, Any] | None:
        """Load the latest step state (pulling from sync_dir if local ckpt_dir is empty)."""
        if not self.state_file.exists() and self.sync_dir is not None:
            remote_state = self.sync_dir / self.state_file.name
            if remote_state.exists():
                shutil.copytree(self.sync_dir, self.ckpt_dir, dirs_exist_ok=True)

        if not self.state_file.exists():
            return None

        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        step_dir = self.ckpt_dir / state["latest_dir"]
        payload_path = step_dir / "payload.json"
        payload = json.loads(payload_path.read_text(encoding="utf-8")) if payload_path.exists() else {}
        return {
            "latest_step": int(state["latest_step"]),
            "step_dir": str(step_dir),
            "metrics": state.get("metrics", {}),
            "payload": payload,
        }


def resolve_local_or_hf_model(model_id: str) -> str:
    """Use local cached model dir or mounted Kaggle Model dir if present, else HF model_id."""
    env_dir = os.environ.get("CLOUD_LOCAL_MODEL_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        if p.is_dir() and (p / "config.json").exists():
            return str(p)

    if model_id == "Qwen/Qwen2.5-0.5B-Instruct":
        local_dir = REPO_ROOT / "models" / "base"
        if local_dir.is_dir() and (local_dir / "config.json").exists():
            return str(local_dir)
    if model_id == "Qwen/Qwen2.5-1.5B-Instruct":
        local_dir = REPO_ROOT / "models" / "base_1.5b"
        if local_dir.is_dir() and (local_dir / "config.json").exists():
            return str(local_dir)

    kaggle_input = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
    if kaggle_input.is_dir():
        configs = sorted(kaggle_input.rglob("config.json"))
        if configs:
            var_map = {
                "0.5B-Instruct": "0.5b-instruct",
                "1.5B-Instruct": "1.5b-instruct",
                "3B-Instruct": "3b-instruct",
                "7B-Instruct": "7b-instruct",
            }
            expected = next((v for k, v in var_map.items() if k in model_id), "")
            if expected:
                for cfg in configs:
                    if expected in str(cfg.parent).lower():
                        return str(cfg.parent)
            if len(configs) == 1:
                return str(configs[0].parent)

    return model_id


def compare_against_local_baseline(
    elapsed_s: float,
    items_evaluated: int,
    model_size_b: float,
) -> dict[str, Any]:
    """Compare cloud throughput against recorded local 4 GB / CPU baselines."""
    ref_key = "1.5b_val" if model_size_b >= 1.2 else "0.5b_all"
    ref = LOCAL_BASELINES[ref_key]
    cloud_s_per_item = elapsed_s / max(1, items_evaluated)
    speedup = ref["s_per_item"] / max(1e-6, cloud_s_per_item)
    return {
        "reference_baseline": ref_key,
        "local_s_per_item": ref["s_per_item"],
        "local_total_elapsed_s": ref["elapsed_s"],
        "cloud_items": items_evaluated,
        "cloud_elapsed_s": round(elapsed_s, 3),
        "cloud_s_per_item": round(cloud_s_per_item, 3),
        "speedup_vs_local": round(speedup, 2),
    }


def run_smoke_benchmark(
    hw: HardwareInfo,
    profile: ExecutionProfile,
    split: str = "proxy",
    out_dir: str | Path = REPO_ROOT / "cloud" / "dist" / "smoke_out",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run ``diagnostics/hard_5x_suite.py`` smoke benchmark and compare to local timing."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report_file = out_path / f"smoke_{split}.json"
    model_arg = resolve_local_or_hf_model(profile.model_id)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "diagnostics" / "hard_5x_suite.py"),
        "--model-dir",
        model_arg,
        "--device",
        "cuda" if hw.device == "cuda" else "cpu",
        "--dtype",
        profile.dtype,
        "--split",
        split,
        "--report-out",
        str(report_file),
    ]

    if dry_run:
        return {
            "status": "DRY_RUN",
            "command": cmd,
            "hardware": dataclasses.asdict(hw),
            "profile": dataclasses.asdict(profile),
            "expected_local_baseline": LOCAL_BASELINES["1.5b_val" if profile.model_size_b >= 1.2 else "0.5b_all"],
        }

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"hard_5x_suite.py exited with code {proc.returncode}")

    report = json.loads(report_file.read_text(encoding="utf-8"))
    items_evaluated = int(report.get("overall", {}).get("total", 0))
    comparison = compare_against_local_baseline(
        elapsed_s=elapsed_s,
        items_evaluated=items_evaluated,
        model_size_b=profile.model_size_b,
    )
    summary = {
        "status": "PASS",
        "hardware": dataclasses.asdict(hw),
        "profile": dataclasses.asdict(profile),
        "accuracy": report.get("overall", {}).get("accuracy"),
        "ppl": report.get("ppl"),
        "comparison": comparison,
        "report_file": str(report_file),
    }
    (out_path / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def export_profile_env(hw: HardwareInfo, profile: ExecutionProfile) -> dict[str, str]:
    """Export detected hardware/profile settings as environment variables for child scripts."""
    env_updates = {
        "CLOUD_TIER": profile.tier_name,
        "CLOUD_DEVICE": hw.device,
        "CLOUD_GPU_COUNT": str(hw.gpu_count),
        "CLOUD_PER_GPU_VRAM_GB": str(hw.per_gpu_vram_gb),
        "CLOUD_TOTAL_VRAM_GB": str(hw.total_vram_gb),
        "CLOUD_MODEL_ID": profile.model_id,
        "CLOUD_LOCAL_MODEL_DIR": resolve_local_or_hf_model(profile.model_id),
        "CLOUD_DTYPE": profile.dtype,
        "CLOUD_ATTN_IMPL": profile.attn_implementation,
        "CLOUD_BATCH_SIZE": str(profile.batch_size),
        "CLOUD_GRPO_G": str(profile.grpo_num_generations),
        "CLOUD_CHUNK_SIZE": str(profile.chunk_size),
        "CLOUD_GRAD_CKPT": "1" if profile.gradient_checkpointing else "0",
        "CLOUD_CPU_OFFLOAD_ADAM": "1" if profile.cpu_offload_adam else "0",
        "CLOUD_TORCH_COMPILE": "1" if profile.use_torch_compile else "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    os.environ.update(env_updates)
    return env_updates


def run_self_test() -> dict[str, Any]:
    """Verify VRAM profile matrix, checkpoint resume round-trip, and smoke dry-run."""
    t0 = time.perf_counter()

    # 1. Profile detection matrix
    scenarios = [
        ("cpu", 0.0, 0, None, "0.5b", "cpu_fallback", "float32", 1),
        ("rtx3050_4gb", 4.0, 1, (8, 6), "1.5b", "local_4gb", "bfloat16", 1),
        ("t4_16gb", 15.0, 1, (7, 5), "1.5b", "cloud_16gb", "float16", 8),
        ("p100_16gb", 16.0, 1, (6, 0), "0.5b", "cloud_16gb", "float16", 16),
        ("kaggle_2x_t4", 15.0, 2, (7, 5), "3b", "cloud_2x16gb", "float16", 4),
        ("modal_l4_24gb", 24.0, 1, (8, 9), "3b", "cloud_24gb_plus", "bfloat16", 8),
        ("modal_a10g_24gb", 24.0, 1, (8, 6), "7b", "cloud_24gb_plus", "bfloat16", 4),
    ]
    matrix_results: dict[str, Any] = {}
    for label, vram, gpus, sm, model, exp_tier, exp_dtype, exp_bs in scenarios:
        hw = detect_hardware(simulate_vram_gb=vram, simulate_gpus=gpus, simulate_sm=sm)
        prof = resolve_execution_profile(hw, model=model)
        assert prof.tier_name == exp_tier, f"{label}: expected {exp_tier}, got {prof.tier_name}"
        assert prof.dtype == exp_dtype, f"{label}: expected {exp_dtype}, got {prof.dtype}"
        assert prof.batch_size == exp_bs, f"{label}: expected bs={exp_bs}, got {prof.batch_size}"
        matrix_results[label] = {
            "tier": prof.tier_name,
            "dtype": prof.dtype,
            "batch_size": prof.batch_size,
            "grpo_G": prof.grpo_num_generations,
            "attn": prof.attn_implementation,
        }

    # 2. Step-level checkpoint save -> simulated timeout -> resume round-trip
    with tempfile.TemporaryDirectory(prefix="cloud_ckpt_test_") as tmp:
        tmp_path = Path(tmp)
        local_ckpt = tmp_path / "local_ckpt"
        remote_sync = tmp_path / "remote_sync"

        mgr1 = CheckpointSyncManager(local_ckpt, sync_dir=remote_sync)
        mgr1.save_step(10, payload={"weights": [1, 2, 3]}, metrics={"loss": 0.42})
        mgr1.save_step(20, payload={"weights": [4, 5, 6]}, metrics={"loss": 0.31})

        # Wipe local_ckpt to simulate session preemption, then resume from remote_sync
        shutil.rmtree(local_ckpt)
        mgr2 = CheckpointSyncManager(local_ckpt, sync_dir=remote_sync)
        resumed = mgr2.load_latest()
        assert resumed is not None
        assert resumed["latest_step"] == 20
        assert resumed["payload"] == {"weights": [4, 5, 6]}
        assert resumed["metrics"]["loss"] == 0.31

    # 3. Smoke benchmark dry-run + baseline comparison math
    hw_l4 = detect_hardware(simulate_vram_gb=24.0, simulate_gpus=1, simulate_sm=(8, 9))
    prof_l4 = resolve_execution_profile(hw_l4, model="0.5b")
    dry = run_smoke_benchmark(hw_l4, prof_l4, split="proxy", dry_run=True)
    assert dry["status"] == "DRY_RUN"
    cmp_res = compare_against_local_baseline(elapsed_s=45.0, items_evaluated=216, model_size_b=0.5)
    assert cmp_res["speedup_vs_local"] > 10.0

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "profile_matrix": matrix_results,
        "checkpoint_resume": "PASS",
        "smoke_dry_run": "PASS",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified Cloud GPU Runner.")
    parser.add_argument("--model", default="0.5b", help="Model alias (0.5b, 1.5b, 3b, 7b) or HF ID.")
    parser.add_argument("--split", default="proxy", choices=["proxy", "dev", "val", "ood", "all"])
    parser.add_argument("--smoke-benchmark", action="store_true", help="Run hard_5x_suite smoke benchmark.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved profile and command without running.")
    parser.add_argument("--ckpt-dir", default=str(REPO_ROOT / "cloud" / "dist" / "checkpoints"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "cloud" / "dist" / "smoke_out"))
    parser.add_argument("--sync-dir", default=None, help="Persistent sync dir (Drive/Kaggle/Modal Volume).")
    parser.add_argument("--hf-repo", default=None, help="Optional HF Hub repo for checkpoint sync.")
    parser.add_argument("--run-cmd", default=None, help="Optional shell command to run with CLOUD_* env vars.")
    parser.add_argument("--simulate-vram-gb", type=float, default=None, help="Simulate GPU VRAM for testing.")
    parser.add_argument("--simulate-gpus", type=int, default=1, help="Simulate GPU count for testing.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only self-test.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    hw = detect_hardware(simulate_vram_gb=args.simulate_vram_gb, simulate_gpus=args.simulate_gpus)
    profile = resolve_execution_profile(hw, model=args.model)
    env_vars = export_profile_env(hw, profile)
    os.environ["CLOUD_OUTPUT_DIR"] = str(args.out_dir)

    if args.smoke_benchmark:
        res = run_smoke_benchmark(hw, profile, split=args.split, out_dir=args.out_dir, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if args.run_cmd:
        if args.dry_run:
            print(json.dumps({"status": "DRY_RUN", "run_cmd": args.run_cmd, "env": env_vars}, indent=2))
            return 0
        proc = subprocess.run(args.run_cmd, shell=True, cwd=str(REPO_ROOT), check=False)
        return proc.returncode

    print(
        json.dumps(
            {
                "hardware": dataclasses.asdict(hw),
                "profile": dataclasses.asdict(profile),
                "env": env_vars,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
