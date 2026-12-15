"""Shared configuration, paths, thresholds, and system helpers."""

from __future__ import annotations

import gc
import json
import os
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any

# Workspace & directory paths
ROOT: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = ROOT / "models"
BASE_MODEL_DIR: Path = MODELS_DIR / "base"
SECONDARY_MODEL_DIR: Path = MODELS_DIR / "secondary"
TMP_CKPT_DIR: Path = ROOT / "tmp_ckpt"
BEST_CKPT_DIR: Path = ROOT / "best_ckpt"
TRANSFORMS_DIR: Path = ROOT / "transforms"
DIAGNOSTICS_DIR: Path = ROOT / "diagnostics"
EXPERIMENTS_JSONL: Path = ROOT / "experiments.jsonl"
RESEARCH_LOG_MD: Path = ROOT / "research_log.md"
RUNTIME_CONFIG_JSON: Path = ROOT / "runtime_config.json"

# Model IDs
BASE_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"
FALLBACK_MODEL_ID: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
SECONDARY_MODELS: dict[str, str] = {
    "coder": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "base_pretrain": "Qwen/Qwen2.5-0.5B",
}

# Hardware & evaluation thresholds
NUM_THREADS: int = 10
MAX_RAM_MB: int = 16384
DEFAULT_EVAL_DEVICE: str = "auto"
MAX_PPL_INCREASE_RATIO: float = 1.10
STAGE1_MAX_PPL_RATIO: float = 1.35
MAX_NEW_TOKENS_STAGE1: int = 96
MAX_NEW_TOKENS_DEV: int = 128
FULL_EVAL_TIMEOUT_SEC: int = 1200

_PEAK_RSS_MB: float = 0.0


def configure_cpu_env(configure_torch: bool = True) -> None:
    """Pin CPU thread counts in environment variables and PyTorch (when available)."""
    threads_str = str(NUM_THREADS)
    os.environ["OMP_NUM_THREADS"] = threads_str
    os.environ["MKL_NUM_THREADS"] = threads_str
    os.environ["OPENBLAS_NUM_THREADS"] = threads_str
    os.environ["NUMEXPR_NUM_THREADS"] = threads_str
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if not configure_torch and "torch" not in sys.modules:
        return

    try:
        import torch  # noqa: WPS433

        torch.set_num_threads(NUM_THREADS)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Already set or parallel work has started.
            pass
    except ImportError:
        pass


def get_ram_stats() -> dict[str, float]:
    """Return current and peak process RSS in MiB via psutil."""
    global _PEAK_RSS_MB
    import psutil  # noqa: WPS433

    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    rss_mb = mem.rss / (1024.0 * 1024.0)
    peak_bytes = getattr(mem, "peak_wset", None)
    if peak_bytes is None:
        peak_bytes = mem.rss
    peak_mb = max(rss_mb, peak_bytes / (1024.0 * 1024.0), _PEAK_RSS_MB)
    _PEAK_RSS_MB = peak_mb
    return {
        "rss_mb": round(rss_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
    }


def _handle_remove_readonly(func: Any, path: str, exc_info: Any) -> None:
    """Clear read-only attribute on Windows if unlink fails, then retry."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        raise


def safe_rmtree(path: str | Path, retries: int = 10, delay: float = 0.5) -> None:
    """Remove a directory tree with gc.collect() and retries for Windows file locks."""
    target = Path(path)
    if not target.exists():
        return

    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        gc.collect()
        try:
            shutil.rmtree(target, onerror=_handle_remove_readonly)
            if not target.exists():
                return
        except FileNotFoundError:
            return
        except OSError as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(delay)

    if target.exists() and last_exc is not None:
        raise last_exc


def load_runtime_config() -> dict[str, Any]:
    """Load runtime_config.json if present, returning an empty dict otherwise."""
    if not RUNTIME_CONFIG_JSON.exists():
        return {}
    text = RUNTIME_CONFIG_JSON.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {RUNTIME_CONFIG_JSON}, got {type(data).__name__}")
    return data


def save_runtime_config(cfg: dict[str, Any]) -> None:
    """Atomically write cfg to runtime_config.json."""
    RUNTIME_CONFIG_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = RUNTIME_CONFIG_JSON.with_name(f"{RUNTIME_CONFIG_JSON.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, RUNTIME_CONFIG_JSON)
