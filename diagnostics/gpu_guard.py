"""Hardware safety guards for single-GPU execution on RTX 3050 (4 GB VRAM).

Provides:
- ``SingleGPULock``: Inter-process lockfile (``diagnostics/.gpu.lock``) with
  atomic creation, token ownership verification, and stale-PID cleanup.
- ``ThermalWatchdog``: ``nvidia-smi`` GPU temperature monitor that pauses
  execution at ``>= max_temp_c`` (80 C) until cooling to ``<= resume_temp_c`` (70 C).
- ``configure_cuda_memory``: Sets ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``.
- ``assert_vram_under``: Enforces strict peak/current VRAM budget (<= 3.6 GiB).
- ``assert_ram_under``: Enforces host process RSS budget (<= 8.0 GiB).
- ``BurstTimer``: Enforces max burst runtime (<= 25.0 minutes).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

GIB = 1024 ** 3
DEFAULT_LOCK_PATH = Path(__file__).resolve().parent / ".gpu.lock"

_LOGGER = logging.getLogger("diagnostics.gpu_guard")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    _LOGGER.addHandler(_handler)
    _LOGGER.setLevel(logging.INFO)

_IN_PROCESS_LOCK = threading.Lock()
_OWNED_LOCKS: dict[Path, dict[str, Any]] = {}


class GPULockTimeoutError(TimeoutError):
    """Raised when ``SingleGPULock`` cannot acquire the GPU lock before timeout."""


class ThermalTimeoutError(TimeoutError):
    """Raised when GPU fails to cool down within ``max_cooldown_s``."""


class MemoryBudgetError(MemoryError):
    """Raised when VRAM or host RAM exceeds its configured hard limit."""


class BurstTimeoutError(TimeoutError):
    """Raised when a burst run exceeds its maximum allowed duration."""


def _is_pid_alive(pid: int) -> bool:
    """Return True if ``pid`` corresponds to a live, non-zombie OS process."""
    if pid <= 0:
        return False

    try:
        import psutil  # type: ignore

        if not psutil.pid_exists(pid):
            return False
        try:
            proc = psutil.Process(pid)
            if not proc.is_running():
                return False
            if proc.status() == psutil.STATUS_ZOMBIE:
                return False
            return True
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied:
            # Process exists but belongs to another privilege context.
            return True
    except ImportError:
        pass

    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            err = ctypes.get_last_error()
            # ERROR_ACCESS_DENIED (5) means process exists.
            return err == 5
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_lock_metadata(lock_path: Path) -> tuple[dict[str, Any] | None, bool]:
    """Read lockfile JSON metadata.

    Returns ``(data, parse_ok)``.
    """
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None, True
    except OSError:
        return None, False

    if not raw:
        return None, False

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "pid" in parsed:
            return parsed, True
    except json.JSONDecodeError:
        pass

    # Support legacy plain-PID lockfiles if present.
    try:
        pid = int(raw.splitlines()[0].strip())
        return {"pid": pid}, True
    except (ValueError, IndexError):
        return None, False


class SingleGPULock:
    """Inter-process file lock serializing GPU access via ``diagnostics/.gpu.lock``."""

    def __init__(
        self,
        lock_path: str | Path = DEFAULT_LOCK_PATH,
        timeout_s: float = 120.0,
        poll_s: float = 0.25,
        corrupt_grace_s: float = 2.0,
        stale_age_s: float | None = None,
        label: str = "gpu-worker",
        logger: logging.Logger | None = None,
    ) -> None:
        self.lock_path = Path(lock_path).resolve()
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self.corrupt_grace_s = float(corrupt_grace_s)
        self.stale_age_s = float(stale_age_s) if stale_age_s is not None else None
        self.label = label
        self.logger = logger or _LOGGER

        self._token: str | None = None
        self._acquired = False
        self._reentrant_depth = 0

    def _try_cleanup_stale(self) -> bool:
        """Remove lockfile if its owning PID is dead or corrupt past grace period."""
        if not self.lock_path.exists():
            return False

        meta, parse_ok = _read_lock_metadata(self.lock_path)
        now = time.time()

        try:
            stat_info = self.lock_path.stat()
            file_age = max(0.0, now - stat_info.st_mtime)
        except FileNotFoundError:
            return True
        except OSError:
            file_age = 0.0

        stale_reason: str | None = None
        if not parse_ok:
            if file_age >= self.corrupt_grace_s:
                stale_reason = f"corrupt/empty lockfile older than {self.corrupt_grace_s:.1f}s"
        elif meta is not None:
            try:
                owner_pid = int(meta["pid"])
            except (KeyError, TypeError, ValueError):
                owner_pid = -1
            if not _is_pid_alive(owner_pid):
                stale_reason = f"dead owner PID {owner_pid}"
            elif self.stale_age_s is not None:
                created_at = float(meta.get("created_at", stat_info.st_mtime))
                if (now - created_at) > self.stale_age_s:
                    stale_reason = f"lock age {(now - created_at):.1f}s > {self.stale_age_s:.1f}s"

        if stale_reason is None:
            return False

        try:
            self.lock_path.unlink()
            self.logger.warning(
                "Cleaned stale GPU lock %s (%s).", self.lock_path, stale_reason
            )
            return True
        except FileNotFoundError:
            return True
        except OSError:
            return False

    def acquire(self) -> "SingleGPULock":
        """Acquire the inter-process GPU lock, waiting up to ``timeout_s``."""
        with _IN_PROCESS_LOCK:
            owned = _OWNED_LOCKS.get(self.lock_path)
            if owned is not None and owned.get("thread_id") == threading.get_ident():
                owned["depth"] += 1
                self._reentrant_depth += 1
                self._acquired = True
                return self

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.0, self.timeout_s)
        token = uuid.uuid4().hex

        while True:
            self._try_cleanup_stale()
            payload = json.dumps(
                {
                    "pid": os.getpid(),
                    "thread_id": threading.get_ident(),
                    "token": token,
                    "label": self.label,
                    "created_at": time.time(),
                }
            )
            try:
                fd = os.open(
                    str(self.lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o644,
                )
                try:
                    os.write(fd, (payload + "\n").encode("utf-8"))
                    os.fsync(fd)
                finally:
                    os.close(fd)

                self._token = token
                self._acquired = True
                with _IN_PROCESS_LOCK:
                    _OWNED_LOCKS[self.lock_path] = {
                        "token": token,
                        "thread_id": threading.get_ident(),
                        "depth": 1,
                    }
                return self
            except FileExistsError:
                pass
            except OSError as exc:
                # Transient Windows sharing/permission error during concurrent unlink.
                if time.monotonic() >= deadline:
                    raise GPULockTimeoutError(
                        f"Timed out acquiring GPU lock {self.lock_path}: {exc}"
                    ) from exc

            if time.monotonic() >= deadline:
                meta, _ = _read_lock_metadata(self.lock_path)
                raise GPULockTimeoutError(
                    f"Timed out after {self.timeout_s:.1f}s waiting for GPU lock "
                    f"{self.lock_path} (held by {meta})."
                )
            time.sleep(self.poll_s)

    def release(self) -> None:
        """Release the lockfile if still owned by this instance."""
        if not self._acquired:
            return

        with _IN_PROCESS_LOCK:
            if self._reentrant_depth > 0:
                self._reentrant_depth -= 1
                owned = _OWNED_LOCKS.get(self.lock_path)
                if owned is not None and owned["depth"] > 1:
                    owned["depth"] -= 1
                    self._acquired = False
                    return

            owned = _OWNED_LOCKS.get(self.lock_path)
            if owned is not None and owned.get("token") == self._token:
                _OWNED_LOCKS.pop(self.lock_path, None)

        meta, parse_ok = _read_lock_metadata(self.lock_path)
        if parse_ok and meta is not None and meta.get("token") == self._token:
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.logger.warning("Failed to unlink GPU lock %s: %s", self.lock_path, exc)

        self._token = None
        self._acquired = False

    def __enter__(self) -> "SingleGPULock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


def query_gpu_temperature(gpu_index: int = 0) -> float | None:
    """Query GPU temperature in Celsius via ``nvidia-smi``.

    Returns ``None`` if ``nvidia-smi`` is unavailable or returns unparseable output.
    """
    cmd = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if gpu_index < 0 or gpu_index >= len(lines):
        return None
    try:
        return float(lines[gpu_index].split(",")[0].strip())
    except ValueError:
        return None


def query_nvidia_smi_memory_gib(gpu_index: int = 0) -> dict[str, float] | None:
    """Return ``used_gb``, ``free_gb``, ``total_gb`` (in GiB) from ``nvidia-smi``."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if gpu_index < 0 or gpu_index >= len(lines):
        return None

    parts = [p.strip() for p in lines[gpu_index].split(",")]
    if len(parts) < 3:
        return None
    try:
        used_mib, free_mib, total_mib = float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None

    return {
        "used_gb": used_mib / 1024.0,
        "free_gb": free_mib / 1024.0,
        "total_gb": total_mib / 1024.0,
    }


class ThermalWatchdog:
    """Pause execution when GPU reaches ``max_temp_c`` until ``resume_temp_c``."""

    def __init__(
        self,
        max_temp_c: float = 80.0,
        resume_temp_c: float = 70.0,
        poll_s: float = 5.0,
        gpu_index: int = 0,
        max_cooldown_s: float = 600.0,
        logger: logging.Logger | None = None,
        temp_reader: Callable[[], float | None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if resume_temp_c > max_temp_c:
            raise ValueError(
                f"resume_temp_c ({resume_temp_c}) must be <= max_temp_c ({max_temp_c})."
            )
        self.max_temp_c = float(max_temp_c)
        self.resume_temp_c = float(resume_temp_c)
        self.poll_s = float(poll_s)
        self.gpu_index = int(gpu_index)
        self.max_cooldown_s = float(max_cooldown_s)
        self.logger = logger or _LOGGER
        self._temp_reader = temp_reader or (lambda: query_gpu_temperature(self.gpu_index))
        self._sleep = sleep_fn

        self.cooldown_events: int = 0
        self.total_cooldown_s: float = 0.0
        self.last_temp_c: float | None = None

    def check_and_cool(self) -> dict[str, Any]:
        """Check GPU temperature; pause and poll if ``>= max_temp_c`` until ``<= resume_temp_c``."""
        temp = self._temp_reader()
        self.last_temp_c = temp
        if temp is None:
            return {"temp_c": None, "cooled": False, "wait_s": 0.0}

        if temp < self.max_temp_c:
            return {"temp_c": temp, "cooled": False, "wait_s": 0.0}

        initial_temp = temp
        start = time.monotonic()
        self.logger.warning(
            "ThermalWatchdog triggered: GPU temp %.1f C >= %.1f C. "
            "Pausing until <= %.1f C (poll=%.1fs).",
            initial_temp,
            self.max_temp_c,
            self.resume_temp_c,
            self.poll_s,
        )

        # Best-effort cache flush before idling if torch CUDA is already active.
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

        while temp is None or temp > self.resume_temp_c:
            elapsed = time.monotonic() - start
            if elapsed >= self.max_cooldown_s:
                last_str = f"{temp:.1f} C" if temp is not None else "unavailable (None)"
                raise ThermalTimeoutError(
                    f"GPU failed to cool to <= {self.resume_temp_c:.1f} C within "
                    f"{self.max_cooldown_s:.1f}s (last temp: {last_str})."
                )
            self._sleep(self.poll_s)
            temp = self._temp_reader()
            self.last_temp_c = temp

        wait_s = time.monotonic() - start
        self.cooldown_events += 1
        self.total_cooldown_s += wait_s
        self.logger.info(
            "ThermalWatchdog resumed: GPU cooled from %.1f C to %s C in %.1fs "
            "(events=%d, total_cooldown=%.1fs).",
            initial_temp,
            f"{temp:.1f}" if temp is not None else "N/A",
            wait_s,
            self.cooldown_events,
            self.total_cooldown_s,
        )
        return {
            "temp_c": temp,
            "cooled": True,
            "wait_s": wait_s,
            "initial_temp_c": initial_temp,
        }

    def __call__(self) -> dict[str, Any]:
        return self.check_and_cool()


def configure_cuda_memory(
    expandable_segments: bool = True,
    memory_fraction: float | None = None,
    device: int = 0,
    enable_tf32: bool = True,
) -> dict[str, Any]:
    """Configure PyTorch CUDA allocator (``expandable_segments:True``) for 4 GB VRAM."""
    if expandable_segments:
        existing = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
        if not existing:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        elif "expandable_segments" not in existing:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{existing},expandable_segments:True"

    info: dict[str, Any] = {
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "cuda_available": False,
        "device": device,
    }

    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(device)
            info["device_name"] = props.name
            info["total_vram_gb"] = round(props.total_memory / GIB, 4)
            if enable_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            if memory_fraction is not None:
                torch.cuda.set_per_process_memory_fraction(float(memory_fraction), device)
                info["memory_fraction"] = float(memory_fraction)
    except ImportError:
        pass

    return info


def _check_vram_stats_under(
    stats: dict[str, float],
    limit_gb: float,
    include_reserved: bool = True,
) -> None:
    """Validate observed current/peak VRAM stats against ``limit_gb`` GiB."""
    observed = (
        max(
            stats["allocated_gb"],
            stats["peak_allocated_gb"],
            stats["reserved_gb"],
            stats["peak_reserved_gb"],
        )
        if include_reserved
        else max(stats["allocated_gb"], stats["peak_allocated_gb"])
    )
    if observed > limit_gb:
        raise MemoryBudgetError(
            f"VRAM budget exceeded: observed {observed:.4f} GiB > limit {limit_gb:.4f} GiB "
            f"(alloc={stats['allocated_gb']:.4f}, peak_alloc={stats['peak_allocated_gb']:.4f}, "
            f"reserved={stats['reserved_gb']:.4f}, peak_reserved={stats['peak_reserved_gb']:.4f})."
        )


def assert_vram_under(
    limit_gb: float = 3.6,
    device: int = 0,
    include_reserved: bool = True,
) -> dict[str, float]:
    """Assert current and peak PyTorch CUDA VRAM are strictly ``<= limit_gb`` GiB."""
    stats: dict[str, float] = {
        "limit_gb": float(limit_gb),
        "allocated_gb": 0.0,
        "reserved_gb": 0.0,
        "peak_allocated_gb": 0.0,
        "peak_reserved_gb": 0.0,
    }

    try:
        import torch

        if torch.cuda.is_available():
            stats["allocated_gb"] = torch.cuda.memory_allocated(device) / GIB
            stats["reserved_gb"] = torch.cuda.memory_reserved(device) / GIB
            stats["peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / GIB
            stats["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / GIB
    except ImportError:
        pass

    smi_mem = query_nvidia_smi_memory_gib(device)
    if smi_mem is not None:
        stats["nvidia_smi_used_gb"] = smi_mem["used_gb"]
        stats["nvidia_smi_free_gb"] = smi_mem["free_gb"]
        stats["nvidia_smi_total_gb"] = smi_mem["total_gb"]

    _check_vram_stats_under(stats, limit_gb=limit_gb, include_reserved=include_reserved)
    return stats


def assert_ram_under(limit_gb: float = 8.0) -> dict[str, float]:
    """Assert current process host RSS is ``<= limit_gb`` GiB."""
    import psutil  # type: ignore

    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    rss_gb = mem.rss / GIB
    peak_wset = getattr(mem, "peak_wset", mem.rss)
    peak_rss_gb = max(rss_gb, peak_wset / GIB)
    sys_avail_gb = psutil.virtual_memory().available / GIB

    stats = {
        "limit_gb": float(limit_gb),
        "rss_gb": rss_gb,
        "peak_rss_gb": peak_rss_gb,
        "system_available_gb": sys_avail_gb,
    }
    if rss_gb > limit_gb:
        raise MemoryBudgetError(
            f"Host RAM budget exceeded: process RSS {rss_gb:.4f} GiB > "
            f"limit {limit_gb:.4f} GiB."
        )
    return stats


class BurstTimer:
    """Enforces maximum burst duration (default 25.0 minutes)."""

    def __init__(self, max_minutes: float = 25.0) -> None:
        if max_minutes <= 0:
            raise ValueError("max_minutes must be > 0.")
        self.max_minutes = float(max_minutes)
        self.max_seconds = self.max_minutes * 60.0
        self._start = time.monotonic()

    def reset(self) -> None:
        self._start = time.monotonic()

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._start

    def elapsed_minutes(self) -> float:
        return self.elapsed_seconds() / 60.0

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed_seconds())

    def remaining_minutes(self) -> float:
        return self.remaining_seconds() / 60.0

    def is_expired(self) -> bool:
        return self.elapsed_seconds() > self.max_seconds

    def check(self, raise_on_expire: bool = True) -> float:
        """Return remaining seconds, or raise ``BurstTimeoutError`` if expired."""
        elapsed = self.elapsed_seconds()
        if elapsed > self.max_seconds:
            if raise_on_expire:
                raise BurstTimeoutError(
                    f"Burst timer expired: elapsed {elapsed / 60.0:.2f} min > "
                    f"max {self.max_minutes:.2f} min."
                )
            return 0.0
        return self.max_seconds - elapsed

    def __enter__(self) -> "BurstTimer":
        self.reset()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None


def run_self_test() -> dict[str, Any]:
    """Run CPU + ``nvidia-smi`` unit tests verifying all guards on Windows."""
    import tempfile

    results: dict[str, Any] = {}

    # 1. Configure CUDA memory & query nvidia-smi
    mem_cfg = configure_cuda_memory()
    results["configure_cuda_memory"] = mem_cfg
    assert "expandable_segments:True" in mem_cfg["PYTORCH_CUDA_ALLOC_CONF"]

    temp_c = query_gpu_temperature()
    smi_mem = query_nvidia_smi_memory_gib()
    results["nvidia_smi_temp_c"] = temp_c
    results["nvidia_smi_mem_gib"] = smi_mem
    assert temp_c is not None and 0.0 < temp_c < 120.0, f"Unexpected GPU temp: {temp_c}"
    assert smi_mem is not None and smi_mem["total_gb"] > 3.5, f"Unexpected VRAM: {smi_mem}"

    # 2. SingleGPULock: acquire/release, reentrancy, stale-PID cleanup, live contention
    with tempfile.TemporaryDirectory() as tmpdir:
        test_lock = Path(tmpdir) / ".test_gpu.lock"

        # 2a. Normal acquire & reentrant enter & cleanup on exit
        with SingleGPULock(lock_path=test_lock, timeout_s=2.0) as lk:
            assert test_lock.exists(), "Lockfile should exist while held"
            with SingleGPULock(lock_path=test_lock, timeout_s=0.5):
                assert test_lock.exists()
            assert test_lock.exists(), "Outer lock must remain until outer exit"
        assert not test_lock.exists(), "Lockfile should be removed after exit"

        # 2b. Stale-PID cleanup (PID 99999999 is non-existent on Windows)
        test_lock.write_text(
            json.dumps({"pid": 99999999, "token": "dead", "created_at": 0.0}),
            encoding="utf-8",
        )
        with SingleGPULock(lock_path=test_lock, timeout_s=2.0):
            meta, ok = _read_lock_metadata(test_lock)
            assert ok and meta is not None and meta["pid"] == os.getpid()
        assert not test_lock.exists()

        # 2c. Live inter-process contention check
        holder_code = (
            "import sys, time; sys.path.insert(0, r'"
            + str(Path(__file__).resolve().parent.parent)
            + "'); from diagnostics.gpu_guard import SingleGPULock; "
            f"lk = SingleGPULock(lock_path=r'{test_lock}', timeout_s=5.0); "
            "lk.acquire(); time.sleep(0.8); lk.release()"
        )
        proc = subprocess.Popen([sys.executable, "-c", holder_code])
        try:
            # Wait briefly until child owns the lockfile
            wait_start = time.monotonic()
            while not test_lock.exists() and (time.monotonic() - wait_start) < 3.0:
                time.sleep(0.05)
            assert test_lock.exists(), "Child process did not create lockfile"

            # Short timeout must fail while child holds lock
            timed_out = False
            try:
                with SingleGPULock(lock_path=test_lock, timeout_s=0.25, poll_s=0.05):
                    pass
            except GPULockTimeoutError:
                timed_out = True
            assert timed_out, "Expected GPULockTimeoutError while live child held lock"

            # Longer timeout must succeed once child exits
            with SingleGPULock(lock_path=test_lock, timeout_s=5.0, poll_s=0.05):
                assert test_lock.exists()
        finally:
            proc.wait(timeout=5.0)
        assert not test_lock.exists()

    results["lock_tests"] = "passed"

    # 3. ThermalWatchdog: real reading + simulated hysteresis >=80 -> <=70
    real_wd = ThermalWatchdog(max_temp_c=80.0, resume_temp_c=70.0, poll_s=5.0)
    real_res = real_wd.check_and_cool()
    assert real_res["temp_c"] == temp_c or real_res["temp_c"] is not None
    assert real_res["cooled"] is False

    temps = iter([79.0, 81.0, 76.0, 71.0, 70.0])
    sleep_calls: list[float] = []
    sim_wd = ThermalWatchdog(
        max_temp_c=80.0,
        resume_temp_c=70.0,
        poll_s=5.0,
        temp_reader=lambda: next(temps),
        sleep_fn=lambda s: sleep_calls.append(s),
    )
    res1 = sim_wd.check_and_cool()
    assert res1["cooled"] is False and res1["temp_c"] == 79.0
    res2 = sim_wd.check_and_cool()
    assert res2["cooled"] is True and res2["temp_c"] == 70.0
    assert len(sleep_calls) == 3, f"Expected 3 poll sleeps (81->76->71->70), got {sleep_calls}"
    assert sim_wd.cooldown_events == 1

    # 3b. Transient None read during cooldown must keep polling until <= resume_temp_c
    none_temps = iter([82.0, None, 74.0, 69.0])
    none_sleeps: list[float] = []
    none_wd = ThermalWatchdog(
        max_temp_c=80.0,
        resume_temp_c=70.0,
        poll_s=5.0,
        temp_reader=lambda: next(none_temps),
        sleep_fn=lambda s: none_sleeps.append(s),
    )
    none_res = none_wd.check_and_cool()
    assert none_res["cooled"] is True and none_res["temp_c"] == 69.0
    assert len(none_sleeps) == 3, f"Expected 3 sleeps across None->74->69, got {none_sleeps}"

    # 3c. Persistent None during cooldown must raise ThermalTimeoutError at max_cooldown_s
    stuck_temps = iter([83.0, None, None, None, None, None])
    stuck_wd = ThermalWatchdog(
        max_temp_c=80.0,
        resume_temp_c=70.0,
        poll_s=0.02,
        max_cooldown_s=0.03,
        temp_reader=lambda: next(stuck_temps, None),
        sleep_fn=lambda s: time.sleep(s),
    )
    stuck_failed = False
    try:
        stuck_wd.check_and_cool()
    except ThermalTimeoutError:
        stuck_failed = True
    assert stuck_failed, "Expected ThermalTimeoutError when temp stays None past max_cooldown_s"

    results["thermal_tests"] = {"passed": True, "live_temp_c": temp_c, "none_resilience": True}

    # 4. VRAM, RAM, and BurstTimer checks
    ram_stats = assert_ram_under(limit_gb=8.0)
    vram_stats = assert_vram_under(limit_gb=3.6)

    peak_reserved_caught = False
    try:
        _check_vram_stats_under(
            {
                "allocated_gb": 1.0,
                "peak_allocated_gb": 2.0,
                "reserved_gb": 2.5,
                "peak_reserved_gb": 3.7,
            },
            limit_gb=3.6,
            include_reserved=True,
        )
    except MemoryBudgetError:
        peak_reserved_caught = True
    assert peak_reserved_caught, "Expected MemoryBudgetError on transient peak_reserved_gb > 3.6"

    ram_failed = False
    try:
        assert_ram_under(limit_gb=0.0001)
    except MemoryBudgetError:
        ram_failed = True
    assert ram_failed, "Expected MemoryBudgetError for tiny RAM limit"

    timer = BurstTimer(max_minutes=25.0)
    assert not timer.is_expired()
    assert timer.check() > 1400.0

    expired_timer = BurstTimer(max_minutes=1e-6)
    time.sleep(0.05)
    timer_failed = False
    try:
        expired_timer.check()
    except BurstTimeoutError:
        timer_failed = True
    assert timer_failed, "Expected BurstTimeoutError for expired BurstTimer"

    results["ram_stats"] = ram_stats
    results["vram_stats"] = vram_stats
    results["burst_timer"] = "passed"
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hardware safety guards for RTX 3050 4 GB.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU + nvidia-smi self-test suite.",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
