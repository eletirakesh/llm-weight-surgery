"""Portable codebase bundler for free cloud GPU runners.

Packages only the minimal, path-independent codebase needed for cloud execution:
- ``benchmark.py``
- ``config.py``
- ``diagnostics/hard_5x_suite.py``, ``diagnostics/gpu_guard.py`` (+ ``__init__.py``)
- ``paradigms/``
- ``transforms/``
- ``cloud/`` (excluding ``cloud/dist/``)

Strictly excludes ``.venv/``, ``models/``, ``tmp_ckpt/``, ``best_ckpt/``,
``__pycache__/``, git metadata, and large model/checkpoint binaries.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_PATH = REPO_ROOT / "cloud" / "dist" / "code_bundle.tar.gz"

REQUIRED_FILES: tuple[str, ...] = (
    "benchmark.py",
    "config.py",
    "diagnostics/hard_5x_suite.py",
    "diagnostics/gpu_guard.py",
    "paradigms/common.py",
    "transforms/__init__.py",
)

INCLUDE_DIRS: tuple[str, ...] = (
    "paradigms",
    "transforms",
    "cloud",
)

INCLUDE_EXACT_FILES: tuple[str, ...] = (
    "benchmark.py",
    "config.py",
    "diagnostics/__init__.py",
    "diagnostics/hard_5x_suite.py",
    "diagnostics/gpu_guard.py",
)

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "models",
        "tmp_ckpt",
        "best_ckpt",
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".mypy_cache",
        "dist",
        "proxy_results",
    }
)

EXCLUDED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".tar",
        ".gz",
        ".zip",
        ".lock",
        ".log",
    }
)

MAX_SINGLE_FILE_BYTES: int = 2 * 1024 * 1024  # 2 MiB guard against accidental data/weights


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_excluded(rel_posix: str, path: Path) -> bool:
    parts = rel_posix.split("/")
    if any(part in EXCLUDED_DIR_NAMES for part in parts[:-1]):
        return True
    if path.name in {".gpu.lock", ".DS_Store"}:
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if rel_posix.startswith("cloud/dist/"):
        return True
    return False


def collect_bundle_files(root: Path = REPO_ROOT) -> list[tuple[str, Path]]:
    """Collect sorted ``(arcname_posix, absolute_path)`` pairs to bundle."""
    collected: dict[str, Path] = {}

    for rel in INCLUDE_EXACT_FILES:
        candidate = root / rel
        if candidate.is_file():
            collected[rel] = candidate

    for d_name in INCLUDE_DIRS:
        d_path = root / d_name
        if not d_path.is_dir():
            continue
        for item in sorted(d_path.rglob("*")):
            if not item.is_file():
                continue
            rel_posix = item.relative_to(root).as_posix()
            if _is_excluded(rel_posix, item):
                continue
            collected[rel_posix] = item

    return sorted(collected.items(), key=lambda kv: kv[0])


def pack_bundle(
    out_path: str | Path = DEFAULT_OUT_PATH,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Create a portable ``.tar.gz`` codebase bundle and return its manifest."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    files = collect_bundle_files(root=root)
    arcnames = {arc for arc, _ in files}
    missing = [req for req in REQUIRED_FILES if req not in arcnames]
    if missing:
        raise FileNotFoundError(f"Missing required files for bundle: {missing}")

    manifest_files: list[dict[str, Any]] = []
    total_bytes = 0

    tmp_out = out.with_suffix(".tmp.tar.gz")
    with tarfile.open(tmp_out, "w:gz", format=tarfile.USTAR_FORMAT) as tf:
        # Ensure diagnostics/__init__.py exists in the bundle even if absent locally.
        if "diagnostics/__init__.py" not in arcnames:
            init_bytes = b'"""Diagnostics package."""\n'
            ti = tarfile.TarInfo("diagnostics/__init__.py")
            ti.size = len(init_bytes)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(init_bytes))
            manifest_files.append(
                {
                    "path": "diagnostics/__init__.py",
                    "bytes": len(init_bytes),
                    "sha256": _sha256_bytes(init_bytes),
                    "synthetic": True,
                }
            )
            total_bytes += len(init_bytes)

        for arcname, abs_path in files:
            data = abs_path.read_bytes()
            if len(data) > MAX_SINGLE_FILE_BYTES:
                raise ValueError(
                    f"Refusing to bundle oversized file {arcname} ({len(data)} bytes > {MAX_SINGLE_FILE_BYTES})"
                )
            ti = tarfile.TarInfo(arcname)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
            manifest_files.append(
                {
                    "path": arcname,
                    "bytes": len(data),
                    "sha256": _sha256_bytes(data),
                }
            )
            total_bytes += len(data)

        manifest: dict[str, Any] = {
            "version": 1,
            "created_unix": round(time.time(), 3),
            "file_count": len(manifest_files),
            "total_uncompressed_bytes": total_bytes,
            "required_files": list(REQUIRED_FILES),
            "files": manifest_files,
        }
        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        m_info = tarfile.TarInfo("bundle_manifest.json")
        m_info.size = len(manifest_bytes)
        m_info.mode = 0o644
        tf.addfile(m_info, io.BytesIO(manifest_bytes))

    tmp_out.replace(out)
    manifest["bundle_path"] = str(out)
    manifest["bundle_bytes"] = out.stat().st_size
    return manifest


def verify_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Verify archive integrity, manifest checksums, and exclusion rules."""
    bpath = Path(bundle_path)
    if not bpath.is_file():
        raise FileNotFoundError(f"Bundle not found: {bpath}")

    with tarfile.open(bpath, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        if "bundle_manifest.json" not in members:
            raise ValueError("Bundle missing bundle_manifest.json")

        manifest_raw = tf.extractfile(members["bundle_manifest.json"])
        assert manifest_raw is not None
        manifest = json.loads(manifest_raw.read().decode("utf-8"))

        for req in REQUIRED_FILES:
            if req not in members:
                raise ValueError(f"Bundle missing required file: {req}")

        for name in members:
            parts = name.split("/")
            if any(part in EXCLUDED_DIR_NAMES for part in parts[:-1]):
                raise ValueError(f"Excluded directory leaked into bundle: {name}")
            if Path(name).suffix.lower() in EXCLUDED_SUFFIXES:
                raise ValueError(f"Excluded suffix leaked into bundle: {name}")

        for entry in manifest["files"]:
            path_key = entry["path"]
            if path_key not in members:
                raise ValueError(f"Manifest entry missing from archive: {path_key}")
            fobj = tf.extractfile(members[path_key])
            assert fobj is not None
            digest = _sha256_bytes(fobj.read())
            if digest != entry["sha256"]:
                raise ValueError(f"Checksum mismatch for {path_key}")

    return {
        "status": "PASS",
        "bundle_path": str(bpath),
        "bundle_bytes": bpath.stat().st_size,
        "file_count": manifest["file_count"],
        "total_uncompressed_bytes": manifest["total_uncompressed_bytes"],
    }


def run_self_test() -> dict[str, Any]:
    """Pack into a temp archive, verify checksums, extract, and test imports."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="cloud_bundle_test_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        bundle_file = tmp_root / "test_bundle.tar.gz"
        extract_dir = tmp_root / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        manifest = pack_bundle(out_path=bundle_file)
        ver = verify_bundle(bundle_file)

        with tarfile.open(bundle_file, "r:gz") as tf:
            tf.extractall(extract_dir)

        probe_code = (
            "import sys; sys.path.insert(0, '.'); "
            "import config, benchmark, paradigms.common, diagnostics.gpu_guard, diagnostics.hard_5x_suite; "
            "print('IMPORTS_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(extract_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or "IMPORTS_OK" not in proc.stdout:
            raise RuntimeError(
                f"Extracted bundle import test failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "file_count": manifest["file_count"],
        "total_uncompressed_bytes": manifest["total_uncompressed_bytes"],
        "bundle_bytes": ver["bundle_bytes"],
        "extracted_imports": "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package portable codebase bundle for cloud GPUs.")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Output .tar.gz path.")
    parser.add_argument("--verify", action="store_true", help="Verify an existing bundle at --out.")
    parser.add_argument("--self-test", action="store_true", help="Run full pack/verify/extract/import self-test.")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0

    if args.verify:
        res = verify_bundle(args.out)
        print(json.dumps(res, indent=2))
        return 0

    manifest = pack_bundle(out_path=args.out)
    ver = verify_bundle(args.out)
    print(
        json.dumps(
            {
                "status": "PASS",
                "bundle_path": manifest["bundle_path"],
                "bundle_bytes": ver["bundle_bytes"],
                "file_count": manifest["file_count"],
                "total_uncompressed_bytes": manifest["total_uncompressed_bytes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
