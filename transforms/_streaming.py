"""Memory-safe shard-by-shard checkpoint streaming and Gram-SVD helpers."""

from __future__ import annotations

import gc
import inspect
import json
import shutil
from pathlib import Path
from typing import Any, Callable

from config import get_ram_stats

_WEIGHT_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".onnx", ".msgpack", ".ot"}
)
_SKIP_SUFFIXES: frozenset[str] = frozenset({".lock", ".tmp"})


def list_weight_files(model_dir: str | Path) -> list[Path]:
    """Return ordered list of safetensors weight files in ``model_dir``.

    Supports both single-file ``model.safetensors`` checkpoints and sharded
    checkpoints accompanied by a ``*.safetensors.index.json`` manifest.
    """
    model_path = Path(model_dir)
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        index_candidates = sorted(model_path.glob("*.safetensors.index.json"))
        if index_candidates:
            index_path = index_candidates[0]

    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        weight_map = index_data.get("weight_map", {})
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")

        seen: set[str] = set()
        shards: list[Path] = []
        for shard_name in weight_map.values():
            if shard_name not in seen:
                seen.add(shard_name)
                shard_path = model_path / shard_name
                if not shard_path.exists():
                    raise FileNotFoundError(
                        f"Missing shard referenced by {index_path.name}: {shard_path}"
                    )
                shards.append(shard_path)
        return shards

    single_path = model_path / "model.safetensors"
    if single_path.exists():
        return [single_path]

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors weight files found in {model_path}")
    return shards


def copy_non_weight_files(
    base_dir: str | Path,
    out_dir: str | Path,
    skip_existing: bool = True,
) -> list[str]:
    """Copy tokenizer, config, and metadata files without overwriting weights or edits.

    When ``skip_existing=True``, files already created in ``out_dir`` (such as a
    modified ``config.json`` written by a structural transform) are preserved.
    """
    src_dir = Path(base_dir)
    dst_dir = Path(out_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Base model directory does not exist: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name.startswith("."):
            continue
        suffix = item.suffix.lower()
        if suffix in _WEIGHT_SUFFIXES or suffix in _SKIP_SUFFIXES:
            continue
        if ".safetensors." in item.name and not item.name.endswith(".index.json"):
            continue

        target = dst_dir / item.name
        if item.resolve() == target.resolve():
            continue
        if skip_existing and target.exists():
            continue

        shutil.copy2(item, target)
        copied.append(item.name)

    return copied


def compute_gram_svd(w_fp32: Any, compute_uv: bool = True) -> Any:
    """Compute exact thin SVD via the smaller Gram matrix to avoid dense SVD RAM spikes.

    For tall matrices like ``embed_tokens`` (``151936 x 896``), forms the
    ``896 x 896`` Gram matrix ``W^T W`` instead of running dense LAPACK SVD on
    the full matrix. Returns ``(U, S, Vh)`` when ``compute_uv=True`` (matching
    ``torch.linalg.svd(..., full_matrices=False)``), or ``S`` when ``compute_uv=False``.
    """
    import torch

    if w_fp32.ndim != 2:
        raise ValueError(f"compute_gram_svd expects a 2D tensor, got shape {tuple(w_fp32.shape)}")

    m, n = w_fp32.shape
    if m == 0 or n == 0:
        raise ValueError(f"compute_gram_svd cannot factor empty tensor of shape {tuple(w_fp32.shape)}")

    w = w_fp32.detach()
    if w.device.type != "cpu" or w.dtype != torch.float32:
        w = w.to(device="cpu", dtype=torch.float32)

    if m >= n:
        gram = w.T @ w
        gram = 0.5 * (gram + gram.T)
        evals, vecs = torch.linalg.eigh(gram.to(torch.float64))
        del gram

        evals = evals.flip(0)
        vecs = vecs.flip(1)
        s = torch.sqrt(torch.clamp(evals, min=0.0)).to(torch.float32)
        del evals
        if not compute_uv:
            del vecs
            return s

        v = vecs.to(torch.float32)
        del vecs
        vh = v.T.contiguous()
        u = w @ v
        del v

        valid = s > 1e-12
        safe_s = torch.where(valid, s, torch.ones_like(s))
        u.div_(safe_s.unsqueeze(0))
        if not bool(torch.all(valid)):
            u[:, ~valid] = 0.0
        return u, s, vh

    gram = w @ w.T
    gram = 0.5 * (gram + gram.T)
    evals, vecs = torch.linalg.eigh(gram.to(torch.float64))
    del gram

    evals = evals.flip(0)
    vecs = vecs.flip(1)
    s = torch.sqrt(torch.clamp(evals, min=0.0)).to(torch.float32)
    del evals
    if not compute_uv:
        del vecs
        return s

    u = vecs.to(torch.float32).contiguous()
    del vecs
    vh = u.T @ w

    valid = s > 1e-12
    safe_s = torch.where(valid, s, torch.ones_like(s))
    vh.div_(safe_s.unsqueeze(1))
    if not bool(torch.all(valid)):
        vh[~valid, :] = 0.0
    return u, s, vh


def _resolve_dtype(dtype_spec: Any) -> Any:
    if dtype_spec is None:
        return None
    import torch

    if isinstance(dtype_spec, torch.dtype):
        return dtype_spec
    if isinstance(dtype_spec, str):
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }
        key = dtype_spec.strip().lower()
        if key not in mapping:
            raise ValueError(f"Unsupported dtype specification: {dtype_spec!r}")
        return mapping[key]
    raise TypeError(f"Invalid dtype specification type: {type(dtype_spec).__name__}")


def _accepts_context_arg(tensor_fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(tensor_fn)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 4


def _unpack_tensor_result(result: Any, key: str) -> tuple[Any, Any]:
    if result is None:
        raise ValueError(f"tensor_fn returned None for tensor {key!r}")
    if isinstance(result, tuple):
        if len(result) != 2:
            raise ValueError(
                f"tensor_fn tuple return for {key!r} must have 2 elements (tensor, dtype_or_flag), got {len(result)}"
            )
        tensor_out, intentional = result
        if tensor_out is None:
            raise ValueError(f"tensor_fn returned None tensor in tuple for {key!r}")
        return tensor_out, intentional
    return result, None


def _finalize_tensor_dtype(
    out_tensor: Any,
    orig_dtype: Any,
    target_dtype_override: Any,
    intentional_dtype: Any,
) -> Any:
    import torch

    if not isinstance(out_tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor from tensor_fn, got {type(out_tensor).__name__}")

    if intentional_dtype is True:
        return out_tensor
    if isinstance(intentional_dtype, torch.dtype):
        return out_tensor if out_tensor.dtype == intentional_dtype else out_tensor.to(dtype=intentional_dtype)
    if isinstance(intentional_dtype, str):
        dt = _resolve_dtype(intentional_dtype)
        return out_tensor if out_tensor.dtype == dt else out_tensor.to(dtype=dt)

    if target_dtype_override is not None:
        if out_tensor.is_floating_point() and out_tensor.dtype != target_dtype_override:
            return out_tensor.to(dtype=target_dtype_override)
        return out_tensor

    # Default policy: downcast fp32 intermediates back to original checkpoint dtype.
    if (
        out_tensor.dtype == torch.float32
        and orig_dtype != torch.float32
        and orig_dtype.is_floating_point
    ):
        return out_tensor.to(dtype=orig_dtype)
    return out_tensor


def stream_transform_checkpoint(
    base_dir: str | Path,
    out_dir: str | Path,
    tensor_fn: Callable[..., Any],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream safetensors shards from ``base_dir``, apply ``tensor_fn``, and save to ``out_dir``.

    Processes one shard and one tensor at a time to stay well within strict CPU RAM
    budgets. Calls ``tensor_fn(key, tensor, orig_dtype)`` (or with ``context`` as a
    4th argument if ``tensor_fn`` declares 4 positional parameters), downcasts fp32
    intermediates back to ``orig_dtype`` unless an intentional dtype is returned,
    closes ``safe_open`` handles before writing, and saves with
    ``metadata={"format": "pt"}``.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_dir = Path(base_dir)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    ctx = dict(context) if context else {}
    gc_interval = max(1, int(ctx.get("gc_interval", 16)))
    target_dtype_override = _resolve_dtype(ctx.get("target_dtype"))
    pass_context = _accepts_context_arg(tensor_fn)

    weight_files = list_weight_files(src_dir)
    total_tensors = 0
    total_params = 0
    dtypes_in: set[str] = set()
    dtypes_out: set[str] = set()
    shard_names: list[str] = []

    for shard_path in weight_files:
        out_tensors: dict[str, Any] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for idx, key in enumerate(keys, start=1):
                tensor = f.get_tensor(key)
                orig_dtype = tensor.dtype
                dtypes_in.add(str(orig_dtype))
                total_params += int(tensor.numel())
                total_tensors += 1

                if pass_context:
                    result = tensor_fn(key, tensor, orig_dtype, ctx)
                else:
                    result = tensor_fn(key, tensor, orig_dtype)
                del tensor

                out_tensor, intentional_dtype = _unpack_tensor_result(result, key)
                del result

                out_tensor = _finalize_tensor_dtype(
                    out_tensor=out_tensor,
                    orig_dtype=orig_dtype,
                    target_dtype_override=target_dtype_override,
                    intentional_dtype=intentional_dtype,
                )
                if out_tensor.device.type != "cpu":
                    out_tensor = out_tensor.cpu()
                if not out_tensor.is_contiguous():
                    out_tensor = out_tensor.contiguous()

                dtypes_out.add(str(out_tensor.dtype))
                out_tensors[key] = out_tensor
                del out_tensor

                if idx % gc_interval == 0:
                    gc.collect()

        # safe_open context has exited and released mmap handles before writing.
        gc.collect()
        out_shard_path = dst_dir / shard_path.name
        save_file(out_tensors, str(out_shard_path), metadata={"format": "pt"})
        shard_names.append(shard_path.name)

        out_tensors.clear()
        del out_tensors
        gc.collect()

    copied_files = copy_non_weight_files(src_dir, dst_dir, skip_existing=True)
    ram = get_ram_stats()
    return {
        "base_dir": str(src_dir),
        "out_dir": str(dst_dir),
        "num_shards": len(weight_files),
        "shards": shard_names,
        "num_tensors": total_tensors,
        "total_params": total_params,
        "dtypes_in": sorted(dtypes_in),
        "dtypes_out": sorted(dtypes_out),
        "copied_non_weight_files": copied_files,
        "peak_rss_mb": ram["peak_rss_mb"],
    }
