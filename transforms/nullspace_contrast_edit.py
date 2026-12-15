"""Theory 3b: calibration-null-space activation-contrast steering edit.

Loads the dev-only ``.pt`` artifact written by ``diagnostics/extract_contrast.py`` and adds a
norm-bounded outer-product update to ``down_proj.weight`` and/or ``o_proj.weight`` of the target
layers::

    dW = alpha * resid_norm[l] * u_hat  (x)  mu / ||mu||^2          (u_hat in calibration null space)

``mu`` is the mean calibration-token input of the edited module, so the update shifts the layer's
residual-stream output by ~``alpha * resid_norm[l]`` along ``u_hat`` on an average token while
``u_hat`` is orthogonal to the top-``calib_k`` fluency subspace of that layer's residual stream.
When several modules are targeted the shift is split evenly between them.  ``u_hat`` is either the
normalised mean contrast (``rank=1``) or a singular-value-weighted combination of the top-``rank``
sign-aligned contrast directions (re-projected to the null space).  Every per-tensor update is
clipped to ``||dW||_F <= max_rel_norm * ||W||_F``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint

_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)\.weight$")

DEFAULTS: dict[str, Any] = {
    "artifact_path": "diagnostics/contrast_artifact.pt",
    "alpha": 0.05,
    "target_modules": ["down_proj"],
    "layers": None,
    "rank": 1,
    "max_rel_norm": 0.05,
    "sign": 1.0,
}


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    p = dict(DEFAULTS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})

    artifact_path = Path(str(p["artifact_path"]))
    if not artifact_path.is_absolute():
        artifact_path = Path(__file__).resolve().parent.parent / artifact_path
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Contrast artifact not found: {artifact_path}")
    artifact = torch.load(str(artifact_path), map_location="cpu", weights_only=False)
    art_layers: dict[int, dict[str, Any]] = {int(k): v for k, v in artifact["layers"].items()}

    alpha = float(p["alpha"]) * float(p["sign"])
    max_rel = float(p["max_rel_norm"])
    rank = max(1, int(p["rank"]))
    targets = [str(t) for t in p["target_modules"]]
    want_down = "down_proj" in targets
    want_o = "o_proj" in targets
    if not (want_down or want_o):
        raise ValueError(f"target_modules must include 'down_proj' and/or 'o_proj', got {targets}")
    n_mod = int(want_down) + int(want_o)
    layer_filter = None if p["layers"] is None else {int(x) for x in p["layers"]}
    edit_layers = sorted(l for l in art_layers if layer_filter is None or l in layer_filter)

    def _direction(entry: dict[str, Any]) -> Any:
        delta = entry["delta_null"].to(torch.float32)
        if rank > 1:
            dirs = entry["dirs"][:rank].to(torch.float32)
            svals = entry["svals"][:rank].to(torch.float32)
            comb = (dirs * svals.unsqueeze(1)).sum(dim=0)
            if float(torch.linalg.vector_norm(comb)) > 1e-12:
                delta = comb
        n = float(torch.linalg.vector_norm(delta))
        return delta / n if n > 1e-12 else None

    directions: dict[int, Any] = {l: _direction(art_layers[l]) for l in edit_layers}
    stats: list[dict[str, Any]] = []

    def _tensor_fn(key: str, tensor: Any, orig_dtype: Any) -> Any:
        m = _KEY_RE.match(key)
        if m is None:
            return tensor
        l = int(m.group(1))
        is_o = m.group(2) == "self_attn.o_proj"
        if l not in directions or directions[l] is None:
            return tensor
        if (is_o and not want_o) or ((not is_o) and not want_down):
            return tensor
        entry = art_layers[l]
        mu = entry["mu_o" if is_o else "mu_down"].to(torch.float32)
        u_hat = directions[l]
        w = tensor.to(torch.float32)
        if w.shape != (u_hat.numel(), mu.numel()):
            raise ValueError(f"{key}: shape {tuple(w.shape)} incompatible with artifact ({u_hat.numel()}, {mu.numel()})")
        mu_sq = float((mu * mu).sum())
        if mu_sq < 1e-12:
            return tensor
        shift = alpha / n_mod * float(entry["resid_norm"])
        c = mu / mu_sq
        dw = shift * torch.outer(u_hat, c)
        dw_norm = float(torch.linalg.vector_norm(dw))
        w_norm = float(torch.linalg.vector_norm(w))
        clipped = False
        if w_norm > 0 and dw_norm > max_rel * w_norm:
            dw = dw * (max_rel * w_norm / dw_norm)
            dw_norm = max_rel * w_norm
            clipped = True
        out = w + dw
        stats.append(
            {
                "key": key,
                "dw_norm": round(dw_norm, 6),
                "rel_norm": round(dw_norm / w_norm, 6) if w_norm > 0 else None,
                "clipped": clipped,
            }
        )
        del dw, w, c
        return out

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_tensor_fn,
        context=context,
    )
    summary["transform"] = "nullspace_contrast_edit"
    summary["params"] = {k: p[k] for k in DEFAULTS}
    summary["artifact_path"] = str(artifact_path)
    summary["edited_tensors"] = len(stats)
    summary["num_clipped"] = sum(1 for s in stats if s["clipped"])
    summary["edit_stats"] = stats
    return summary
