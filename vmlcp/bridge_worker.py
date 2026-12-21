"""Subprocess worker for the QGIS-side VMLCP bridge.

The QGIS plugin normally has no torch/rasterio in its bundled Python.  The
adapter ``adaptive_lcp/core/solver/vmlcp_solver.py`` can therefore delegate the
model part (feature building, VMamba inference, projection back to full
resolution, and the admissible b2 coarse potential) to an external interpreter
that does have the VMLCP dependencies (e.g. a conda env like ``Lcvlm``).

Invocation (done by the client, not by hand)::

    <python> bridge_worker.py <request.json>

Request JSON::

    {
      "cost_path": ".../cost.npy",       # float32 (H, W) cost grid
      "npz_path": ".../out.npz",         # output arrays prob_i / hmap_i
      "response_path": ".../response.json",
      "checkpoint": ".../best.pt",
      "device": "auto" | "cuda" | "cpu" | null,
      "dx": 10.0, "dy": 10.0,            # absolute pixel spacing
      "max_dim": 128,
      "block": 2,
      "pairs": [[[sr, sc], [tr, tc]], ...]
    }

Response JSON: ``{"ok": true, "device": ..., "scan_backend": ..., "factor": ...,
"pairs": [{"s": [r, c], "t": [r, c]}, ...], "timings_ms": {...}}``.  On error
``{"ok": false, "error": "...", "traceback": "..."}``.

Notes:
  * all heavy imports happen inside this process, so invoking it with the
    QGIS Python would fail cleanly with a JSON error instead of crashing;
  * on CPU the model always runs the pure-PyTorch ``reference_scan`` path even
    for fused checkpoints (weights are identical; mamba_ssm kernels are
    CUDA-only);
  * on CUDA a fused checkpoint falls back to ``reference_scan`` if mamba_ssm
    is missing, and reports which backend was used in ``scan_backend``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_HOME = Path(__file__).resolve().parents[1]
if str(_HOME) not in sys.path:
    sys.path.insert(0, str(_HOME))


def _resolve_device(torch, want):
    want = (want or os.environ.get("VMLCP_DEVICE", "auto") or "auto").strip().lower()
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if want.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"VMLCP_DEVICE={want!r} was requested but CUDA is not available "
            "in the worker interpreter"
        )
    return torch.device(want)


def _run(req: dict, t_start: float) -> dict:
    import torch
    from vmlcp.coarse_graph import CoarseCache
    from vmlcp.geo import features, project_probability
    from vmlcp.model import VMLCP

    ckpt = Path(req["checkpoint"])
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    dev = _resolve_device(torch, req.get("device"))
    threads = int(os.environ.get("VMLCP_THREADS", 4))
    torch.set_num_threads(max(1, threads))

    t_load0 = time.perf_counter()
    ck = torch.load(ckpt, map_location=dev, weights_only=True)
    use_fused = bool(ck.get("use_fused", False)) and dev.type == "cuda"
    scan_backend = "reference_scan"
    if use_fused:
        try:
            model = VMLCP(ck["width"], ck["state"], use_fused=True).to(dev)
            scan_backend = "fused_mamba_ssm"
        except Exception:
            use_fused = False
    if not use_fused:
        model = VMLCP(ck["width"], ck["state"], use_fused=False).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    scale = float(ck["scale"])
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    c = np.ascontiguousarray(np.load(req["cost_path"]), dtype=np.float32)
    H, W = c.shape
    dx = abs(float(req.get("dx", 1.0)))
    dy = abs(float(req.get("dy", 1.0)))
    max_dim = max(1, int(req.get("max_dim") or 128))
    block = max(1, int(req.get("block") or 2))
    factor = max(1, int(math.ceil(max(c.shape) / max_dim)))

    pairs = [(tuple(int(v) for v in s), tuple(int(v) for v in t))
             for s, t in req["pairs"]]

    coarse = CoarseCache(max_entries=8)
    arrays = {}
    out_pairs = []
    infer_ms = 0.0
    coarse_ms = 0.0
    with torch.inference_mode():
        for i, (s, t) in enumerate(pairs):
            ti0 = time.perf_counter()
            x = features(c, s, t, factor, scale)
            logits = model(torch.from_numpy(x[None]).to(dev))
            prob = logits.sigmoid()[0, 0].cpu().numpy()
            prob = project_probability(prob, factor, c.shape).astype(np.float32)
            infer_ms += (time.perf_counter() - ti0) * 1000.0

            tc0 = time.perf_counter()
            hmap = coarse.potential(c, t, (dy, dx), block)
            coarse_ms += (time.perf_counter() - tc0) * 1000.0

            arrays[f"prob_{i}"] = np.ascontiguousarray(prob)
            arrays[f"hmap_{i}"] = np.ascontiguousarray(hmap, dtype=np.float64)
            out_pairs.append({"s": list(s), "t": list(t)})

    np.savez(req["npz_path"], **arrays)
    return {
        "ok": True,
        "device": str(dev),
        "scan_backend": scan_backend,
        "factor": factor,
        "block": block,
        "pairs": out_pairs,
        "timings_ms": {
            "load": round(load_ms, 2),
            "infer": round(infer_ms, 2),
            "coarse": round(coarse_ms, 2),
            "total": round((time.perf_counter() - t_start) * 1000.0, 2),
        },
    }


def main() -> int:
    t_start = time.perf_counter()
    if len(sys.argv) < 2:
        print("usage: bridge_worker.py <request.json>", file=sys.stderr)
        return 2
    req_path = Path(sys.argv[1])
    resp_path = None
    try:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        resp_path = Path(req["response_path"])
        resp = _run(req, t_start)
    except Exception as exc:  # report failures as JSON so the client can show them
        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}
    if resp_path is None:
        print(resp.get("error", "invalid request"), file=sys.stderr)
        return 1
    resp_path.write_text(json.dumps(resp, ensure_ascii=True), encoding="utf-8")
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
