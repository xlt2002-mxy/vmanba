"""Pilot comparison: Dijkstra vs coarse-A* vs weighted A* vs focal search.

All model-assisted methods include inference time; all coarse-potential
methods include per-query b2 preprocessing. Method order is rotated per sample
to reduce machine-load drift bias. Writes benchmark.csv, summary.csv and
analysis.txt under --out.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from vmlcp.cli import load, predict
from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.focal_search import focal_search, weighted_astar
from vmlcp.guided_search import soft_guided_astar
from vmlcp.search import solve
from vmlcp.verification import astar_with_potential


def summarize(rows, outdir):
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    dijk = {r["sample"]: float(r["total_s"]) for r in by["dijkstra"]}
    summary = []
    lines = []
    for method, rs in by.items():
        ok = [r for r in rs if r["success"]]
        tot = np.array([float(r["total_s"]) for r in ok])
        gaps = np.array([float(r["gap_pct"]) for r in ok]) if ok else np.array([])
        exp = np.array([float(r["expanded"]) for r in ok if r["expanded"] != ""])
        gb = np.array([float(r["gap_bound_pct"]) for r in ok if r["gap_bound_pct"] != ""])
        ratios = []
        for r in ok:
            base = dijk.get(r["sample"])
            if base and base > 0:
                ratios.append(base / float(r["total_s"]))
        rat = np.array(ratios) if ratios else np.array([np.nan])
        cert = sum(1 for r in ok if str(r["certified_bounded"]).lower() == "true")
        summary.append(dict(
            method=method, n=len(rs), success_rate=len(ok) / max(1, len(rs)),
            gap_mean=float(gaps.mean()) if len(gaps) else "",
            gap_median=float(np.median(gaps)) if len(gaps) else "",
            gap_p95=float(np.percentile(gaps, 95)) if len(gaps) else "",
            gap_max=float(gaps.max()) if len(gaps) else "",
            frac_gt2=float((gaps > 2.0).mean()) if len(gaps) else "",
            gap_bound_max=float(gb.max()) if len(gb) else "",
            total_ms_median=float(np.median(tot) * 1000) if len(tot) else "",
            total_ms_mean=float(tot.mean() * 1000) if len(tot) else "",
            paired_speed_median=float(np.nanmedian(rat)),
            paired_speed_mean=float(np.nanmean(rat)),
            expanded_median=float(np.median(exp)) if len(exp) else "",
            certified_rate=cert / max(1, len(ok)),
        ))
    with (outdir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    lines.append(f"{'method':<20}{'gap_mean':>9}{'gap_p95':>9}{'gap_max':>9}"
                 f"{'ms_med':>9}{'spd_med':>9}{'exp_med':>9}{'cert':>7}")
    for s in summary:
        lines.append(
            f"{s['method']:<20}{s['gap_mean']:>9.3f}{s['gap_p95']:>9.3f}"
            f"{s['gap_max']:>9.3f}{s['total_ms_median']:>9.1f}"
            f"{s['paired_speed_median']:>9.2f}{s['expanded_median']:>9.0f}"
            f"{s['certified_rate']:>7.2f}")
    text = "\n".join(lines) + "\n"
    (outdir / "analysis.txt").write_text(text)
    print(text)


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, scale = load(args.checkpoint, device)
    files = sorted((Path(args.data) / "test").glob("*.npz"))[:args.limit]
    if not files:
        raise SystemExit("no test samples")
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    with np.load(files[0]) as z:
        predict(z["cost"], tuple(map(int, z["start"])), tuple(map(int, z["goal"])),
                model, scale, device, args.max_dim)

    rows = []
    for k, file in enumerate(files):
        with np.load(file) as z:
            c = z["cost"]; s = tuple(map(int, z["start"])); t = tuple(map(int, z["goal"]))
            dx, dy = float(z["spacing"][0]), float(z["spacing"][1])
            truth = float(z["cstar"])
        p, infer_s, factor = predict(c, s, t, model, scale, device, args.max_dim)
        t0 = time.perf_counter()
        G, bid, _ = build_relaxed_graph(c, (dy, dx), args.block)
        hm = coarse_potential(c, t, (dy, dx), args.block, graph=G, bid=bid)
        pre_s = time.perf_counter() - t0

        def row_base(name):
            return dict(sample=file.stem, method=name)

        def m_dijkstra():
            t0 = time.perf_counter(); r = solve(c, s, t, dx, dy); el = time.perf_counter() - t0
            return dict(sample=file.stem, method="dijkstra", success=r is not None,
                        cost=float(r["cost"]) if r else "", gap_pct=100 * (float(r["cost"]) / truth - 1) if r else "",
                        total_s=el, inference_s=0.0, preprocess_s=0.0, search_s=el,
                        expanded=float(r["expanded"]) if r else "", lower_bound=float(r["cost"]) if r else "",
                        gap_bound_pct=0.0 if r else "", certified_exact=True if r else "",
                        certified_bounded=True if r else "", bound_type="exact", eps="", guide="")

        def m_coarse():
            t0 = time.perf_counter(); r = astar_with_potential(c, s, t, dx, dy, hm); el = time.perf_counter() - t0
            return dict(sample=file.stem, method="coarse_astar_b2", success=r is not None,
                        cost=float(r["cost"]) if r else "", gap_pct=100 * (float(r["cost"]) / truth - 1) if r else "",
                        total_s=pre_s + el, inference_s=0.0, preprocess_s=pre_s, search_s=el,
                        expanded=float(r["expanded"]) if r else "", lower_bound=float(r["cost"]) if r else "",
                        gap_bound_pct=0.0 if r else "", certified_exact=True if r else "",
                        certified_bounded=True if r else "", bound_type="exact", eps="", guide="")

        def make_weighted(eps):
            def f():
                t0 = time.perf_counter(); r = weighted_astar(c, s, t, dx, dy, hm, w=1.0 + eps); el = time.perf_counter() - t0
                return dict(sample=file.stem, method=f"weighted_e{eps:.3f}", success=r is not None,
                            cost=float(r["cost"]) if r else "", gap_pct=100 * (float(r["cost"]) / truth - 1) if r else "",
                            total_s=pre_s + el, inference_s=0.0, preprocess_s=pre_s, search_s=el,
                            expanded=float(r["expanded"]) if r else "", lower_bound="",
                            gap_bound_pct="", certified_exact=False if r else "",
                            certified_bounded=True if r else "", bound_type="weighted_theorem",
                            eps=eps, guide="")
            return f

        def make_focal(eps, guide):
            def f():
                t0 = time.perf_counter(); r = focal_search(c, s, t, dx, dy, p, hm, eps=eps, guide=guide)
                el = time.perf_counter() - t0
                return dict(sample=file.stem, method=f"focal_{guide}_e{eps:.3f}", success=r is not None,
                            cost=float(r["cost"]) if r else "", gap_pct=100 * (float(r["cost"]) / truth - 1) if r else "",
                            total_s=infer_s + pre_s + el, inference_s=infer_s, preprocess_s=pre_s, search_s=el,
                            expanded=float(r["expanded"]) if r else "",
                            lower_bound=float(r["lower_bound"]) if r else "",
                            gap_bound_pct=float(r["gap_bound_pct"]) if r else "",
                            certified_exact=bool(r["certified_exact"]) if r else "",
                            certified_bounded=bool(r["certified_bounded"]) if r else "",
                            bound_type="focal", eps=eps, guide=guide)
            return f

        def m_p1_fast():
            t0 = time.perf_counter(); r = soft_guided_astar(c, s, t, dx, dy, p, args.soft_lam, hmap=hm)
            el = time.perf_counter() - t0
            return dict(sample=file.stem, method="p1_fast_ref", success=r is not None,
                        cost=float(r["cost"]) if r else "", gap_pct=100 * (float(r["cost"]) / truth - 1) if r else "",
                        total_s=infer_s + pre_s + el, inference_s=infer_s, preprocess_s=pre_s, search_s=el,
                        expanded=float(r["expanded"]) if r else "", lower_bound="",
                        gap_bound_pct="", certified_exact="", certified_bounded=False,
                        bound_type="approximate", eps="", guide="soft")

        methods = [m_dijkstra, m_coarse,
                   make_weighted(0.02), make_weighted(0.05),
                   make_focal(0.02, "p"), make_focal(0.05, "p"),
                   make_focal(0.02, "soft"), make_focal(0.05, "soft"),
                   m_p1_fast]
        order = methods[k % len(methods):] + methods[:k % len(methods)]
        for fn in order:
            rows.append(fn())
        if (k + 1) % 10 == 0:
            print(f"[{k+1}/{len(files)}] done", flush=True)

    with (outdir / "benchmark.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    summarize(rows, outdir)
    print("wrote", outdir)


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-dim", type=int, default=128)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--soft-lam", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    run(ap.parse_args())


if __name__ == "__main__":
    cli()
