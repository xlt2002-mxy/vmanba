"""P1 benchmark: adaptive connectivity corridor + soft guidance candidates.

Evaluates many candidate strategies per task and stores one long CSV.  Strategy
execution order is rotated per task to reduce bias from machine load drift.
Run on E5/val first to choose parameters, then on E5/test with frozen choices.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from vmlcp.cli import load, predict
from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.corridor import adaptive_candidate, connectivity_threshold, corridor_mask
from vmlcp.guided_search import soft_guided_astar, tiebreak_astar
from vmlcp.search import solve
from experiments.benchmark_p0 import candidate_from_probability


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, scale = load(args.checkpoint, device)
    split = Path(args.data) / args.split
    files = sorted(split.glob("*.npz"))[:args.limit]
    if not files:
        raise SystemExit("no samples in " + str(split))
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    with np.load(files[0]) as z:
        predict(z["cost"], tuple(map(int, z["start"])), tuple(map(int, z["goal"])),
                model, scale, device, args.max_dim)

    rows = []
    for k, file in enumerate(files):
        with np.load(file) as z:
            c = z["cost"]; s = tuple(map(int, z["start"])); t = tuple(map(int, z["goal"]))
            dx, dy = float(z["spacing"][0]), float(z["spacing"][1]); truth = float(z["cstar"])
        spacing = (dy, dx)
        p, infer_s, factor = predict(c, s, t, model, scale, device, args.max_dim)

        # shared precomputation: tau* once for adaptive strategies, b2 potential once for h-based
        t0 = time.perf_counter(); tau = connectivity_threshold(p, c, s, t); tau_s = time.perf_counter() - t0
        if tau is None:
            tau = 0.0
        t0 = time.perf_counter()
        G, bid, _ = build_relaxed_graph(c, spacing, 2)
        hc = coarse_potential(c, t, spacing, 2, graph=G, bid=bid)
        b2_pre_s = time.perf_counter() - t0

        def make_legacy():
            t0 = time.perf_counter()
            r, info = candidate_from_probability(c, s, t, dx, dy, p, factor)
            el = time.perf_counter() - t0
            return r, dict(time_s=el, attempts=info["attempts"], fallback=info["fallback"],
                           corridor_ratio=info["corridor_ratio"], expanded=info["expanded_candidate"],
                           tau="", threshold="", radius="", note="")

        def make_adaptive_single(off, rad):
            t0 = time.perf_counter()
            thr = max(0.0, tau - off)
            t1 = time.perf_counter(); mask = corridor_mask(p, c, s, t, thr, rad); mask_s = time.perf_counter() - t1
            t2 = time.perf_counter(); r = solve(c, s, t, dx, dy, mask=mask); search_s = time.perf_counter() - t2
            el = tau_s + mask_s + search_s
            return r, dict(time_s=el, tau_s=tau_s, mask_s=mask_s, search_s=search_s,
                           attempts=1, fallback=False, corridor_ratio=float(mask.mean()),
                           expanded=r["expanded"] if r else "", tau=tau, threshold=thr, radius=rad, note="")

        def make_adaptive_cascade():
            t0 = time.perf_counter()
            r, info = adaptive_candidate(
                p, c, s, t, dx, dy, lambda m: solve(c, s, t, dx, dy, mask=m),
                thresholds_offsets=(0.0, 0.05, 0.10), radii=(0, 2, 4, 8))
            if r is None:
                r = solve(c, s, t, dx, dy)
                info["fallback"] = True
            el = time.perf_counter() - t0
            return r, dict(time_s=tau_s + el, tau_s=tau_s, mask_s="", search_s="",
                           attempts=info.get("attempts", 0), fallback=info.get("fallback", False),
                           corridor_ratio=info.get("corridor_ratio", 1.0),
                           expanded=r["expanded"] if r else "", tau=tau,
                           threshold=info.get("threshold", ""), radius=info.get("radius", ""), note="")

        def make_soft(lam, use_h):
            t0 = time.perf_counter()
            r = soft_guided_astar(c, s, t, dx, dy, p, lam, hmap=hc if use_h else None)
            el = (b2_pre_s if use_h else 0.0) + (time.perf_counter() - t0)
            return r, dict(time_s=el, tau_s="", mask_s="", search_s="", attempts=1, fallback=False,
                           corridor_ratio="", expanded=r["expanded"] if r else "", tau="",
                           threshold="", radius="", note="lam=" + str(lam) + (",h=b2" if use_h else ",h=geo"))

        def make_tiebreak(use_h):
            t0 = time.perf_counter()
            r = tiebreak_astar(c, s, t, dx, dy, p, hmap=hc if use_h else None)
            el = (b2_pre_s if use_h else 0.0) + (time.perf_counter() - t0)
            return r, dict(time_s=el, tau_s="", mask_s="", search_s="", attempts=1, fallback=False,
                           corridor_ratio="", expanded=r["expanded"] if r else "", tau="",
                           threshold="", radius="", note=("h=b2" if use_h else "h=geo"))

        strategies = [("legacy_cascade", "", lambda: make_legacy())]
        for off in (0.0, 0.05, 0.10):
            for rad in (0, 2, 4, 8):
                name = f"adapt_off{off:.2f}_rad{rad}"
                strategies.append((name, "adaptive", (lambda o=off, rr=rad: make_adaptive_single(o, rr))))
        strategies.append(("adapt_cascade", "adaptive", lambda: make_adaptive_cascade()))
        for lam in (0.25, 0.5, 1.0, 2.0):
            strategies.append((f"soft_{lam}_geo", "soft", (lambda l=lam: make_soft(l, False))))
        for lam in (0.5, 1.0):
            strategies.append((f"soft_{lam}_b2", "soft", (lambda l=lam: make_soft(l, True))))
        strategies.append(("tiebreak_geo", "tie", lambda: make_tiebreak(False)))
        strategies.append(("tiebreak_b2", "tie", lambda: make_tiebreak(True)))

        order = strategies[k % len(strategies):] + strategies[:k % len(strategies)]
        for name, group, fn in order:
            r, info = fn()
            row = dict(sample=file.stem, strategy=name, group=group, success=r is not None,
                       cost=float(r["cost"]) if r else "", gap_pct=100.0 * (float(r["cost"]) / truth - 1.0) if r else "",
                       inference_s=infer_s, time_s=info.get("time_s", ""),
                       tau_s=info.get("tau_s", ""), mask_s=info.get("mask_s", ""),
                       search_s=info.get("search_s", ""), attempts=info.get("attempts", ""),
                       fallback=info.get("fallback", ""), corridor_ratio=info.get("corridor_ratio", ""),
                       expanded=info.get("expanded", ""), tau=info.get("tau", ""),
                       threshold=info.get("threshold", ""), radius=info.get("radius", ""), note=info.get("note", ""))
            rows.append(row)
        if (k + 1) % 10 == 0:
            print(f"[{k+1}/{len(files)}] done", flush=True)

    with (outdir / f"benchmark_p1_{args.split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", outdir / f"benchmark_p1_{args.split}.csv", "rows", len(rows))


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--max-dim", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())


if __name__ == "__main__":
    cli()
