"""V3 P0 benchmark: staged timing for coarse potentials, coarse-A*, legacy and V3 verification.

Usage:
  python -m experiments.benchmark_p0 --data data/e0_e5_n3000/E5 \
      --checkpoint runs/e0_e5_n3000/E5/seed_42/best.pt --out runs/v3_p0/e5_s42 \
      --limit 100 --max-dim 128 --device cuda --threads 4
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from vmlcp.cli import load, predict
from vmlcp.coarse_graph import CoarseCache, build_relaxed_graph, coarse_potential
from vmlcp.heuristics import combined_potential
from vmlcp.search import solve, verify
from vmlcp.verification import astar_with_potential, verify_v3


def expanded_total(method, expanded_search, cinfo):
    def num(x):
        return int(x) if x not in ("", None) else 0
    if method in ("dijkstra", "astar") or method.startswith("coarse_astar") or method.startswith("oracle"):
        return expanded_search
    if method == "vmamba_fast":
        return cinfo["expanded_candidate"]
    return num(cinfo["expanded_candidate"]) + num(expanded_search)


def candidate_from_probability(c, s, t, dx, dy, p, factor):
    """Existing VMamba corridor cascade (fast mode), timed per stage."""
    start = time.perf_counter()
    total_success_exp = 0
    failed_s = 0.0
    attempts = 0
    result = None
    ratio = 1.0
    for threshold, radius in [(0.7, 2), (0.5, 4), (0.3, 8), (0.1, 16)]:
        attempts += 1
        t_att = time.perf_counter()
        mask = binary_dilation(p >= threshold, iterations=radius * factor) & np.isfinite(c)
        mask[s] = np.isfinite(c[s])
        mask[t] = np.isfinite(c[t])
        ratio = float(mask.mean())
        result = solve(c, s, t, dx, dy, mask=mask)
        if result is not None:
            total_success_exp += result["expanded"]
            candidate_s = time.perf_counter() - start
            break
        failed_s += time.perf_counter() - t_att
    fallback = result is None
    if fallback:
        t_fb = time.perf_counter()
        result = solve(c, s, t, dx, dy)
        ratio = 1.0
        if result:
            total_success_exp += result["expanded"]
        failed_s += time.perf_counter() - t_fb
        candidate_s = time.perf_counter() - start
    return result, dict(attempts=attempts, fallback=fallback, corridor_ratio=ratio,
                        candidate_s=candidate_s, failed_attempts_s=failed_s,
                        expanded_candidate=total_success_exp)


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, scale = load(args.checkpoint, device)
    files = sorted((Path(args.data) / "test").glob("*.npz"))[:args.limit]
    if not files:
        raise SystemExit("no test samples")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # untimed warm-up so CUDA init / first kernel load does not contaminate inference_s
    with np.load(files[0]) as z:
        predict(z["cost"], tuple(map(int, z["start"])), tuple(map(int, z["goal"])),
                model, scale, device, args.max_dim)

    blocks = tuple(args.blocks)
    rows = []
    for k, file in enumerate(files):
        with np.load(file) as z:
            c = z["cost"]
            s = tuple(map(int, z["start"]))
            t = tuple(map(int, z["goal"]))
            dx, dy = float(z["spacing"][0]), float(z["spacing"][1])
            truth = float(z["cstar"])
        spacing = (dy, dx)

        # 1) inference (shared by all vmamba methods)
        p, infer_s, factor = predict(c, s, t, model, scale, device, args.max_dim)
        # 2) candidate generation (shared by all vmamba verification methods)
        cand, cinfo = candidate_from_probability(c, s, t, dx, dy, p, factor)
        cand_U = float(cand["cost"]) if cand is not None else math.inf

        base = dict(sample=file.stem, inference_s=infer_s,
                    candidate_s=cinfo["candidate_s"], failed_attempts_s=cinfo["failed_attempts_s"],
                    attempts=cinfo["attempts"], fallback=cinfo["fallback"],
                    corridor_ratio=cinfo["corridor_ratio"],
                    expanded_candidate=cinfo["expanded_candidate"])

        def emit(method, b, eps, success, cost, gap_pct, U, L, gap_bound_pct,
                 cert_exact, cert_bounded, termination, build_s, pot_s, search_s,
                 total_s, expanded_search):
            row = dict(base)
            row.update(method=method, block_size=b, eps=eps, success=success, cost=cost,
                       gap_pct=gap_pct, U=U, L=L, gap_bound_pct=gap_bound_pct,
                       certified_exact=cert_exact, certified_bounded=cert_bounded,
                       termination=termination, graph_build_s=build_s, potential_s=pot_s,
                       search_s=search_s, total_s=total_s,
                       expanded_search=expanded_search,
                       expanded_total=expanded_total(method, expanded_search, cinfo))
            rows.append(row)

        # 3) exact baselines
        t0 = time.perf_counter(); r = solve(c, s, t, dx, dy); el = time.perf_counter() - t0
        emit("dijkstra", "", "", r is not None, r["cost"] if r else "", 0.0 if r else "",
             "", "", "", True if r else "", "", "optimal", "", "", el, el,
             r["expanded"] if r else "")
        t0 = time.perf_counter(); r = solve(c, s, t, dx, dy, astar=True); el = time.perf_counter() - t0
        emit("astar", "", "", r is not None, r["cost"] if r else "", 0.0 if r else "",
             "", "", "", True if r else "", "", "optimal", "", "", el, el,
             r["expanded"] if r else "")

        # 4) legacy verification (geometric heuristic only)
        t0 = time.perf_counter()
        v = verify(c, s, t, dx, dy, cand_U, args.eps)
        leg_b = time.perf_counter() - t0
        cost = v["cost"] if v["path"] is not None else cand_U
        emit("legacy_bounded", "", args.eps, True, cost, 100 * (cost / truth - 1),
             cand_U, v["lower_bound"], 100 * max(0.0, cand_U / max(1e-12, v["lower_bound"]) - 1),
             v["certified_exact"], True, "verified", "", "", leg_b,
             infer_s + cinfo["candidate_s"] + leg_b, v["expanded"])
        t0 = time.perf_counter()
        r = solve(c, s, t, dx, dy, astar=True, incumbent=cand)
        leg_e = time.perf_counter() - t0
        emit("legacy_exact", "", 0.0, r is not None, r["cost"] if r else "",
             100 * (r["cost"] / truth - 1) if r else "", cand_U, r["cost"] if r else "",
             0.0, True, True, "optimal", "", "", leg_e,
             infer_s + cinfo["candidate_s"] + leg_e, r.get("expanded") if r else "")

        # 5) vmamba_fast (candidate only)
        emit("vmamba_fast", "", "", cand is not None, cand_U if cand else "",
             100 * (cand_U / truth - 1) if cand else "", "", "", "", "", "", "candidate",
             "", "", cinfo["candidate_s"], infer_s + cinfo["candidate_s"], "")

        # 6) V3: coarse graph build (cold), potential, coarse-A* and verify_v3
        for b in blocks:
            t0 = time.perf_counter(); G, bid, _ = build_relaxed_graph(c, spacing, b)
            build_s = time.perf_counter() - t0
            t0 = time.perf_counter(); h_c = coarse_potential(c, t, spacing, b, graph=G, bid=bid)
            pot_s = time.perf_counter() - t0
            t0 = time.perf_counter(); r = astar_with_potential(c, s, t, dx, dy, h_c)
            csearch_s = time.perf_counter() - t0
            emit(f"coarse_astar_b{b}", b, 0.0, r is not None, r["cost"] if r else "",
                 100 * (r["cost"] / truth - 1) if r else "", "", r["cost"] if r else "",
                 0.0, True, True, "optimal", build_s, pot_s, csearch_s,
                 build_s + pot_s + csearch_s, r["expanded"] if r else "")

            hmax = combined_potential(c, t, spacing, (b,))
            for eps, name in ((args.eps, "v3_bounded"), (0.0, "v3_exact")):
                t0 = time.perf_counter()
                vr = verify_v3(c, s, t, dx, dy, cand_U, eps=eps, hmap=hmax)
                ver_s = time.perf_counter() - t0
                if vr["path"] is not None:
                    vc = float(vr["cost"]); suc = True
                else:
                    vc = cand_U; suc = cand is not None
                gb = 100.0 * max(0.0, vc / truth - 1.0) if suc else ""
                L = vr["lower_bound"]
                lb_gap = 100.0 * max(0.0, vc / max(1e-12, L) - 1.0) if suc and eps > 0 else 0.0
                emit(f"{name}_b{b}", b, eps, suc, vc, gb, vr["upper_bound"], L,
                     vr["gap_bound_pct"] if vr["gap_bound_pct"] is not None else lb_gap,
                     vr["certified_exact"], vr["certified_bounded"], vr["termination"],
                     build_s, pot_s, ver_s,
                     infer_s + cinfo["candidate_s"] + build_s + pot_s + ver_s,
                     vr["expanded"])

        # 7) oracle diagnostic: verify with U = C* using b=2 potential
        b0 = 2
        G, bid, _ = build_relaxed_graph(c, spacing, b0)
        t0 = time.perf_counter(); build_s = time.perf_counter() - t0
        t0 = time.perf_counter(); h_c = coarse_potential(c, t, spacing, b0, graph=G, bid=bid)
        pot_s = time.perf_counter() - t0
        t0 = time.perf_counter(); vr = verify_v3(c, s, t, dx, dy, truth, eps=0.0, hmap=h_c)
        el = time.perf_counter() - t0
        emit("oracle_v3_exact_b2", b0, 0.0, True, truth, 0.0, truth, vr["lower_bound"], 0.0,
             vr["certified_exact"], vr["certified_bounded"], vr["termination"],
             build_s, pot_s, el, build_s + pot_s + el, vr["expanded"])
        if (k + 1) % 10 == 0:
            print(f"[{k+1}/{len(files)}] done", flush=True)

    fields = list(rows[0].keys())
    with (outdir / "benchmark_p0.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    # cache microbenchmark on one map: repeated queries reuse graph/potential
    with np.load(files[0]) as z:
        c = z["cost"]; s = tuple(map(int, z["start"])); t = tuple(map(int, z["goal"]))
        dx, dy = float(z["spacing"][0]), float(z["spacing"][1])
    cache = CoarseCache()
    t0 = time.perf_counter(); h = cache.potential(c, t, (dy, dx), 2); cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(20):
        h = cache.potential(c, t, (dy, dx), 2)
    warm_same = (time.perf_counter() - t0) / 20
    # new goal on same map: graph cached, potential recomputed
    t2 = (int(t[0] * 0.5), int(t[1] * 0.5))
    t0 = time.perf_counter(); h2 = cache.potential(c, t2, (dy, dx), 2); warm_newgoal = time.perf_counter() - t0
    (outdir / "cache_microbench.json").write_text(json.dumps(dict(
        cold_potential_s=cold, warm_same_goal_s=warm_same, warm_new_goal_s=warm_newgoal), indent=2))
    print("wrote", outdir / "benchmark_p0.csv", "rows", len(rows))


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--max-dim", type=int, default=128)
    p.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())


if __name__ == "__main__":
    cli()
