"""Epsilon sweep for Bounded V3 + bidirectional Dijkstra baseline (B3)."""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch
from vmlcp.cli import load, predict
from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.guided_search import soft_guided_astar
from vmlcp.search import solve
from vmlcp.bidirectional import bidirectional_dijkstra
from vmlcp.verification import verify_v3


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, scale = load(args.checkpoint, device)
    files = sorted((Path(args.data) / args.split).glob("*.npz"))[:args.limit]
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    with np.load(files[0]) as z:
        predict(z["cost"], tuple(map(int, z["start"])), tuple(map(int, z["goal"])),
                model, scale, device, args.max_dim)
    rows = []
    eps_list = [0.01, 0.02, 0.05, 0.10]
    for k, file in enumerate(files):
        with np.load(file) as z:
            c = z["cost"]; s = tuple(map(int, z["start"])); t = tuple(map(int, z["goal"]))
            dx, dy = float(z["spacing"][0]), float(z["spacing"][1]); truth = float(z["cstar"])
        p, infer_s, factor = predict(c, s, t, model, scale, device, args.max_dim)
        t0 = time.perf_counter()
        G, bid, _ = build_relaxed_graph(c, (dy, dx), 2)
        hc = coarse_potential(c, t, (dy, dx), 2, graph=G, bid=bid)
        pre_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        cand = soft_guided_astar(c, s, t, dx, dy, p, args.soft_lam, hmap=hc)
        soft_s = time.perf_counter() - t0
        U = float(cand["cost"])

        def m_dij():
            t0 = time.perf_counter(); r = solve(c, s, t, dx, dy); return r, time.perf_counter() - t0
        def m_bidir():
            t0 = time.perf_counter(); r = bidirectional_dijkstra(c, s, t, dx, dy); return r, time.perf_counter() - t0
        def m_coarse():
            t0 = time.perf_counter(); r = soft_guided_astar(c, s, t, dx, dy, p, 0.0, hmap=hc); return r, time.perf_counter() - t0
        def make_v3(eps):
            def f():
                t0 = time.perf_counter(); v = verify_v3(c, s, t, dx, dy, U, eps=eps, hmap=hc)
                vel = time.perf_counter() - t0
                cost = float(v["cost"]) if v["path"] is not None else U
                return dict(cost=cost, expanded=v["expanded"], certified_exact=v["certified_exact"],
                            certified_bounded=v["certified_bounded"], gap_bound_pct=v["gap_bound_pct"],
                            termination=v["termination"], lower_bound=v["lower_bound"]), vel
            return f
        methods = [("dijkstra", m_dij), ("bidirectional_dijkstra", m_bidir), ("soft_lam0_b2", m_coarse)]
        methods += [(f"v3_bounded_eps{e:.2f}", make_v3(e)) for e in eps_list]
        methods.append(("v3_exact", make_v3(0.0)))
        order = methods[k % len(methods):] + methods[:k % len(methods)]
        for name, fn in order:
            r, el = fn()
            cost = float(r["cost"]) if isinstance(r, dict) and "cost" in r else (r["cost"] if r else "")
            row = dict(sample=file.stem, method=name, success=bool(r is not None and cost != ""),
                       cost=cost, gap_pct=100 * (float(cost) / truth - 1) if cost != "" else "",
                       total_s=el, expanded=r.get("expanded", "") if isinstance(r, dict) else "",
                       certified_exact=r.get("certified_exact", "") if isinstance(r, dict) else (True if r else ""),
                       certified_bounded=r.get("certified_bounded", True) if isinstance(r, dict) else (True if r else ""),
                       gap_bound_pct=r.get("gap_bound_pct", 0.0) if isinstance(r, dict) else (0.0 if r else ""),
                       termination=r.get("termination", "optimal") if isinstance(r, dict) else ("optimal" if r else ""),
                       inference_s=infer_s if name.startswith("v3") or name.startswith("soft") else "",
                       candidate_s=(soft_s if name.startswith("v3") else ""))
            if name.startswith("v3"):
                row["total_s"] = infer_s + pre_s + soft_s + el
            rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"[{k+1}/{len(files)}]", flush=True)
    with (outdir / f"eps_bidir_{args.split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", outdir / f"eps_bidir_{args.split}.csv")


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True); p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=100); p.add_argument("--max-dim", type=int, default=128)
    p.add_argument("--soft-lam", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())


if __name__ == "__main__":
    cli()
