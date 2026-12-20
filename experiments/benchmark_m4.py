"""M4 regression: frozen V3 search on E0-E5 checkpoints, 3 seeds, 100 test tasks.

Methods: Dijkstra, bidirectional Dijkstra, legacy Fast, coarse-A* b2, P1 Fast
(soft lam=0.5 + b2, frozen on E5/val), P1 Bounded eps=0.02, P1 Exact.
Method order is rotated per sample to reduce machine-load drift bias.
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch

from vmlcp.cli import load, predict
from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.guided_search import soft_guided_astar
from vmlcp.search import solve
from vmlcp.bidirectional import bidirectional_dijkstra
from vmlcp.verification import astar_with_potential, verify_v3
from experiments.benchmark_p0 import candidate_from_probability


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, scale = load(args.checkpoint, device)
    files = sorted((Path(args.data) / "test").glob("*.npz"))[:args.limit]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(files[0]) as z:
        predict(z["cost"], tuple(map(int, z["start"])), tuple(map(int, z["goal"])),
                model, scale, device, args.max_dim)
    rows = []
    for k, file in enumerate(files):
        with np.load(file) as z:
            c = z["cost"]; s = tuple(map(int, z["start"])); t = tuple(map(int, z["goal"]))
            dx, dy = float(z["spacing"][0]), float(z["spacing"][1]); truth = float(z["cstar"])
        p, infer_s, factor = predict(c, s, t, model, scale, device, args.max_dim)
        t0 = time.perf_counter()
        G, bid, _ = build_relaxed_graph(c, (dy, dx), 2)
        hc = coarse_potential(c, t, (dy, dx), 2, graph=G, bid=bid)
        pre_s = time.perf_counter() - t0
        t0 = time.perf_counter(); cand = soft_guided_astar(c, s, t, dx, dy, p, args.soft_lam, hmap=hc)
        soft_s = time.perf_counter() - t0
        U = float(cand["cost"])

        def m_dij():
            t0 = time.perf_counter(); r = solve(c, s, t, dx, dy); el = time.perf_counter() - t0
            return r, el, dict(expanded=r["expanded"] if r else "", cert=True if r else "", gb=0.0 if r else "")
        def m_bidir():
            t0 = time.perf_counter(); r = bidirectional_dijkstra(c, s, t, dx, dy); el = time.perf_counter() - t0
            return r, el, dict(expanded=r["expanded"] if r else "", cert=True if r else "", gb=0.0 if r else "")
        def m_legacy():
            t0 = time.perf_counter(); r, info = candidate_from_probability(c, s, t, dx, dy, p, factor); el = time.perf_counter() - t0
            return r, infer_s + el, dict(expanded_candidate=info["expanded_candidate"], cert=False, gb="", fallback=info["fallback"])
        def m_coarse():
            t0 = time.perf_counter(); r = astar_with_potential(c, s, t, dx, dy, hc); el = time.perf_counter() - t0
            return r, pre_s + el, dict(expanded=r["expanded"] if r else "", cert=True if r else "", gb=0.0 if r else "")
        def m_p1fast():
            r = cand; el = infer_s + pre_s + soft_s
            return r, el, dict(expanded_candidate=r["expanded"] if r else "", cert="", gb="", fallback=r is None)
        def m_v3(eps):
            t0 = time.perf_counter(); v = verify_v3(c, s, t, dx, dy, U, eps=eps, hmap=hc); vel = time.perf_counter()-t0
            cost = float(v["cost"]) if v["path"] is not None else U
            r = dict(cost=cost, path=v["path"] if v["path"] is not None else cand.get("path"), expanded=v["expanded"])
            return r, infer_s + pre_s + soft_s + vel, dict(
                expanded=r["expanded"], cert_exact=v["certified_exact"], cert_b=v["certified_bounded"],
                gb=v["gap_bound_pct"], expanded_cand=cand["expanded"], verify_s=vel, U=U, L=v["lower_bound"],
                termination=v["termination"])

        def run_v3(eps):
            r, el, info = m_v3(eps)
            row_extra = dict(inference_s=infer_s, candidate_s=soft_s, preprocess_s=pre_s,
                             verify_s=info["verify_s"], expanded_candidate=info["expanded_cand"],
                             expanded_verify=info["expanded"],
                             certified_exact=info["cert_exact"], certified_bounded=info["cert_b"],
                             gap_bound_pct=info["gb"], U=info["U"], L=info["L"],
                             termination=info["termination"])
            return r, el, row_extra

        methods = [("dijkstra", m_dij), ("bidirectional_dijkstra", m_bidir),
                   ("legacy_fast", m_legacy), ("coarse_astar_b2", m_coarse),
                   ("p1_fast", m_p1fast),
                   ("p1_bounded_b2", lambda: run_v3(0.02)),
                   ("p1_exact_b2", lambda: run_v3(0.0))]
        order = methods[k % len(methods):] + methods[:k % len(methods)]
        for name, fn in order:
            r, el, extra = fn()
            row = dict(sample=file.stem, method=name, success=r is not None,
                       cost=float(r["cost"]) if r else "",
                       gap_pct=100 * (float(r["cost"]) / truth - 1) if r else "",
                       total_s=el, inference_s=extra.get("inference_s", ""),
                       candidate_s=extra.get("candidate_s", ""), preprocess_s=extra.get("preprocess_s", ""),
                       verify_s=extra.get("verify_s", ""), expanded_candidate=extra.get("expanded_candidate", ""),
                       expanded_verify=extra.get("expanded_verify", extra.get("expanded", "")),
                       certified_exact=extra.get("certified_exact", extra.get("cert", "")),
                       certified_bounded=extra.get("certified_bounded", extra.get("cert", "")),
                       gap_bound_pct=extra.get("gb", ""), U=extra.get("U", ""), L=extra.get("L", ""),
                       fallback=extra.get("fallback", False), termination=extra.get("termination", ""))
            rows.append(row)
        if (k + 1) % 25 == 0:
            print(f"[{args.group} seed{args.seed} {k+1}/{len(files)}]", flush=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True); p.add_argument("--group", default="E5")
    p.add_argument("--seed", type=int, default=42); p.add_argument("--limit", type=int, default=100)
    p.add_argument("--max-dim", type=int, default=128); p.add_argument("--soft-lam", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())


if __name__ == "__main__":
    cli()
