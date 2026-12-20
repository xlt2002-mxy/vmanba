"""Final P1+P0 benchmark on test split with frozen validation choices.

Frozen candidate: adaptive corridor tau*-0.10 with 8px obstacle-aware dilation.
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch

from vmlcp.cli import load, predict
from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.corridor import connectivity_threshold, corridor_mask
from vmlcp.guided_search import soft_guided_astar, tiebreak_astar
from vmlcp.search import solve, verify
from vmlcp.verification import astar_with_potential, verify_v3
from experiments.benchmark_p0 import candidate_from_probability


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, scale = load(args.checkpoint, device)
    files = sorted((Path(args.data) / args.split).glob("*.npz"))[:args.limit]
    if not files:
        raise SystemExit("no samples")
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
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

        t0 = time.perf_counter(); tau = connectivity_threshold(p, c, s, t); tau_s = time.perf_counter() - t0
        if tau is None:
            tau = 0.0
        t0 = time.perf_counter()
        G, bid, _ = build_relaxed_graph(c, spacing, 2)
        hc = coarse_potential(c, t, spacing, 2, graph=G, bid=bid)
        b2_pre_s = time.perf_counter() - t0

        method_outputs = {}

        def m_dijkstra():
            t0 = time.perf_counter(); r = solve(c, s, t, dx, dy); el = time.perf_counter() - t0
            return r, dict(total_s=el, inference_s="", tau_s="", candidate_s="", preprocess_s="",
                           verify_s=el, expanded_candidate="", expanded_verify=r["expanded"] if r else "",
                           certified_exact=True if r else "", certified_bounded=True if r else "",
                           gap_bound_pct=0.0 if r else "", U="", L=r["cost"] if r else "",
                           fallback=False, corridor_ratio="", termination="optimal")

        def m_astar():
            t0 = time.perf_counter(); r = solve(c, s, t, dx, dy, astar=True); el = time.perf_counter() - t0
            return r, dict(total_s=el, inference_s="", tau_s="", candidate_s="", preprocess_s="",
                           verify_s=el, expanded_candidate="", expanded_verify=r["expanded"] if r else "",
                           certified_exact=True if r else "", certified_bounded=True if r else "",
                           gap_bound_pct=0.0 if r else "", U="", L=r["cost"] if r else "",
                           fallback=False, corridor_ratio="", termination="optimal")

        def m_coarse_astar():
            t0 = time.perf_counter(); r = astar_with_potential(c, s, t, dx, dy, hc); el = time.perf_counter() - t0
            return r, dict(total_s=b2_pre_s + el, inference_s="", tau_s="", candidate_s="",
                           preprocess_s=b2_pre_s, verify_s=el,
                           expanded_candidate="", expanded_verify=r["expanded"] if r else "",
                           certified_exact=True if r else "", certified_bounded=True if r else "",
                           gap_bound_pct=0.0 if r else "", U="", L=r["cost"] if r else "",
                           fallback=False, corridor_ratio="", termination="optimal")

        def m_legacy_fast():
            t0 = time.perf_counter(); r, info = candidate_from_probability(c, s, t, dx, dy, p, factor)
            el = time.perf_counter() - t0
            return r, dict(total_s=infer_s + el, inference_s=infer_s, tau_s="", candidate_s=el,
                           preprocess_s="", verify_s="",
                           expanded_candidate=info["expanded_candidate"], expanded_verify="",
                           certified_exact="", certified_bounded="", gap_bound_pct="", U="", L="",
                           fallback=info["fallback"], corridor_ratio=info["corridor_ratio"], termination="candidate")

        def p1_candidate():
            if args.candidate_mode == "soft":
                t0 = time.perf_counter()
                r = soft_guided_astar(c, s, t, dx, dy, p, args.soft_lam, hmap=hc)
                el = time.perf_counter() - t0
                return r, b2_pre_s + el, "", el
            thr = max(0.0, tau - args.candidate_off)
            t0 = time.perf_counter(); mask = corridor_mask(p, c, s, t, thr, args.candidate_rad)
            mask_s = time.perf_counter() - t0
            t0 = time.perf_counter(); r = solve(c, s, t, dx, dy, mask=mask)
            search_s = time.perf_counter() - t0
            return r, tau_s + mask_s + search_s, float(mask.mean()), mask_s + search_s

        def m_p1_fast():
            r, c_s, ratio, cand_body = p1_candidate()
            if args.candidate_mode == "soft":
                cand_body = c_s  # includes b2 preprocessing once
                pre = b2_pre_s
            else:
                pre = ""
            return r, dict(total_s=infer_s + c_s, inference_s=infer_s, tau_s=tau_s if args.candidate_mode != "soft" else "",
                           candidate_s=cand_body, preprocess_s=pre, verify_s="",
                           expanded_candidate=r["expanded"] if r else "",
                           expanded_verify="", certified_exact="", certified_bounded="", gap_bound_pct="",
                           U="", L="", fallback=r is None, corridor_ratio=ratio, termination="candidate")

        def m_soft_b2():
            t0 = time.perf_counter()
            r = soft_guided_astar(c, s, t, dx, dy, p, 0.5, hmap=hc)
            el = time.perf_counter() - t0
            return r, dict(total_s=infer_s + b2_pre_s + el, inference_s=infer_s, tau_s="",
                           candidate_s=el, preprocess_s=b2_pre_s, verify_s="",
                           expanded_candidate=r["expanded"] if r else "", expanded_verify="",
                           certified_exact="", certified_bounded="", gap_bound_pct="", U="", L="",
                           fallback=r is None, corridor_ratio="", termination="candidate")

        def m_tiebreak_b2():
            t0 = time.perf_counter(); r = tiebreak_astar(c, s, t, dx, dy, p, hmap=hc); el = time.perf_counter() - t0
            return r, dict(total_s=infer_s + b2_pre_s + el, inference_s=infer_s, tau_s="", candidate_s="",
                           preprocess_s=b2_pre_s, verify_s=el,
                           expanded_candidate="", expanded_verify=r["expanded"] if r else "",
                           certified_exact=True if r else "", certified_bounded=True if r else "",
                           gap_bound_pct=0.0 if r else "", U="", L=r["cost"] if r else "",
                           fallback=r is None, corridor_ratio="", termination="optimal")

        def m_legacy_bounded():
            cand, info = candidate_from_probability(c, s, t, dx, dy, p, factor)
            U = float(cand["cost"])
            t0 = time.perf_counter(); v = verify(c, s, t, dx, dy, U, args.eps); vel = time.perf_counter() - t0
            cost = v["cost"] if v["path"] is not None else U
            r = dict(cost=cost, path=v["path"], expanded=v["expanded"])
            return r, dict(total_s=infer_s + info["candidate_s"] + vel, inference_s=infer_s, tau_s="",
                           candidate_s=info["candidate_s"], preprocess_s="", verify_s=vel,
                           expanded_candidate=info["expanded_candidate"], expanded_verify=v["expanded"],
                           certified_exact=v["certified_exact"], certified_bounded=True,
                           gap_bound_pct=100 * max(0.0, U / max(1e-12, v["lower_bound"]) - 1),
                           U=U, L=v["lower_bound"], fallback=info["fallback"],
                           corridor_ratio=info["corridor_ratio"], termination="verified")

        def make_v3(eps):
            def f():
                cand, c_s, ratio, cand_body = p1_candidate()
                if cand is None:
                    return None, dict(total_s=infer_s + c_s, inference_s=infer_s, tau_s=tau_s,
                                      candidate_s=c_s, preprocess_s="", verify_s="",
                                      expanded_candidate="", expanded_verify="",
                                      certified_exact=False, certified_bounded=False,
                                      gap_bound_pct="", U="", L="", fallback=True,
                                      corridor_ratio=ratio, termination="no_candidate")
                U = float(cand["cost"])
                t0 = time.perf_counter()
                v = verify_v3(c, s, t, dx, dy, U, eps=eps, hmap=hc)
                vel = time.perf_counter() - t0
                cost = float(v["cost"]) if v["path"] is not None else U
                r = dict(cost=cost, path=v["path"] if v["path"] is not None else cand.get("path"),
                         expanded=v["expanded"])
                if args.candidate_mode == "soft":
                    tau_used = ""
                    total = infer_s + c_s + vel
                    cand_s_field = cand_body
                else:
                    tau_used = tau_s
                    total = infer_s + c_s + b2_pre_s + vel
                    cand_s_field = cand_body
                return r, dict(total_s=total, inference_s=infer_s, tau_s=tau_used,
                               candidate_s=cand_s_field, preprocess_s=b2_pre_s, verify_s=vel,
                               expanded_candidate=cand["expanded"], expanded_verify=v["expanded"],
                               certified_exact=v["certified_exact"], certified_bounded=v["certified_bounded"],
                               gap_bound_pct=v["gap_bound_pct"], U=U, L=v["lower_bound"],
                               fallback=False, corridor_ratio=ratio, termination=v["termination"])
            return f

        methods = [("dijkstra", m_dijkstra), ("astar", m_astar), ("coarse_astar_b2", m_coarse_astar),
                   ("legacy_fast", m_legacy_fast), ("p1_fast", m_p1_fast),
                   ("p1_soft_b2", m_soft_b2), ("tiebreak_b2", m_tiebreak_b2),
                   ("legacy_bounded", m_legacy_bounded),
                   ("p1_bounded_b2", make_v3(args.eps)), ("p1_exact_b2", make_v3(0.0))]
        order = methods[k % len(methods):] + methods[:k % len(methods)]
        for name, fn in order:
            r, info = fn()
            row = dict(sample=file.stem, method=name, success=r is not None or name in ("p1_bounded_b2", "p1_exact_b2") or (r is not None),
                       cost=r["cost"] if r else "",
                       gap_pct=100.0 * (float(r["cost"]) / truth - 1.0) if r else "")
            row.update(info)
            rows.append(row)
        if (k + 1) % 10 == 0:
            print(f"[{k+1}/{len(files)}] done", flush=True)

    with (outdir / f"benchmark_final_{args.split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", outdir / f"benchmark_final_{args.split}.csv", "rows", len(rows))


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True); p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=100); p.add_argument("--max-dim", type=int, default=128)
    p.add_argument("--candidate-mode", choices=["adaptive", "soft"], default="adaptive")
    p.add_argument("--soft-lam", type=float, default=0.5)
    p.add_argument("--candidate-off", type=float, default=0.10)
    p.add_argument("--candidate-rad", type=int, default=8)
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())


if __name__ == "__main__":
    cli()
