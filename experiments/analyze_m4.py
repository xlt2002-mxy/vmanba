"""Aggregate M4 regression CSV files across groups and seeds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "v3_m4"
GROUPS = ["E0", "E1", "E2", "E3", "E4", "E5"]
SEEDS = [42, 43, 44]
METHODS = ["dijkstra", "bidirectional_dijkstra", "coarse_astar_b2", "legacy_fast",
           "p1_fast", "p1_bounded_b2", "p1_exact_b2"]


def per_seed(path):
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(dict)
    for r in rows:
        by[r["method"]][r["sample"]] = r
    dij = {k: float(r["total_s"]) for k, r in by["dijkstra"].items()}
    out = {}
    for m, d in by.items():
        rs = list(d.values())
        gaps = np.array([float(r["gap_pct"]) for r in rs if r["gap_pct"] != ""])
        tm = np.array([float(r["total_s"]) for r in rs]) * 1000
        sp = np.array([dij[k] / float(r["total_s"]) for k, r in d.items()
                       if k in dij and float(r["total_s"]) > 0])
        ex = []
        for r in rs:
            vals = [float(r[k]) for k in ("expanded_candidate", "expanded_verify") if r.get(k, "") not in ("",)]
            if vals:
                ex.append(sum(vals))
        cbv = [r["certified_bounded"] for r in rs if r.get("certified_bounded", "") != ""]
        gbv = [float(r["gap_bound_pct"]) for r in rs if r.get("gap_bound_pct", "") not in ("",)]
        out[m] = dict(
            success_rate=np.mean([r["success"] == "True" for r in rs]),
            gap_mean=gaps.mean() if len(gaps) else np.nan,
            gap_median=np.median(gaps) if len(gaps) else np.nan,
            gap_p95=np.percentile(gaps, 95) if len(gaps) else np.nan,
            gap_max=gaps.max() if len(gaps) else np.nan,
            frac_gt2=np.mean(gaps > 2) if len(gaps) else np.nan,
            total_ms_mean=tm.mean(), total_ms_median=np.median(tm),
            paired_speed_median=np.median(sp) if len(sp) else np.nan,
            paired_speed_mean=sp.mean() if len(sp) else np.nan,
            faster_frac=np.mean(sp > 1) if len(sp) else np.nan,
            expanded_median=np.median(ex) if ex else np.nan,
            certB_rate=np.mean([x == "True" for x in cbv]) if cbv else np.nan,
            gap_bound_max=max(gbv) if gbv else np.nan,
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="runs/v3_m4")
    args = p.parse_args()
    BASE = ROOT / args.base
    per = {}
    for g in GROUPS:
        for s in SEEDS:
            p = BASE / g / f"seed_{s}" / "benchmark.csv"
            if not p.exists():
                print("missing", p)
                continue
            per[(g, s)] = per_seed(p)
    # write per-seed
    cols = ["success_rate", "gap_mean", "gap_median", "gap_p95", "gap_max", "frac_gt2",
            "total_ms_mean", "total_ms_median", "paired_speed_median", "paired_speed_mean",
            "faster_frac", "expanded_median", "certB_rate", "gap_bound_max"]
    with (BASE / "per_seed.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["group", "seed", "method"] + cols)
        for (g, s), data in sorted(per.items()):
            for m in METHODS:
                if m in data:
                    w.writerow([g, s, m] + [data[m][k] for k in cols])
    # aggregate by group/method
    agg_cols = ["success_rate", "gap_mean", "gap_p95", "gap_max", "frac_gt2",
                "total_ms_median", "paired_speed_median", "paired_speed_mean", "expanded_median", "certB_rate"]
    with (BASE / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "method"] + [f"{c}_mean" for c in agg_cols] + [f"{c}_sd" for c in agg_cols])
        print(f"{'grp':<3} {'method':<23} {'gap_mean':>10} {'gap_p95':>9} {'gap_max':>9} {'>2%':>6} "
              f"{'tot_ms_med':>11} {'sp_med':>8} {'exp_med':>8} {'certB':>6}")
        for g in GROUPS:
            for m in METHODS:
                rows = [per[(g, s)][m] for s in SEEDS if (g, s) in per and m in per[(g, s)]]
                if not rows:
                    continue
                stat = {c: float(np.mean([r[c] for r in rows])) for c in agg_cols}
                sd = {c: float(np.std([r[c] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for c in agg_cols}
                w.writerow([g, m] + [stat[c] for c in agg_cols] + [sd[c] for c in agg_cols])
                print(f"{g:<3} {m:<23} {stat['gap_mean']:>10.4f} {stat['gap_p95']:>9.3f} {stat['gap_max']:>9.3f} "
                      f"{stat['frac_gt2']:>6.2f} {stat['total_ms_median']:>11.1f} {stat['paired_speed_median']:>8.2f} "
                      f"{stat['expanded_median']:>8.0f} {stat['certB_rate']:>6.2f}")
            print()


if __name__ == "__main__":
    main()
