import argparse, csv
from collections import defaultdict
from pathlib import Path
import numpy as np

def summarize(path, limit=None):
    rows = list(csv.DictReader(open(path)))
    if limit:
        samples = sorted({r['sample'] for r in rows})[:limit]
        sset = set(samples)
        rows = [r for r in rows if r['sample'] in sset]
    by = defaultdict(dict)
    for r in rows:
        by[r['strategy']][r['sample']] = r
    legacy = by.get('legacy_cascade', {})
    leg_total = {k: float(v['inference_s']) + float(v['time_s']) for k, v in legacy.items()}
    print(f"{'strategy':<22} {'succ':>5} {'gap mean/med/p95/max':>27} {'>2%':>5} {'time_ms med':>11} {'total_ms med':>12} {'vs legacy':>10} {'tau_ms':>7} {'exp_med':>8}")
    out = {}
    for name, d in by.items():
        rs = list(d.values())
        succ = np.mean([r['success'] == 'True' for r in rs])
        gaps = np.array([float(r['gap_pct']) for r in rs if r['gap_pct'] != ''])
        ts = np.array([float(r['time_s']) for r in rs if r['time_s'] != ''])
        tot = {k: float(r['inference_s']) + float(r['time_s']) for k, r in d.items() if r['time_s'] != ''}
        ratios = np.array([leg_total[k] / tot[k] for k in tot if k in leg_total and tot[k] > 0])
        taus = np.array([float(r['tau_s']) for r in rs if r['tau_s'] != ''])
        exps = np.array([float(r['expanded']) for r in rs if r['expanded'] != ''])
        gapstr = f"{gaps.mean():.3f}/{np.median(gaps):.3f}/{np.percentile(gaps,95):.3f}/{gaps.max():.3f}" if len(gaps) else '-'
        print(f"{name:<22} {succ:>5.2f} {gapstr:>27} {(gaps>2).mean() if len(gaps) else 0:>5.2f} "
              f"{1000*np.median(ts) if len(ts) else 0:>11.1f} {1000*np.median(list(tot.values())) if tot else 0:>12.1f} "
              f"{(np.median(ratios) if len(ratios) else 0):>10.2f} {(1000*np.median(taus) if len(taus) else 0):>7.1f} "
              f"{(np.median(exps) if len(exps) else 0):>8.0f}")
        out[name] = dict(succ=succ, gaps=gaps, ts=ts, tot=tot, ratios=ratios)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args(); summarize(a.csv, a.limit)
