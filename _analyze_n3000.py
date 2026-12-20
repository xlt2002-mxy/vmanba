import csv, json, numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
from vmlcp.data import Samples, collate
from vmlcp.cli import load

device = torch.device('cuda')
res = {}
for g in ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']:
    for s in [42, 43, 44]:
        d = Path(f'runs/e0_e5_n3000/{g}/seed_{s}')
        model, scale = load(d / 'best.pt', device)
        loader = DataLoader(Samples(Path(f'data/e0_e5_n3000/{g}/test')), batch_size=4, collate_fn=collate)
        ps = []; ys = []
        with torch.inference_mode():
            for x, y, v in loader:
                z = model(x.to(device)).sigmoid().cpu().numpy(); vv = v.numpy() > 0
                ps.append(z[vv]); ys.append(y.numpy()[vv])
        p = np.concatenate(ps); y = np.concatenate(ys) > 0
        order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(len(p))
        n1 = y.sum(); n0 = len(y) - n1
        auc = (ranks[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)
        tp = ((p >= .5) & y).sum(); fp = ((p >= .5) & ~y).sum()
        prec = tp / max(1, tp + fp)
        m = json.loads((d / 'test_metrics.json').read_text())
        res[(g, s)] = dict(dice=m['dice'], recall=m['recall'], iou=m['iou'], loss=m['loss'],
                           auc=float(auc), precision=float(prec))
        print(g, s, f"dice={m['dice']:.4f} recall={m['recall']:.4f} iou={m['iou']:.4f} loss={m['loss']:.4f} prec={prec:.4f} auc={auc:.4f}", flush=True)

print('\n=== group mean +- sd (n=3 seeds) ===')
print('grp  dice             recall           iou              precision        AUC')
for g in ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']:
    v = {k: np.array([res[(g, s)][k] for s in [42, 43, 44]]) for k in ['dice', 'recall', 'iou', 'precision', 'auc']}
    print(f"{g}  {v['dice'].mean():.4f}+-{v['dice'].std(ddof=1):.4f}  {v['recall'].mean():.4f}+-{v['recall'].std(ddof=1):.4f}  "
          f"{v['iou'].mean():.4f}+-{v['iou'].std(ddof=1):.4f}  {v['precision'].mean():.4f}+-{v['precision'].std(ddof=1):.4f}  "
          f"{v['auc'].mean():.4f}+-{v['auc'].std(ddof=1):.4f}")

print('\n=== paired difference vs E0 (same seed), t with df=2 ===')
for g in ['E1', 'E2', 'E3', 'E4', 'E5']:
    for k in ['dice', 'recall', 'auc', 'precision']:
        diff = np.array([res[(g, s)][k] - res[('E0', s)][k] for s in [42, 43, 44]])
        sd = diff.std(ddof=1)
        t = diff.mean() / (sd / np.sqrt(3)) if sd > 0 else float('inf')
        print(f"{g} {k:9s} diff={diff.mean():+.4f} sd={sd:.4f} t={t:+.2f}")

print('\n=== fast / bounded / exact gap & timing distributions (all 3 seeds x 100 samples) ===')
for g in ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']:
    rows = []
    for s in [42, 43, 44]:
        rows += list(csv.DictReader(open(f'runs/e0_e5_n3000/{g}/seed_{s}/benchmark.csv')))
    print(f'--- {g} ---')
    dij = {r['sample'] + str(s): float(r['total_s']) for s in [42] for r in rows}
    for m in ['dijkstra', 'astar', 'vmamba_fast', 'vmamba_bounded', 'vmamba_exact']:
        b = [r for r in rows if r['method'] == m]
        gap = np.array([float(r['gap_pct']) for r in b if r['gap_pct'] != ''])
        tt = np.array([float(r['total_s']) for r in b]) * 1000
        exp = np.array([float(r['expanded_successful_searches']) for r in b if r['expanded_successful_searches'] != ''])
        cert = np.mean([r['certified_exact'] == 'True' for r in b if r.get('certified_exact', '') != '']) if m.startswith('vmamba') else 1.0
        gb = np.array([float(r['gap_bound_pct']) for r in b if r.get('gap_bound_pct', '') != ''])
        print(f"  {m:<14} n={len(b)} gap_mean={gap.mean():.3f} p50={np.percentile(gap,50):.3f} p90={np.percentile(gap,90):.2f} p95={np.percentile(gap,95):.2f} max={gap.max():.2f} "
              f"gap>2%={np.mean(gap>2):.3f} | total_ms mean={tt.mean():.1f} p50={np.median(tt):.1f} | exp_mean={exp.mean():.0f} | cert={cert:.2f} gb_mean={gb.mean() if len(gb) else 0:.2f}")

print('\n=== paired speed ratios per sample (3 seeds x 100) ===')
for g in ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']:
    out = []
    for s in [42, 43, 44]:
        rows = list(csv.DictReader(open(f'runs/e0_e5_n3000/{g}/seed_{s}/benchmark.csv')))
        S = {m: {r['sample']: r for r in rows if r['method'] == m} for m in ['dijkstra', 'astar', 'vmamba_fast', 'vmamba_bounded', 'vmamba_exact']}
        dij = np.array([float(S['dijkstra'][k]['total_s']) for k in S['dijkstra']])
        for m in ['astar', 'vmamba_fast', 'vmamba_bounded', 'vmamba_exact']:
            tt = np.array([float(S[m][k]['total_s']) for k in S['dijkstra']])
            if m == 'astar':
                out.append(('dijkstra/astar', np.median(dij / tt), np.mean(dij / tt)))
            else:
                out.append((f'dijkstra/{m}', np.median(dij / tt), np.mean(dij / tt)))
    names = dict.fromkeys(n for n, _, _ in out)
    print(g, {n: f'med={np.mean([a for nn,a,b in out if nn==n]):.2f}' for n in names})
