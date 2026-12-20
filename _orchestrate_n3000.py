"""Orchestrator for E0-E5 n=3000, 3 seeds (42/43/44).

Phase A: train all 18 (group, seed) runs with up to 3 concurrent CUDA workers,
         skipping the benchmark step (--no-benchmark) so timings are not polluted.
Phase B: run benchmarks strictly sequentially, then rebuild summary.csv.

Usage:
  python _orchestrate_n3000.py train
  python _orchestrate_n3000.py bench
  python _orchestrate_n3000.py all
"""
import concurrent.futures as cf
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'e0_e5_n3000'
OUT = ROOT / 'runs' / 'e0_e5_n3000'
LOGS = ROOT / 'runs' / 'e0_e5_n3000_logs'
GROUPS = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']
SEEDS = [42, 43, 44]
WORKERS = 3


def train_one(job):
    group, seed = job
    dest = OUT / group / f'seed_{seed}'
    if (dest / 'run_config.json').exists():
        return f'skip {group} seed {seed} (already complete)'
    if dest.exists():
        shutil.rmtree(dest)  # incomplete run created by this orchestrator
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f'{group}_seed{seed}.log'
    cmd = [sys.executable, '-u', '-m', 'vmlcp.ablation', 'run',
           '--data', str(DATA), '--out', str(OUT), '--groups', group,
           '--seeds', str(seed), '--epochs', '50', '--batch', '4', '--width', '48',
           '--state', '8', '--device', 'cuda', '--threads', '4', '--limit', '100',
           '--max-dim', '128', '--no-benchmark']
    t0 = time.time()
    with log.open('w', encoding='utf-8') as f:
        f.write('CMD ' + ' '.join(cmd) + '\n')
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f'train failed: {group} seed {seed}, log {log}')
    return f'done {group} seed {seed} in {dt/60:.1f} min'


def bench_one(job):
    group, seed = job
    dest = OUT / group / f'seed_{seed}'
    log = LOGS / f'{group}_seed{seed}_bench.log'
    cmd = [sys.executable, '-u', '-m', 'vmlcp.cli', 'benchmark',
           '--data', str(DATA / group), '--checkpoint', str(dest / 'best.pt'),
           '--out', str(dest / 'benchmark.csv'), '--limit', '100', '--max-dim', '128',
           '--device', 'cuda', '--threads', '4']
    t0 = time.time()
    with log.open('w', encoding='utf-8') as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f'benchmark failed: {group} seed {seed}, log {log}')
    return f'bench {group} seed {seed} in {time.time()-t0:.1f}s'


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    jobs = [(g, s) for g in GROUPS for s in SEEDS]
    if mode in ('train', 'all'):
        print(f'=== Phase A: {len(jobs)} trainings, {WORKERS} parallel workers ===', flush=True)
        with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(train_one, j): j for j in jobs}
            for fut in cf.as_completed(futs):
                print(time.strftime('[%H:%M:%S]'), fut.result(), flush=True)
    if mode in ('bench', 'all'):
        print('=== Phase B: sequential benchmarks ===', flush=True)
        for j in jobs:
            print(time.strftime('[%H:%M:%S]'), bench_one(j), flush=True)
        subprocess.run([sys.executable, '-m', 'vmlcp.ablation', 'summarize', '--out', str(OUT)], check=True)
        print('summary written', flush=True)


if __name__ == '__main__':
    main()
