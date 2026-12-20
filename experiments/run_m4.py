"""Run M4 regression: E0-E5 x seeds 42/43/44 with worker processes."""
import argparse, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-root", default="runs/e0_e5_n3000")
    p.add_argument("--out", default="runs/v3_m4")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--limit", type=int, default=100)
    a = p.parse_args()
    ckpt_root = ROOT / a.ckpt_root
    out = ROOT / a.out
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def job(g, s):
        dest = out / g / f"seed_{s}" / "benchmark.csv"
        if dest.exists():
            return g, s, 0, "skip"
        cmd = [sys.executable, "-u", "-m", "experiments.benchmark_m4",
               "--data", str(ROOT / "data" / "e0_e5_n3000" / g),
               "--checkpoint", str(ckpt_root / g / f"seed_{s}" / "best.pt"),
               "--out", str(dest),
               "--group", g, "--seed", str(s), "--limit", str(a.limit), "--max-dim", "128",
               "--threads", str(a.threads), "--device", "cuda"]
        log = log_dir / f"{g}_seed{s}.log"
        with log.open("w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT)).returncode
        return g, s, rc, "ok" if rc == 0 else "failed"

    jobs = [(g, s) for g in ["E0", "E1", "E2", "E3", "E4", "E5"] for s in [42, 43, 44]]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job, g, s) for g, s in jobs]
        for fut in as_completed(futs):
            g, s, rc, status = fut.result()
            print(g, s, status, "rc", rc, flush=True)
            if rc != 0:
                raise SystemExit(f"job failed {g} seed {s}")
    print("all done")


if __name__ == "__main__":
    main()
