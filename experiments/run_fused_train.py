"""Train E0-E5 x seeds 42/43/44 with fused mamba_ssm scan; skip completed runs."""
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "e0_e5_n3000_fused"
LOG = OUT / "logs"
GROUPS = ["E0", "E1", "E2", "E3", "E4", "E5"]
SEEDS = [42, 43, 44]


def is_done(dest):
    best, tm = dest / "best.pt", dest / "test_metrics.json"
    if not (best.exists() and tm.exists()):
        return False
    try:
        ck = torch.load(best, map_location="cpu", weights_only=True)
    except Exception:
        return False
    return bool(ck.get("use_fused", False)) and ck.get("scan_backend") == "fused"


def job(g, s, a):
    dest = OUT / g / f"seed_{s}"
    if is_done(dest):
        return g, s, "skip", 0.0
    if (dest / "best.pt").exists():
        return g, s, "exists-nonfused", 0.0
    dest.mkdir(parents=True, exist_ok=True)
    log = LOG / f"{g}_seed{s}.log"
    cmd = [sys.executable, "-u", "-m", "vmlcp.cli", "train",
           "--data", str(ROOT / "data" / "e0_e5_n3000" / g), "--out", str(dest),
           "--epochs", "50", "--batch", "4", "--width", "48", "--state", "8",
           "--lr", "1e-4", "--seed", str(s), "--device", "cuda",
           "--threads", str(a.threads), "--use-fused"]
    t0 = time.time()
    with log.open("w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT)).returncode
    if rc != 0:
        return g, s, f"rc={rc}", time.time() - t0
    cfg = dict(group=g, seed=s, epochs=50, batch=4, width=48, state=8, lr=1e-4,
               device="cuda", threads=a.threads, use_fused=True, scan_backend="fused")
    (dest / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return g, s, ("ok" if is_done(dest) else "missing-artifacts"), time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    # Finish option A (E5 seed43/44) first, then the remaining groups.
    jobs = [("E5", 43), ("E5", 44)] + [(g, s) for g in GROUPS for s in SEEDS]
    seen = set(); jobs = [j for j in jobs if not (j in seen or seen.add(j))]
    failed = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, g, s, a): (g, s) for g, s in jobs}
        for fut in as_completed(futs):
            g, s, status, el = fut.result()
            print(f"{g} seed{s} {status} {el/60:.1f}min", flush=True)
            if status not in ("ok", "skip"):
                failed.append((g, s, status))
    if failed:
        print("FAILED:", failed, flush=True)
        raise SystemExit(1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
