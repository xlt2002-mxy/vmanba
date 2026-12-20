"""Run M4 regression: E0-E5 x seeds 42/43/44 with 3 worker processes."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "v3_m4"
LOG = OUT / "logs"
LOG.mkdir(parents=True, exist_ok=True)


def job(g, s):
    cmd = [sys.executable, "-u", "-m", "experiments.benchmark_m4",
           "--data", str(ROOT / "data" / "e0_e5_n3000" / g),
           "--checkpoint", str(ROOT / "runs" / "e0_e5_n3000" / g / f"seed_{s}" / "best.pt"),
           "--out", str(OUT / g / f"seed_{s}" / "benchmark.csv"),
           "--group", g, "--seed", str(s), "--limit", "100", "--max-dim", "128",
           "--threads", "2", "--device", "cuda"]
    log = LOG / f"{g}_seed{s}.log"
    with log.open("w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT)).returncode
    return g, s, rc


jobs = [(g, s) for g in ["E0", "E1", "E2", "E3", "E4", "E5"] for s in [42, 43, 44]]
with ThreadPoolExecutor(max_workers=3) as ex:
    futs = [ex.submit(job, g, s) for g, s in jobs]
    for fut in as_completed(futs):
        g, s, rc = fut.result()
        print(g, s, "rc", rc, flush=True)
        if rc != 0:
            raise SystemExit(f"job failed {g} seed {s}")
print("all done")
