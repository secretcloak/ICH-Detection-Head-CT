"""One-shot Kaggle driver for the final experiments, meant for "Save Version -> Save & Run All" (runs in the
background, so a closed browser cannot stop it). Everything resumes: finished runs are skipped.

Inputs: ich-cache (prepared data), ich-runs-interim (9 interim runs), and the code. No curation is redone.
Stages: 1 tune BiLSTM on RSNA val (seed 0) -> 2 tuned model + 3 ablations x 3 seeds -> 3 CPU latency for interim runs
-> 4 tables, paired tests, reliability plot -> 5 failure analysis -> 6 labelling sheets + draft auto-labels -> 7 zip.
A time guard stops launching new training runs before Kaggle's 12 h limit, so the version always finishes and saves.

python scripts/kaggle_final.py --budget-h 11"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 3600:.2f}h] {msg}", flush=True)


def sh(args, check=True):
    log("$ " + " ".join(map(str, args)))
    r = subprocess.run(list(map(str, args)), cwd=CODE, env={**os.environ, "PYTHONPATH": str(CODE)})
    if check and r.returncode != 0:
        log(f"!! command failed with code {r.returncode}")
    return r.returncode


def find_dir(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return Path(hits[0]).parent if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-h", type=float, default=11.0, help="stop starting new runs after this many hours")
    ap.add_argument("--run-min", type=float, default=45, help="assumed minutes per run for the time guard")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--set", nargs="*", default=[], help="overrides for every training run (smoke tests only)")
    a = ap.parse_args()
    work = Path(a.work)

    # writable cache view: symlink the big read-only volumes, copy the small CSVs (labelling merges into the manifest)
    src = find_dir(f"{a.input}/**/manifest.csv")
    assert src, "ich-cache input not found (needs manifest.csv)"
    cache = Path(a.work).parent / "tmp_cache" if a.work != "/kaggle/working" else Path("/tmp/cache")
    cache.mkdir(exist_ok=True)
    for p in src.iterdir():
        dst = cache / p.name
        if not dst.exists():
            shutil.copy(p, dst) if p.suffix == ".csv" else dst.symlink_to(p)
    log(f"cache view {cache} -> {src}")

    runs = work / "runs"
    if not (runs / "mw_cnn_s0" / "best.pt").exists():
        rsrc = find_dir(f"{a.input}/**/mw_cnn_s0/best.pt")
        assert rsrc, "ich-runs-interim input not found"
        shutil.copytree(rsrc.parent, runs, dirs_exist_ok=True)
        log(f"copied interim runs from {rsrc.parent}")

    left_h = lambda: a.budget_h - (time.time() - T0) / 3600

    # 1) tuning on RSNA validation only
    log("STAGE 1/7 tuning")
    xs = ["--set", *a.set] if a.set else []
    sh([sys.executable, "-m", "ich.tune", "--cache", cache, "--out", runs, *xs])
    tuned = json.loads((CODE / "ich" / "tuned.json").read_text())
    log(f"tuned: {tuned}")

    # 2) tuned model + ablations, seed-major so a full comparison exists early
    log("STAGE 2/7 tuned model + ablations x 3 seeds")
    from ich.experiments import FINAL  # noqa: E402  (imported after tuned.json exists)
    skipped = []
    for seed in (0, 1, 2):
        for e in FINAL:
            if (runs / f"{e}_s{seed}" / "metrics.json").exists():
                continue
            if left_h() < a.run_min / 60 + 0.5:
                skipped.append(f"{e}_s{seed}"); continue
            sh([sys.executable, "-m", "ich.run_all", "--cache", cache, "--out", runs, "--exps", e, "--seeds", seed, *xs])
    if skipped:
        log(f"time guard skipped {skipped}; re-run this notebook (with this version's output as input) to finish")

    # 3) CPU latency for interim runs that lack it
    log("STAGE 3/7 CPU latency for older runs")
    for mj in sorted(runs.glob("*_s[0-9]/metrics.json")):
        if "latency_cpu_ms_median" not in json.loads(mj.read_text()).get("latency", {}):
            sh([sys.executable, "-m", "ich.evaluate", "--run", mj.parent, "--cache", cache, "--latency-only"])

    # 4) tables, paired tests
    log("STAGE 4/7 tables and paired tests")
    sh([sys.executable, "-c", f"from pathlib import Path; from ich.run_all import aggregate, reliability_plot; "
        f"aggregate(Path('{runs}')); reliability_plot(Path('{runs}'), list(dict.fromkeys(['cnn_baseline','mw_cnn','proposed_bilstm', *{FINAL!r}])))"])
    M, A1, A2, A3 = FINAL
    pairs = [(A1, M, "cq500_thick"), (A2, M, "cq500_thick"), (A3, M, "cq500_thick"), (A3, M, "cq500_thin"),
             ("proposed_bilstm", M, "cq500_thick"), ("mw_cnn", M, "cq500_thick"),
             ("cnn_baseline", M, "cq500_thick"), ("cnn_baseline", "mw_cnn", "cq500_thick")]
    pairs = [p for p in pairs if p[0] != p[1]]
    with open(runs / "paired_tests.txt", "w") as f:
        for x, y, s in pairs:
            if glob.glob(str(runs / f"{x}_s*/metrics.json")) and glob.glob(str(runs / f"{y}_s*/metrics.json")):
                r = subprocess.run([sys.executable, "-m", "ich.compare", "--runs", str(runs), "--a", x, "--b", y, "--split", s],
                                   cwd=CODE, env={**os.environ, "PYTHONPATH": str(CODE)}, capture_output=True, text=True)
                f.write(r.stdout + r.stderr[-2000:] + "\n"); print(r.stdout, flush=True)

    # 5) failure analysis on the tuned model
    log("STAGE 5/7 failure analysis")
    for e in (FINAL[0], "mw_cnn"):
        if (runs / f"{e}_s0" / "metrics.json").exists():
            sh([sys.executable, "-m", "ich.failure_analysis", "--run", runs / f"{e}_s0", "--split", "cq500_thick", "--k", "20", "--cache", cache])

    # 6) labelling material
    log("STAGE 6/7 labelling sheets + draft auto-labels")
    lab = work / "labelling"
    sh([sys.executable, "scripts/labelling.py", "sheets", "--cache", cache, "--out", lab])
    sh([sys.executable, "scripts/auto_label.py", "--cache", cache, "--out", lab])

    # 7) zip for download (checkpoints included)
    log("STAGE 7/7 zip")
    shutil.copy(CODE / "ich" / "tuned.json", runs / "tuning" / "tuned.json") if (CODE / "ich" / "tuned.json").exists() else None
    subprocess.run(["zip", "-qr", str(work / "runs_final.zip"), "runs", "labelling"], cwd=work)
    log("ALL DONE")


if __name__ == "__main__":
    main()
