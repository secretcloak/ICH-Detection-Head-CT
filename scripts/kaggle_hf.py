"""Kaggle driver for the DINOv2 extension: a pretrained Hugging Face ViT (facebook/dinov2-small) fine-tuned as the
slice encoder. Meant for "Save Version -> Save & Run All" (background run). Everything resumes: finished runs are
skipped. Uses both GPUs of a "T4 x2" session by running two training jobs at once.

Inputs: ich-cache (prepared data), ich-runs-final (earlier runs: only their metrics/predictions are copied, for the
comparison tables and paired tests), and the code. Internet must be on (the backbone is downloaded from the Hub).
Stages: 1 pick the fine-tuning recipe on RSNA validation (seed 0) -> 2 dino_slice and dino_bilstm x 3 seeds, each
evaluated on RSNA test and CQ500 -> 3 tables and paired tests -> 4 failure analysis -> 5 zip.

python scripts/kaggle_hf.py --budget-h 11"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

T0 = time.time()
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
PRINT_LOCK = threading.Lock()


def log(msg):
    with PRINT_LOCK:
        print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 3600:.2f}h] {msg}", flush=True)


def run(args, gpu=None, tag="main"):
    """Run a command, prefixing each output line with its tag so two parallel jobs stay readable in the log."""
    env = {**os.environ, "PYTHONPATH": str(CODE)}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log(f"[{tag}] $ " + " ".join(map(str, args)))
    p = subprocess.Popen(list(map(str, args)), cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        line = line.rstrip("\r\n")
        if line:
            with PRINT_LOCK:
                print(f"[{tag}] {line.split(chr(13))[-1]}", flush=True)
    rc = p.wait()
    if rc != 0:
        log(f"[{tag}] !! command failed with code {rc}")
    return rc


def n_gpus():
    try:
        import torch
        return max(torch.cuda.device_count(), 1)
    except Exception:
        return 1


def run_queue(tasks, n_workers, left_h, est_h):
    """tasks: list of dict(name, args, done=path, needs=[paths], dep=name prefix). Each worker (one per GPU) takes the
    first task whose inputs exist. A task is not started when less than its estimated time is left in the budget."""
    lock = threading.Lock(); pending = list(tasks); skipped = []; running = [0]

    def worker(gpu):
        while True:
            with lock:
                if not pending:
                    return
                ready = [t for t in pending if all(Path(n).exists() for n in t.get("needs", []))]
                if not ready and running[0] == 0:          # nothing can ever become ready
                    skipped.extend(t["name"] + " (inputs missing)" for t in pending); pending.clear(); return
                t = ready[0] if ready else None
                if t is not None:
                    pending.remove(t)
                    if Path(t["done"]).exists():
                        continue
                    if left_h() < est_h(t):
                        skipped.append(t["name"] + " (time budget)"); continue
                    running[0] += 1
            if t is None:                                  # waiting for the other GPU's job to produce our input
                time.sleep(30); continue
            try:
                run(t["args"], gpu=gpu if n_workers > 1 else None, tag=f"gpu{gpu}:{t['name']}")
            finally:
                with lock:
                    running[0] -= 1

    th = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(n_workers)]
    for x in th:
        x.start()
        time.sleep(20)          # stagger start-up so both jobs do not hit the Hub download at the same instant
    for x in th:
        x.join()
    return skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-h", type=float, default=11.0, help="stop starting new runs after this many hours")
    ap.add_argument("--slice-h", type=float, default=1.4, help="assumed hours per DINOv2 slice-model run (8 epochs)")
    ap.add_argument("--seq-h", type=float, default=0.9, help="assumed hours per DINOv2+BiLSTM run (4 epochs)")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--set", nargs="*", default=[], help="overrides for every training run (smoke tests only)")
    a = ap.parse_args()
    work = Path(a.work); runs = work / "runs"; runs.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    G = n_gpus()
    workers = 2 if G > 1 else 4
    xs = ["--set", f"workers={workers}", *a.set]
    left_h = lambda: a.budget_h - (time.time() - T0) / 3600
    log(f"{G} GPU(s); {workers} loader workers per job")

    # writable cache view: symlink the big read-only volumes, copy the small CSVs
    src = Path(sorted(glob.glob(f"{a.input}/**/manifest.csv", recursive=True))[0]).parent
    cache = work.parent / "tmp_cache" if a.work != "/kaggle/working" else Path("/tmp/cache")
    cache.mkdir(exist_ok=True)
    for p in src.iterdir():
        dst = cache / p.name
        if not dst.exists():
            shutil.copy(p, dst) if p.suffix == ".csv" else dst.symlink_to(p)
    log(f"cache view {cache} -> {src}")

    # earlier runs: copy only the small result files (no checkpoints are needed)
    old = sorted(glob.glob(f"{a.input}/**/tuned_bilstm_s0/metrics.json", recursive=True))
    if old:
        old_runs = Path(old[0]).parent.parent
        for d in old_runs.glob("*_s[0-9]"):
            if d.name.startswith(("tune_", "dino_")):
                continue
            (runs / d.name).mkdir(exist_ok=True)
            for f in ("metrics.json", "predictions.csv", "config.json", "history.csv", "subgroups_cq500_thick.csv"):
                if (d / f).exists() and not (runs / d.name / f).exists():
                    shutil.copy(d / f, runs / d.name / f)
        tj = old_runs / "tuning" / "tuned.json"
        if tj.exists():
            shutil.copy(tj, CODE / "ich" / "tuned.json")
        log(f"copied result files of earlier runs from {old_runs}")
    else:
        log("!! ich-runs-final not found: the comparison tables will contain only the new runs")
    log(f"tuned BiLSTM recipe: {json.loads((CODE / 'ich' / 'tuned.json').read_text())}")

    # 1) recipe selection on RSNA validation only (seed 0); CQ500 is not evaluated here
    log("STAGE 1/5 fine-tuning recipe for the DINOv2 slice model (RSNA validation, seed 0)")
    from ich.experiments import DINO_TUNING
    tasks = [dict(name=e, args=[py, "-m", "ich.train", "--cache", cache, "--exp", e, "--seed", 0, "--out", runs, *xs],
                  done=runs / f"{e}_s0" / "TRAIN_DONE" ) for e in DINO_TUNING]
    skipped = run_queue(tasks, min(G, 2), left_h, lambda t: a.slice_h)
    import pandas as pd
    rows = []
    for e in DINO_TUNING:
        h = runs / f"{e}_s0" / "history.csv"
        if h.exists():
            d = pd.read_csv(h); i = int(d["val_auc_any"].idxmax())
            rows.append({"config": e, "best_epoch": int(d.loc[i, "epoch"]) + 1, "epochs": len(d),
                         "val_auc_any": round(float(d.loc[i, "val_auc_any"]), 4),
                         "val_auc_mean": round(float(d.loc[i, "val_auc_mean"]), 4),
                         "train_min": round(float(d["sec"].sum()) / 60, 1)})
    assert rows, f"no tuning run finished (skipped: {skipped})"
    df = pd.DataFrame(rows).sort_values(["val_auc_any", "val_auc_mean"], ascending=False).reset_index(drop=True)
    close = df[df["val_auc_any"] >= df["val_auc_any"].iloc[0] - 0.002]       # same rule as the BiLSTM tuning
    winner = close.sort_values("val_auc_mean", ascending=False).iloc[0]["config"]
    td = runs / "tuning_dino"; td.mkdir(exist_ok=True)
    df.to_csv(td / "tuning_results.csv", index=False)
    rec = {"winner": winner, "rule": "max RSNA-val AUROC(any), seed 0; ties<0.002 -> mean subtype AUROC"}
    for p in (CODE / "ich" / "dino_tuned.json", td / "dino_tuned.json"):
        p.write_text(json.dumps(rec, indent=2))
    log(f"recipe results:\n{df.to_string(index=False)}\nwinner: {winner}")

    # the winning tuning run IS dino_slice seed 0 (same config, same seed): reuse it instead of retraining
    s0 = runs / "dino_slice_s0"
    if not (s0 / "TRAIN_DONE").exists():
        import torch
        shutil.copytree(runs / f"{winner}_s0", s0, dirs_exist_ok=True)
        ck = torch.load(s0 / "best.pt", map_location="cpu", weights_only=False)
        ck["cfg"]["exp"] = "dino_slice"; ck["cfg"]["selected_from"] = winner
        torch.save(ck, s0 / "best.pt")
        (s0 / "config.json").write_text(json.dumps(ck["cfg"], indent=2))
        log(f"dino_slice_s0 <- {winner}_s0")

    # 2) seeds: dino_slice s1, s2 and dino_bilstm s0-2, each followed by evaluation (run_all trains + evaluates)
    log("STAGE 2/5 dino_slice and dino_bilstm x 3 seeds (+ evaluation on RSNA test, CQ500 thick/thin)")
    tasks = []
    for seed in (0, 1, 2):
        tasks.append(dict(name=f"dino_slice_s{seed}", done=runs / f"dino_slice_s{seed}" / "metrics.json",
                          args=[py, "-m", "ich.run_all", "--cache", cache, "--out", runs, "--exps", "dino_slice",
                                "--seeds", seed, *xs]))
    for seed in (0, 1, 2):
        tasks.append(dict(name=f"dino_bilstm_s{seed}", done=runs / f"dino_bilstm_s{seed}" / "metrics.json",
                          needs=[str(runs / f"dino_slice_s{seed}" / "TRAIN_DONE")],
                          args=[py, "-m", "ich.run_all", "--cache", cache, "--out", runs, "--exps", "dino_bilstm",
                                "--seeds", seed, *xs]))
    est = lambda t: (0.3 if t["name"] == "dino_slice_s0" else a.slice_h if "slice" in t["name"] else a.seq_h)
    skipped = run_queue(tasks, min(G, 2), left_h, est)
    if skipped:
        log(f"time guard / failures skipped {skipped}; re-run this notebook with this version's output as input")

    # 3) tables, reliability plot, paired tests
    log("STAGE 3/5 tables and paired tests")
    run([py, "-c", f"from pathlib import Path; from ich.run_all import aggregate, reliability_plot; "
         f"aggregate(Path('{runs}')); reliability_plot(Path('{runs}'), "
         f"['cnn_baseline','mw_cnn','tuned_bilstm','dino_slice','dino_bilstm'])"])
    pairs = [("mw_cnn", "dino_slice", "cq500_thick"), ("tuned_bilstm", "dino_bilstm", "cq500_thick"),
             ("dino_slice", "dino_bilstm", "cq500_thick"), ("cnn_baseline", "dino_bilstm", "cq500_thick"),
             ("tuned_bilstm", "dino_bilstm", "cq500_thin"), ("mw_cnn", "dino_slice", "rsna_test"),
             ("tuned_bilstm", "dino_bilstm", "rsna_test")]
    with open(runs / "paired_tests_dino.txt", "w") as f:
        for x, y, s in pairs:
            if glob.glob(str(runs / f"{x}_s*/predictions.csv")) and glob.glob(str(runs / f"{y}_s*/predictions.csv")):
                r = subprocess.run([py, "-m", "ich.compare", "--runs", str(runs), "--a", x, "--b", y, "--split", s],
                                   cwd=CODE, env={**os.environ, "PYTHONPATH": str(CODE)}, capture_output=True, text=True)
                f.write(r.stdout + r.stderr[-2000:] + "\n"); print(r.stdout, flush=True)

    # 4) failure analysis + Grad-CAM panels for the DINOv2 models
    log("STAGE 4/5 failure analysis")
    for e in ("dino_bilstm", "dino_slice"):
        if (runs / f"{e}_s0" / "metrics.json").exists():
            run([py, "-m", "ich.failure_analysis", "--run", runs / f"{e}_s0", "--split", "cq500_thick", "--k", "20",
                 "--cache", cache])

    # 5) zip the new runs (with checkpoints) and the refreshed tables
    log("STAGE 5/5 zip")
    shutil.copy(CODE / "ich" / "tuned.json", runs / "tuning_dino" / "tuned_bilstm_recipe.json")
    new = [str(p.relative_to(work)) for p in sorted(runs.glob("dino_*"))] + \
          [str(p.relative_to(work)) for p in runs.glob("*") if p.is_file()] + ["runs/tuning_dino"]
    subprocess.run(["zip", "-qr", str(work / "runs_dino.zip"), *new], cwd=work)
    log("ALL DONE")


if __name__ == "__main__":
    main()
