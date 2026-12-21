"""Kaggle driver for the bleed segmentation extension. Meant for "Save Version -> Save & Run All" with internet on
(BHSD is downloaded from the Hugging Face Hub) and GPU T4 x2. Finished runs are skipped, so it can be re-run with an
earlier version's output added as an input.

Inputs: ich-cache (prepared RSNA/CQ500 data), ich-runs-final (the trained classifiers: tuned_bilstm_s{0,1,2}/best.pt),
and the code.
Stages (--stage):
  prep    download BHSD label_192.zip, build cache/bhsd + manifest_seg.csv, report RSNA overlap
  frozen  prep + seg_frozen seed 0
  tune    prep + seg_ft, seg_mtl_l1, seg_mtl_l05 seed 0 (two at a time on two GPUs)
  final   prep + the winner (--exp) for seeds 1 and 2
Outputs: /kaggle/working/runs_seg/<exp>_s<seed>/, bhsd_manifest_seg.csv, runs_seg.zip

python scripts/kaggle_seg.py --stage frozen"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

T0 = time.time()
CODE = Path(__file__).resolve().parents[1]
BHSD_URL = "https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/label_192.zip"
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 3600:.2f}h] {msg}", flush=True)


def run(args, gpu=None, tag="main"):
    env = {**os.environ, "PYTHONPATH": str(CODE)}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log(f"[{tag}] $ " + " ".join(map(str, args)))
    p = subprocess.Popen(list(map(str, args)), cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        line = line.rstrip("\r\n")
        if line:
            with LOCK:
                print(f"[{tag}] {line.split(chr(13))[-1]}", flush=True)
    rc = p.wait()
    if rc:
        log(f"[{tag}] !! failed with code {rc}")
    return rc


def download(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 1e9:
        return
    log(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done, last = 0, 0
        while chunk := r.read(1 << 22):
            f.write(chunk); done += len(chunk)
            if done - last > 2e8:
                log(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB"); last = done
    log(f"downloaded {dst.stat().st_size / 1e9:.2f} GB")


def prep(a, cache: Path):
    src = Path(sorted(glob.glob(f"{a.input}/**/manifest.csv", recursive=True))[0]).parent
    cache.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():                                   # writable view of the read-only cache
        dst = cache / p.name
        if not dst.exists():
            shutil.copy(p, dst) if p.suffix == ".csv" else dst.symlink_to(p)
    log(f"cache view {cache} -> {src}")
    if (cache / "manifest_seg.csv").exists():
        return
    old = sorted(glob.glob(f"{a.input}/**/manifest_seg.csv", recursive=True))   # from an earlier version's output
    olddir = sorted(glob.glob(f"{a.input}/**/bhsd_cache/bhsd", recursive=True))
    if old and olddir:
        shutil.copy(old[0], cache / "manifest_seg.csv"); (cache / "bhsd").symlink_to(olddir[0])
        log("reusing BHSD cache from an earlier version"); return
    tmp = Path("/tmp/bhsd"); tmp.mkdir(exist_ok=True)
    z = tmp / "label_192.zip"; download(BHSD_URL, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp / "raw")
    z.unlink()
    rc = run([sys.executable, "scripts/preprocess_bhsd.py", "--bhsd-dir", tmp / "raw", "--out", cache,
              "--rsna-manifest", cache / "manifest.csv"])
    if rc:
        sys.exit("BHSD preprocessing failed")
    shutil.rmtree(tmp / "raw", ignore_errors=True)
    keep = Path(a.work) / "bhsd_cache"; keep.mkdir(exist_ok=True)           # save for later versions (about 0.5 GB)
    if not (keep / "bhsd").exists():
        shutil.copytree(cache / "bhsd", keep / "bhsd")
    shutil.copy(cache / "manifest_seg.csv", keep / "manifest_seg.csv")


def link_classifiers(a, runs: Path):
    hits = sorted(glob.glob(f"{a.input}/**/tuned_bilstm_s0/best.pt", recursive=True))
    if not hits:
        sys.exit("ich-runs-final (tuned_bilstm_s*/best.pt) is not attached")
    root = Path(hits[0]).parent.parent
    runs.mkdir(parents=True, exist_ok=True)
    for d in root.glob("tuned_bilstm_s[0-9]"):
        (runs / d.name).mkdir(exist_ok=True)
        for f in ("best.pt", "config.json", "metrics.json"):
            if (d / f).exists() and not (runs / d.name / f).exists():
                (runs / d.name / f).symlink_to(d / f)
    log(f"classifier runs from {root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "frozen", "tune", "final"], required=True)
    ap.add_argument("--exp", default=None, help="winner for --stage final")
    ap.add_argument("--work", default="/kaggle/working"); ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    work = Path(a.work); cache = Path("/tmp/cache") if a.work == "/kaggle/working" else work.parent / "tmp_cache"
    runs, out = work / "runs", work / "runs_seg"
    import torch
    G = max(torch.cuda.device_count(), 1)
    xs = ["--set", f"workers={2 if G > 1 else 4}", *a.set]
    prep(a, cache)
    if a.stage == "prep":
        return
    link_classifiers(a, runs)
    jobs = {"frozen": [("seg_frozen", 0)],
            "tune": [("seg_ft", 0), ("seg_mtl_l1", 0), ("seg_mtl_l05", 0)],
            "final": [(a.exp, 1), (a.exp, 2)]}[a.stage]
    old = sorted(glob.glob(f"{a.input}/**/runs_seg", recursive=True))
    for o in old:                                            # earlier versions' finished runs
        for d in Path(o).glob("seg_*_s[0-9]"):
            if (d / "TRAIN_DONE").exists() and not (out / d.name).exists():
                shutil.copytree(d, out / d.name)
    todo = [j for j in jobs if not (out / f"{j[0]}_s{j[1]}" / "TRAIN_DONE").exists()]
    log(f"{G} GPU(s); jobs: {todo}")
    q, threads = list(todo), []

    def worker(gpu):
        while True:
            with LOCK:
                if not q:
                    return
                exp, seed = q.pop(0)
            run([sys.executable, "-m", "ich.train_seg", "--cache", cache, "--runs", runs, "--exp", exp,
                 "--seed", seed, "--out", out, *xs], gpu=gpu if G > 1 else None, tag=f"{exp}_s{seed}")

    for g in range(min(G, len(todo)) or 1):
        t = threading.Thread(target=worker, args=(g,)); t.start(); threads.append(t)
    for t in threads:
        t.join()
    import pandas as pd
    rows = []
    for d in sorted(out.glob("seg_*_s[0-9]")):
        if (d / "history.csv").exists():
            h = pd.read_csv(d / "history.csv"); b = h.loc[h.val_dice_any.idxmax()]
            rows.append({"run": d.name, "best_epoch": int(b.epoch), "val_dice_any": b.val_dice_any,
                         "val_dice_subtypes_mean": b.val_dice_subtypes_mean,
                         "rsna_val_auc_any": b.get("rsna_val_auc_any"), "minutes": h.sec.sum() / 60})
    if rows:
        s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False); print(s.to_string(index=False))
    shutil.make_archive(str(work / "runs_seg"), "zip", out)
    log("done")


if __name__ == "__main__":
    main()
