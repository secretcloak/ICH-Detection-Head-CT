"""Kaggle driver for the bleed segmentation extension. Meant for "Save Version -> Save & Run All" with internet on
(BHSD is downloaded from the Hugging Face Hub) and GPU T4 x2. Finished runs are skipped, so it can be re-run with an
earlier version's output added as an input.

Inputs: ich-cache (prepared RSNA/CQ500 data), ich-runs-final (the trained classifiers: tuned_bilstm_s{0,1,2}/best.pt),
and the code.
Stages (--stage):
  prep    download BHSD label_192.zip + dataset.json (official test list), build cache/bhsd + manifest_seg.csv
          (with sanity checks), report RSNA overlap; download Seg-CQ500 (Zenodo 8063221) and list it.
          Needs no GPU: run it in a CPU session, then attach its output to the GPU runs, which reuse
          bhsd_cache/ and segcq500/ from the input.
  day1    prep + U-Net seg_frozen and seg_ft, seed 0 (one per GPU)
  day2    prep + Mask R-CNN seed 0 on one GPU, the U-Net winner (--exp) seeds 1 and 2 on the other
Outputs: /kaggle/working/runs_seg/<exp>_s<seed>/, bhsd_manifest_seg.csv, runs_seg.zip

python scripts/kaggle_seg.py --stage day1"""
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
SEGCQ500_API = "https://zenodo.org/api/records/8063221"
BHSD_JSON_URL = "https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/dataset.json"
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
    if dst.exists() and dst.stat().st_size > 1e6:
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
        import pandas as pd
        om = pd.read_csv(old[0])
        if "mask_max" in om and om.hu_max.max() >= 1000 and (om.split == "test").any():   # passed the sanity checks
            shutil.copy(old[0], cache / "manifest_seg.csv"); (cache / "bhsd").symlink_to(olddir[0])
            log("reusing BHSD cache from an earlier version"); return
        log("ignoring an earlier BHSD cache that predates the sanity checks; rebuilding")
    tmp = Path("/tmp/bhsd"); tmp.mkdir(exist_ok=True)
    js = tmp / "dataset.json"
    if not js.exists():
        urllib.request.urlretrieve(BHSD_JSON_URL, js)              # official 96/96 train/test lists
    z = tmp / "label_192.zip"; download(BHSD_URL, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp / "raw")
    z.unlink()
    rc = run([sys.executable, "scripts/preprocess_bhsd.py", "--bhsd-dir", tmp / "raw", "--out", cache,
              "--rsna-manifest", cache / "manifest.csv", "--split-json", js])
    if rc:
        sys.exit("BHSD preprocessing failed")
    shutil.rmtree(tmp / "raw", ignore_errors=True)
    keep = Path(a.work) / "bhsd_cache"; keep.mkdir(parents=True, exist_ok=True)           # save for later versions (about 0.5 GB)
    if not (keep / "bhsd").exists():
        shutil.copytree(cache / "bhsd", keep / "bhsd")
    shutil.copy(cache / "manifest_seg.csv", keep / "manifest_seg.csv")
    shutil.copy(js, keep / "dataset.json")


def fetch_segcq500(work: Path, inp: str = "/kaggle/input"):
    """Download every file of the Seg-CQ500 Zenodo record into work/segcq500 and print the tree, so the file
    format and the CQ500 ids can be checked before it is used as an external test."""
    import json as _json
    dst = work / "segcq500"
    if (dst / "DONE").exists():
        return dst
    old = sorted(glob.glob(f"{inp}/**/segcq500/DONE", recursive=True))      # from an earlier version's output
    if old:
        log(f"reusing Seg-CQ500 from {Path(old[0]).parent}")
        return Path(old[0]).parent
    dst.mkdir(parents=True, exist_ok=True)
    try:
        rec = _json.load(urllib.request.urlopen(SEGCQ500_API))
        for f in rec.get("files", []):
            name = f["key"]; url = f["links"]["self"]
            log(f"Seg-CQ500: {name} ({f.get('size', 0) / 1e6:.0f} MB)")
            download(url, dst / name)
            if name.endswith(".zip"):
                with zipfile.ZipFile(dst / name) as z:
                    z.extractall(dst / name[:-4])
                (dst / name).unlink()
        (dst / "DONE").write_text("ok")
    except Exception as e:                                    # external test is optional; never stop the run
        log(f"Seg-CQ500 download failed: {e}")
        return None
    files = sorted(p for p in dst.rglob("*") if p.is_file())
    log(f"Seg-CQ500: {len(files)} files; first 30:")
    for p in files[:30]:
        print("   ", p.relative_to(dst), f"{p.stat().st_size / 1e3:.0f} kB", flush=True)
    return dst


def prep_segcq500(a, work: Path, cache: Path, sq):
    """Seg-CQ500 -> cache/segcq500 + manifest_segcq500.csv (reused from an attached earlier output if present)."""
    if (cache / "manifest_segcq500.csv").exists():
        return
    old = sorted(glob.glob(f"{a.input}/**/segcq500_cache/manifest_segcq500.csv", recursive=True))
    if old:
        shutil.copy(old[0], cache / "manifest_segcq500.csv")
        (cache / "segcq500").symlink_to(Path(old[0]).parent / "segcq500"); log("reusing Seg-CQ500 cache"); return
    if sq is None:
        log("no Seg-CQ500: external mask test skipped"); return
    if run([sys.executable, "scripts/preprocess_segcq500.py", "--root", sq, "--out", cache,
            "--cq500-manifest", cache / "manifest.csv"]):
        log("Seg-CQ500 preprocessing failed: external mask test skipped"); return
    keep = work / "segcq500_cache"; keep.mkdir(parents=True, exist_ok=True)
    if not (keep / "segcq500").exists():
        shutil.copytree(cache / "segcq500", keep / "segcq500")
    shutil.copy(cache / "manifest_segcq500.csv", keep / "manifest_segcq500.csv")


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
    ap.add_argument("--stage", choices=["prep", "day1", "day2"], required=True)
    ap.add_argument("--exp", default="seg_ft", help="U-Net winner for --stage day2 (seg_frozen or seg_ft)")
    ap.add_argument("--work", default="/kaggle/working"); ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    work = Path(a.work); cache = Path("/tmp/cache") if a.work == "/kaggle/working" else work.parent / "tmp_cache"
    runs, out = work / "runs", work / "runs_seg"
    import torch
    G = max(torch.cuda.device_count(), 1)
    xs = ["--set", f"workers={2 if G > 1 else 4}", *a.set]
    prep(a, cache)
    sq = fetch_segcq500(work, a.input)
    prep_segcq500(a, work, cache, sq)
    if a.stage == "prep":
        return
    link_classifiers(a, runs)
    jobs = {"day1": [("seg_frozen", 0), ("seg_ft", 0)],
            "day2": [("maskrcnn", 0), (a.exp, 1), (a.exp, 2)]}[a.stage]
    old = sorted(glob.glob(f"{a.input}/**/runs_seg", recursive=True))
    for o in old:                                            # earlier versions' finished runs
        for d in list(Path(o).glob("seg_*_s[0-9]")) + list(Path(o).glob("maskrcnn_s[0-9]")):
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
            if exp == "maskrcnn":
                cmd = [sys.executable, "-m", "ich.maskrcnn", "--cache", cache, "--seed", seed, "--out", out,
                       "--workers", 2 if G > 1 else 4]
            else:
                cmd = [sys.executable, "-m", "ich.train_seg", "--cache", cache, "--runs", runs, "--exp", exp,
                       "--seed", seed, "--out", out, *xs]
            run(cmd, gpu=gpu if G > 1 else None, tag=f"{exp}_s{seed}")

    for g in range(min(G, len(todo)) or 1):
        t = threading.Thread(target=worker, args=(g,)); t.start(); threads.append(t)
    for t in threads:
        t.join()
    import pandas as pd
    rows = []
    for d in sorted(out.glob("seg_*_s[0-9]")):
        if (d / "history.csv").exists():
            h = pd.read_csv(d / "history.csv")
            if "val_dice_any" not in h:
                continue
            b = h.loc[h.val_dice_any.idxmax()]
            rows.append({"run": d.name, "best_epoch": int(b.epoch), "val_dice_any": b.val_dice_any,
                         "val_dice_subtypes_mean": b.val_dice_subtypes_mean,
                         "rsna_val_auc_any": b.get("rsna_val_auc_any"), "minutes": h.sec.sum() / 60})
    for d in sorted(out.glob("maskrcnn_s[0-9]")):
        if (d / "history.csv").exists():
            h = pd.read_csv(d / "history.csv"); b = h.loc[h.val_f1.idxmax()]
            rows.append({"run": d.name, "best_epoch": int(b.epoch), "val_f1_iou01": b.val_f1,
                         "val_ap": b.val_ap, "minutes": h.sec.sum() / 60})
    if rows:
        s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False); print(s.to_string(index=False))
    shutil.make_archive(str(work / "runs_seg"), "zip", out)
    log("done")


if __name__ == "__main__":
    main()
