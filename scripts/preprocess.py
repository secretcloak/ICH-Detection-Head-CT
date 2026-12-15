"""Turn raw DICOM folders into a compact cache of per-scan volumes plus a manifest CSV.

RSNA:  python scripts/preprocess.py rsna  --dicom-dir .../stage_2_train --labels .../stage_2_train.csv --out cache --n-scans 3000
CQ500: python scripts/preprocess.py cq500 --dicom-dir .../cq500 --reads .../reads.csv --out cache [--bhx .../bhx.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ich.data import (SUBTYPES, choose_cq500_series, cq500_id_from_path, list_dicoms, load_bhx_boxes,
                      load_cq500_labels, load_rsna_labels, load_series, scan_headers)


def patient_split(scans: pd.DataFrame, seed: int = 0) -> pd.Series:
    """70/15/15 split with no patient in two splits, stratified on the scan-level 'any' label."""
    split = pd.Series("train", index=scans.index)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    folds = np.zeros(len(scans), int)
    for k, (_, idx) in enumerate(sgkf.split(scans, scans["any"], groups=scans["patient_id"])):
        folds[idx] = k
    split[folds < 3] = "val"
    split[(folds >= 3) & (folds < 6)] = "test"
    return split


def save_scan(out_dir: Path, scan_id: str, ser: pd.DataFrame, slice_labels: bool) -> dict:
    ser = ser.sort_values(["z", "instance"]).reset_index(drop=True)
    vol, spacing, orig = load_series(ser)
    lab = ser[SUBTYPES].to_numpy(np.uint8) if slice_labels else np.zeros((0, len(SUBTYPES)), np.uint8)
    p = out_dir / f"{scan_id}.npz"
    np.savez_compressed(p, vol=vol, spacing=spacing, orig_size=orig, slice_labels=lab, sop_uids=ser["sop_uid"].to_numpy(str))
    return {"scan_id": scan_id, "npz": str(p.relative_to(out_dir.parent)), "n_slices": len(vol), "spacing": spacing,
            "manufacturer": ser["manufacturer"].iloc[0], "model": ser["model"].iloc[0],
            "patient_id": ser["patient_id"].iloc[0]}


def run_rsna(a):
    out = Path(a.out); vol_dir = out / "volumes"; vol_dir.mkdir(parents=True, exist_ok=True)
    hdr_cache = out / "rsna_headers.csv"
    if hdr_cache.exists():
        hdr = pd.read_csv(hdr_cache)
    else:
        files = list_dicoms(a.dicom_dir)
        print(f"reading {len(files)} DICOM headers (cached afterwards)...")
        hdr = scan_headers(files, a.workers)
        hdr.to_csv(hdr_cache, index=False)
    labels = load_rsna_labels(a.labels)
    hdr = hdr.merge(labels, on="sop_uid", how="inner")
    scans = (hdr.groupby("series_uid")
                .agg(patient_id=("patient_id", "first"), n=("path", "size"), **{s: (s, "max") for s in SUBTYPES})
                .reset_index())
    scans = scans[scans["n"] >= 10]
    # Subset: keep the RSNA positive rate roughly but cap total size for free-GPU budgets.
    rng = np.random.default_rng(a.seed)
    pos, neg = scans[scans["any"] == 1], scans[scans["any"] == 0]
    n_pos = min(len(pos), int(a.n_scans * a.pos_frac))
    n_neg = min(len(neg), a.n_scans - n_pos)
    scans = pd.concat([pos.sample(n_pos, random_state=a.seed), neg.sample(n_neg, random_state=a.seed)])
    scans["split"] = patient_split(scans.reset_index(drop=True), a.seed).to_numpy()
    groups = dict(tuple(hdr[hdr["series_uid"].isin(scans["series_uid"])].groupby("series_uid")))
    rows = []
    for _, s in tqdm(scans.iterrows(), total=len(scans), desc="RSNA scans"):
        ser = groups[s["series_uid"]]
        r = save_scan(vol_dir, f"rsna_{s['series_uid']}", ser, slice_labels=True)
        r.update({"dataset": "rsna", "split": s["split"], **{k: int(s[k]) for k in SUBTYPES}})
        rows.append(r)
    _write_manifest(out, pd.DataFrame(rows), "rsna")


def run_cq500(a):
    out = Path(a.out); vol_dir = out / "volumes"; vol_dir.mkdir(parents=True, exist_ok=True)
    hdr_cache = out / "cq500_headers.csv"
    if hdr_cache.exists():
        hdr = pd.read_csv(hdr_cache)
    else:
        files = list_dicoms(a.dicom_dir)
        print(f"reading {len(files)} DICOM headers...")
        hdr = scan_headers(files, a.workers)
        hdr["cq_id"] = hdr["path"].map(cq500_id_from_path)
        hdr = hdr.dropna(subset=["cq_id"]).astype({"cq_id": int})
        hdr.to_csv(hdr_cache, index=False)
    labels = load_cq500_labels(a.reads)
    rows = []
    for prefer in a.variants:
        chosen = choose_cq500_series(hdr, prefer)
        for cq_id, ser in tqdm(chosen.groupby("cq_id"), desc=f"CQ500 {prefer}"):
            lab = labels[labels["cq_id"] == cq_id]
            if lab.empty:
                continue
            r = save_scan(vol_dir, f"cq500_{prefer}_{cq_id}", ser, slice_labels=False)
            lab = lab.iloc[0]
            r.update({"dataset": "cq500", "split": f"cq500_{prefer}", "patient_id": f"CQ500-{cq_id}",
                      "any_votes": int(lab["any_votes"]), **{k: int(lab[k]) for k in SUBTYPES}})
            for extra in ("fracture", "calvarialfracture", "masseffect", "midlineshift"):
                if extra in lab.index:
                    r[extra] = int(lab[extra])
            rows.append(r)
    m = pd.DataFrame(rows)
    # Optional: your own artefact / mimic labels, one row per CQ500 id (columns: cq_id, artefact, mimic, notes).
    if a.artefacts and Path(a.artefacts).exists():
        art = pd.read_csv(a.artefacts)
        m["cq_id"] = m["scan_id"].str.extract(r"_(\d+)$")[0].astype(int)
        m = m.merge(art, on="cq_id", how="left")
    _write_manifest(out, m, "cq500")
    if a.bhx:
        load_bhx_boxes(a.bhx).to_csv(out / "cq500_boxes.csv", index=False)


def _write_manifest(out: Path, new: pd.DataFrame, dataset: str):
    mp = out / "manifest.csv"
    if mp.exists():
        old = pd.read_csv(mp)
        new = pd.concat([old[old["dataset"] != dataset], new], ignore_index=True)
    new.to_csv(mp, index=False)
    print(new.groupby(["dataset", "split"])["any"].agg(["size", "mean"]).rename(columns={"size": "scans", "mean": "pos_rate"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rsna")
    r.add_argument("--dicom-dir", required=True); r.add_argument("--labels", required=True)
    r.add_argument("--n-scans", type=int, default=3000); r.add_argument("--pos-frac", type=float, default=0.4)
    c = sub.add_parser("cq500")
    c.add_argument("--dicom-dir", required=True); c.add_argument("--reads", required=True)
    c.add_argument("--bhx", default=None, help="BHX bounding-box CSV (PhysioNet)")
    c.add_argument("--artefacts", default=None, help="your own artefact/mimic labels CSV")
    c.add_argument("--variants", nargs="+", default=["thick", "thin"], choices=["thick", "thin"])
    for p in (r, c):
        p.add_argument("--out", default="cache"); p.add_argument("--workers", type=int, default=4)
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run_rsna(a) if a.cmd == "rsna" else run_cq500(a)
