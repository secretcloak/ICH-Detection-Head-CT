"""Head-crop test: crop each scan to the head before windowing, then re-run a trained model (no retraining).

Why: CQ500 scans often have a smaller head in a larger field of view than RSNA scans, so after resizing to 224 px
the brain covers fewer pixels. Cropping to the head's bounding box (union over slices, with a margin, made square)
and resizing back to 224 px removes that difference. The cache is already 224 px, so the crop is upsampled from the
cached volume; this is an exploratory test, not a new preprocessing pipeline.

Rule (decided before running): the crop is kept only if RSNA val AUROC(any) does not get worse. CQ500 is reported
but never used to decide.

python -m ich.headcrop --runs runs/tuned_bilstm_s0 runs/dino_bilstm_s0 --cache cache --out headcrop"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch.utils.data import DataLoader

from .augment import fit_slices
from .data import SUBTYPES, window_stack
from .dataset import ScanDataset
from .metrics import auroc, sens_spec, sigmoid, threshold_for_sensitivity

HEAD_HU = -300          # air is about -1000 HU, skin/fat about -100; -300 separates head from air and padding
MARGIN = 0.05           # margin added on every side, as a fraction of the box size


def head_bbox(vol: np.ndarray, hu=HEAD_HU, margin=MARGIN):
    """Square (r0, r1, c0, c1) box around the largest connected body in the max-projection; None if nothing found.
    vol: (S,H,W) HU."""
    proj = (vol > hu).any(0)
    proj = ndimage.binary_opening(proj, iterations=2)
    lab, n = ndimage.label(proj)
    if n == 0:
        return None
    sizes = ndimage.sum(proj, lab, range(1, n + 1))
    comp = lab == (int(np.argmax(sizes)) + 1)          # drops the scanner table and small bits of noise
    rows, cols = np.where(comp)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = int(max(r1 - r0, c1 - c0) * (1 + 2 * margin))
    H, W = proj.shape
    side = min(side, H, W)
    rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
    r0 = int(np.clip(rc - side // 2, 0, H - side)); c0 = int(np.clip(cc - side // 2, 0, W - side))
    return r0, r0 + side, c0, c0 + side


def crop_volume(vol: np.ndarray, box) -> np.ndarray:
    if box is None:
        return vol
    r0, r1, c0, c1 = box
    H, W = vol.shape[1:]
    if (r1 - r0) >= H and (c1 - c0) >= W:
        return vol
    return np.stack([cv2.resize(s[r0:r1, c0:c1], (W, H), interpolation=cv2.INTER_LINEAR) for s in vol.astype(np.float32)])


class HeadCropDataset(ScanDataset):
    """Evaluation-only ScanDataset whose volumes are cropped to the head first. Records the crop size per scan."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        assert not self.train, "HeadCropDataset is for evaluation only"
        self.crop_frac = np.full(len(self.m), np.nan)

    def __getitem__(self, i):
        row = self.m.iloc[i]
        z = np.load(self.root / row["npz"])
        vol = z["vol"].astype(np.float32)
        box = head_bbox(vol)
        self.crop_frac[i] = 1.0 if box is None else (box[1] - box[0]) / vol.shape[1]
        vol, _ = fit_slices(crop_volume(vol, box), None, self.max_slices)
        x = torch.from_numpy(window_stack(vol, self.windows))
        if len(self.windows) == 1:
            x = x.expand(-1, 3, -1, -1)
        S = x.shape[0]; pad = self.max_slices - S
        mask = torch.zeros(self.max_slices, dtype=torch.bool); mask[:S] = True
        x = torch.cat([x, x.new_zeros(pad, *x.shape[1:])]) if pad > 0 else x
        y = torch.tensor(row[SUBTYPES].to_numpy(np.float32))
        return {"x": x, "mask": mask, "slice_y": torch.zeros(self.max_slices, len(SUBTYPES)),
                "has_slice_y": torch.tensor(False), "y": y, "idx": torch.tensor(i), "n_slices": torch.tensor(S)}


def run_one(run: Path, sets: dict, cache: str, device, workers: int):
    from .evaluate import load_run          # imported here so the crop helpers work without the model code
    from .train import predict
    model, cfg = load_run(run, device)
    rows, crops = [], {}
    for crop in (False, True):
        logits = {}
        for k, df in sets.items():
            cls = HeadCropDataset if crop else ScanDataset
            ds = cls(df, cache, train=False, max_slices=cfg["max_slices"], multiwindow=cfg["multiwindow"])
            dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0 if crop else workers)
            logits[k] = predict(model, dl, device, desc=f"{run.name} {k} crop={crop}")[:, 0]
            if crop:
                crops[k] = ds.crop_frac
        yv = sets["rsna_val"]["any"].to_numpy()
        thr = threshold_for_sensitivity(yv, sigmoid(logits["rsna_val"]), 0.90)   # each condition gets its own val threshold
        for k, df in sets.items():
            y = df["any"].to_numpy(); p = sigmoid(logits[k]); se, sp = sens_spec(y, p, thr)
            rows.append({"run": run.name, "exp": cfg["exp"], "crop": crop, "set": k, "n": len(y),
                         "auroc_any": auroc(y, p), "sensitivity": se, "specificity": sp, "threshold": thr})
    del model; torch.cuda.empty_cache()
    stats = {k: {"median_crop_side_frac": float(np.nanmedian(v)), "share_cropped": float(np.mean(v < 0.98))}
             for k, v in crops.items()}
    return rows, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="headcrop"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N scans per set (smoke tests only)")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = pd.read_csv(Path(a.cache) / "manifest.csv")
    sets = {"rsna_val": man[(man.dataset == "rsna") & (man.split == "val")],
            "rsna_test": man[(man.dataset == "rsna") & (man.split == "test")],
            "cq500_thick": man[man.split == "cq500_thick"]}
    if a.limit:
        sets = {k: v.head(a.limit) for k, v in sets.items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, stats = [], {}
    for r in a.runs:
        rr, st = run_one(Path(r), sets, a.cache, device, a.workers); rows += rr; stats[Path(r).name] = st
    res = pd.DataFrame(rows); res.to_csv(out / "headcrop.csv", index=False)
    w = res.pivot_table(index=["run", "set"], columns="crop", values="auroc_any").rename(columns={False: "no_crop", True: "crop"})
    w["diff"] = w["crop"] - w["no_crop"]; w = w.reset_index()
    val = w[w.set == "rsna_val"].set_index("run")["diff"]
    decision = {run: ("keep" if d >= 0 else "drop") for run, d in val.items()}
    (out / "headcrop_summary.json").write_text(json.dumps({"decision_by_rsna_val": decision, "crop_stats": stats},
                                                          indent=2, default=float))
    w.to_csv(out / "headcrop_auroc_diff.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(w.to_string(index=False)); print(json.dumps(decision), json.dumps(stats, default=float))


if __name__ == "__main__":
    main()
