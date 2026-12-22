"""Seg-CQ500 (Spahr et al. 2023, Front. Neuroimaging 2:1157565; Zenodo 8063221): radiologist bleed masks for CQ500 scans -> external segmentation test.

Each data/volumes/<CQ500-CT-id>/ holds CT.nii and ICH_mask.nii.gz. The volume is put in the same display
orientation as our cache (preprocess_bhsd.to_display), resized to 224 px and, because many series are thin
(~0.6 mm) while the models were trained on ~5 mm slices, averaged along z into slabs of about `target_mm`
(image: mean, mask: max), as fit_slices does for thin CQ500 series in classification.
The masks mark bleed without subtype (value 1, or 2 in a few volumes; any non-zero value = bleed), so this set
is scored subtype-agnostic. Masks above --max-ml are flagged as implausible and left out of the main score.

python scripts/preprocess_segcq500.py --root segcq500 --out cache [--cq500-manifest cache/manifest.csv]"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_bhsd import IMG_SIZE, to_display  # noqa: E402


def slab_average(vol, mask, spacing, target_mm):
    k = max(1, int(round(target_mm / max(spacing, 1e-3))))
    if k == 1:
        return vol, mask, spacing
    n = len(vol) // k
    v = vol[: n * k].reshape(n, k, *vol.shape[1:]).mean(1)
    m = mask[: n * k].reshape(n, k, *mask.shape[1:]).max(1)
    return v, m, spacing * k


def load_case(ct_path: Path, mask_path: Path, target_mm: float = 5.0, size: int = IMG_SIZE):
    import nibabel as nib
    im, lb = nib.load(str(ct_path)), nib.load(str(mask_path))
    vol = to_display(np.asarray(im.dataobj, dtype=np.float32), im.affine)
    raw = to_display(np.asarray(lb.dataobj), lb.affine)
    if vol.shape != raw.shape:
        raise ValueError(f"CT {vol.shape} and mask {raw.shape} differ")
    values = {int(v): int(c) for v, c in zip(*np.unique(raw.round().astype(np.int64), return_counts=True))}
    mask = (raw > 0.5).astype(np.uint8)
    if vol.min() >= 0:
        vol = vol - 1024
    vol = np.clip(vol, -1024, 3071)        # -3024 padding outside the scan circle would darken edges when averaged
    aff_diff = float(np.abs(im.affine - lb.affine).max())
    if nib.aff2axcodes(im.affine) != nib.aff2axcodes(lb.affine):
        raise ValueError(f"CT {nib.aff2axcodes(im.affine)} and mask {nib.aff2axcodes(lb.affine)} orientations differ")
    zooms = np.asarray(im.header.get_zooms()[:3], dtype=float)
    ornt = nib.orientations.io_orientation(im.affine)
    z_axis = int(np.argmax(ornt[:, 0] == 2))
    spacing = float(zooms[z_axis]); inplane = [zooms[i] for i in range(3) if i != z_axis]
    H, W = vol.shape[1:]
    vol, mask, spacing = slab_average(vol, mask, spacing, target_mm)
    v = np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA) for s in vol])
    m = np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_NEAREST) for s in mask])
    voxel_ml = float(spacing * inplane[0] * (W / size) * inplane[1] * (H / size) / 1000.0)
    return np.clip(v, -1024, 3071).astype(np.int16), m.astype(np.uint8), spacing, voxel_ml, values, aff_diff


def save_preview(vol, mask, path: Path, n: int = 6):
    """Brain-window slices with the most mask, mask outline in red, for a visual check of flagged cases."""
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = np.argsort(mask.sum((1, 2)))[::-1][:n]; tiles = []
    for k in sorted(idx):
        g = ((np.clip(vol[k], 0, 80) / 80) * 255).astype(np.uint8)
        rgb = np.stack([g] * 3, -1)
        edge = mask[k].astype(np.uint8) - cv2.erode(mask[k].astype(np.uint8), np.ones((3, 3), np.uint8))
        rgb[edge > 0] = (255, 0, 0)
        tiles.append(rgb)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="cache")
    ap.add_argument("--target-mm", type=float, default=5.0); ap.add_argument("--cq500-manifest", default=None)
    ap.add_argument("--max-ml", type=float, default=250.0,
                    help="masks larger than this are flagged as implausible, left out of the main score, and previewed")
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "segcq500").mkdir(parents=True, exist_ok=True)
    cases = sorted(p for p in Path(a.root).rglob("ICH_mask.nii*"))
    print(f"{len(cases)} Seg-CQ500 masks under {a.root}")
    rows = []
    for mp in cases:
        d = mp.parent
        ct = next((p for p in d.glob("CT.nii*")), None)
        m = re.search(r"CQ500-?CT-?(\d+)", str(d), re.I)
        if ct is None or m is None:
            print(f"skip {d}: no CT or no CQ500 id"); continue
        try:
            vol, mask, spacing, vml, values, aff_diff = load_case(ct, mp, a.target_mm)
        except Exception as e:
            print(f"skip {d.name}: {e}"); continue
        cid = int(m.group(1)); npz = out / "segcq500" / f"CQ500-CT-{cid}.npz"
        np.savez_compressed(npz, vol=vol, mask=mask, spacing=spacing, voxel_ml=vml)
        rows.append({"scan_id": f"CQ500-CT-{cid}", "cq_id": cid, "patient_id": f"CQ500-{cid}",
                     "npz": str(npz.relative_to(out)), "n_slices": len(vol), "spacing": spacing, "voxel_ml": vml,
                     "hu_min": int(vol.min()), "hu_max": int(vol.max()), "mask_values": str(values),
                     "ml_bleed": float(mask.sum() * vml), "bleed_slices": int(mask.any((1, 2)).sum()),
                     "split": "segcq500", "any": int(mask.any()), "affine_max_diff": aff_diff})
        if rows[-1]["ml_bleed"] > a.max_ml:
            save_preview(vol, mask, out / "segcq500_flagged" / f"CQ500-CT-{cid}.png")
    man = pd.DataFrame(rows)
    if man.empty:
        sys.exit("no Seg-CQ500 case loaded")
    if a.cq500_manifest and Path(a.cq500_manifest).exists():
        cq = pd.read_csv(a.cq500_manifest)
        cq = cq[cq.dataset == "cq500"]
        ids = set(cq["patient_id"].str.extract(r"(\d+)$")[0].dropna().astype(int))
        man["in_our_cq500"] = man.cq_id.isin(ids)
        print(f"{man.in_our_cq500.sum()} of {len(man)} Seg-CQ500 cases are CQ500 patients in our cache")
    man["implausible"] = man.ml_bleed > a.max_ml
    if man.implausible.any():
        print("FLAGGED (mask > %.0f mL, excluded from the main score; previews in segcq500_flagged/):" % a.max_ml,
              man.loc[man.implausible, ["scan_id", "ml_bleed", "bleed_slices", "n_slices"]].to_string(index=False))
    odd = man[man.affine_max_diff > 0.01]
    if len(odd):
        print("CT and mask affines differ by > 0.01 (same axis codes and shape, so voxels still line up):",
              ", ".join(f"{r.scan_id} ({r.affine_max_diff:.3g})" for r in odd.itertuples()))
    man.to_csv(out / "manifest_segcq500.csv", index=False)
    nz = sorted({k for v in man.mask_values for k in ast.literal_eval(v) if k})
    print(f"mask values found (non-zero): {nz}  -> {'subtype labels?' if len(nz) > 1 else 'binary bleed masks'}")
    print(man[["n_slices", "spacing", "ml_bleed", "bleed_slices"]].describe().round(2).to_string())
    print("HU range:", int(man.hu_min.min()), int(man.hu_max.max()), "| wrote", out / "manifest_segcq500.csv")


if __name__ == "__main__":
    main()
