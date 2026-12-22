"""Seg-CQ500 (Zenodo 8063221, CC BY 4.0): radiologist bleed masks for CQ500 scans -> external segmentation test.

Each data/volumes/<CQ500-CT-id>/ holds CT.nii and ICH_mask.nii.gz. The volume is put in the same display
orientation as our cache (preprocess_bhsd.to_display), resized to 224 px and, because many series are thin
(~0.6 mm) while the models were trained on ~5 mm slices, averaged along z into slabs of about `target_mm`
(image: mean, mask: max), as fit_slices does for thin CQ500 series in classification.
The masks mark bleed without subtype (any non-zero value = bleed), so this set is scored subtype-agnostic.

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
    zooms = np.asarray(im.header.get_zooms()[:3], dtype=float)
    ornt = nib.orientations.io_orientation(im.affine)
    z_axis = int(np.argmax(ornt[:, 0] == 2))
    spacing = float(zooms[z_axis]); inplane = [zooms[i] for i in range(3) if i != z_axis]
    H, W = vol.shape[1:]
    vol, mask, spacing = slab_average(vol, mask, spacing, target_mm)
    v = np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA) for s in vol])
    m = np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_NEAREST) for s in mask])
    voxel_ml = float(spacing * inplane[0] * (W / size) * inplane[1] * (H / size) / 1000.0)
    return np.clip(v, -1024, 3071).astype(np.int16), m.astype(np.uint8), spacing, voxel_ml, values


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="cache")
    ap.add_argument("--target-mm", type=float, default=5.0); ap.add_argument("--cq500-manifest", default=None)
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
            vol, mask, spacing, vml, values = load_case(ct, mp, a.target_mm)
        except Exception as e:
            print(f"skip {d.name}: {e}"); continue
        cid = int(m.group(1)); npz = out / "segcq500" / f"CQ500-CT-{cid}.npz"
        np.savez_compressed(npz, vol=vol, mask=mask, spacing=spacing, voxel_ml=vml)
        rows.append({"scan_id": f"CQ500-CT-{cid}", "cq_id": cid, "patient_id": f"CQ500-{cid}",
                     "npz": str(npz.relative_to(out)), "n_slices": len(vol), "spacing": spacing, "voxel_ml": vml,
                     "hu_min": int(vol.min()), "hu_max": int(vol.max()), "mask_values": str(values),
                     "ml_bleed": float(mask.sum() * vml), "bleed_slices": int(mask.any((1, 2)).sum()),
                     "split": "segcq500", "any": int(mask.any())})
    man = pd.DataFrame(rows)
    if man.empty:
        sys.exit("no Seg-CQ500 case loaded")
    if a.cq500_manifest and Path(a.cq500_manifest).exists():
        cq = pd.read_csv(a.cq500_manifest)
        cq = cq[cq.dataset == "cq500"]
        ids = set(cq["patient_id"].str.extract(r"(\d+)$")[0].dropna().astype(int))
        man["in_our_cq500"] = man.cq_id.isin(ids)
        print(f"{man.in_our_cq500.sum()} of {len(man)} Seg-CQ500 cases are CQ500 patients in our cache")
    man.to_csv(out / "manifest_segcq500.csv", index=False)
    nz = sorted({k for v in man.mask_values for k in ast.literal_eval(v) if k})
    print(f"mask values found (non-zero): {nz}  -> {'subtype labels?' if len(nz) > 1 else 'binary bleed masks'}")
    print(man[["n_slices", "spacing", "ml_bleed", "bleed_slices"]].describe().round(2).to_string())
    print("HU range:", int(man.hu_min.min()), int(man.hu_max.max()), "| wrote", out / "manifest_segcq500.csv")


if __name__ == "__main__":
    main()
