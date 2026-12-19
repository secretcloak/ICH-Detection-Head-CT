"""BHSD (Brain Hemorrhage Segmentation Dataset) -> segmentation cache.

Each labelled NIfTI volume becomes cache/bhsd/<scan_id>.npz with
  vol   (S,224,224) int16 HU, slices ordered inferior -> superior, rows/cols in the same display orientation as our
        DICOM cache (row = anterior->posterior, col = patient right->left)
  mask  (S,224,224) uint8, 0 = background, 1..5 = epidural, intraparenchymal, intraventricular, subarachnoid, subdural
  spacing (mm between slices), voxel_ml (volume of one voxel at the 224 grid, in mL)
and cache/manifest_seg.csv gets one row per volume with the split, slice-level subtype flags and bleed volumes.

python scripts/preprocess_bhsd.py --bhsd-dir label_192 --out cache [--rsna-manifest cache/manifest.csv]

Split: BHSD's own train/test lists are kept (imagesTr vs imagesTs; dataset.json if present). 20 training volumes,
grouped by patient, become validation. If our RSNA manifest is given, BHSD patients that are also in the RSNA
validation/test splits are flagged (rsna_split column) so that leakage can be reported and removed."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SEG_CLASSES = ["background", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
IMG_SIZE = 224
N_VAL = 20


def find_pairs(root: Path) -> pd.DataFrame:
    """Every image volume that has a label volume with the same file name. Works for the nnU-Net layout
    (imagesTr/labelsTr/imagesTs/labelsTs) and for flat folders (images/ + labels/ or ground truths/)."""
    rows = []
    labels = {p.name: p for p in root.rglob("*.nii*") if re.search(r"label|mask|ground", str(p.parent), re.I)}
    for img in sorted(root.rglob("*.nii*")):
        if img.name not in labels or labels[img.name] == img:
            continue
        sub = "test" if re.search(r"Ts$|test", img.parent.name, re.I) else "train"
        m = re.match(r"(ID_[0-9a-f]+)_(ID_[0-9a-f]+)", img.name)
        rows.append({"scan_id": img.name.split(".nii")[0], "image": str(img), "label": str(labels[img.name]),
                     "bhsd_split": sub, "patient_id": m.group(1) if m else img.name,
                     "study_uid": m.group(2) if m else ""})
    return pd.DataFrame(rows)


def to_display(arr: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Reorient a NIfTI array to (z inferior->superior, row anterior->posterior, col right->left), i.e. how a
    radiologist views an axial DICOM slice, so masks line up with our DICOM-based cache and the BHX boxes."""
    import nibabel as nib
    cur = nib.orientations.io_orientation(affine)
    want = nib.orientations.axcodes2ornt(("L", "P", "S"))
    a = nib.orientations.apply_orientation(arr, nib.orientations.ornt_transform(cur, want))
    return np.ascontiguousarray(a.transpose(2, 1, 0))          # (L,P,S) -> (S,P,L) = (z,row,col)


def load_pair(img_path: str, lab_path: str, size: int = IMG_SIZE):
    import nibabel as nib
    im, lb = nib.load(img_path), nib.load(lab_path)
    vol = to_display(np.asarray(im.dataobj, dtype=np.float32), im.affine)
    seg = to_display(np.asarray(lb.dataobj).round().astype(np.int16), lb.affine)
    if vol.shape != seg.shape:
        raise ValueError(f"image {vol.shape} and label {seg.shape} differ")
    if vol.min() >= 0:            # stored as raw CT numbers with no rescale: shift to HU
        vol = vol - 1024
    zooms = np.asarray(im.header.get_zooms()[:3], dtype=float)
    ornt = nib.orientations.io_orientation(im.affine)
    z_axis = int(np.argmax(ornt[:, 0] == 2))                        # original axis that became S
    spacing = float(zooms[z_axis])
    inplane = [zooms[i] for i in range(3) if i != z_axis]
    H, W = vol.shape[1:]
    v_out = np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA) for s in vol])
    m_out = np.stack([cv2.resize(s.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) for s in seg])
    voxel_ml = float(spacing * inplane[0] * (W / size) * inplane[1] * (H / size) / 1000.0)
    return np.clip(v_out, -1024, 3071).astype(np.int16), m_out.astype(np.uint8), spacing, voxel_ml


def split_val(df: pd.DataFrame, n_val: int = N_VAL, seed: int = 0) -> pd.Series:
    """BHSD train -> train/val by patient (fixed seed); BHSD test stays test."""
    split = df["bhsd_split"].map({"train": "train", "test": "test"})
    pats = df.loc[df.bhsd_split == "train", "patient_id"].drop_duplicates().sample(frac=1, random_state=seed)
    n_val = min(n_val, len(pats) // 4)                # tiny test folders: keep most volumes for training
    val_p, n = [], 0
    for p in pats:
        if n >= n_val:
            break
        val_p.append(p); n += int((df.patient_id == p).sum())
    split[(df.bhsd_split == "train") & df.patient_id.isin(val_p)] = "val"
    return split


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bhsd-dir", required=True); ap.add_argument("--out", default="cache")
    ap.add_argument("--rsna-manifest", default=None); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "bhsd").mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(Path(a.bhsd_dir))
    if pairs.empty:
        sys.exit(f"no image/label pairs found under {a.bhsd_dir}")
    if a.limit:
        pairs = pairs.head(a.limit)
    print(f"{len(pairs)} labelled volumes ({(pairs.bhsd_split == 'train').sum()} train, "
          f"{(pairs.bhsd_split == 'test').sum()} test)", flush=True)
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    rows = []
    for _, r in tqdm(pairs.iterrows(), total=len(pairs), desc="BHSD", mininterval=20, file=sys.stdout):
        try:
            vol, seg, spacing, vml = load_pair(r.image, r.label)
        except Exception as e:                                       # keep going; report at the end
            print(f"skip {r.scan_id}: {e}", flush=True); continue
        npz = out / "bhsd" / f"{r.scan_id}.npz"
        np.savez_compressed(npz, vol=vol, mask=seg, spacing=spacing, voxel_ml=vml)
        rec = {k: r[k] for k in ("scan_id", "patient_id", "study_uid", "bhsd_split")}
        rec.update(npz=str(npz.relative_to(out)), n_slices=len(vol), spacing=spacing, voxel_ml=vml,
                   hu_min=int(vol.min()), hu_max=int(vol.max()))
        present = [int((seg == c).any()) for c in range(1, 6)]
        rec["any"] = int(any(present))
        rec.update({c: p for c, p in zip(SEG_CLASSES[1:], present)})
        rec.update({f"ml_{c}": float((seg == k).sum() * vml) for k, c in enumerate(SEG_CLASSES[1:], 1)})
        rec["bleed_slices"] = int((seg > 0).any((1, 2)).sum())
        rows.append(rec)
    m = pd.DataFrame(rows)
    m["split"] = split_val(m).to_numpy()
    if a.rsna_manifest and Path(a.rsna_manifest).exists():
        rs = pd.read_csv(a.rsna_manifest)
        rs = rs[rs.dataset == "rsna"].drop_duplicates("patient_id").set_index("patient_id")["split"]
        m["rsna_split"] = m.patient_id.map(rs).fillna("not_in_subset")
        print("BHSD patients by RSNA split:\n" + m.groupby(["split", "rsna_split"]).size().to_string())
    m.to_csv(out / "manifest_seg.csv", index=False)
    print(m.groupby("split").agg(volumes=("scan_id", "size"), patients=("patient_id", "nunique"),
                                 with_bleed=("any", "sum"), slices=("n_slices", "sum"),
                                 bleed_slices=("bleed_slices", "sum")).to_string())
    print("HU range over all volumes:", int(m.hu_min.min()), int(m.hu_max.max()))
    print("wrote", out / "manifest_seg.csv")


if __name__ == "__main__":
    main()
