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
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SEG_CLASSES = ["background", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
IMG_SIZE = 224
N_VAL = 20


def print_tree(root: Path, max_dirs: int = 40):
    """Folder tree with file counts, so the archive layout is visible in the log."""
    dirs = {}
    for p in root.rglob("*"):
        if p.is_file():
            d = str(p.parent.relative_to(root)); dirs[d] = dirs.get(d, 0) + 1
    print(f"layout of {root}:")
    for d in sorted(dirs)[:max_dirs]:
        print(f"   {d or '.'}/  {dirs[d]} files")


_LABEL_DIR = re.compile(r"label|mask|ground|seg|gt", re.I)
_IMAGE_DIR = re.compile(r"image|img|ct|volume|data", re.I)


def _is_label_volume(path: Path) -> bool:
    """Fallback when folder names do not tell: a label volume holds only small integers (0..5)."""
    import nibabel as nib
    a = np.asarray(nib.load(str(path)).dataobj)
    return a.min() >= 0 and a.max() <= 10 and np.allclose(a[:: max(1, a.shape[0] // 8)], np.round(a[:: max(1, a.shape[0] // 8)]))


def find_pairs(root: Path, split_json: str | None = None) -> pd.DataFrame:
    """Image/label pairs with the same file name, classified by their OWN folder name (not the full path, which
    may contain e.g. 'label_192'), falling back to the voxel values. The test list comes from BHSD's
    dataset.json ('test' entries) when given, otherwise from nnU-Net folder names (imagesTs/labelsTs)."""
    by_name: dict[str, list[Path]] = {}
    for p in root.rglob("*.nii*"):
        by_name.setdefault(p.name, []).append(p)
    test_names = set()
    if split_json:
        js = json.loads(Path(split_json).read_text())
        test_names = {Path(t if isinstance(t, str) else t.get("image", "")).name for t in js.get("test", [])}
        print(f"{split_json}: {len(test_names)} test, {len(js.get('training', []))} training entries")
    rows, unpaired = [], 0
    for name, files in sorted(by_name.items()):
        if len(files) != 2:
            unpaired += 1; continue
        lab = [f for f in files if _LABEL_DIR.search(f.parent.name) and not _IMAGE_DIR.search(f.parent.name)]
        if len(lab) != 1:
            lab = [f for f in files if _is_label_volume(f)]
        if len(lab) != 1:
            unpaired += 1; continue
        img = next(f for f in files if f != lab[0])
        if test_names:
            sub = "test" if name in test_names else "train"
        else:
            sub = "test" if re.search(r"Ts$|test", img.parent.name, re.I) else "train"
        m = re.match(r"(ID_[0-9a-f]+)_(ID_[0-9a-f]+)", name)
        rows.append({"scan_id": name.split(".nii")[0], "image": str(img), "label": str(lab[0]), "bhsd_split": sub,
                     "patient_id": m.group(1) if m else name, "study_uid": m.group(2) if m else ""})
    if unpaired:
        print(f"{unpaired} file names without exactly one image + one label (skipped)")
    return pd.DataFrame(rows)


def sanity_checks(m: pd.DataFrame, n_pairs: int, need_test: bool = True):
    """Stop early on the failure modes seen so far (swapped image/label, missing test split)."""
    errs = []
    if m.hu_max.max() < 1000:
        errs.append(f"HU max {m.hu_max.max()} < 1000: images look like label maps (image/label swapped?)")
    if m.mask_max.max() > 5:
        errs.append(f"mask values up to {m.mask_max.max()} (> 5): labels look like images")
    if (m.bleed_slices >= m.n_slices).all():
        errs.append("every slice of every volume has bleed: masks are probably not masks")
    if need_test and (m.split == "test").sum() == 0:
        errs.append("no test volumes: pass --split-json dataset.json")
    if len(m) < 0.9 * n_pairs:
        errs.append(f"only {len(m)} of {n_pairs} volumes loaded")
    if errs:
        sys.exit("BHSD SANITY CHECK FAILED:\n  " + "\n  ".join(errs))
    print("sanity checks passed")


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
    if seg.min() < 0 or seg.max() > 5:
        raise ValueError(f"label values {seg.min()}..{seg.max()} outside 0..5 (image/label swapped?)")
    if vol.min() >= 0:            # stored as raw CT numbers with no rescale: shift to HU
        vol = vol - 1024
    vol = np.clip(vol, -1024, 3071)     # padding values (e.g. -3024) would darken edge pixels when resized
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
    ap.add_argument("--split-json", default=None, help="BHSD dataset.json (official train/test lists)")
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "bhsd").mkdir(parents=True, exist_ok=True)
    print_tree(Path(a.bhsd_dir))
    pairs = find_pairs(Path(a.bhsd_dir), a.split_json)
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
                   hu_min=int(vol.min()), hu_max=int(vol.max()), mask_max=int(seg.max()))
        present = [int((seg == c).any()) for c in range(1, 6)]
        rec["any"] = int(any(present))
        rec.update({c: p for c, p in zip(SEG_CLASSES[1:], present)})
        rec.update({f"ml_{c}": float((seg == k).sum() * vml) for k, c in enumerate(SEG_CLASSES[1:], 1)})
        rec["bleed_slices"] = int((seg > 0).any((1, 2)).sum())
        rows.append(rec)
    m = pd.DataFrame(rows)
    if m.empty:
        sys.exit("BHSD SANITY CHECK FAILED: no volume loaded (see the skip messages above)")
    m["split"] = split_val(m).to_numpy()
    if a.rsna_manifest and Path(a.rsna_manifest).exists():
        rs = pd.read_csv(a.rsna_manifest)
        rs = rs[rs.dataset == "rsna"].drop_duplicates("patient_id").set_index("patient_id")["split"]
        m["rsna_split"] = m.patient_id.map(rs).fillna("not_in_subset")
        print("BHSD patients by RSNA split:\n" + m.groupby(["split", "rsna_split"]).size().to_string())
    sanity_checks(m, len(pairs), need_test=not a.limit)
    m.to_csv(out / "manifest_seg.csv", index=False)
    print(m.groupby("split").agg(volumes=("scan_id", "size"), patients=("patient_id", "nunique"),
                                 with_bleed=("any", "sum"), slices=("n_slices", "sum"),
                                 bleed_slices=("bleed_slices", "sum")).to_string())
    print("HU range over all volumes:", int(m.hu_min.min()), int(m.hu_max.max()))
    print("wrote", out / "manifest_seg.csv")


if __name__ == "__main__":
    main()
