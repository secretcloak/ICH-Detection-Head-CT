"""Generate tiny fake RSNA-style and CQ500-style DICOM datasets to test the pipeline end to end.
These are NOT real data and their results mean nothing: they only prove the code runs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SUB = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
N = 128  # in-plane size, small for speed


def phantom(rng, n_slices, bleed: bool):
    yy, xx = np.mgrid[:N, :N]
    vol = np.full((n_slices, N, N), -1000, np.float32); lab = np.zeros(n_slices, int); box = {}
    for s in range(n_slices):
        r = 50 * np.sqrt(max(1 - ((s - n_slices / 2) / (n_slices / 1.6)) ** 2, 0.05))
        d = np.sqrt((yy - N / 2) ** 2 + (xx - N / 2) ** 2)
        vol[s][d < r] = 1000; vol[s][d < r - 5] = 35 + rng.normal(0, 4, (d < r - 5).sum())
    if bleed:
        c = rng.integers(n_slices // 3, 2 * n_slices // 3); cy, cx = rng.integers(40, 88, 2); rad = rng.integers(6, 12)
        for s in range(max(0, c - 2), min(n_slices, c + 3)):
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < rad ** 2
            vol[s][m] = 70; lab[s] = 1; box[s] = (cx - rad, cy - rad, 2 * rad, 2 * rad)
    return vol, lab, box


def write_dcm(path, hu, patient, study, series, sop, z, thick, desc, kernel, inst, manu="SynthCo", model="S1"):
    meta = FileMetaDataset(); meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = sop; meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SOPInstanceUID = patient, study, series, sop
    ds.Modality = "CT"; ds.SeriesDescription = desc; ds.ConvolutionKernel = kernel; ds.InstanceNumber = inst
    ds.ImagePositionPatient = [0, 0, float(z)]; ds.SliceThickness = thick
    ds.Manufacturer = manu; ds.ManufacturerModelName = model
    ds.Rows = ds.Columns = N; ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15
    ds.PixelRepresentation = 1; ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope = 1; ds.RescaleIntercept = -1024
    ds.PixelData = (hu + 1024).astype(np.int16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def make_rsna(root: Path, n_scans=40, seed=0):
    rng = np.random.default_rng(seed); d = root / "rsna" / "stage_2_train"; d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_scans):
        pat = f"PAT{i // 2}"  # two scans per patient -> tests patient-level splitting
        study, series = generate_uid(), generate_uid()
        vol, lab, _ = phantom(rng, int(rng.integers(24, 36)), bleed=i % 2 == 0)
        sub = SUB[i % 5]
        for s in range(len(vol)):
            sop = generate_uid(); write_dcm(d / f"ID_{sop}.dcm", vol[s], pat, study, series, sop, 5 * s, 5, "", "", s)
            for t in SUB + ["any"]:
                rows.append({"ID": f"ID_{sop}_{t}", "Label": int(lab[s] and t in (sub, "any"))})
    pd.DataFrame(rows).to_csv(root / "rsna" / "stage_2_train.csv", index=False)


def make_cq500(root: Path, n=16, seed=1):
    rng = np.random.default_rng(seed); base = root / "cq500"; reads, boxes = [], []
    for i in range(n):
        bleed = i % 2 == 0
        thick_vol, lab, box = phantom(rng, 30, bleed)
        study = generate_uid()
        for kind, thick, step, kernel in (("PLAIN THICK", 5.0, 1, "H30s"), ("PLAIN THIN", 1.25, 0.25, "H30s"),
                                          ("BONE THICK", 5.0, 1, "H70h")):
            series = generate_uid(); d = base / f"CQ500CT{i} CQ500CT{i}" / "Unknown Study" / f"CT {kind}"
            d.mkdir(parents=True, exist_ok=True)
            zs = np.arange(0, 30, step)
            for j, zz in enumerate(zs):
                s = int(min(zz, 29)); sop = generate_uid()
                write_dcm(d / f"CT{j:06d}.dcm", thick_vol[s], f"CQ500-CT-{i}", study, series, sop, zz * 5, thick,
                          kind, kernel, j, manu="GE" if i % 3 else "Philips", model="M" + str(i % 3))
                if kind == "PLAIN THICK" and s in box:
                    x, y, w, h = box[s]
                    boxes.append({"SOPInstanceUID": sop, "data": str({"x": int(x), "y": int(y), "width": int(w), "height": int(h)}),
                                  "labelName": "Intraparenchymal"})
        r = {"name": f"CQ500-CT-{i}", "Category": "B1"}
        for k in (1, 2, 3):
            vote = bleed if not (i == 2 and k == 3) else (not bleed)
            for f in ("ICH", "IPH", "IVH", "SDH", "EDH", "SAH", "Fracture", "CalvarialFracture", "MassEffect", "MidlineShift"):
                r[f"R{k}:{f}"] = int(vote and f in ("ICH", "IPH"))
        reads.append(r)
    pd.DataFrame(reads).to_csv(root / "cq500" / "reads.csv", index=False)
    pd.DataFrame(boxes).to_csv(root / "cq500" / "bhx.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic"); make_rsna(root); make_cq500(root); print("done", root)
