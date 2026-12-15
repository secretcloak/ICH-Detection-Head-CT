"""DICOM reading, CT windowing, series assembly and label parsing for RSNA ICH and CQ500."""
from __future__ import annotations

import ast
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

SUBTYPES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
# (centre, width) in HU. Order matters: channel 0 is the brain window used by the single-window baseline.
WINDOWS = {"brain": (40, 80), "subdural": (80, 200), "bone": (600, 2800)}
IMG_SIZE = 224


# ----------------------------------------------------------------------------- DICOM helpers
def _first(v, default=None):
    if v is None:
        return default
    try:
        return float(v[0]) if isinstance(v, (pydicom.multival.MultiValue, list, tuple)) else float(v)
    except (TypeError, ValueError):
        return default


def read_header(path: str) -> dict | None:
    """Read the metadata we need from one DICOM file (no pixels)."""
    try:
        d = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except Exception:
        return None
    ipp = getattr(d, "ImagePositionPatient", None)
    return {
        "path": str(path),
        "sop_uid": str(getattr(d, "SOPInstanceUID", "")),
        "patient_id": str(getattr(d, "PatientID", "")),
        "study_uid": str(getattr(d, "StudyInstanceUID", "")),
        "series_uid": str(getattr(d, "SeriesInstanceUID", "")),
        "series_desc": str(getattr(d, "SeriesDescription", "")),
        "kernel": str(getattr(d, "ConvolutionKernel", "")),
        "z": float(ipp[2]) if ipp is not None and len(ipp) == 3 else np.nan,
        "instance": _first(getattr(d, "InstanceNumber", None), np.nan),
        "slice_thickness": _first(getattr(d, "SliceThickness", None), np.nan),
        "manufacturer": str(getattr(d, "Manufacturer", "")).strip(),
        "model": str(getattr(d, "ManufacturerModelName", "")).strip(),
    }


def scan_headers(paths: list[str], workers: int = 8) -> pd.DataFrame:
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(read_header, paths, chunksize=256) if r is not None]
    return pd.DataFrame(rows)


def read_hu(path: str) -> np.ndarray:
    """Pixel data in Hounsfield units, float32. Includes the known RSNA 12-bit intercept fix."""
    d = pydicom.dcmread(path, force=True)
    img = d.pixel_array.astype(np.float32)
    slope = _first(getattr(d, "RescaleSlope", 1), 1.0)
    intercept = _first(getattr(d, "RescaleIntercept", 0), 0.0)
    # A handful of RSNA files store 12-bit data as unsigned with a positive intercept.
    if getattr(d, "BitsStored", 16) == 12 and getattr(d, "PixelRepresentation", 0) == 0 and intercept > -100:
        img = img.copy()
        img += 1000
        px_mode = 4096
        img[img >= px_mode] = img[img >= px_mode] - px_mode
        intercept = -1000
    return img * slope + intercept


def load_series(df_series: pd.DataFrame, size: int = IMG_SIZE) -> tuple[np.ndarray, float, int]:
    """Stack the slices of one series (sorted along z) into an int16 HU volume (S,H,W).

    Returns the volume, the slice spacing in mm (from z positions, falling back to SliceThickness) and the
    original in-plane size in pixels (needed to rescale bounding boxes)."""
    df = df_series.sort_values(["z", "instance"]).reset_index(drop=True)
    vol, orig = [], None
    for p in df["path"]:
        hu = read_hu(p)
        orig = orig or hu.shape[0]
        if hu.shape != (size, size):
            hu = cv2.resize(hu, (size, size), interpolation=cv2.INTER_AREA)
        vol.append(np.clip(hu, -1024, 3071).astype(np.int16))
    z = df["z"].to_numpy()
    spacing = float(np.median(np.diff(z))) if len(z) > 1 and np.isfinite(z).all() else np.nan
    if not np.isfinite(spacing) or spacing <= 0:
        spacing = float(np.nanmedian(df["slice_thickness"])) if df["slice_thickness"].notna().any() else 5.0
    return np.stack(vol), spacing, int(orig)


def window_stack(vol: np.ndarray, windows=("brain", "subdural", "bone")) -> np.ndarray:
    """(S,H,W) HU -> (S,C,H,W) float32 in [0,1], one channel per window."""
    out = []
    for w in windows:
        c, wd = WINDOWS[w]
        lo, hi = c - wd / 2, c + wd / 2
        out.append((np.clip(vol.astype(np.float32), lo, hi) - lo) / (hi - lo))
    return np.stack(out, axis=1)


# ----------------------------------------------------------------------------- RSNA labels
def load_rsna_labels(csv_path: str) -> pd.DataFrame:
    """stage_2_train.csv (ID_<sop>_<subtype>, Label) -> one row per SOP with 6 label columns."""
    df = pd.read_csv(csv_path).drop_duplicates("ID")
    parts = df["ID"].str.rsplit("_", n=1, expand=True)
    df["sop_uid"] = parts[0]
    df["subtype"] = parts[1]
    wide = df.pivot(index="sop_uid", columns="subtype", values="Label").reset_index()
    wide.columns.name = None
    wide["sop_uid"] = wide["sop_uid"].str.replace(r"^ID_", "", regex=True)
    return wide[["sop_uid"] + SUBTYPES]


# ----------------------------------------------------------------------------- CQ500 labels
CQ500_MAP = {"ICH": "any", "EDH": "epidural", "IPH": "intraparenchymal", "IVH": "intraventricular",
             "SAH": "subarachnoid", "SDH": "subdural"}


def load_cq500_labels(reads_csv: str) -> pd.DataFrame:
    """reads.csv with R1:/R2:/R3: columns -> majority vote (>=2 of 3) per finding, plus agreement."""
    r = pd.read_csv(reads_csv)
    out = pd.DataFrame({"name": r["name"]})
    out["cq_id"] = out["name"].str.extract(r"(\d+)$")[0].astype(int)
    for src, dst in CQ500_MAP.items():
        votes = r[[f"R{i}:{src}" for i in (1, 2, 3)]].sum(axis=1)
        out[dst] = (votes >= 2).astype(int)
        if dst == "any":
            out["any_votes"] = votes
    # Extras that are useful for mimic/artefact subgroup analysis.
    for src in ("Fracture", "CalvarialFracture", "MassEffect", "MidlineShift"):
        cols = [f"R{i}:{src}" for i in (1, 2, 3)]
        if all(c in r.columns for c in cols):
            out[src.lower()] = (r[cols].sum(axis=1) >= 2).astype(int)
    return out


def cq500_id_from_path(path: str) -> int | None:
    m = re.search(r"CQ500-?CT-?(\d+)", str(path), flags=re.I)
    return int(m.group(1)) if m else None


def choose_cq500_series(hdr: pd.DataFrame, prefer: str = "thick") -> pd.DataFrame:
    """CQ500 has several series per patient. Keep one soft-tissue (non-bone-kernel) series per patient:
    prefer='thick' picks the spacing closest to 5 mm; 'thin' picks the thinnest."""
    g = (hdr.groupby(["cq_id", "series_uid"])
            .agg(n=("path", "size"), desc=("series_desc", "first"), kernel=("kernel", "first"),
                 thick=("slice_thickness", "median"))
            .reset_index())
    bone = g["desc"].str.contains("bone", case=False) | g["kernel"].str.contains(r"bone|H70|H60|B70|B60", case=False)
    g = g[~bone & (g["n"] >= 10)]
    key = (g["thick"] - 5).abs() if prefer == "thick" else g["thick"]
    g = g.assign(_k=key.fillna(99)).sort_values(["cq_id", "_k", "n"], ascending=[True, True, False])
    keep = g.drop_duplicates("cq_id")
    return hdr[hdr["series_uid"].isin(keep["series_uid"])]


def load_bhx_boxes(csv_path: str) -> pd.DataFrame:
    """BHX (Brain Hemorrhage Extended, PhysioNet) bounding boxes for CQ500.
    Expects a SOPInstanceUID column and a `data` column holding a dict with x, y, width, height (pixels, 512 grid)."""
    b = pd.read_csv(csv_path)
    sop_col = next(c for c in b.columns if c.lower().replace("_", "") == "sopinstanceuid")
    rows = []
    for _, r in b.iterrows():
        raw = r.get("data")
        try:
            d = json.loads(raw) if isinstance(raw, str) and raw.strip().startswith("{\"") else ast.literal_eval(str(raw))
        except Exception:
            continue
        if not isinstance(d, dict) or not {"x", "y", "width", "height"} <= set(d):
            continue
        rows.append({"sop_uid": str(r[sop_col]), "x": float(d["x"]), "y": float(d["y"]),
                     "w": float(d["width"]), "h": float(d["height"]),
                     "label": r.get("labelName", "")})
    return pd.DataFrame(rows, columns=["sop_uid", "x", "y", "w", "h", "label"])


def list_dicoms(root: str) -> list[str]:
    out = []
    for dp, _, fs in os.walk(root):
        out += [os.path.join(dp, f) for f in fs if f.lower().endswith(".dcm") or "." not in f]
    return sorted(out)
