"""Bleed outlines for the demo app: run the fine-tuned U-Net on an uploaded scan, split its mask into separate
bleeds (one bleed = one 3D connected region of one subtype) and draw each bleed's outline in its subtype colour.

Used by app/app.py when it is started with --seg-run. The cut-offs (p_cut, min_diam_mm) come from the run's
cuts.json, which ich.eval_instances writes on BHSD validation; without it the defaults below are used."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .augment import fit_slices
from .instances import SUBTYPES5, unet_bleeds
from .seg import load_seg_checkpoint
from .seg_metrics import predict_volume

# RGB colour per subtype, chosen to stay apart from each other on a grey brain window
COLOURS = {"epidural": (255, 64, 64), "intraparenchymal": (255, 200, 0), "intraventricular": (0, 200, 255),
           "subarachnoid": (80, 255, 80), "subdural": (255, 0, 255)}
DEFAULT_CUTS = {"p_cut": 0.5, "min_diam_mm": 3.0}
MAX_SLICES = 64                 # thin series are averaged down along z first (the U-Net was trained on ~5 mm BHSD slices)
DEFAULT_PIXEL_MM = 0.45         # typical head-CT pixel spacing on a 512 grid, used when the DICOM has none


def pixel_mm_224(dicom_path: str | None, orig_px: int) -> tuple[float, bool]:
    """Pixel size in mm on the 224-px grid. Returns (size, read_from_header)."""
    ps = None
    if dicom_path:
        try:
            import pydicom
            d = pydicom.dcmread(dicom_path, stop_before_pixels=True, force=True)
            ps = float(d.PixelSpacing[0])
        except Exception:
            ps = None
    found = ps is not None and ps > 0
    return (ps if found else DEFAULT_PIXEL_MM) * orig_px / 224.0, found


def brain_rgb(hu: np.ndarray) -> np.ndarray:
    g = (np.clip(hu / 80.0, 0, 1) * 255).astype(np.uint8)
    return np.stack([g] * 3, -1)


def outline_slice(hu: np.ndarray, masks: list[tuple[str, np.ndarray]], scale: int = 2) -> np.ndarray:
    """Brain-window slice (upscaled for legibility) with one coloured outline per (subtype, 2D mask)."""
    img = brain_rgb(hu)
    img = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_LINEAR)
    for name, m in masks:
        big = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, COLOURS[name], 2)
    return img


class BleedOutliner:
    def __init__(self, run_dir: str, device=None):
        run = Path(run_dir)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg = load_seg_checkpoint(str(run / "best.pt"), self.device)
        self.model = model.to(self.device).eval()
        self.windows = ("brain", "subdural", "bone") if cfg.get("multiwindow", True) else ("brain",)
        cp = run / "cuts.json"
        self.cuts = {**DEFAULT_CUTS, **(json.loads(cp.read_text()) if cp.exists() else {})}
        self.cuts_from_val = cp.exists()

    @torch.no_grad()
    def __call__(self, vol_hu: np.ndarray, spacing: float, pix_mm: float, n_show: int = 3):
        """vol_hu (S,224,224). Returns (table of bleeds, gallery of (image, caption), notes)."""
        S0 = len(vol_hu)
        vol, _ = fit_slices(vol_hu.astype(np.float32), None, MAX_SLICES)
        spacing = spacing * S0 / len(vol)
        prob = predict_volume(self.model, vol, self.device, self.windows).astype(np.float32)
        vml = pix_mm * pix_mm * spacing / 1000.0
        bleeds = unet_bleeds(prob, vml, pix_mm, self.cuts["min_diam_mm"], self.cuts["p_cut"])
        bleeds.sort(key=lambda b: -b.ml)
        rows = []
        for k, b in enumerate(bleeds, 1):
            zs = np.nonzero(b.mask.any((1, 2)))[0]
            rows.append({"bleed": k, "type": SUBTYPES5[b.cls - 1], "volume_mL": round(b.ml, 1),
                         "slices": f"{zs.min()}-{zs.max()}", "mean_P(bleed)": round(b.score, 2)})
        table = pd.DataFrame(rows, columns=["bleed", "type", "volume_mL", "slices", "mean_P(bleed)"])
        area = np.zeros(len(vol))
        for b in bleeds:
            area += b.mask.sum((1, 2))
        gallery = []
        for z in [int(z) for z in np.argsort(-area)[:n_show] if area[z] > 0]:
            masks = [(SUBTYPES5[b.cls - 1], b.mask[z]) for b in bleeds if b.mask[z].any()]
            names = ", ".join(sorted({n for n, _ in masks}))
            gallery.append((outline_slice(vol[z], masks), f"slice {z}: {names}"))
        notes = []
        if S0 != len(vol):
            notes.append(f"{S0} thin slices were averaged into {len(vol)} slabs before segmentation")
        if not self.cuts_from_val:
            notes.append("cut-offs are defaults (no cuts.json from BHSD validation found)")
        return table, gallery, notes


def legend_markdown() -> str:
    return " · ".join(f"<span style='color:rgb{c}'>■</span> {n}" for n, c in COLOURS.items())
