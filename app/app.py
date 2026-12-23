"""Research-only triage demo. Upload an unseen head CT (zip of DICOMs or several .dcm files) and get:
calibrated bleed probability, subtype probabilities, an uncertainty estimate, a per-slice score curve,
and Grad-CAM heatmaps on the most suspicious slices. With --seg-run it also outlines each bleed found by the
segmentation U-Net, with its subtype and volume.

python app/app.py --run runs/proposed_bilstm_s0      (add --share on Kaggle/Colab for a public link)
python app/app.py --run runs/tuned_bilstm_s0 --seg-run runs_seg/seg_ft_s0"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ich.data import SUBTYPES, list_dicoms, load_series, scan_headers  # noqa: E402
from ich.evaluate import load_run  # noqa: E402
from ich.infer import overlay, predict_with_cam, prepare  # noqa: E402

DISCLAIMER = ("**Research prototype only. Not a medical device and not validated for clinical use.** "
              "Trained on RSNA (US/Brazil) data; tested on CQ500 (India). No local Pakistani validation.")


def collect_dicoms(files) -> list[str]:
    tmp = Path(tempfile.mkdtemp()); paths = []
    for f in files or []:
        p = Path(f if isinstance(f, str) else f.name)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                z.extractall(tmp / p.stem)
            paths += list_dicoms(str(tmp / p.stem))
        else:
            paths.append(str(p))
    return paths


def pick_series(hdr: pd.DataFrame) -> pd.DataFrame:
    """If several series were uploaded, use a soft-tissue one with slice thickness closest to 5 mm
    (the regime the model was trained on), breaking ties by number of slices."""
    g = hdr.groupby("series_uid").agg(n=("path", "size"), desc=("series_desc", "first"), k=("kernel", "first"),
                                      t=("slice_thickness", "median"))
    if len(g) > 1:
        soft = g[~(g["desc"].str.contains("bone", case=False) | g["k"].str.contains(r"bone|H70|H60|B70|B60", case=False))]
        g = soft if len(soft) else g
    g = g.assign(d=(g["t"] - 5).abs().fillna(99)).sort_values(["d", "n"], ascending=[True, False])
    return hdr[hdr["series_uid"] == g.index[0]]


def make_analyser(run_dir: str, seg_run: str | None = None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(Path(run_dir), device)
    met = json.loads((Path(run_dir) / "metrics.json").read_text())
    T, thr = met["temperature"], met["threshold"]
    outliner = None
    if seg_run:
        from ich.seg_app import BleedOutliner
        outliner = BleedOutliner(seg_run, device)

    def analyse(files):
        paths = collect_dicoms(files)
        if not paths:
            return "Upload a zip of DICOM files or several .dcm files.", None, None, None, "", None, []
        hdr = pick_series(scan_headers(paths, workers=2))
        vol, spacing, orig_px = load_series(hdr)
        warnings = []
        if not 2.0 <= spacing <= 7.5:
            warnings.append(f"slice spacing {spacing:.2f} mm is outside the 2–7.5 mm the model mostly saw in training")
        if len(vol) < 15:
            warnings.append(f"only {len(vol)} slices: may not cover the whole head")
        t0 = time.perf_counter()
        x, mask, v = prepare(vol, cfg)
        p_scan, p_slice, _, std = predict_with_cam(model, x, mask, device, cam_slices=[], mc_dropout=10)
        top = list(np.argsort(-p_slice)[:3])
        _, _, cams, _ = predict_with_cam(model, x, mask, device, cam_slices=top)
        ms = 1000 * (time.perf_counter() - t0)
        logit_any = np.log(p_scan[0] / (1 - p_scan[0] + 1e-8) + 1e-8)
        p_cal = float(1 / (1 + np.exp(-logit_any / T)))
        flag = "SUSPECTED HAEMORRHAGE: prioritise for review" if p_scan[0] >= thr else "No haemorrhage flagged"
        unc = "high" if (std or 0) > 0.15 or abs(p_scan[0] - thr) < 0.05 else "low"
        md = [DISCLAIMER, f"### {flag}",
              f"- Calibrated probability of any bleed: **{p_cal:.1%}** (operating threshold tuned for ≥90% sensitivity)",
              f"- Uncertainty: **{unc}** (MC-dropout std {std:.3f})",
              f"- Scan: {len(vol)} slices, {spacing:.2f} mm spacing, {hdr['manufacturer'].iloc[0]} {hdr['model'].iloc[0]}",
              f"- Inference time incl. explanations: {ms:.0f} ms on {device.type}"]
        md += [f"- ⚠️ {w}" for w in warnings]
        sub = {s: float(p_scan[i]) for i, s in enumerate(SUBTYPES) if i}
        fig, ax = plt.subplots(figsize=(6, 2.2))
        ax.plot(p_slice, "o-", ms=3); ax.axhline(thr, ls="--", c="r", lw=1)
        ax.set_xlabel("slice (inferior → superior)"); ax.set_ylabel("P(bleed)"); ax.set_ylim(0, 1); fig.tight_layout()
        gallery = [(overlay(v[k], cams.get(k)), f"slice {k}: p={p_slice[k]:.2f}") for k in top]
        seg_md, seg_table, seg_gallery = "", None, []
        if outliner is not None:
            from ich.seg_app import legend_markdown, pixel_mm_224
            pix, found = pixel_mm_224(hdr["path"].iloc[0], orig_px)
            seg_table, seg_gallery, notes = outliner(vol, spacing, pix)
            if not found:
                notes.append("no pixel spacing in the DICOM header, so volumes assume 0.45 mm pixels")
            n = len(seg_table)
            seg_md = "\n".join([f"### Segmentation: {n} bleed region{'s' if n != 1 else ''} outlined" if n else
                                 "### Segmentation: no bleed region above the size cut-off",
                                 "Outlines come from a separate U-Net trained on 76 BHSD scans; volumes are rough "
                                 "estimates. " + legend_markdown()] + [f"- ⚠️ {w}" for w in notes])
        return "\n".join(md), sub, fig, gallery, seg_md, seg_table, seg_gallery

    return analyse


def build(run_dir: str, seg_run: str | None = None):
    import gradio as gr
    analyse = make_analyser(run_dir, seg_run)
    with gr.Blocks(title="ICH triage (research)") as demo:
        gr.Markdown("# Intracranial haemorrhage triage on head CT (research prototype)\n" + DISCLAIMER)
        inp = gr.File(file_count="multiple", label="DICOM files or a .zip of one scan")
        btn = gr.Button("Analyse", variant="primary")
        out_md = gr.Markdown(); out_lab = gr.Label(label="Subtype probabilities (uncalibrated)", num_top_classes=5)
        out_plot = gr.Plot(label="Per-slice score"); out_gal = gr.Gallery(label="Most suspicious slices with Grad-CAM", columns=3)
        seg_md = gr.Markdown(); seg_tab = gr.Dataframe(label="Bleeds found (largest first)", visible=bool(seg_run))
        seg_gal = gr.Gallery(label="Bleed outlines on the slices with the most bleed", columns=3, visible=bool(seg_run))
        btn.click(analyse, inp, [out_md, out_lab, out_plot, out_gal, seg_md, seg_tab, seg_gal])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--share", action="store_true")
    ap.add_argument("--seg-run", default=None, help="segmentation run folder (best.pt + cuts.json) for bleed outlines")
    a = ap.parse_args()
    build(a.run, a.seg_run).launch(share=a.share)
