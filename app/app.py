"""Research-only triage demo. Upload an unseen head CT (zip of DICOMs or several .dcm files) and get:
calibrated bleed probability, subtype probabilities, an uncertainty estimate, a per-slice score curve,
and Grad-CAM heatmaps on the most suspicious slices. With --seg-run it also outlines each bleed found by the
segmentation U-Net, with its subtype and volume.

python app/app.py --run runs/proposed_bilstm_s0      (add --share on Kaggle/Colab for a public link)
python app/app.py --run runs/tuned_bilstm_s0 --seg-run runs_seg/seg_ft_s0
python app/app.py --run runs/tuned_bilstm_s0 --scans demo_scans --open      (pick prepared scans from a list)

--scans is a folder of scan zips. If it has an answers.json ({zip stem: text}), the radiologists' reading of a scan
is shown only when the "Reveal" button is pressed; it is never given to the model."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ich.data import SUBTYPES, list_dicoms, load_series, read_header  # noqa: E402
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


def read_headers(paths: list[str]) -> pd.DataFrame:
    """Headers of one uploaded scan. Read in this process: worker processes are slow to start on Windows."""
    rows = [r for r in map(read_header, paths) if r is not None and r["series_uid"]]
    if not rows:
        raise ValueError("No readable CT DICOM files were found in the upload.")
    return pd.DataFrame(rows)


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
    thr_cal = float(1 / (1 + np.exp(-np.log(thr / (1 - thr)) / T)))      # same cut-off on the calibrated scale
    outliner = None
    if seg_run:
        from ich.seg_app import BleedOutliner
        outliner = BleedOutliner(seg_run, device)

    def analyse(files):
        paths = collect_dicoms(files)
        if not paths:
            raise ValueError("Upload a zip of DICOM files or several .dcm files.")
        hdr = pick_series(read_headers(paths))
        vol, spacing, orig_px = load_series(hdr)
        warnings = []
        if not 2.0 <= spacing <= 7.5:
            warnings.append(f"slice spacing {spacing:.2f} mm is outside the 2–7.5 mm the model mostly saw in training")
        if len(vol) < 15:
            warnings.append(f"only {len(vol)} slices: may not cover the whole head")
        t0 = time.perf_counter()
        x, mask, v = prepare(vol, cfg)
        p_scan, p_slice, cams, std = predict_with_cam(model, x, mask, device, mc_dropout=10, cam_top=3)
        top = list(cams) or [int(k) for k in np.argsort(-p_slice)[:3]]
        ms = 1000 * (time.perf_counter() - t0)
        logit_any = np.log(p_scan[0] / (1 - p_scan[0] + 1e-8) + 1e-8)
        p_cal = float(1 / (1 + np.exp(-logit_any / T)))
        flag = "SUSPECTED HAEMORRHAGE: prioritise for review" if p_scan[0] >= thr else "No haemorrhage flagged"
        unc = "high" if (std or 0) > 0.15 or abs(p_scan[0] - thr) < 0.05 else "low"
        scanner = " ".join(s for s in (hdr["manufacturer"].iloc[0], hdr["model"].iloc[0]) if s) or "scanner not recorded"
        md = [f"### {flag}",
              f"- Calibrated probability of any bleed: **{p_cal:.1%}** (flagged from {thr_cal:.0%}, a cut-off set on RSNA validation for ≥90% sensitivity)",
              f"- Uncertainty: **{unc}** (MC-dropout std {std:.3f})",
              f"- Scan: {len(vol)} slices, {spacing:.2f} mm spacing, {scanner}",
              f"- Inference time incl. explanations: {ms:.0f} ms on {device.type}"]
        if p_scan[0] < thr:
            md.append("- Not flagged, so the heat maps only show the highest-scoring slices. They are not findings.")
        md += [f"- ⚠️ {w}" for w in warnings]
        sub = {s: float(p_scan[i]) for i, s in enumerate(SUBTYPES) if i}
        plt.close("all")
        fig, ax = plt.subplots(figsize=(9, 2.2))
        ax.plot(p_slice, "o-", ms=3); ax.axhline(thr, ls="--", c="r", lw=1, label="flag cut-off"); ax.legend(loc="upper right", fontsize=8)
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
        view = {"img": [cv2.resize(overlay(s, None), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for s in v], "p": [float(q) for q in p_slice], "top": int(top[0])}
        return "\n".join(md), sub, fig, gallery, seg_md, seg_table, seg_gallery, view

    return analyse


def find_scans(folder: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """Prepared scans as {name: zip path} plus the reference readings {name: text} from answers.json, if present."""
    if not folder:
        return {}, {}
    root = Path(folder)
    if not root.is_dir():
        raise SystemExit(f"--scans folder not found: {root.resolve()}")
    ans = root / "answers.json"
    answers = json.loads(ans.read_text(encoding="utf-8")) if ans.exists() else {}
    zips = {p.stem: str(p) for p in root.glob("*.zip")}
    order = [n for n in answers if n in zips] + sorted(set(zips) - set(answers))
    return {n: zips[n] for n in order}, answers


def build(run_dir: str, seg_run: str | None = None, scans_dir: str | None = None):
    import gradio as gr
    analyse = make_analyser(run_dir, seg_run)
    scans, answers = find_scans(scans_dir)

    def show_slice(view, k):
        if not view:
            return None, ""
        k = min(int(k), len(view["img"]) - 1)
        return view["img"][k], f"Slice {k} of 0-{len(view['img']) - 1}, P(bleed on this slice) = **{view['p'][k]:.2f}**"

    def run(choice, files):
        """An uploaded file wins over the list, so a new scan can be dropped in at any time."""
        src = files or ([scans[choice]] if choice in scans else None)
        name = "uploaded scan" if files else (choice or "")
        try:
            *out, view = analyse(src)
        except Exception as e:                       # keep the app usable after a bad file
            raise gr.Error(f"Could not analyse this scan: {e}") from e
        img, cap = show_slice(view, view["top"])
        slider = gr.Slider(0, len(view["img"]) - 1, value=view["top"], step=1, interactive=True)
        return [f"## Result for {name}\n" + out[0], *out[1:], view, slider, img, cap, "" if files else choice, ""]

    def reveal(name):
        if not name:
            return "No reference reading: this scan was uploaded, or nothing has been analysed yet."
        return "### Radiologists' reading\n" + answers.get(name, "Not available for this scan.")

    with gr.Blocks(title="ICH triage (research)") as demo:
        gr.Markdown("# Intracranial haemorrhage triage on head CT (research prototype)\n" + DISCLAIMER)
        view, done = gr.State(None), gr.State("")
        with gr.Row():
            pick = gr.Dropdown(list(scans), label="Prepared scan", value=next(iter(scans), None), visible=bool(scans))
            inp = gr.File(file_count="multiple", label="Or upload DICOM files / a .zip of one scan", height=140)
        btn = gr.Button("Analyse", variant="primary")
        with gr.Row():
            with gr.Column():
                out_md = gr.Markdown()
                out_lab = gr.Label(label="Subtype probabilities (uncalibrated)", num_top_classes=5, show_heading=False)
            with gr.Column():
                img = gr.Image(label="Scan (brain window)", height=440)
                sl = gr.Slider(0, 1, value=0, step=1, label="Scroll through the slices", interactive=True)
                cap = gr.Markdown()
        out_plot = gr.Plot(label="Per-slice score")
        out_gal = gr.Gallery(label="Most suspicious slices with Grad-CAM", columns=3)
        seg_md = gr.Markdown(); seg_tab = gr.Dataframe(label="Bleeds found (largest first)", visible=bool(seg_run))
        seg_gal = gr.Gallery(label="Bleed outlines on the slices with the most bleed", columns=3, visible=bool(seg_run))
        rev = gr.Button("Reveal the radiologists' reading", visible=bool(answers))
        rev_md = gr.Markdown()
        btn.click(run, [pick, inp], [out_md, out_lab, out_plot, out_gal, seg_md, seg_tab, seg_gal, view, sl, img, cap,
                                     done, rev_md])
        sl.input(show_slice, [view, sl], [img, cap], show_progress="hidden")
        rev.click(reveal, done, rev_md)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--share", action="store_true")
    ap.add_argument("--seg-run", default=None, help="segmentation run folder (best.pt + cuts.json) for bleed outlines")
    ap.add_argument("--scans", default=None, help="folder of scan zips to offer in a list")
    ap.add_argument("--open", action="store_true", help="open the app in the browser when it is ready")
    a = ap.parse_args()
    build(a.run, a.seg_run, a.scans).launch(share=a.share, inbrowser=a.open)
