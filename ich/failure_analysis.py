"""Failure-mode analysis for one evaluated run.

Writes, inside the run folder:
  failures/<split>/FN_*.png, FP_*.png : brain window, subdural window, Grad-CAM on the most suspicious slice
  failures/<split>/errors.csv          : one row per error with scanner, spacing, reader votes, fracture, artefact
                                         and an empty `root_cause` column for you to fill in after looking
  failures/<split>/error_rates.csv     : error rate per attribute (where do errors concentrate?)

python -m ich.failure_analysis --run runs/proposed_bilstm_s0 --split cq500_thick --k 20"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .evaluate import load_run
from .infer import overlay, predict_with_cam, prepare
from .metrics import sigmoid

ROOT_CAUSE_HINTS = ("small/thin bleed; beam-hardening or streak artefact; motion; post-op change or calcification "
                    "(mimic); skull-base/near-bone bleed; very thin or thick slices; label disagreement (2-of-3); "
                    "unusual scanner; other")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--split", default="cq500_thick")
    ap.add_argument("--k", type=int, default=20); ap.add_argument("--cache", default=None)
    a = ap.parse_args(argv)
    run = Path(a.run); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(run, device)
    cache = Path(a.cache or cfg["cache"])
    met = json.loads((run / "metrics.json").read_text())
    thr, T = met["threshold"], met["temperature"]
    pred = pd.read_csv(run / "predictions.csv"); pred = pred[pred.split == a.split]
    man = pd.read_csv(cache / "manifest.csv")
    df = pred[["scan_id", "logit_any"]].merge(man, on="scan_id")
    df["p"] = sigmoid(df["logit_any"]); df["p_cal"] = sigmoid(df["logit_any"] / T)
    df["error"] = np.where((df["any"] == 1) & (df["p"] < thr), "FN", np.where((df["any"] == 0) & (df["p"] >= thr), "FP", ""))
    out = run / "failures" / a.split; out.mkdir(parents=True, exist_ok=True)

    # Where do errors concentrate?
    df["spacing_bin"] = pd.cut(df["spacing"], [0, 1.5, 3.5, 6, 100])
    df["scanner"] = df["manufacturer"].fillna("?") + " " + df["model"].fillna("")
    rows = []
    for col in [c for c in ("scanner", "spacing_bin", "any_votes", "fracture", "artefact", "mimic") if c in df]:
        for g, d in df.groupby(col, observed=True):
            rows.append({"attribute": col, "value": str(g), "n": len(d),
                         "FN_rate": ((d.error == "FN").sum() / max((d["any"] == 1).sum(), 1)),
                         "FP_rate": ((d.error == "FP").sum() / max((d["any"] == 0).sum(), 1))})
    pd.DataFrame(rows).to_csv(out / "error_rates.csv", index=False)

    # Most confident errors first: these are the most informative failures.
    fn = df[df.error == "FN"].sort_values("p").head(a.k)
    fp = df[df.error == "FP"].sort_values("p", ascending=False).head(a.k)
    keep = [c for c in ("scan_id", "error", "p", "p_cal", "any_votes", "spacing", "scanner", "fracture",
                        "artefact", "mimic", "epidural", "intraparenchymal", "intraventricular", "subarachnoid",
                        "subdural") if c in df]
    errs = pd.concat([fn, fp])[keep].copy()
    errs["top_slice"] = -1; errs["mc_dropout_std"] = np.nan; errs["root_cause"] = ""
    for i, r in errs.iterrows():
        vol = np.load(cache / man.loc[man.scan_id == r.scan_id, "npz"].iloc[0])["vol"]
        x, mask, v = prepare(vol, cfg)
        _, p_slice, cams, std = predict_with_cam(model, x, mask, device, mc_dropout=10)
        k = int(p_slice.argmax()); errs.loc[i, "top_slice"] = k; errs.loc[i, "mc_dropout_std"] = std
        sl = v[k]
        sub = (np.clip((sl - 20) / 200, 0, 1) * 255).astype(np.uint8)
        panel = np.concatenate([overlay(sl, None), np.stack([sub] * 3, -1), overlay(sl, cams.get(k))], 1)
        cv2.putText(panel, f"{r.error} p={r.p:.2f} slice {k} votes={r.get('any_votes', '?')}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.imwrite(str(out / f"{r.error}_{r.scan_id}.png"), panel[..., ::-1])
    errs.to_csv(out / "errors.csv", index=False)
    (out / "README.txt").write_text(
        "Open each PNG (left: brain window, middle: subdural window, right: Grad-CAM on the model's most suspicious "
        "slice). Fill `root_cause` in errors.csv. Suggested categories: " + ROOT_CAUSE_HINTS + "\n")
    print(f"{len(fn)} FN, {len(fp)} FP written to {out}")


if __name__ == "__main__":
    main()
