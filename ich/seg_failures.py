"""Sort segmentation errors by type, per reference bleed and per predicted bleed.

Reference bleed outcomes (checked in this order):
  found          matched one-to-one to a prediction of the same subtype at 3D IoU >= thr (the F1 rule)
  merged         one prediction covers >= 10% of this bleed and >= 10% of another reference bleed
  split          two or more predictions each lie mostly (>= 50% of their voxels) inside this bleed
  wrong subtype  a prediction of another subtype overlaps it at IoU >= thr
  poor overlap   some prediction touches it, but below the IoU threshold
  missed         no predicted voxel touches it
Predicted bleed outcomes: matched, or false alarm (touches no reference bleed), or other (touches one, unmatched)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .instances import SUBTYPES5, Bleed, iou3d

COVER = 0.10
INSIDE = 0.50


def _greedy(pred: list[Bleed], gt: list[Bleed], thr: float) -> dict[int, int]:
    """Same greedy one-to-one, class-aware matching as instances.match; returns {gt index: pred index}."""
    used, pairs = set(), {}
    for i in sorted(range(len(pred)), key=lambda i: -pred[i].score):
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j in used or g.cls != pred[i].cls:
                continue
            v = iou3d(pred[i].mask, g.mask)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= thr:
            used.add(bj); pairs[bj] = i
    return pairs


def classify(pred: list[Bleed], gt: list[Bleed], thr: float = 0.1):
    """Returns (rows for reference bleeds, rows for predicted bleeds) for one volume."""
    pairs = _greedy(pred, gt, thr)
    inter = np.array([[np.logical_and(p.mask, g.mask).sum() for g in gt] for p in pred], float).reshape(len(pred), len(gt))
    gsize = np.array([g.mask.sum() for g in gt], float); psize = np.array([p.mask.sum() for p in pred], float)
    cov = inter / np.maximum(gsize, 1)[None, :]           # share of each reference covered by each prediction
    inside = inter / np.maximum(psize, 1)[:, None]        # share of each prediction lying inside each reference
    g_rows = []
    for j, g in enumerate(gt):
        if j in pairs:
            out = "found"
        elif any((cov[i, j] >= COVER) and ((cov[i] >= COVER).sum() >= 2) for i in range(len(pred))):
            out = "merged"
        elif (inside[:, j] >= INSIDE).sum() >= 2:
            out = "split"
        elif any(p.cls != g.cls and iou3d(p.mask, g.mask) >= thr for p in pred):
            out = "wrong subtype"
        elif len(pred) and inter[:, j].sum() > 0:
            out = "poor overlap"
        else:
            out = "missed"
        g_rows.append({"type": SUBTYPES5[g.cls - 1], "ml": g.ml, "outcome": out})
    matched = set(pairs.values())
    p_rows = [{"type": SUBTYPES5[p.cls - 1], "ml": p.ml, "score": p.score,
               "outcome": "matched" if i in matched else ("false alarm" if inter[i].sum() == 0 else "other")}
              for i, p in enumerate(pred)]
    return g_rows, p_rows


def failure_tables(preds: list[list[Bleed]], refs: list[list[Bleed]], scan_ids: list[str], thr: float = 0.1):
    """Per-bleed tables over a dataset plus a summary (counts by subtype x outcome)."""
    g_all, p_all = [], []
    for sid, p, g in zip(scan_ids, preds, refs):
        gr, pr = classify(p, g, thr)
        g_all += [{"scan_id": sid, **r} for r in gr]; p_all += [{"scan_id": sid, **r} for r in pr]
    G = pd.DataFrame(g_all, columns=["scan_id", "type", "ml", "outcome"])
    P = pd.DataFrame(p_all, columns=["scan_id", "type", "ml", "score", "outcome"])
    summary = {"reference": G.groupby(["type", "outcome"]).size().unstack(fill_value=0).to_dict("index") if len(G) else {},
               "reference_all": G.outcome.value_counts().to_dict(),
               "predicted_all": P.outcome.value_counts().to_dict(),
               "missed_median_ml": float(G[G.outcome == "missed"].ml.median()) if (G.outcome == "missed").any() else None,
               "found_median_ml": float(G[G.outcome == "found"].ml.median()) if (G.outcome == "found").any() else None}
    return G, P, summary
