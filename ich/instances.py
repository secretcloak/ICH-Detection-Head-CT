"""Instance segmentation of bleeds: what counts as one bleed, how predictions are turned into bleeds, and scoring.

One bleed = a connected 3D region of one subtype (26-connectivity); regions under `min_diam_mm` across are ignored.
BHSD has subtype masks but no bleed-by-bleed labels, so the reference instances are built with this rule.
Two routes produce predicted bleeds:
  A (U-Net)      the semantic mask is split with the same rule; score = mean bleed probability inside the region
  B (Mask R-CNN) 2D detections on each slice are linked into 3D bleeds when the same subtype overlaps on
                 neighbouring slices (2D IoU >= link_iou); score = highest detection score in the chain
Scores: detection F1 at 3D IoU 0.1 (main; rough location is what matters clinically, cf. Baumgartner et al.
2021, nnDetection) and 0.5, average precision, panoptic quality, count and volume errors, per subtype and for the
countable types (EDH, IPH, SDH) separately from the diffuse ones (SAH, IVH)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

SUBTYPES5 = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
COUNTABLE = ["epidural", "intraparenchymal", "subdural"]
DIFFUSE = ["intraventricular", "subarachnoid"]
_STRUCT = np.ones((3, 3, 3), bool)


@dataclass
class Bleed:
    cls: int                    # 1..5 (index into SUBTYPES5 + 1)
    mask: np.ndarray            # (S,H,W) bool
    score: float = 1.0
    ml: float = 0.0
    extra: dict = field(default_factory=dict)


def _big_enough(m: np.ndarray, pix_mm: float, min_diam_mm: float) -> bool:
    ys, xs = np.nonzero(m.any(0))
    if len(ys) == 0:
        return False
    return max(np.ptp(ys) + 1, np.ptp(xs) + 1) * pix_mm >= min_diam_mm


def split_label_volume(lab: np.ndarray, voxel_ml: float, pix_mm: float, min_diam_mm: float = 3.0,
                       prob: np.ndarray | None = None) -> list[Bleed]:
    """lab (S,H,W) ints 0..5 -> list of bleeds. prob (S,6,H,W) optional: gives each bleed a score."""
    out = []
    for c in range(1, 6):
        cc, n = ndimage.label(lab == c, structure=_STRUCT)
        if n == 0:
            continue
        for k, sl in enumerate(ndimage.find_objects(cc), 1):
            m = np.zeros(lab.shape, bool); m[sl] = cc[sl] == k
            if not _big_enough(m, pix_mm, min_diam_mm):
                continue
            s = float(prob[:, c][m].astype(np.float32).mean()) if prob is not None else 1.0
            out.append(Bleed(c, m, s, float(m.sum() * voxel_ml)))
    return out


def unet_bleeds(prob: np.ndarray, voxel_ml: float, pix_mm: float, min_diam_mm: float = 3.0,
                p_cut: float = 0.5) -> list[Bleed]:
    """Route A. prob (S,6,H,W) softmax. A pixel is bleed if P(bleed) >= p_cut; its subtype is the argmax over
    the five bleed classes. p_cut and min_diam_mm are set on validation."""
    p = prob.astype(np.float32)
    bleed = p[:, 1:].sum(1) >= p_cut
    lab = np.where(bleed, p[:, 1:].argmax(1) + 1, 0)
    return split_label_volume(lab, voxel_ml, pix_mm, min_diam_mm, prob)


def unet_bleeds_compact(p_bleed: np.ndarray, subtype: np.ndarray, voxel_ml: float, pix_mm: float,
                        min_diam_mm: float = 3.0, p_cut: float = 0.5) -> list[Bleed]:
    """Route A from a compact prediction: p_bleed (S,H,W) = P(any bleed), subtype (S,H,W) = argmax over the five
    bleed classes (1..5). Same result as unet_bleeds, but with the score = mean P(bleed) in the region; used when
    many volumes are kept in memory for the validation cut-off search."""
    pb = p_bleed.astype(np.float32)
    lab = np.where(pb >= p_cut, subtype, 0).astype(np.int16)
    out = split_label_volume(lab, voxel_ml, pix_mm, min_diam_mm)
    for b in out:
        b.score = float(pb[b.mask].mean())
    return out


def link_slices(dets: list[list[dict]], shape, voxel_ml: float, pix_mm: float, score_cut: float = 0.5,
                link_iou: float = 0.1, min_diam_mm: float = 3.0) -> list[Bleed]:
    """Route B. dets[z] = list of {cls, score, mask (H,W) bool} on slice z. Detections of the same class on
    neighbouring slices whose masks overlap with IoU >= link_iou join the same bleed (union-find)."""
    S = len(dets)
    nodes = [(z, d) for z in range(S) for d in dets[z] if d["score"] >= score_cut and d["mask"].any()]
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    by_z: dict[int, list[int]] = {}
    for i, (z, _) in enumerate(nodes):
        by_z.setdefault(z, []).append(i)
    for i, (z, d) in enumerate(nodes):
        for j in by_z.get(z + 1, []):
            e = nodes[j][1]
            if e["cls"] != d["cls"]:
                continue
            inter = (d["mask"] & e["mask"]).sum(); union = (d["mask"] | e["mask"]).sum()
            if union and inter / union >= link_iou:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(nodes)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        m = np.zeros(shape, bool); best = 0.0; cls = nodes[members[0]][1]["cls"]
        for i in members:
            z, d = nodes[i]; m[z] |= d["mask"]; best = max(best, d["score"])
        if _big_enough(m, pix_mm, min_diam_mm):
            out.append(Bleed(cls, m, best, float(m.sum() * voxel_ml)))
    return out


# ----------------------------------------------------------------------------- matching and scores
def iou3d(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def match(pred: list[Bleed], gt: list[Bleed], thr: float, class_aware: bool = True):
    """Greedy one-to-one matching, highest-scoring predictions first (the usual detection protocol).
    Returns per-prediction (score, cls, matched, iou) and the number of reference bleeds per class."""
    order = sorted(range(len(pred)), key=lambda i: -pred[i].score)
    used, recs = set(), []
    for i in order:
        p, best, bj = pred[i], 0.0, -1
        for j, g in enumerate(gt):
            if j in used or (class_aware and g.cls != p.cls):
                continue
            v = iou3d(p.mask, g.mask)
            if v > best:
                best, bj = v, j
        ok = best >= thr and bj >= 0
        if ok:
            used.add(bj)
        recs.append({"score": p.score, "cls": p.cls, "tp": ok, "iou": best if ok else 0.0})
    n_gt = {c: sum(g.cls == c for g in gt) for c in range(1, 6)}
    return recs, n_gt


def average_precision(recs: list[dict], n_gt: int) -> float:
    """Area under the precision-recall curve (all-point interpolation, as in VOC 2010+ / COCO)."""
    if n_gt == 0:
        return float("nan")
    if not recs:
        return 0.0
    r = sorted(recs, key=lambda x: -x["score"])
    tp = np.cumsum([x["tp"] for x in r]); fp = np.cumsum([not x["tp"] for x in r])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rec = np.concatenate([[0], rec]); prec = np.concatenate([[prec[0] if len(prec) else 0], prec])
    return float(np.sum((rec[1:] - rec[:-1]) * prec[1:]))


def volume_counts(pred: list[Bleed], gt: list[Bleed], thr: float = 0.1) -> dict:
    """True positives, predictions and references for one volume (for bootstrap confidence intervals)."""
    recs, n_gt = match(pred, gt, thr)
    return {"tp": int(sum(r["tp"] for r in recs)), "n_pred": len(pred), "n_ref": int(sum(n_gt.values()))}


def f1_from_counts(df) -> float:
    d = df["n_pred"].sum() + df["n_ref"].sum()
    return float(2 * df["tp"].sum() / d) if d else float("nan")


def score_dataset(cases: list[tuple[list[Bleed], list[Bleed]]], thr: float = 0.1) -> dict:
    """cases = [(predicted bleeds, reference bleeds) per volume]. Pools all volumes. Returns F1, precision,
    recall and AP at IoU `thr`, panoptic quality (always at IoU 0.5, its definition), count and volume errors,
    for all subtypes, per subtype, and for the countable / diffuse groups."""
    groups = {"all": list(range(1, 6)), "countable": [SUBTYPES5.index(s) + 1 for s in COUNTABLE],
              "diffuse": [SUBTYPES5.index(s) + 1 for s in DIFFUSE],
              **{s: [i + 1] for i, s in enumerate(SUBTYPES5)}}
    all_recs, all_recs05, n_gt_tot = [], [], {c: 0 for c in range(1, 6)}
    count_err, ml_err = [], []
    for pred, gt in cases:
        recs, n_gt = match(pred, gt, thr); recs05, _ = match(pred, gt, 0.5)
        all_recs += recs; all_recs05 += recs05
        for c in n_gt:
            n_gt_tot[c] += n_gt[c]
        count_err.append(len(pred) - len(gt))
        ml_err.append(sum(p.ml for p in pred) - sum(g.ml for g in gt))
    out = {"n_volumes": len(cases), "count_err_mean_abs": float(np.mean(np.abs(count_err))) if cases else np.nan,
           "ml_err_median_abs": float(np.median(np.abs(ml_err))) if cases else np.nan}
    for name, cls in groups.items():
        r = [x for x in all_recs if x["cls"] in cls]; r5 = [x for x in all_recs05 if x["cls"] in cls]
        ng = sum(n_gt_tot[c] for c in cls); tp = sum(x["tp"] for x in r); tp5 = sum(x["tp"] for x in r5)
        p_ = tp / len(r) if r else np.nan; rc = tp / ng if ng else np.nan
        f1 = 2 * tp / (len(r) + ng) if (len(r) + ng) else np.nan
        f1_5 = 2 * tp5 / (len(r5) + ng) if (len(r5) + ng) else np.nan
        sq = float(np.mean([x["iou"] for x in r5 if x["tp"]])) if tp5 else 0.0
        pq = sq * f1_5 if np.isfinite(f1_5) else np.nan        # PQ = SQ x RQ, RQ = F1 at IoU 0.5
        out.update({f"{name}_n_ref": ng, f"{name}_n_pred": len(r), f"{name}_precision": p_, f"{name}_recall": rc,
                    f"{name}_f1": f1, f"{name}_f1_iou05": f1_5, f"{name}_ap": average_precision(r, ng),
                    f"{name}_pq": pq})
    return out
