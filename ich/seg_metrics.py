"""Segmentation loss and metrics.

Loss: cross-entropy + soft Dice over the five bleed classes (the nnU-Net combination, Isensee et al., 2021).
Metrics on BHSD (whole volumes): Dice / IoU per subtype and for any bleed, bleed-volume error in mL, scan-level
detection from the predicted volume. On CQ500 (no masks, only BHX boxes): mask pointing game and the share of
predicted bleed pixels that fall inside a box, directly comparable with the Grad-CAM pointing game."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .seg import N_SEG, SEG_CLASSES

BLEED = SEG_CLASSES[1:]


# ----------------------------------------------------------------------------- loss
def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - mean soft Dice over the bleed classes, summed over the whole batch (batch Dice, as in nnU-Net), so
    slices without a given class do not produce 0/0 terms. logits (N,6,H,W), target (N,H,W) long."""
    p = logits.float().softmax(1)[:, 1:]
    t = F.one_hot(target, N_SEG).permute(0, 3, 1, 2).float()[:, 1:]
    inter = (p * t).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + t.sum((0, 2, 3))
    dice = (2 * inter + eps) / (den + eps)
    present = t.sum((0, 2, 3)) > 0                      # classes absent from the batch only push false positives down
    return 1 - (dice[present].mean() if present.any() else dice.mean())


def seg_loss(logits, target, dice_w: float = 1.0, ce_w: float = 1.0):
    return ce_w * F.cross_entropy(logits.float(), target) + dice_w * soft_dice_loss(logits, target)


# ----------------------------------------------------------------------------- BHSD metrics
def _dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


@torch.no_grad()
def predict_volume(model, vol_hu: np.ndarray, device, windows=("brain", "subdural", "bone"), chunk: int = 16,
                   amp: bool = True) -> np.ndarray:
    """(S,H,W) HU -> (S,6,H,W) float16 softmax probabilities, slice by slice."""
    from .data import window_stack
    x = torch.from_numpy(window_stack(vol_hu.astype(np.float32), windows))
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    out = []
    model.eval()
    for i in range(0, len(x), chunk):
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            out.append(model.segment(x[i:i + chunk].to(device)).float().softmax(1).half().cpu())
    return torch.cat(out).numpy()


def volume_metrics(prob: np.ndarray, gt: np.ndarray, voxel_ml: float) -> dict:
    """One BHSD volume. prob (S,6,H,W), gt (S,H,W)."""
    pred = prob.argmax(1)
    rec = {"dice_any": _dice(pred > 0, gt > 0), "iou_any": _iou(pred > 0, gt > 0),
           "ml_true": float((gt > 0).sum() * voxel_ml), "ml_pred": float((pred > 0).sum() * voxel_ml),
           "p_bleed_max": float(prob[:, 1:].sum(1).max())}
    for c, name in enumerate(BLEED, 1):
        rec[f"dice_{name}"] = _dice(pred == c, gt == c)
        rec[f"true_{name}"] = int((gt == c).any())
    return rec


def evaluate_bhsd(model, man: pd.DataFrame, root: str, device, windows=("brain", "subdural", "bone"),
                  progress: bool = True) -> tuple[dict, pd.DataFrame]:
    """Per-volume metrics and their summary. Dice for a class is averaged over volumes that contain it
    (and over all volumes with any bleed for dice_any); 'dice_any_global' pools every voxel."""
    rows, inter, tot = [], 0, 0
    it = man.reset_index(drop=True).iterrows()
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(man), desc="BHSD eval", mininterval=30, ncols=100)
    for _, r in it:
        with np.load(Path(root) / r["npz"]) as z:
            vol, gt, vml = z["vol"], z["mask"], float(z["voxel_ml"])
        prob = predict_volume(model, vol, device, windows)
        rec = volume_metrics(prob, gt, vml); rec["scan_id"] = r["scan_id"]
        rows.append(rec)
        pb, gb = prob.argmax(1) > 0, gt > 0
        inter += int((pb & gb).sum()); tot += int(pb.sum() + gb.sum())
    df = pd.DataFrame(rows)
    pos = df[df.ml_true > 0]
    s = {"n_volumes": len(df), "n_with_bleed": len(pos),
         "dice_any": float(pos.dice_any.mean()), "iou_any": float(pos.iou_any.mean()),
         "dice_any_global": 2 * inter / tot if tot else float("nan"),
         "ml_abs_err_median": float((pos.ml_pred - pos.ml_true).abs().median()),
         "ml_corr": float(np.corrcoef(pos.ml_true, pos.ml_pred)[0, 1]) if len(pos) > 2 else float("nan")}
    for name in BLEED:
        d = df[df[f"true_{name}"] == 1][f"dice_{name}"]
        s[f"dice_{name}"] = float(d.mean()) if len(d) else float("nan")
        s[f"n_{name}"] = int(len(d))
    s["dice_subtypes_mean"] = float(np.nanmean([s[f"dice_{n}"] for n in BLEED]))
    if 0 < (df.ml_true > 0).sum() < len(df):
        from sklearn.metrics import roc_auc_score
        s["auroc_any_from_mask"] = float(roc_auc_score(df.ml_true > 0, df.p_bleed_max))
    return s, df


# ----------------------------------------------------------------------------- CQ500 + BHX boxes
def box_mask(boxes, src_size: int, size: int = 224) -> np.ndarray:
    """Union of BHX boxes (pixel coords on the source grid) rasterised on the size x size grid. Same scaling as
    the Grad-CAM pointing game in evaluate.localisation."""
    m = np.zeros((size, size), bool); sc = size / src_size
    for r in boxes.itertuples():
        x0, y0 = int(np.floor(r.x * sc)), int(np.floor(r.y * sc))
        x1, y1 = int(np.ceil((r.x + r.w) * sc)), int(np.ceil((r.y + r.h) * sc))
        m[max(y0, 0):min(y1 + 1, size), max(x0, 0):min(x1 + 1, size)] = True
    return m


def cq500_box_localisation(model, man_cq: pd.DataFrame, boxes: pd.DataFrame, cache: str, device,
                           windows=("brain", "subdural", "bone"), max_slices: int = 40, progress: bool = True) -> dict:
    """On every CQ500 slice that has a BHX box:
    * mask_pointing_game: the pixel with the highest bleed probability lies inside a box (cf. Grad-CAM);
    * frac_pred_in_box: share of predicted bleed pixels (argmax != background) inside the boxes, pooled;
    * box_hit_rate: share of boxed slices where the predicted mask touches a box;
    * fp_slice_rate: share of slices from bleed-negative scans with any predicted bleed pixel (false alarms)."""
    sop_set = set(boxes.sop_uid); by_sop = boxes.groupby("sop_uid")
    hits = n = touch = in_px = all_px = 0; neg_sl = neg_fp = 0
    it = man_cq.reset_index(drop=True).iterrows()
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(man_cq), desc="CQ500 box localisation", mininterval=30, ncols=100)
    for _, r in it:
        z = np.load(Path(cache) / r["npz"])
        sops, src = z["sop_uids"], int(z["orig_size"]) if "orig_size" in z else 512
        if len(sops) > max_slices and r["any"] == 1:
            continue                       # same rule as the Grad-CAM check: thin series cannot be mapped 1:1
        boxed = [k for k, s in enumerate(sops) if s in sop_set]
        if r["any"] == 0:
            idx = np.linspace(0, len(sops) - 1, min(len(sops), max_slices)).astype(int)
            prob = predict_volume(model, z["vol"][idx], device, windows)
            neg_sl += len(idx); neg_fp += int((prob.argmax(1) > 0).any((1, 2)).sum())
            continue
        if not boxed:
            continue
        prob = predict_volume(model, z["vol"][boxed], device, windows)
        for j, k in enumerate(boxed):
            bm = box_mask(by_sop.get_group(sops[k]), src)
            pb = prob[j, 1:].astype(np.float32).sum(0)
            yy, xx = np.unravel_index(int(pb.argmax()), pb.shape)
            hits += int(bm[yy, xx]); n += 1
            pred = prob[j].argmax(0) > 0
            touch += int((pred & bm).any()); in_px += int((pred & bm).sum()); all_px += int(pred.sum())
    return {"mask_pointing_game": hits / n if n else float("nan"), "box_hit_rate": touch / n if n else float("nan"),
            "frac_pred_in_box": in_px / all_px if all_px else float("nan"), "n_boxed_slices": n,
            "fp_slice_rate_negative_scans": neg_fp / neg_sl if neg_sl else float("nan")}
