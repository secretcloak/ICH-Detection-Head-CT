"""Route B of instance segmentation: Mask R-CNN (He et al., 2017) on single CT slices.

torchvision's Mask R-CNN with a ResNet-50 FPN v2 backbone pretrained on COCO (Li et al., 2021). Changes for bleeds:
* 6 classes (background + 5 subtypes): new box and mask predictors;
* smaller anchors (16-256 px instead of 32-512), because many bleeds are small;
* input = the same 3-window 224 px slices as the classifier, enlarged to 512 px.
Training targets: every 2D connected region of one subtype on a slice is one object. Bleed and normal slices are
sampled half and half (normal slices have empty targets, which teaches the model not to fire). Detections are
linked into 3D bleeds in instances.link_slices.

python -m ich.maskrcnn --cache cache --seed 0 --out runs_seg"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

from .data import window_stack
from .seg import SliceSegDataset

MRCNN_SIZE = 512
MIN_OBJ_PX = 4            # 2D regions smaller than this (at 224 px) are not used as training objects


def build_maskrcnn(pretrained: bool = True, small_anchors: bool = True, n_classes: int = 6):
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    m = maskrcnn_resnet50_fpn_v2(weights="DEFAULT" if pretrained else None, weights_backbone=None,
                                 min_size=MRCNN_SIZE, max_size=MRCNN_SIZE, box_detections_per_img=20)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, n_classes)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, n_classes)
    if small_anchors:   # same 3 aspect ratios per level, so the RPN head keeps its pretrained shape
        m.rpn.anchor_generator = AnchorGenerator(((16,), (32,), (64,), (128,), (256,)), ((0.5, 1.0, 2.0),) * 5)
    return m


def slice_targets(mask224: np.ndarray, size: int = MRCNN_SIZE) -> dict:
    """(224,224) labels 0..5 -> Mask R-CNN targets at `size` px: one object per 2D connected region per class."""
    boxes, labels, masks = [], [], []
    for c in range(1, 6):
        cc, n = ndimage.label(mask224 == c)
        for k in range(1, n + 1):
            r = cc == k
            if r.sum() < MIN_OBJ_PX:
                continue
            big = F.interpolate(torch.from_numpy(r[None, None].astype(np.float32)), size=(size, size),
                                mode="nearest")[0, 0].bool()
            ys, xs = torch.nonzero(big, as_tuple=True)
            if len(ys) == 0:
                continue
            boxes.append([xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1])
            labels.append(c); masks.append(big)
    if not boxes:
        return {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, size, size), dtype=torch.uint8)}
    return {"boxes": torch.tensor(boxes, dtype=torch.float32), "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": torch.stack(masks).to(torch.uint8)}


class MaskRCNNSlices(Dataset):
    """Wraps SliceSegDataset (same slices, windows and paired augmentation) and builds detection targets."""

    def __init__(self, base: SliceSegDataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, j):
        b = self.base[j]
        x = F.interpolate(b["x"][None], size=(MRCNN_SIZE, MRCNN_SIZE), mode="bilinear", align_corners=False)[0]
        return x.clamp(0, 1), slice_targets(b["mask"].numpy())


def collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def detect_volume(model, vol_hu: np.ndarray, device, windows=("brain", "subdural", "bone"), chunk: int = 8,
                  min_score: float = 0.05) -> list[list[dict]]:
    """(S,224,224) HU -> per slice a list of {cls, score, mask (224,224) bool}; masks thresholded at 0.5."""
    x = torch.from_numpy(window_stack(vol_hu.astype(np.float32), windows))
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    x = F.interpolate(x, size=(MRCNN_SIZE, MRCNN_SIZE), mode="bilinear", align_corners=False)
    model.eval(); out = []
    H = vol_hu.shape[-1]
    for i in range(0, len(x), chunk):
        res = model([t.to(device) for t in x[i:i + chunk]])
        for r in res:
            keep = r["scores"] >= min_score
            ms = F.interpolate(r["masks"][keep].float(), size=(H, H), mode="bilinear", align_corners=False)[:, 0] >= 0.5
            out.append([{"cls": int(c), "score": float(s), "mask": m.cpu().numpy()}
                        for c, s, m in zip(r["labels"][keep], r["scores"][keep], ms)])
    return out


def val_f1(model, man: pd.DataFrame, root: str, device, score_cut=0.5, link_iou=0.1) -> dict:
    from .instances import link_slices, score_dataset, split_label_volume
    cases = []
    for _, r in man.iterrows():
        with np.load(Path(root) / r["npz"]) as z:
            vol, gt, vml, sp = z["vol"], z["mask"], float(z["voxel_ml"]), float(z["spacing"])
        pix = float(np.sqrt(vml * 1000 / sp))
        dets = detect_volume(model, vol, device)
        cases.append((link_slices(dets, gt.shape, vml, pix, score_cut, link_iou), split_label_volume(gt, vml, pix)))
    return score_dataset(cases, thr=0.1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs_seg"); ap.add_argument("--exp", default="maskrcnn")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-small-anchors", action="store_true")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(a.out) / f"{a.exp}_s{a.seed}"; run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(a), "size": MRCNN_SIZE, "min_obj_px": MIN_OBJ_PX}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    ms = pd.read_csv(Path(a.cache) / "manifest_seg.csv")
    base = SliceSegDataset(ms[ms.split == "train"], a.cache, train=True, seed=a.seed)
    va = ms[ms.split == "val"]
    ds = MaskRCNNSlices(base)
    sampler = WeightedRandomSampler(base.sample_weights(0.5), a.steps_per_epoch * a.batch_size, replacement=True,
                                    generator=torch.Generator().manual_seed(a.seed))
    dl = DataLoader(ds, batch_size=a.batch_size, sampler=sampler, collate_fn=collate, num_workers=a.workers,
                    persistent_workers=a.workers > 0, drop_last=True)
    model = build_maskrcnn(not a.no_pretrained, not a.no_small_anchors).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps_per_epoch,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    print(f"{a.exp} s{a.seed}: {len(base)} training slices, {len(va)} validation volumes, device {device}", flush=True)
    best, hist = -1.0, []
    for ep in range(a.epochs):
        model.train(); base.epoch = ep; t0 = time.time(); tot = {}
        for imgs, tgts in tqdm(dl, desc=f"{a.exp} s{a.seed} ep{ep + 1}/{a.epochs}", mininterval=30, file=sys.stdout,
                               ncols=100):
            imgs = [i.to(device) for i in imgs]; tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                losses = model(imgs, tgts)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in losses.items():
                tot[k] = tot.get(k, 0.0) + v.item() / a.steps_per_epoch
        s = val_f1(model, va, a.cache, device)
        rec = {"epoch": ep, **{f"loss_{k}": v for k, v in tot.items()}, "val_f1": s["all_f1"],
               "val_f1_countable": s["countable_f1"], "val_ap": s["all_ap"], "sec": time.time() - t0}
        hist.append(rec); print(json.dumps(rec), flush=True)
        score = rec["val_f1"] if np.isfinite(rec["val_f1"]) else -sum(tot.values())
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, run_dir / "best.pt")
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    (run_dir / "TRAIN_DONE").write_text(str(best))


def load_maskrcnn(path: str, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_maskrcnn(pretrained=False, small_anchors=not ck["cfg"].get("no_small_anchors", False))
    m.load_state_dict(ck["model"]); return m.to(device).eval(), ck["cfg"]


if __name__ == "__main__":
    main()
