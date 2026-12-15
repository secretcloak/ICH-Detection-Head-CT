"""Train one experiment with one seed.

python -m ich.train --cache cache --exp proposed_bilstm --seed 0 --out runs"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import SUBTYPES
from .dataset import ScanDataset
from .experiments import EXPERIMENTS
from .models import ICHNet

DEFAULTS = dict(encoder="resnet18", seq="bilstm", multiwindow=True, thickness_aug=True, pretrained=True,
                epochs=8, batch_size=4, lr=3e-4, weight_decay=1e-4, max_slices=40, workers=4,
                slice_loss_w=1.0, any_w=2.0, max_train_scans=None)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def loss_fn(scan_logits, slice_logits, batch, cfg):
    w = torch.ones(len(SUBTYPES), device=scan_logits.device); w[0] = cfg["any_w"]
    l_scan = (F.binary_cross_entropy_with_logits(scan_logits, batch["y"], reduction="none") * w).mean()
    m = (batch["mask"] & batch["has_slice_y"][:, None]).float().unsqueeze(-1)
    if m.sum() > 0:
        ls = F.binary_cross_entropy_with_logits(slice_logits, batch["slice_y"], reduction="none") * w
        l_slice = (ls * m).sum() / (m.sum() * len(SUBTYPES))
    else:
        l_slice = scan_logits.new_zeros(())
    return l_scan + cfg["slice_loss_w"] * l_slice


@torch.no_grad()
def predict(model, loader, device, amp=True):
    model.eval()
    out = []
    for b in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits, _ = model(b["x"].to(device, non_blocking=True), b["mask"].to(device))
        out.append(logits.float().cpu())
    return torch.cat(out).numpy()


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="runs")
    ap.add_argument("--set", nargs="*", default=[], help="override defaults, e.g. epochs=2 pretrained=False")
    a = ap.parse_args(argv)
    cfg = {**DEFAULTS, **EXPERIMENTS[a.exp]}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v.lower()) if v.lower() in ("true", "false", "null") or v.replace(".", "").replace("e-", "").isdigit() else v
    cfg.update(exp=a.exp, seed=a.seed, cache=a.cache)
    run_dir = Path(a.out) / f"{a.exp}_s{a.seed}"; run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man = pd.read_csv(Path(a.cache) / "manifest.csv")
    tr = man[(man.dataset == "rsna") & (man.split == "train")]
    if cfg["max_train_scans"]:
        tr = tr.sample(min(len(tr), int(cfg["max_train_scans"])), random_state=a.seed)
    va = man[(man.dataset == "rsna") & (man.split == "val")]
    common = dict(root=a.cache, max_slices=cfg["max_slices"], multiwindow=cfg["multiwindow"], seed=a.seed)
    ds_tr = ScanDataset(tr, train=True, thickness_aug=cfg["thickness_aug"], **common)
    ds_va = ScanDataset(va, train=False, **common)
    kw = dict(num_workers=cfg["workers"], pin_memory=device.type == "cuda", persistent_workers=cfg["workers"] > 0)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(ds_va, batch_size=cfg["batch_size"], shuffle=False, **kw)

    model = ICHNet(cfg["encoder"], cfg["seq"], cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, hist = -1.0, []
    for ep in range(cfg["epochs"]):
        model.train(); ds_tr.epoch = ep
        t0, tot = time.time(), 0.0
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                scan_logits, slice_logits = model(b["x"], b["mask"])
                loss = loss_fn(scan_logits.float(), slice_logits.float(), b, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        logits = predict(model, dl_va, device)
        y = va[SUBTYPES].to_numpy()
        aucs = {s: safe_auc(y[:, i], logits[:, i]) for i, s in enumerate(SUBTYPES)}
        rec = {"epoch": ep, "train_loss": tot / max(len(dl_tr), 1), "val_auc_any": aucs["any"],
               "val_auc_mean": float(np.nanmean(list(aucs.values()))), "sec": time.time() - t0}
        hist.append(rec); print(json.dumps(rec))
        score = rec["val_auc_any"] if np.isfinite(rec["val_auc_any"]) else -rec["train_loss"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, run_dir / "best.pt")
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    (run_dir / "TRAIN_DONE").write_text(str(best))


if __name__ == "__main__":
    main()
