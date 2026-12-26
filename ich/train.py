"""Train one experiment with one seed.

python -m ich.train --cache cache --exp proposed_bilstm --seed 0 --out runs"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import SUBTYPES
from .dataset import ScanDataset
from .experiments import EXPERIMENTS
from .models import build_model

DEFAULTS = dict(encoder="resnet18", seq="bilstm", multiwindow=True, thickness_aug=True, pretrained=True,
                epochs=8, batch_size=4, lr=3e-4, weight_decay=1e-4, max_slices=40, workers=4,
                slice_loss_w=1.0, any_w=2.0, max_train_scans=None,
                # sequence-model capacity (tuned on RSNA validation only)
                hidden=256, dropout=0.3, seq_layers=2,
                # two-stage training: start from a trained slice-CNN run, optionally freeze it, and give the new
                # sequence/head layers a larger learning rate. init_exp=None trains everything from ImageNet.
                init_exp=None, runs_dir=None, freeze_encoder_epochs=0, head_lr_mult=1.0,
                # layer-wise learning-rate decay for transformer encoders: block i of L gets lr * llrd**(L+1-i)
                # (Clark et al., 2020; Bao et al., 2022). None = one learning rate for the whole encoder.
                llrd=None)


def param_groups(model, cfg):
    """Optimiser groups: encoder (one group, or one per depth with layer-wise decay) + everything else at
    lr * head_lr_mult. Returns (groups, max_lrs)."""
    enc = list(model.encoder.parameters()); enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    if cfg.get("llrd") and hasattr(model.encoder, "layer_groups"):
        layers = model.encoder.layer_groups(); n = len(layers)
        lrs = [cfg["lr"] * cfg["llrd"] ** (n - 1 - i) for i in range(n)]
        groups = [{"params": g, "lr": lr} for g, lr in zip(layers, lrs)]
    else:
        lrs, groups = [cfg["lr"]], [{"params": enc, "lr": cfg["lr"]}]
    groups.append({"params": rest, "lr": cfg["lr"] * cfg["head_lr_mult"]})
    return groups, lrs + [cfg["lr"] * cfg["head_lr_mult"]]


def warm_start(model, cfg, seed, device):
    """Load encoder/projection/heads from runs/<init_exp>_s<seed>/best.pt (same seed). The sequence model, which the
    slice CNN does not have, keeps its fresh initialisation. Returns the list of loaded parameter names."""
    src = Path(cfg["runs_dir"]) / f"{cfg['init_exp']}_s{seed}" / "best.pt"
    if not src.exists():
        raise FileNotFoundError(f"warm start needs {src}; train {cfg['init_exp']} seed {seed} first")
    sd = torch.load(src, map_location=device, weights_only=False)["model"]
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith("seq.")}
    model.load_state_dict(keep, strict=False)
    print(f"warm start from {src}: loaded {len(keep)}/{len(own)} tensors", flush=True)
    return list(keep)


def set_encoder_trainable(model, trainable: bool):
    for p in model.encoder.parameters():
        p.requires_grad_(trainable)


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
def predict(model, loader, device, amp=True, desc="predict"):
    model.eval()
    out = []
    for b in tqdm(loader, desc=desc, mininterval=30, file=sys.stdout, ncols=100, leave=False):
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
    cfg["runs_dir"] = cfg["runs_dir"] or a.out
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

    model = build_model(cfg).to(device)
    if cfg["init_exp"]:
        warm_start(model, cfg, a.seed, device)
    groups, lrs = param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, hist = -1.0, []
    for ep in range(cfg["epochs"]):
        frozen = ep < cfg["freeze_encoder_epochs"]
        set_encoder_trainable(model, not frozen)
        model.train(); ds_tr.epoch = ep
        if frozen:
            model.encoder.eval()             # keep the warm-started BatchNorm statistics while frozen
        t0, tot = time.time(), 0.0
        bar = tqdm(dl_tr, desc=f"{a.exp} s{a.seed} ep{ep + 1}/{cfg['epochs']}" + (" (encoder frozen)" if frozen else ""),
                   mininterval=30, file=sys.stdout, dynamic_ncols=False, ncols=100)
        for b in bar:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                scan_logits, slice_logits = model(b["x"], b["mask"])
                loss = loss_fn(scan_logits.float(), slice_logits.float(), b, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            bar.set_postfix(loss=f"{loss.item():.3f}", refresh=False)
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
