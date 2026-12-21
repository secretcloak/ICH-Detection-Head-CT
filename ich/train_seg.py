"""Train the segmentation decoder (and optionally fine-tune the encoder) starting from a trained classifier.

python -m ich.train_seg --cache cache --runs runs --exp seg_frozen --seed 0 --out runs_seg

Experiments (all warm-started from runs/<init_exp>_s<seed>/best.pt, default tuned_bilstm):
  seg_frozen   encoder frozen, only the decoder learns (what the classifier's features already know)
  seg_ft       decoder alone for `freeze_encoder_epochs`, then the encoder too at lr * enc_lr_mult
  seg_mtl_*    as seg_ft, plus RSNA classification batches (scan + slice BCE) alternating with BHSD batches,
               total loss = L_cls + lambda * L_seg, so the classifier keeps (or gains) accuracy
Selection inside a run: best BHSD-validation Dice(any). RSNA-validation AUROC(any) is logged every epoch so the
classification cost of fine-tuning is visible. CQ500 is never used here."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from .data import SUBTYPES
from .dataset import ScanDataset
from .seg import SliceSegDataset, from_classifier_checkpoint
from .seg_metrics import evaluate_bhsd, seg_loss
from .train import loss_fn as cls_loss_fn, predict, safe_auc, set_seed

SEG_DEFAULTS = dict(init_exp="tuned_bilstm", epochs=12, batch_size=16, lr=1e-3, enc_lr_mult=0.1,
                    weight_decay=1e-4, freeze_encoder_epochs=99, steps_per_epoch=400, bleed_share=0.5,
                    dice_w=1.0, ce_w=1.0, mtl_lambda=0.0, cls_batch_size=4, workers=4, dec_dropout=0.1)
SEG_EXPERIMENTS = {
    "seg_frozen": dict(),
    "seg_ft": dict(freeze_encoder_epochs=4),
    "seg_mtl_l1": dict(freeze_encoder_epochs=4, mtl_lambda=1.0),
    "seg_mtl_l05": dict(freeze_encoder_epochs=4, mtl_lambda=0.5),
}


def parse_set(kvs):
    out = {}
    for kv in kvs:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _forever(dl):
    """Endless stream of batches, reshuffled every pass (itertools.cycle would replay the first pass)."""
    while True:
        yield from dl


def rsna_val_auc(model, dl, y, device):
    logits = predict(model, dl, device, desc="RSNA val")
    return safe_auc(y[:, 0], logits[:, 0]), float(np.nanmean([safe_auc(y[:, i], logits[:, i]) for i in range(len(SUBTYPES))]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--runs", required=True, help="classifier runs dir")
    ap.add_argument("--exp", required=True, choices=list(SEG_EXPERIMENTS)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs_seg"); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no-rsna", action="store_true", help="skip RSNA validation (smoke tests)")
    a = ap.parse_args(argv)
    sc = {**SEG_DEFAULTS, **SEG_EXPERIMENTS[a.exp], **parse_set(a.set)}
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(a.out) / f"{a.exp}_s{a.seed}"; run_dir.mkdir(parents=True, exist_ok=True)

    src = Path(a.runs) / f"{sc['init_exp']}_s{a.seed}" / "best.pt"
    model, cfg = from_classifier_checkpoint(str(src), dec_dropout=sc["dec_dropout"])
    model.to(device)
    cfg = {**cfg, **{f"seg_{k}": v for k, v in sc.items()}, "seg_exp": a.exp, "seg_seed": a.seed, "seg_init": str(src),
           "dec_dropout": sc["dec_dropout"]}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    windows = ("brain", "subdural", "bone") if cfg["multiwindow"] else ("brain",)
    print(f"{a.exp} s{a.seed}: warm start from {src}", flush=True)

    ms = pd.read_csv(Path(a.cache) / "manifest_seg.csv")
    ds_tr = SliceSegDataset(ms[ms.split == "train"], a.cache, train=True, multiwindow=cfg["multiwindow"], seed=a.seed)
    va = ms[ms.split == "val"]
    sampler = WeightedRandomSampler(ds_tr.sample_weights(sc["bleed_share"]), sc["steps_per_epoch"] * sc["batch_size"],
                                    replacement=True, generator=torch.Generator().manual_seed(a.seed))
    kw = dict(num_workers=sc["workers"], pin_memory=device.type == "cuda", persistent_workers=sc["workers"] > 0)
    dl_tr = DataLoader(ds_tr, batch_size=sc["batch_size"], sampler=sampler, drop_last=True, **kw)
    print(f"BHSD: {len(ds_tr)} training slices ({ds_tr.is_bleed.mean():.0%} with bleed), {len(va)} validation volumes",
          flush=True)

    man = pd.read_csv(Path(a.cache) / "manifest.csv") if (Path(a.cache) / "manifest.csv").exists() else None
    use_rsna = man is not None and not a.no_rsna
    common = dict(root=a.cache, max_slices=cfg["max_slices"], multiwindow=cfg["multiwindow"], seed=a.seed)
    if use_rsna:
        rva = man[(man.dataset == "rsna") & (man.split == "val")]
        dl_rva = DataLoader(ScanDataset(rva, train=False, **common), batch_size=cfg["batch_size"], shuffle=False, **kw)
        y_rva = rva[SUBTYPES].to_numpy()
        auc0 = rsna_val_auc(model, dl_rva, y_rva, device)
        print(f"RSNA val AUROC before segmentation training: any {auc0[0]:.4f}, mean {auc0[1]:.4f}", flush=True)
    mtl = sc["mtl_lambda"] > 0 and man is not None
    if mtl:
        rtr = man[(man.dataset == "rsna") & (man.split == "train")]
        ds_rtr = ScanDataset(rtr, train=True, thickness_aug=cfg["thickness_aug"], **common)
        dl_rtr = DataLoader(ds_rtr, batch_size=sc["cls_batch_size"], shuffle=True, drop_last=True, **kw)
        cls_iter = _forever(dl_rtr)

    enc_ids = {id(p) for p in model.encoder.parameters()}
    dec_params = [p for p in model.decoder.parameters()]
    head_params = [p for n, p in model.base.named_parameters() if id(p) not in enc_ids]   # seq + heads (mtl only)
    groups = [{"params": dec_params, "lr": sc["lr"]},
              {"params": list(model.encoder.parameters()), "lr": sc["lr"] * sc["enc_lr_mult"]}]
    if mtl:
        groups.append({"params": head_params, "lr": sc["lr"] * sc["enc_lr_mult"]})
    opt = torch.optim.AdamW(groups, weight_decay=sc["weight_decay"])
    total = sc["epochs"] * sc["steps_per_epoch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, hist = -1.0, []
    for ep in range(sc["epochs"]):
        enc_train = ep >= sc["freeze_encoder_epochs"]
        for p in model.encoder.parameters():
            p.requires_grad_(enc_train)
        for p in head_params:
            p.requires_grad_(mtl and enc_train)
        model.train(); ds_tr.epoch = ep
        if not enc_train:
            model.base.eval()                 # frozen encoder keeps its BatchNorm statistics
        t0, tot_s, tot_c = time.time(), 0.0, 0.0
        bar = tqdm(dl_tr, desc=f"{a.exp} s{a.seed} ep{ep + 1}/{sc['epochs']}" + ("" if enc_train else " (encoder frozen)"),
                   mininterval=30, file=sys.stdout, ncols=100)
        for b in bar:
            x, m = b["x"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                ls = seg_loss(model.segment(x), m, sc["dice_w"], sc["ce_w"])
                loss = ls if not mtl else sc["mtl_lambda"] * ls
                if mtl and enc_train:
                    cb = {k: v.to(device, non_blocking=True) for k, v in next(cls_iter).items()}
                    s_log, sl_log = model(cb["x"], cb["mask"])
                    lc = cls_loss_fn(s_log.float(), sl_log.float(), cb, cfg)
                    loss = loss + lc; tot_c += lc.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot_s += ls.item(); bar.set_postfix(seg=f"{ls.item():.3f}", refresh=False)
        summ, _ = evaluate_bhsd(model, va, a.cache, device, windows, progress=False)
        rec = {"epoch": ep, "encoder_trained": enc_train, "seg_loss": tot_s / sc["steps_per_epoch"],
               "cls_loss": tot_c / sc["steps_per_epoch"] if mtl and enc_train else None,
               "val_dice_any": summ["dice_any"], "val_dice_subtypes_mean": summ["dice_subtypes_mean"],
               "val_ml_abs_err_median": summ["ml_abs_err_median"], "sec": time.time() - t0}
        if use_rsna and (enc_train or ep == 0):
            rec["rsna_val_auc_any"], rec["rsna_val_auc_mean"] = rsna_val_auc(model, dl_rva, y_rva, device)
        elif use_rsna:
            rec["rsna_val_auc_any"], rec["rsna_val_auc_mean"] = auc0
        hist.append(rec); print(json.dumps(rec), flush=True)
        score = rec["val_dice_any"] if np.isfinite(rec["val_dice_any"]) else -rec["seg_loss"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, run_dir / "best.pt")
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    if use_rsna:
        (run_dir / "rsna_val_before.json").write_text(json.dumps({"auc_any": auc0[0], "auc_mean": auc0[1]}))
    (run_dir / "TRAIN_DONE").write_text(str(best))


if __name__ == "__main__":
    main()
