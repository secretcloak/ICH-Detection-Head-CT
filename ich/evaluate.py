"""Evaluate a trained run on RSNA test (internal) and CQ500 (external, thick and thin series).

python -m ich.evaluate --run runs/proposed_bilstm_s0"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import SUBTYPES
from .dataset import ScanDataset
from .metrics import (auroc, auroc_ci, brier, ece, fit_temperature, sens_spec, sigmoid,
                      threshold_for_sensitivity)
from .models import build_model
from .train import predict


def load_run(run: Path, device):
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg, pretrained=False).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    return model, cfg


def loader(df, cfg, cache):
    ds = ScanDataset(df, cache, train=False, max_slices=cfg["max_slices"], multiwindow=cfg["multiwindow"])
    return ds, DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["workers"])


def block_metrics(y, logit, T, thr, boot=True):
    """All scan-level metrics for one dataset. y, logit: (N,6)."""
    p_any = sigmoid(logit[:, 0]); p_cal = sigmoid(logit[:, 0] / T)
    out = {"n": int(len(y)), "prevalence": float(y[:, 0].mean()),
           "auroc_any": auroc(y[:, 0], p_any),
           "auroc_subtypes_mean": float(np.nanmean([auroc(y[:, i], logit[:, i]) for i in range(1, 6)])),
           **{f"auroc_{s}": auroc(y[:, i], logit[:, i]) for i, s in enumerate(SUBTYPES) if i},
           "ece_raw": ece(y[:, 0], p_any), "ece_temp": ece(y[:, 0], p_cal),
           "brier_raw": brier(y[:, 0], p_any), "brier_temp": brier(y[:, 0], p_cal)}
    out["sensitivity"], out["specificity"] = sens_spec(y[:, 0], p_any, thr)
    if boot:
        out["auroc_any_ci"] = auroc_ci(y[:, 0], p_any)
    return out


def subgroup_metrics(df, logit, thr):
    """CQ500 subgroups: scanner, slice spacing, reader agreement, mimics/artefacts (if labelled)."""
    df = df.reset_index(drop=True).copy()
    df["p"] = sigmoid(logit[:, 0])
    df["spacing_bin"] = pd.cut(df["spacing"], [0, 1.5, 3.5, 6, 100], labels=["<=1.5mm", "1.5-3.5mm", "3.5-6mm", ">6mm"])
    df["scanner"] = df["manufacturer"].fillna("?") + " " + df["model"].fillna("")
    if "any_votes" in df:
        df["agreement"] = np.where(df["any_votes"].isin([0, 3]), "unanimous", "2-of-3")
    rows = []
    for col in [c for c in ("scanner", "spacing_bin", "agreement", "fracture", "artefact", "mimic") if c in df]:
        for g, d in df.groupby(col, observed=True):
            se, sp = sens_spec(d["any"].to_numpy(), d["p"].to_numpy(), thr)
            rows.append({"group": col, "value": str(g), "n": len(d), "pos": int(d["any"].sum()),
                         "auroc": auroc(d["any"].to_numpy(), d["p"].to_numpy()), "sensitivity": se, "specificity": sp,
                         "ece": ece(d["any"].to_numpy(), d["p"].to_numpy())})
    return pd.DataFrame(rows)


from .infer import last_conv  # noqa: E402


def localisation(model, cfg, df, boxes, cache, device, img_size=224):
    """Grad-CAM pointing game on CQ500 slices with BHX boxes: a hit if the CAM peak of the 'any' slice logit
    falls inside a box. Also reports whether the model's top-scoring slice is one of the boxed slices."""
    layer = last_conv(model)
    if layer is None or boxes is None or boxes.empty:
        return {}
    acts = {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    hits = n = top_hit = n_scans = 0
    ds, _ = loader(df, cfg, cache)
    by_sop = boxes.groupby("sop_uid")
    sop_set = set(boxes["sop_uid"])
    from tqdm.auto import tqdm
    for i in tqdm(range(len(ds)), desc="Grad-CAM localisation", mininterval=30, ncols=100):
        z = np.load(Path(cache) / df.iloc[i]["npz"])
        sops = z["sop_uids"]
        src_size = int(z["orig_size"]) if "orig_size" in z else 512
        if len(sops) > cfg["max_slices"]:
            continue                             # slices were averaged; boxes no longer map 1:1
        boxed = [k for k, s in enumerate(sops) if s in sop_set]
        if not boxed:
            continue
        b = ds[i]
        x = b["x"][None].to(device); mask = b["mask"][None].to(device)
        x.requires_grad_(False)
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            _, sl = model(x, mask)
            a = acts["a"]; a.retain_grad()
            n_scans += 1
            top_hit += int(int(sl[0, : len(sops), 0].argmax()) in boxed)
            for k in boxed:
                model.zero_grad(set_to_none=True)
                if a.grad is not None:
                    a.grad = None
                sl[0, k, 0].backward(retain_graph=True)
                g = a.grad[k]; w = g.mean((1, 2), keepdim=True)
                cam = torch.relu((w * a[k]).sum(0)).detach()
                cam = torch.nn.functional.interpolate(cam[None, None], size=(img_size, img_size), mode="bilinear")[0, 0]
                yy, xx = np.unravel_index(int(cam.argmax()), cam.shape)
                sc = img_size / src_size
                inside = any(r.x * sc <= xx <= (r.x + r.w) * sc and r.y * sc <= yy <= (r.y + r.h) * sc
                             for r in by_sop.get_group(sops[k]).itertuples())
                hits += int(inside); n += 1
    h1.remove()
    return {"pointing_game": hits / n if n else np.nan, "n_boxed_slices": n,
            "top_slice_hit": top_hit / n_scans if n_scans else np.nan, "n_scans": n_scans}


def latency(model, ds, device, n=30):
    """Median wall time of one forward pass for one whole scan (batch 1, after 3 warm-up scans)."""
    ts = []
    model.eval()
    with torch.no_grad():
        for i in range(min(n + 3, len(ds))):
            b = ds[i]; x = b["x"][None].to(device); m = b["mask"][None].to(device)
            if device.type == "cuda": torch.cuda.synchronize()
            t = time.perf_counter(); model(x, m)
            if device.type == "cuda": torch.cuda.synchronize()
            if i >= 3: ts.append(time.perf_counter() - t)
    return {"latency_ms_median": 1000 * float(np.median(ts)) if ts else np.nan, "device": device.type}


def measure_latency(model, ds, device):
    """GPU latency (if available) plus CPU latency with 4 threads, which matters for hospitals without a GPU."""
    out = latency(model, ds, device)
    if device.type == "cuda":
        import copy
        cpu_model = copy.deepcopy(model).cpu(); torch.set_num_threads(4)
        out["latency_cpu_ms_median"] = latency(cpu_model, ds, torch.device("cpu"), n=10)["latency_ms_median"]
        out["cpu_threads"] = 4
        del cpu_model
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--cache", default=None)
    ap.add_argument("--target-sens", type=float, default=0.90)
    ap.add_argument("--no-cam", action="store_true")
    ap.add_argument("--latency-only", action="store_true", help="only (re)measure latency into an existing metrics.json")
    a = ap.parse_args(argv)
    run = Path(a.run); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(run, device)
    cache = a.cache or cfg["cache"]
    if a.latency_only:
        man = pd.read_csv(Path(cache) / "manifest.csv")
        ds, _ = loader(man[(man.dataset == "rsna") & (man.split == "test")], cfg, cache)
        res = json.loads((run / "metrics.json").read_text()); res["latency"] = measure_latency(model, ds, device)
        (run / "metrics.json").write_text(json.dumps(res, indent=2, default=float)); print(run.name, res["latency"])
        return
    man = pd.read_csv(Path(cache) / "manifest.csv")
    sets = {"rsna_val": man[(man.dataset == "rsna") & (man.split == "val")],
            "rsna_test": man[(man.dataset == "rsna") & (man.split == "test")],
            "cq500_thick": man[man.split == "cq500_thick"], "cq500_thin": man[man.split == "cq500_thin"]}
    logits = {}
    preds = []
    for k, df in sets.items():
        if len(df):
            _, dl = loader(df, cfg, cache)
            logits[k] = predict(model, dl, device, desc=f"predict {k}")
            preds.append(df[["scan_id", "dataset", "split"] + SUBTYPES].assign(
                **{f"logit_{s}": logits[k][:, i] for i, s in enumerate(SUBTYPES)}))
    yv = sets["rsna_val"][SUBTYPES].to_numpy()
    T = fit_temperature(logits["rsna_val"][:, 0], yv[:, 0])
    thr = threshold_for_sensitivity(yv[:, 0], sigmoid(logits["rsna_val"][:, 0]), a.target_sens)
    res = {"exp": cfg["exp"], "seed": cfg["seed"], "temperature": T, "threshold": thr}
    for k in ("rsna_test", "cq500_thick", "cq500_thin"):
        if k in logits:
            res[k] = block_metrics(sets[k][SUBTYPES].to_numpy(), logits[k], T, thr)
    if "cq500_thick" in res:
        res["auroc_drop_rsna_to_cq500"] = res["rsna_test"]["auroc_any"] - res["cq500_thick"]["auroc_any"]
        subgroup_metrics(sets["cq500_thick"], logits["cq500_thick"], thr).to_csv(run / "subgroups_cq500_thick.csv", index=False)
    if "cq500_thin" in res:
        res["auroc_drop_thick_to_thin"] = res["cq500_thick"]["auroc_any"] - res["cq500_thin"]["auroc_any"]
    bp = Path(cache) / "cq500_boxes.csv"
    if not a.no_cam and bp.exists() and "cq500_thick" in sets:
        res["localisation"] = localisation(model, cfg, sets["cq500_thick"].reset_index(drop=True),
                                           pd.read_csv(bp), cache, device)
    ds, _ = loader(sets["rsna_test"], cfg, cache)
    res["latency"] = measure_latency(model, ds, device)
    pd.concat(preds).to_csv(run / "predictions.csv", index=False)
    (run / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
