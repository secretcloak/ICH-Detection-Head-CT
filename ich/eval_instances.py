"""Instance segmentation evaluation for both routes.

Step 1, validation (cut-offs):   python -m ich.eval_instances --cache cache --run runs_seg/seg_ft_s0 --split val
Step 2, test (scored once):      python -m ich.eval_instances --cache cache --run runs_seg/seg_ft_s0 --split test
Compare two runs on test:        python -m ich.eval_instances --compare runs_seg/seg_ft_s0 runs_seg/maskrcnn_s0

The route is read from the run (a maskrcnn run has 'size' in its config). On validation the cut-offs are searched
on a small grid and the best by F1 at IoU 0.1 is written to <run>/cuts.json; the test step refuses to run without
it, so test data never influence a choice. Test writes <run>/instances_test.json (all scores) and
instances_test_volumes.csv (per-volume counts for bootstrap). Scans of BHSD patients that are also in our RSNA
training or validation split are scored separately ('no_overlap' block): the U-Net encoder was trained on
the former and the classifier was tuned on the latter."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .instances import (f1_from_counts, link_slices, score_dataset, split_label_volume, unet_bleeds_compact,
                        volume_counts)

UNET_GRID = {"p_cut": [0.3, 0.4, 0.5, 0.6, 0.7], "min_diam_mm": [3.0, 5.0, 8.0]}
MRCNN_GRID = {"score_cut": [0.3, 0.5, 0.7, 0.9], "link_iou": [0.05, 0.1, 0.3], "min_diam_mm": [3.0]}


def load_route(run: Path, device):
    cfg = json.loads((run / "config.json").read_text())
    if "size" in cfg:                                     # Mask R-CNN run
        from .maskrcnn import load_maskrcnn
        m, cfg = load_maskrcnn(str(run / "best.pt"), device)
        return "maskrcnn", m, cfg
    from .seg import load_seg_checkpoint
    m, cfg = load_seg_checkpoint(str(run / "best.pt"), device)
    return "unet", m.to(device).eval(), cfg


def predict_all(route, model, cfg, man, cache, device):
    """Raw predictions for every volume, kept compact: U-Net -> (P(bleed) float16, subtype uint8);
    Mask R-CNN -> detections with score >= 0.05. Also the reference bleeds and voxel sizes."""
    from .seg_metrics import predict_volume
    windows = ("brain", "subdural", "bone") if cfg.get("multiwindow", True) else ("brain",)
    out = []
    for _, r in tqdm(man.iterrows(), total=len(man), desc=f"{route} predict", mininterval=30, ncols=100):
        with np.load(Path(cache) / r["npz"]) as z:
            vol, gt, vml, sp = z["vol"], z["mask"], float(z["voxel_ml"]), float(z["spacing"])
        pix = float(np.sqrt(vml * 1000 / sp))
        if route == "unet":
            prob = predict_volume(model, vol, device, windows).astype(np.float32)
            pred = (prob[:, 1:].sum(1).astype(np.float16), (prob[:, 1:].argmax(1) + 1).astype(np.uint8))
        else:
            from .maskrcnn import detect_volume
            pred = detect_volume(model, vol, device, windows)
        out.append({"scan_id": r["scan_id"], "rsna_split": r.get("rsna_split", "unknown"), "pred": pred,
                    "gt_lab": gt, "vml": vml, "pix": pix})
    return out


def bleeds_for(route, item, cuts):
    if route == "unet":
        pb, sub = item["pred"]
        return unet_bleeds_compact(pb, sub, item["vml"], item["pix"], cuts["min_diam_mm"], cuts["p_cut"])
    return link_slices(item["pred"], item["gt_lab"].shape, item["vml"], item["pix"], cuts["score_cut"],
                       cuts["link_iou"], cuts["min_diam_mm"])


def references(items, agnostic=False):
    out = [split_label_volume(it["gt_lab"], it["vml"], it["pix"]) for it in items]
    return [_agnostic(b) for b in out] if agnostic else out


def _agnostic(bleeds):
    """Subtype-agnostic scoring (Seg-CQ500 masks have no subtype): every bleed becomes class 1, and touching
    predicted regions of different subtypes are merged into one bleed, like the reference."""
    if not bleeds:
        return bleeds
    from .instances import Bleed
    from scipy import ndimage
    u = np.zeros_like(bleeds[0].mask)
    score = np.zeros(u.shape, np.float32)
    for b in bleeds:
        u |= b.mask; score[b.mask] = np.maximum(score[b.mask], b.score)
    cc, n = ndimage.label(u, structure=np.ones((3, 3, 3), bool))
    vml = bleeds[0].ml / max(bleeds[0].mask.sum(), 1)
    return [Bleed(1, cc == k, float(score[cc == k].max()), float((cc == k).sum() * vml)) for k in range(1, n + 1)]


def dice_any(preds, items):
    d, inter, tot = [], 0, 0
    for p, it in zip(preds, items):
        pm = np.zeros(it["gt_lab"].shape, bool)
        for b in p:
            pm |= b.mask
        g = it["gt_lab"] > 0; s = pm.sum() + g.sum()
        inter += int((pm & g).sum()); tot += int(s)
        if g.any():
            d.append(2 * (pm & g).sum() / s)
    return {"dice_any_mean": float(np.mean(d)) if d else float("nan"),
            "dice_any_global": 2 * inter / tot if tot else float("nan")}


def search_cuts(route, items):
    grid = UNET_GRID if route == "unet" else MRCNN_GRID
    refs = references(items); rows = []
    for vals in itertools.product(*grid.values()):
        cuts = dict(zip(grid, vals))
        s = score_dataset([(bleeds_for(route, it, cuts), g) for it, g in zip(items, refs)], thr=0.1)
        rows.append({**cuts, "f1": s["all_f1"], "f1_countable": s["countable_f1"], "ap": s["all_ap"]})
    df = pd.DataFrame(rows).sort_values(["f1", "ap"], ascending=False)
    best = {k: float(df.iloc[0][k]) for k in grid}
    return best, df


def bootstrap_f1(vols: pd.DataFrame, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(vols)); f = []
    for _ in range(n):
        f.append(f1_from_counts(vols.iloc[rng.choice(idx, len(idx))]))
    return [float(np.nanpercentile(f, 2.5)), float(np.nanpercentile(f, 97.5))]


def test_scores(route, items, cuts, agnostic=False):
    refs = references(items, agnostic); preds = [bleeds_for(route, it, cuts) for it in items]
    if agnostic:
        preds = [_agnostic(p) for p in preds]
    vols = pd.DataFrame([{"scan_id": it["scan_id"], "rsna_split": it["rsna_split"], **volume_counts(p, g, 0.1)}
                         for it, p, g in zip(items, preds, refs)])
    res = {"cuts": cuts, "all": score_dataset(list(zip(preds, refs)), 0.1), "semantic_from_instances": dice_any(preds, items)}
    res["all"]["f1_ci95"] = bootstrap_f1(vols)
    from .seg_failures import failure_tables
    fails = failure_tables(preds, refs, [it["scan_id"] for it in items], 0.1)
    res["failures"] = fails[2]
    # BHSD patients that are in our RSNA train split (the U-Net encoder trained on them) or val split (used for
    # tuning the classifier) are left out of the no-overlap score
    keep = [i for i, it in enumerate(items) if it["rsna_split"] not in ("train", "val")]
    if len(keep) < len(items):
        res["no_overlap"] = score_dataset([(preds[i], refs[i]) for i in keep], 0.1)
        res["no_overlap"]["f1_ci95"] = bootstrap_f1(vols.iloc[keep])
        res["no_overlap"]["n_excluded_in_rsna_train_or_val"] = len(items) - len(keep)
    return res, vols, fails


def paired_compare(run_a: Path, run_b: Path, n=2000, seed=0, tag="test"):
    """Paired bootstrap over test volumes of the F1 difference (b - a)."""
    a = pd.read_csv(run_a / f"instances_{tag}_volumes.csv"); b = pd.read_csv(run_b / f"instances_{tag}_volumes.csv")
    m = a.merge(b, on="scan_id", suffixes=("_a", "_b"))
    A = m[["tp_a", "n_pred_a", "n_ref_a"]].set_axis(["tp", "n_pred", "n_ref"], axis=1)
    B = m[["tp_b", "n_pred_b", "n_ref_b"]].set_axis(["tp", "n_pred", "n_ref"], axis=1)
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.choice(len(m), len(m)); d.append(f1_from_counts(B.iloc[i]) - f1_from_counts(A.iloc[i]))
    d = np.asarray(d)
    return {"a": run_a.name, "b": run_b.name, "f1_a": f1_from_counts(A), "f1_b": f1_from_counts(B),
            "diff_b_minus_a": f1_from_counts(B) - f1_from_counts(A),
            "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
            "p_two_sided": float(min(1.0, 2 * min((d < 0).mean() + 0.5 * (d == 0).mean(), (d > 0).mean() + 0.5 * (d == 0).mean()))), "n_volumes": len(m)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache"); ap.add_argument("--run"); ap.add_argument("--split", choices=["val", "test"])
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--dataset", choices=["bhsd", "segcq500"], default="bhsd",
                    help="segcq500 = external CQ500 masks (test only, subtype-agnostic, BHSD-validation cut-offs)")
    a = ap.parse_args(argv)
    if a.compare:
        tag = "segcq500" if a.dataset == "segcq500" else "test"
        r = paired_compare(Path(a.compare[0]), Path(a.compare[1]), tag=tag); print(json.dumps(r, indent=2))
        (Path(a.compare[1]) / f"compare_{tag}_vs_{Path(a.compare[0]).name}.json").write_text(json.dumps(r, indent=2))
        return
    run = Path(a.run); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    route, model, cfg = load_route(run, device)
    if a.dataset == "segcq500":
        if a.split != "test":
            raise SystemExit("Seg-CQ500 is an external test set: --split test only")
        man = pd.read_csv(Path(a.cache) / "manifest_segcq500.csv").assign(rsna_split="external")
        if "implausible" in man and man.implausible.any():
            print("left out (implausibly large reference mask):", ", ".join(man.loc[man.implausible, "scan_id"]))
            man = man[~man.implausible]
    else:
        ms = pd.read_csv(Path(a.cache) / "manifest_seg.csv")
        man = ms[ms.split == a.split]
    if a.split == "test" and not (run / "cuts.json").exists():
        raise SystemExit("run --split val first: the cut-offs must come from validation")
    items = predict_all(route, model, cfg, man, a.cache, device)
    if a.split == "val":
        best, grid = search_cuts(route, items)
        grid.to_csv(run / "cuts_grid_val.csv", index=False)
        (run / "cuts.json").write_text(json.dumps(best, indent=2))
        print(grid.head(5).to_string(index=False)); print("chosen cut-offs:", best)
    else:
        cuts = json.loads((run / "cuts.json").read_text())
        agn = a.dataset == "segcq500"
        res, vols, (fail_ref, fail_pred, _) = test_scores(route, items, cuts, agnostic=agn)
        tag = "segcq500" if agn else "test"
        if route == "unet" and not agn:
            from .seg_metrics import evaluate_bhsd
            windows = ("brain", "subdural", "bone") if cfg.get("multiwindow", True) else ("brain",)
            res["semantic"], _ = evaluate_bhsd(model, man, a.cache, device, windows)
        (run / f"instances_{tag}.json").write_text(json.dumps(res, indent=2, default=float))
        vols.to_csv(run / f"instances_{tag}_volumes.csv", index=False)
        fail_ref.to_csv(run / f"failures_{tag}_reference.csv", index=False)
        fail_pred.to_csv(run / f"failures_{tag}_predicted.csv", index=False)
        print("reference bleeds by outcome:", res["failures"]["reference_all"])
        print("predicted bleeds by outcome:", res["failures"]["predicted_all"])
        keys = ("all_f1", "f1_ci95", "all_f1_iou05", "all_ap", "all_pq") + (() if agn else ("countable_f1", "diffuse_f1"))
        print(json.dumps({**{k: res["all"][k] for k in keys}, **res["semantic_from_instances"]}, indent=2, default=float))


if __name__ == "__main__":
    main()
