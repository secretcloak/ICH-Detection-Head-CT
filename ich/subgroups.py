"""Failure breakdown by artefact / mimic / image-quality labels, from saved predictions (no retraining).

Reads <run>/predictions.csv for every run of the given experiments (all seeds), the cache manifest (for the CQ500
patient ids, reader votes and fracture flags) and labelling/labels.csv (AI-made labels, see LABELS_README.md).
Sensitivity and specificity use each run's RSNA-validation 90%-sensitivity threshold, as in evaluate.py.

python -m ich.subgroups --runs runs_final runs_dino --cache cache --exps tuned_bilstm dino_bilstm --out results/subgroups"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import auroc, sigmoid, threshold_for_sensitivity


def subgroup_masks(d: pd.DataFrame) -> dict[str, pd.Series]:
    g = {"all scans": pd.Series(True, index=d.index),
         "no artefact": d.artefact == "none", "any artefact": d.artefact != "none",
         "no mimic": d.mimic == "none", "calcification": d.mimic == "calcification",
         "good quality": d.image_quality == "good", "fair or poor quality": d.image_quality != "good"}
    if "any_votes" in d:
        g["unanimous readers"] = d.any_votes.isin([0, 3]); g["2-of-3 readers"] = d.any_votes.isin([1, 2])
    if "fracture" in d:
        g["fracture"] = d.fracture == 1; g["no fracture"] = d.fracture == 0
    return g


def one_run(run: Path, man: pd.DataFrame, labels: pd.DataFrame, split="cq500_thick"):
    p = pd.read_csv(run / "predictions.csv")
    val = p[(p.dataset == "rsna") & (p.split == "val")]
    thr = threshold_for_sensitivity(val["any"].to_numpy(), sigmoid(val["logit_any"].to_numpy()), 0.90)
    extra = [c for c in ("any_votes", "fracture") if c in man]
    d = p[p.split == split].merge(man[["scan_id"] + extra], on="scan_id", how="left") if extra else p[p.split == split].copy()
    d["cq_id"] = d.scan_id.str.rsplit("_", n=1).str[-1].astype(int)
    n0 = len(d); d = d.merge(labels, on="cq_id", how="inner")
    if len(d) < n0:
        print(f"{run.name}: {n0 - len(d)} scans have no label row and are left out")
    d["p"] = sigmoid(d.logit_any.to_numpy()); d["pred"] = d.p >= thr
    rows = []
    for name, m in subgroup_masks(d).items():
        s = d[m]; y = s["any"].to_numpy()
        rows.append({"subgroup": name, "n": len(s), "positives": int(y.sum()), "auroc": auroc(y, s.p.to_numpy()),
                     "sensitivity": float(s.pred[y == 1].mean()) if y.sum() else np.nan,
                     "specificity": float((~s.pred[y == 0]).mean()) if (y == 0).sum() else np.nan})
    fn = d[(d["any"] == 1) & ~d.pred]; fp = d[(d["any"] == 0) & d.pred]
    err = {"run": run.name, "threshold": thr, "false_negatives": len(fn), "fn_with_calcification": int((fn.mimic == "calcification").sum()),
           "fn_with_artefact": int((fn.artefact != "none").sum()), "false_positives": len(fp),
           "fp_with_calcification": int((fp.mimic == "calcification").sum()), "fp_with_artefact": int((fp.artefact != "none").sum())}
    return pd.DataFrame(rows), err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one or more folders holding <exp>_s<seed> runs"); ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", default=str(Path(__file__).resolve().parents[1] / "labelling" / "labels.csv"))
    ap.add_argument("--exps", nargs="+", default=["tuned_bilstm", "dino_bilstm"])
    ap.add_argument("--split", default="cq500_thick"); ap.add_argument("--out", default="subgroups")
    a = ap.parse_args(argv)
    man = pd.read_csv(Path(a.cache) / "manifest.csv"); labels = pd.read_csv(a.labels)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tables, errs = [], []
    for exp in a.exps:
        found = sorted({r for d in a.runs for r in Path(d).rglob(f"{exp}_s[0-9]")
                        if r.is_dir() and (r / "predictions.csv").exists()}, key=lambda r: (r.name, str(r)))
        runs, seen = [], set()
        for r in found:                      # the same run can sit in several datasets: count each seed once
            if r.name in seen:
                print(f"skipping duplicate copy of {r.name}: {r}"); continue
            seen.add(r.name); runs.append(r)
        if not runs:
            print(f"{exp}: no predictions found"); continue
        per = []
        for r in runs:
            t, e = one_run(r, man, labels, a.split); per.append(t.assign(run=r.name)); errs.append({"exp": exp, **e})
        t = pd.concat(per)
        agg = t.groupby("subgroup", sort=False).agg(n=("n", "first"), positives=("positives", "first"),
                                                     auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                                                     sens=("sensitivity", "mean"), spec=("specificity", "mean"))
        tables.append(agg.reset_index().assign(exp=exp, seeds=len(runs)))
    res = pd.concat(tables); res.to_csv(out / "subgroups_by_model.csv", index=False)
    pd.DataFrame(errs).to_csv(out / "error_shares.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(res.to_string(index=False)); print(pd.DataFrame(errs).to_string(index=False))
    # side-by-side AUROC / sens / spec for the first two experiments
    if len(a.exps) >= 2 and res.exp.nunique() >= 2:
        e1, e2 = a.exps[:2]
        w = res[res.exp == e1].merge(res[res.exp == e2], on=["subgroup", "n", "positives"], suffixes=(f"_{e1}", f"_{e2}"))
        w[f"auroc_diff_{e2}_minus_{e1}"] = w[f"auroc_mean_{e2}"] - w[f"auroc_mean_{e1}"]
        w.to_csv(out / f"compare_{e1}_vs_{e2}.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
