"""Paired comparison of two experiments on the SAME scans (fairer than comparing two separate CIs).

For each seed present in both, a paired bootstrap over scans gives the distribution of
AUROC(B) - AUROC(A); we report the mean difference, 95% CI and the fraction of resamples where B <= A.

python -m ich.compare --runs runs --a abl_no_sequence --b proposed_bilstm --split cq500_thick"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def paired_bootstrap(y, pa, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--split", default="cq500_thick"); ap.add_argument("--label", default="any")
    a = ap.parse_args(argv); rows = []
    for ra in sorted(Path(a.runs).glob(f"{a.a}_s*")):
        seed = ra.name.rsplit("_s", 1)[1]; rb = Path(a.runs) / f"{a.b}_s{seed}"
        if not (rb / "predictions.csv").exists():
            continue
        A = pd.read_csv(ra / "predictions.csv"); B = pd.read_csv(rb / "predictions.csv")
        A, B = A[A.split == a.split], B[B.split == a.split]
        m = A.merge(B, on="scan_id", suffixes=("_a", "_b"))
        mean, lo, hi, p = paired_bootstrap(m[f"{a.label}_a"].to_numpy(), m[f"logit_{a.label}_a"].to_numpy(),
                                           m[f"logit_{a.label}_b"].to_numpy())
        rows.append({"seed": seed, "delta_auroc(B-A)": mean, "ci_low": lo, "ci_high": hi, "p_B_not_better": p})
    df = pd.DataFrame(rows); print(f"B={a.b} vs A={a.a} on {a.split}\n", df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
