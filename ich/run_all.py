"""Run the experiment grid (experiments x seeds), evaluate each run, and aggregate results tables.
Safe to re-run: finished runs are skipped, so you can continue across Kaggle sessions.

python -m ich.run_all --cache cache --out runs --exps core --seeds 0 1 2"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate, train
from .experiments import CORE, EXPERIMENTS, FINAL

KEYS = [("rsna_test", "auroc_any"), ("cq500_thick", "auroc_any"), ("cq500_thin", "auroc_any"),
        ("cq500_thick", "auroc_subtypes_mean"), ("cq500_thick", "sensitivity"), ("cq500_thick", "specificity"),
        ("cq500_thick", "ece_raw"), ("cq500_thick", "ece_temp"), ("cq500_thick", "brier_temp"),
        (None, "auroc_drop_rsna_to_cq500"), (None, "auroc_drop_thick_to_thin"),
        ("localisation", "pointing_game"), ("localisation", "top_slice_hit"), ("latency", "latency_ms_median"),
        ("latency", "latency_cpu_ms_median")]


def aggregate(out: Path):
    rows = []
    for mj in sorted(out.glob("*_s[0-9]*/metrics.json")):
        r = json.loads(mj.read_text())
        row = {"exp": r["exp"], "seed": r["seed"]}
        for blk, k in KEYS:
            v = r.get(k) if blk is None else r.get(blk, {}).get(k)
            row[f"{blk}.{k}" if blk else k] = v
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows); df.to_csv(out / "all_runs.csv", index=False)
    num = df.drop(columns=["seed"]).groupby("exp")
    mean, sd = num.mean(numeric_only=True), num.std(numeric_only=True)
    order = [e for e in EXPERIMENTS if e in mean.index] + [e for e in mean.index if e not in EXPERIMENTS]
    # mean ± sd across seeds; with a single seed only the mean is shown (an sd of 0 would be misleading)
    table = mean.loc[order].round(3).astype(str) + np.where(sd.loc[order].notna(), " ± " + sd.loc[order].round(3).astype(str), "")
    table.insert(0, "n_seeds", num.size().loc[order])
    table.to_csv(out / "summary.csv")
    (out / "summary.md").write_text(table.to_markdown() if hasattr(table, "to_markdown") else table.to_string())
    print(table.to_string())
    return table


def reliability_plot(out: Path, exps, split="cq500_thick"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .metrics import sigmoid
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=1)
    for e in exps:
        f = out / f"{e}_s0" / "predictions.csv"
        if not f.exists(): continue
        d = pd.read_csv(f); d = d[d.split == split]
        T = json.loads((out / f"{e}_s0" / "metrics.json").read_text())["temperature"]
        p = sigmoid(d["logit_any"].to_numpy() / T); y = d["any"].to_numpy()
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).any()]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).any()]
        ax.plot(xs, ys, "o-", label=e)
    ax.set_xlabel("predicted P(haemorrhage), temperature-scaled"); ax.set_ylabel("observed frequency")
    ax.set_title(f"Reliability on {split} (seed 0)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / f"reliability_{split}.png", dpi=150)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="runs")
    ap.add_argument("--exps", nargs="+", default=["core"], help="'core', 'final' (tuned model + its ablations), 'all', or names")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--no-cam", action="store_true")
    a = ap.parse_args(argv)
    groups = {"core": CORE, "final": FINAL, "all": [e for e in EXPERIMENTS if not e.startswith("tune_")]}
    exps = [e for g in a.exps for e in groups.get(g, [g])]
    missing = [e for e in exps if e not in EXPERIMENTS]
    if missing:
        raise SystemExit(f"unknown experiments {missing}; for 'final' run `python -m ich.tune` first")
    out = Path(a.out)
    for seed in a.seeds:                    # seed-major order: one full comparison exists early
        for e in exps:
            rd = out / f"{e}_s{seed}"
            if not (rd / "TRAIN_DONE").exists():
                print(f"=== train {e} seed {seed}")
                train.main(["--cache", a.cache, "--exp", e, "--seed", str(seed), "--out", str(out), "--set", *a.set])
            if not (rd / "metrics.json").exists():
                print(f"=== evaluate {e} seed {seed}")
                evaluate.main(["--run", str(rd), "--cache", a.cache] + (["--no-cam"] if a.no_cam else []))
    aggregate(out)
    reliability_plot(out, list(dict.fromkeys(["cnn_baseline", "mw_cnn", "proposed_bilstm", *exps]))[:8])


if __name__ == "__main__":
    main()
