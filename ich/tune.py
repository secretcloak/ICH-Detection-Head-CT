"""Tune the CNN-BiLSTM on the RSNA validation split only (seed 0), then write ich/tuned.json.

Selection rule, fixed before running: highest best-epoch RSNA-validation AUROC for 'any' (the same number that picks
each run's checkpoint); ties (< 0.002) go to the higher mean subtype AUROC. CQ500 is not evaluated here at all, so the
external test set cannot leak into model selection.

python -m ich.tune --cache cache --out runs"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import train
from .experiments import EXPERIMENTS, TUNING, _P

REFERENCE = "proposed_bilstm"


def summarise(out: Path, names):
    rows = []
    for e in names:
        h = out / f"{e}_s0" / "history.csv"
        if not h.exists():
            continue
        d = pd.read_csv(h); i = int(d["val_auc_any"].idxmax())
        cfg = EXPERIMENTS[e]
        rows.append({"config": e, "best_epoch": int(d.loc[i, "epoch"]) + 1, "epochs": len(d),
                     "val_auc_any": round(float(d.loc[i, "val_auc_any"]), 4),
                     "val_auc_mean": round(float(d.loc[i, "val_auc_mean"]), 4),
                     "train_min": round(float(d["sec"].sum()) / 60, 1),
                     "changes_vs_proposed": json.dumps({k: v for k, v in cfg.items() if _P.get(k, "<unset>") != v})})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="runs")
    ap.add_argument("--configs", nargs="+", default=list(TUNING))
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides for every tuning run (smoke tests only)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    for i, e in enumerate(a.configs, 1):
        if not (out / f"{e}_s0" / "TRAIN_DONE").exists():
            print(f"=== tuning {i}/{len(a.configs)}: {e}", flush=True)
            train.main(["--cache", a.cache, "--exp", e, "--seed", "0", "--out", str(out), "--set", *a.set])
    df = summarise(out, [REFERENCE] + a.configs)
    df["_key"] = df["val_auc_any"].round(3) + 1e-4 * df["val_auc_mean"]
    df = df.sort_values(["val_auc_any", "val_auc_mean"], ascending=False).reset_index(drop=True)
    top = df.iloc[0]
    close = df[df["val_auc_any"] >= top["val_auc_any"] - 0.002]
    winner = close.sort_values("val_auc_mean", ascending=False).iloc[0]["config"]
    df = df.drop(columns="_key")
    td = out / "tuning"; td.mkdir(parents=True, exist_ok=True)
    df.to_csv(td / "tuning_results.csv", index=False)
    (td / "tuning_results.md").write_text(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string())
    overrides = {} if winner == REFERENCE else {k: v for k, v in EXPERIMENTS[winner].items() if _P.get(k, "<unset>") != v}
    rec = {"winner": winner, "overrides": overrides, "rule": "max RSNA-val AUROC(any), seed 0; ties<0.002 -> mean subtype AUROC"}
    for p in (Path(__file__).with_name("tuned.json"), td / "tuned.json"):
        p.write_text(json.dumps(rec, indent=2))
    print(df.to_string(index=False)); print("winner:", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
