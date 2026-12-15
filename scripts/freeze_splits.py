"""Freeze the evaluation splits for the interim submission: writes splits/frozen_splits.csv (scan -> split,
patient) and its SHA-256, and checks that no patient appears in more than one split.
Later runs can verify they use the same splits with --check.

python scripts/freeze_splits.py --cache cache            # freeze
python scripts/freeze_splits.py --cache cache --check    # verify nothing changed"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="splits")
ap.add_argument("--check", action="store_true"); a = ap.parse_args()
m = pd.read_csv(Path(a.cache) / "manifest.csv")
f = m[["scan_id", "dataset", "split", "patient_id", "any"]].sort_values("scan_id").reset_index(drop=True)
leak = f[f.dataset == "rsna"].groupby("patient_id")["split"].nunique()
assert (leak <= 1).all(), f"patient leakage across splits: {list(leak[leak > 1].index)[:5]}"
csv = f.to_csv(index=False).encode(); h = hashlib.sha256(csv).hexdigest()
out = Path(a.out); out.mkdir(exist_ok=True)
if a.check:
    old = (out / "frozen_splits.sha256").read_text().split()[0]
    print("splits unchanged" if old == h else "SPLITS CHANGED since freezing!"); sys.exit(0 if old == h else 1)
(out / "frozen_splits.csv").write_bytes(csv); (out / "frozen_splits.sha256").write_text(f"{h}  frozen_splits.csv\n")
print(f.groupby(["dataset", "split"]).agg(scans=("scan_id", "size"), patients=("patient_id", "nunique"),
                                         positive=("any", "sum")).to_string())
print("no patient appears in two RSNA splits; sha256", h)
