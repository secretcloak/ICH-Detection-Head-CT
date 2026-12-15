"""Your own artefact / mimic labels for CQ500 (the original data contribution).

1) sheets : make one contact-sheet PNG per CQ500 scan (brain window + bone window) and two blank label CSVs,
            one per annotator.
      python scripts/labelling.py sheets --cache cache --out labelling
2) Both students label independently in labelling/labels_A.csv and labels_B.csv (do NOT look at each other's).
3) kappa  : inter-annotator agreement (Cohen's kappa) per column, and a list of disagreements to adjudicate.
      python scripts/labelling.py kappa --out labelling
4) merge  : after you resolve disagreements together in labelling/adjudicated.csv, this writes
            labelling/artefact_labels.csv, which preprocess.py cq500 --artefacts ... merges into the manifest.
      python scripts/labelling.py merge --out labelling
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

COLUMNS = {
    "artefact": "none | streak_beam_hardening | motion | metal | noise | other",
    "mimic": "none | calcification | postop_change | tumour_or_mass | dense_vessel_or_dural | other",
    "image_quality": "good | fair | poor",
}


def sheet(vol: np.ndarray, cols=8) -> np.ndarray:
    idx = np.linspace(0, len(vol) - 1, min(len(vol), 32)).astype(int)
    def win(x, c, w): return (np.clip((x - (c - w / 2)) / w, 0, 1) * 255).astype(np.uint8)
    tiles = []
    for k in idx:
        t = np.concatenate([win(vol[k], 40, 80), win(vol[k], 600, 2800)], 0)
        t = cv2.resize(t, (160, 320)); cv2.putText(t, str(k), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sheets", "kappa", "merge"])
    ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="labelling")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    if a.cmd == "sheets":
        man = pd.read_csv(Path(a.cache) / "manifest.csv"); m = man[man.split == "cq500_thick"]
        (out / "sheets").mkdir(exist_ok=True)
        ids = []
        for _, r in m.iterrows():
            cq = int(r.scan_id.rsplit("_", 1)[1]); ids.append(cq)
            cv2.imwrite(str(out / "sheets" / f"cq500_{cq:03d}.png"), sheet(np.load(Path(a.cache) / r.npz)["vol"]))
        blank = pd.DataFrame({"cq_id": sorted(ids), **{c: "" for c in COLUMNS}, "notes": ""})
        for who in ("A", "B"):
            blank.to_csv(out / f"labels_{who}.csv", index=False)
        (out / "GUIDE.txt").write_text("Label from the sheets/ images (top: brain window, bottom: bone window).\n"
                                       "Do not look at the bleed labels while labelling (avoids bias).\nAllowed values:\n" +
                                       "\n".join(f"  {k}: {v}" for k, v in COLUMNS.items()) + "\n")
        print(f"{len(ids)} sheets in {out/'sheets'}")
    elif a.cmd == "kappa":
        A, B = pd.read_csv(out / "labels_A.csv"), pd.read_csv(out / "labels_B.csv")
        j = A.merge(B, on="cq_id", suffixes=("_A", "_B")); rows = []
        for c in COLUMNS:
            x, y = j[f"{c}_A"].fillna("none").astype(str), j[f"{c}_B"].fillna("none").astype(str)
            rows.append({"column": c, "n": len(j), "raw_agreement": float((x == y).mean()),
                         "cohen_kappa": float(cohen_kappa_score(x, y)) if len(set(x) | set(y)) > 1 else 1.0})
        pd.DataFrame(rows).to_csv(out / "agreement.csv", index=False); print(pd.DataFrame(rows))
        dis = j[np.any([j[f"{c}_A"].astype(str) != j[f"{c}_B"].astype(str) for c in COLUMNS], axis=0)]
        dis.to_csv(out / "to_adjudicate.csv", index=False)
        print(f"{len(dis)} scans to adjudicate -> {out/'to_adjudicate.csv'}; write final labels to adjudicated.csv")
    else:
        A = pd.read_csv(out / "labels_A.csv")
        adj = pd.read_csv(out / "adjudicated.csv") if (out / "adjudicated.csv").exists() else pd.DataFrame(columns=A.columns)
        final = pd.concat([adj[A.columns], A[~A.cq_id.isin(adj.cq_id)]]).sort_values("cq_id")
        final["artefact"] = final["artefact"].fillna("none"); final["mimic"] = final["mimic"].fillna("none")
        final.to_csv(out / "artefact_labels.csv", index=False); print(f"wrote {out/'artefact_labels.csv'}")
        mp = Path(a.cache) / "manifest.csv"
        if mp.exists():   # merge straight into the manifest so evaluation/failure analysis can use it
            man = pd.read_csv(mp).drop(columns=[c for c in list(COLUMNS) + ["notes", "cq_id"] if c in pd.read_csv(mp, nrows=0).columns])
            man["cq_id"] = pd.to_numeric(man["scan_id"].str.extract(r"^cq500_\w+?_(\d+)$")[0], errors="coerce")
            man = man.merge(final.drop(columns=["notes"]), on="cq_id", how="left")
            man.to_csv(mp, index=False); print(f"merged into {mp}")


if __name__ == "__main__":
    main()
