"""AI-assisted pre-labelling of artefacts and image quality on CQ500 (thick series).

Computes simple, documented image measurements per scan and turns them into DRAFT labels. These are NOT radiologist
labels and NOT the students' own reads: every row carries label_source so the report can say exactly how each label
was made. scripts/labelling.py then uses the same columns (artefact, mimic, image_quality).

Measurements (inside a head mask, HU volume):
  metal_frac      fraction of head voxels > 2500 HU (dental fillings, clips, coils)      -> artefact = metal
  noise_hu        robust SD (1.4826*MAD) of the residual after a 3x3 median filter, in brain tissue (0-80 HU)
  streak_frac     fraction of brain-tissue-window voxels in long dark/bright runs next to dense bone (beam hardening)
  dense_foci      number of 3D connected 100-1000 HU blobs inside the brain (calcification / dense-vessel candidates)
  z_jump          median slice-to-slice mean-HU jump normalised by in-slice SD (crude motion / misregistration cue)

python scripts/auto_label.py --cache cache --out labelling"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from tqdm.auto import tqdm


def measures(vol: np.ndarray) -> dict:
    vol = vol.astype(np.float32)
    head = ndi.binary_fill_holes(vol > -300, structure=np.ones((1, 3, 3)))
    skull = vol > 300
    inner = head & ~ndi.binary_dilation(skull, iterations=3) & ndi.binary_erosion(head, iterations=8)
    tissue = inner & (vol > 0) & (vol < 80)
    nh = max(int(head.sum()), 1)
    metal_frac = float((head & (vol > 2500)).sum() / nh)
    med = ndi.median_filter(vol, size=(1, 3, 3))
    r = (vol - med)[tissue]
    noise = float(1.4826 * np.median(np.abs(r - np.median(r)))) if r.size > 100 else np.nan
    # beam hardening: very dark (<-20 HU) or bright (>90 HU) voxels in the brain interior next to thick bone
    near_bone = inner & ndi.binary_dilation(skull, iterations=12)
    nb = max(int(near_bone.sum()), 1)
    streak_frac = float((near_bone & ((vol < -20) | ((vol > 90) & (vol < 300)))).sum() / nb)
    lab, n = ndi.label(inner & (vol > 100) & (vol < 1000))
    sizes = ndi.sum(np.ones_like(vol), lab, index=np.arange(1, n + 1)) if n else np.array([])
    dense_foci = int(((sizes >= 3) & (sizes <= 2000)).sum())
    means = np.array([vol[k][tissue[k]].mean() if tissue[k].sum() > 500 else np.nan for k in range(len(vol))])
    sds = np.array([vol[k][tissue[k]].std() if tissue[k].sum() > 500 else np.nan for k in range(len(vol))])
    jumps = np.abs(np.diff(means)) / np.maximum(sds[1:], 1)
    z_jump = float(np.nanmedian(jumps)) if np.isfinite(jumps).any() else np.nan
    return dict(metal_frac=metal_frac, noise_hu=noise, streak_frac=streak_frac, dense_foci=dense_foci, z_jump=z_jump,
                n_slices=len(vol))


def draft_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Thresholds are set from the distribution on CQ500 itself (upper tail), so they flag outliers, not truths."""
    q = lambda c, p: float(np.nanpercentile(df[c], p))
    t_noise_poor, t_noise_fair = q("noise_hu", 95), q("noise_hu", 80)
    t_streak, t_motion = q("streak_frac", 95), q("z_jump", 97)
    art = np.full(len(df), "none", object)
    art[(df.z_jump > t_motion).to_numpy()] = "motion"
    art[(df.streak_frac > t_streak).to_numpy()] = "streak_beam_hardening"
    art[(df.noise_hu > t_noise_poor).to_numpy()] = "noise"
    art[(df.metal_frac > 2e-4).to_numpy()] = "metal"
    iq = np.where(df.noise_hu > t_noise_poor, "poor", np.where(df.noise_hu > t_noise_fair, "fair", "good"))
    iq = np.where((art != "none") & (iq == "good"), "fair", iq)
    out = df.assign(artefact=art, image_quality=iq, mimic="", label_source="auto-heuristic (draft)")
    out.attrs["thresholds"] = dict(noise_poor=t_noise_poor, noise_fair=t_noise_fair, streak=t_streak, motion=t_motion,
                                   metal_frac=2e-4)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="labelling")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(Path(a.cache) / "manifest.csv"); m = man[man.split == "cq500_thick"]
    rows = []
    for _, r in tqdm(list(m.iterrows()), desc="auto-label CQ500", mininterval=30, ncols=100):
        cq = int(r.scan_id.rsplit("_", 1)[1])
        rows.append({"cq_id": cq, "scan_id": r.scan_id, **measures(np.load(Path(a.cache) / r.npz)["vol"])})
    df = draft_labels(pd.DataFrame(rows).sort_values("cq_id"))
    df.to_csv(out / "auto_labels.csv", index=False)
    (out / "auto_thresholds.txt").write_text("\n".join(f"{k}: {v:.5g}" for k, v in df.attrs["thresholds"].items()) + "\n")
    print(df.artefact.value_counts().to_string()); print(df.image_quality.value_counts().to_string())
    print(f"wrote {out/'auto_labels.csv'}")


if __name__ == "__main__":
    main()
