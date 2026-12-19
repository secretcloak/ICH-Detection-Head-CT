"""Tiny synthetic BHSD-style folder (nnU-Net layout) for the smoke test, plus an orientation check.

python tests/make_synthetic_bhsd.py synth/bhsd            # writes imagesTr/labelsTr/imagesTs/labelsTs
python tests/make_synthetic_bhsd.py synth/bhsd --check    # also checks that preprocessing keeps the orientation

Each volume is a bright ellipse 'skull' with a 'bleed' blob (one of the 5 classes) in the ANTERIOR, patient-RIGHT
quarter. In display orientation (row = anterior->posterior, col = patient right->left) that is the top-left
quarter of the image, so after preprocessing the mask must sit in the top-left."""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def make_volume(rng, S=24, N=256):
    yy, xx = np.mgrid[:N, :N]
    disp = np.full((S, N, N), -1000, np.float32)                       # (z, row, col) display orientation
    head = ((yy - N / 2) / (0.42 * N)) ** 2 + ((xx - N / 2) / (0.36 * N)) ** 2 < 1
    skull = head & ~(((yy - N / 2) / (0.39 * N)) ** 2 + ((xx - N / 2) / (0.33 * N)) ** 2 < 1)
    disp[:, head] = 35; disp[:, skull] = 1200
    disp += rng.normal(0, 5, disp.shape).astype(np.float32)
    seg = np.zeros((S, N, N), np.uint8)
    c = int(rng.integers(1, 6)); cy, cx = int(N * 0.33), int(N * 0.36); r = N // 14
    blob = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
    for z in range(S // 3, 2 * S // 3):
        disp[z, blob] = 70; seg[z, blob] = c
    return disp, seg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    rng = np.random.default_rng(0); out = Path(a.out)
    # NIfTI world space is RAS+ (+x = patient right, +y = anterior, +z = superior). Display (z,row,col) is
    # (S,P,L); stored as an (L,P,S) array, so axis 0 needs a negative x step and axis 1 a negative y step.
    aff = np.diag([-0.5, -0.5, 5.0, 1.0])
    for i in range(a.n):
        sub = "Tr" if i < a.n // 2 + 1 else "Ts"
        disp, seg = make_volume(rng)
        arr_img, arr_seg = disp.transpose(2, 1, 0), seg.transpose(2, 1, 0)
        name = f"ID_{i:08x}_ID_{i:010x}.nii.gz"
        for d, arr, dt in ((f"images{sub}", arr_img, np.int16), (f"labels{sub}", arr_seg, np.uint8)):
            (out / d).mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(arr.astype(dt), aff), out / d / name)
    print("wrote", a.n, "volumes to", out)
    if a.check:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from preprocess_bhsd import find_pairs, load_pair
        p = find_pairs(out).iloc[0]
        vol, m, spacing, vml = load_pair(p.image, p.label)
        ys, xs = np.nonzero(m.max(0))
        assert ys.mean() < 112 and xs.mean() < 112, f"mask not top-left after reorientation: {ys.mean():.0f},{xs.mean():.0f}"
        assert abs(spacing - 5.0) < 1e-6, spacing
        assert vol.max() > 1000 and vol.min() <= -1000
        print(f"orientation OK (mask centre row {ys.mean():.0f}, col {xs.mean():.0f} of 224), spacing {spacing} mm, "
              f"voxel {vml * 1000:.2f} uL")


if __name__ == "__main__":
    main()
