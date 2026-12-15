from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import fit_slices, resample_z, spatial_augment
from .data import SUBTYPES, window_stack

ALL_WINDOWS = ("brain", "subdural", "bone")


class ScanDataset(Dataset):
    """One item = one whole head CT, padded to `max_slices`.

    Returns dict(x=(S,C,H,W), mask=(S,), slice_y=(S,6), has_slice_y=bool, y=(6,), idx=int)."""

    def __init__(self, manifest: pd.DataFrame, root: str, train: bool, max_slices: int = 40,
                 multiwindow: bool = True, thickness_aug: bool = False, thick_range=(2.5, 10.0),
                 thick_p: float = 0.6, seed: int = 0):
        self.m = manifest.reset_index(drop=True)
        self.root = Path(root)
        self.train, self.max_slices = train, max_slices
        self.windows = ALL_WINDOWS if multiwindow else ("brain",)
        self.thickness_aug, self.thick_range, self.thick_p = thickness_aug, thick_range, thick_p
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        row = self.m.iloc[i]
        rng = np.random.default_rng((self.seed, self.epoch, i)) if self.train else np.random.default_rng(i)
        z = np.load(self.root / row["npz"])
        vol = z["vol"].astype(np.float32)
        spacing = float(z["spacing"])
        lab = z["slice_labels"].astype(np.float32)
        has_slice = len(lab) == len(vol)
        lab = lab if has_slice else None
        if self.train and self.thickness_aug and rng.random() < self.thick_p:
            target = rng.uniform(*self.thick_range)
            vol, lab = resample_z(vol, lab, target / max(spacing, 0.3), rng)
        vol, lab = fit_slices(vol, lab, self.max_slices)
        x = torch.from_numpy(window_stack(vol, self.windows))
        if self.train:
            x = spatial_augment(x, rng)
        if len(self.windows) == 1:          # single-window baseline: replicate so ImageNet weights still fit
            x = x.expand(-1, 3, -1, -1)
        S = x.shape[0]
        pad = self.max_slices - S
        mask = torch.zeros(self.max_slices, dtype=torch.bool); mask[:S] = True
        x = torch.cat([x, x.new_zeros(pad, *x.shape[1:])]) if pad > 0 else x
        sy = torch.zeros(self.max_slices, len(SUBTYPES))
        if lab is not None:
            sy[:S] = torch.from_numpy(np.asarray(lab, np.float32))
        y = torch.tensor(row[SUBTYPES].to_numpy(np.float32))
        return {"x": x, "mask": mask, "slice_y": sy, "has_slice_y": torch.tensor(has_slice), "y": y,
                "idx": torch.tensor(i), "n_slices": torch.tensor(S)}
