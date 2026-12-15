"""Augmentations. The key one is slice-thickness augmentation: it re-samples the slice axis so the model sees
scans as if they were acquired with thicker (partial-volume averaged) or thinner (noisier) slices."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def resample_z(vol: np.ndarray, labels: np.ndarray | None, factor: float, rng: np.random.Generator,
               noise_hu: float = 6.0):
    """vol: (S,H,W) HU float32. factor > 1 -> thicker slices (fewer), factor < 1 -> thinner slices (more).

    Thicker: each output slice is the mean of `factor` consecutive input slices (partial-volume effect);
             its label is the max of the source labels.
    Thinner: linear interpolation along z plus Gaussian noise, since thin slices have lower SNR;
             labels come from the nearest source slice."""
    S = vol.shape[0]
    if abs(factor - 1) < 1e-3 or S < 2:
        return vol, labels
    if factor > 1:
        n_out = max(2, int(round(S / factor)))
        edges = np.linspace(0, S, n_out + 1)
        out, lab = [], []
        for i in range(n_out):
            a, b = int(np.floor(edges[i])), max(int(np.ceil(edges[i + 1])), int(np.floor(edges[i])) + 1)
            out.append(vol[a:b].mean(0))
            if labels is not None:
                lab.append(labels[a:b].max(0))
        return np.stack(out), (np.stack(lab) if labels is not None else None)
    n_out = int(round(S / factor))
    pos = np.linspace(0, S - 1, n_out)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, S - 1); w = (pos - lo)[:, None, None]
    out = vol[lo] * (1 - w) + vol[hi] * w
    out = out + rng.normal(0, noise_hu * np.sqrt(1 / factor - 1 + 1e-6), out.shape).astype(np.float32)
    lab = labels[np.rint(pos).astype(int)] if labels is not None else None
    return out.astype(np.float32), lab


def fit_slices(vol: np.ndarray, labels: np.ndarray | None, max_slices: int):
    """Scans with more slices than the model takes (e.g. 0.625 mm CQ500 series) are averaged down along z."""
    if vol.shape[0] <= max_slices:
        return vol, labels
    factor = vol.shape[0] / max_slices
    edges = np.linspace(0, vol.shape[0], max_slices + 1).astype(int)
    v = np.stack([vol[edges[i]:edges[i + 1]].mean(0) for i in range(max_slices)])
    l = np.stack([labels[edges[i]:edges[i + 1]].max(0) for i in range(max_slices)]) if labels is not None and len(labels) else labels
    return v, l


def spatial_augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Same random flip / rotation / scale / shift for every slice of a scan. x: (S,C,H,W)."""
    if rng.random() < 0.5:
        x = x.flip(-1)
    ang = np.deg2rad(rng.uniform(-15, 15)); sc = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.08, 0.08, 2)
    theta = torch.tensor([[np.cos(ang) / sc, -np.sin(ang) / sc, tx],
                          [np.sin(ang) / sc, np.cos(ang) / sc, ty]], dtype=x.dtype)
    grid = F.affine_grid(theta.expand(x.shape[0], 2, 3), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    # mild contrast jitter
    return (x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)).clamp(0, 1)
