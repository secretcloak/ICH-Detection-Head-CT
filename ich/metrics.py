from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -50, 50)))


def auroc(y, p):
    return float(roc_auc_score(y, p)) if 0 < np.sum(y) < len(y) else float("nan")


def auroc_ci(y, p, n_boot=1000, seed=0):
    """Percentile bootstrap 95% CI over scans."""
    rng = np.random.default_rng(seed); vals = []
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if 0 < y[i].sum() < n:
            vals.append(roc_auc_score(y[i], p[i]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def ece(y, p, n_bins=15):
    """Expected calibration error with equal-width bins (Guo et al., 2017)."""
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def fit_temperature(logits, y):
    """Temperature scaling on validation logits (single scalar T > 0)."""
    lt = torch.tensor(logits, dtype=torch.float64); yt = torch.tensor(y, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lt / log_t.exp(), yt)
        loss.backward(); return loss
    opt.step(closure)
    return float(log_t.exp())


def threshold_for_sensitivity(y, p, target=0.90):
    """Highest threshold whose sensitivity on (validation) data is >= target. Triage favours sensitivity."""
    pos = np.sort(p[y == 1])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[k]) if k < len(pos) else float(pos[-1])


def sens_spec(y, p, thr):
    pred = p >= thr
    tp = (pred & (y == 1)).sum(); fn = (~pred & (y == 1)).sum()
    tn = (~pred & (y == 0)).sum(); fp = (pred & (y == 0)).sum()
    return (float(tp / (tp + fn)) if tp + fn else np.nan, float(tn / (tn + fp)) if tn + fp else np.nan)
