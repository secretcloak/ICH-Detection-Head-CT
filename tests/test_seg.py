"""CPU checks for the segmentation code (shapes, augmentation alignment, classifier unchanged).

python tests/make_synthetic_bhsd.py synth/bhsd && python scripts/preprocess_bhsd.py --bhsd-dir synth/bhsd --out smoke_cache
PYTHONPATH=. python tests/test_seg.py smoke_cache"""
import sys

import numpy as np
import pandas as pd
import torch

from ich.models import ICHNet
from ich.seg import N_SEG, ICHSegNet, SliceSegDataset, paired_augment


def test_paired_augment():
    """An image whose first channel equals the mask must still equal it after augmentation (up to edge pixels)."""
    m = torch.zeros(224, 224, dtype=torch.long); m[60:100, 50:90] = 3; m[150:170, 120:180] = 5
    x = torch.stack([m.float() / 5, torch.rand(224, 224), torch.rand(224, 224)])
    for s in range(5):
        xa, ma = paired_augment(x, m, np.random.default_rng(s))
        agree = ((xa[0] * 5).round().long() == ma).float().mean().item()
        assert agree > 0.99, agree
        assert set(ma.unique().tolist()) <= {0, 3, 5}
    print("paired augmentation keeps image and mask aligned")


def test_dataset(cache):
    man = pd.read_csv(f"{cache}/manifest_seg.csv")
    ds = SliceSegDataset(man[man.split == "train"], cache, train=True)
    b = ds[int(np.argmax(ds.is_bleed))]
    assert b["x"].shape == (3, 224, 224) and b["mask"].shape == (224, 224) and b["present"].shape == (5,)
    assert 0 <= b["x"].min() and b["x"].max() <= 1 and b["mask"].max() <= 5
    w = ds.sample_weights()
    assert abs(w[torch.from_numpy(ds.is_bleed)].sum().item() - 0.5) < 1e-6
    print(f"dataset OK: {len(ds)} slices, {ds.is_bleed.sum()} with bleed")


def test_model():
    torch.manual_seed(0)
    base = ICHNet("resnet18", "bilstm", pretrained=False, hidden=128, seq_layers=1, dropout=0.5).eval()
    net = ICHSegNet(base).eval()
    n_dec = sum(p.numel() for p in net.decoder.parameters())
    x = torch.rand(2, 6, 3, 224, 224); mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2], dtype=torch.bool)
    with torch.no_grad():
        s0, l0 = base(x, mask)
        s1, l1, seg = net.forward_all(x, mask)
        seg2 = net.segment(x[0])
    assert torch.allclose(s0, s1, atol=1e-5) and torch.allclose(l0, l1, atol=1e-5), "classifier output changed"
    assert seg.shape == (2, 6, N_SEG, 224, 224) and torch.allclose(seg[0], seg2, atol=1e-5)
    net.train()
    loss = net.segment(torch.rand(4, 3, 224, 224)).logsumexp(1).mean()
    loss.backward()
    assert net.decoder.head.weight.grad is not None and net.base.encoder.conv1.weight.grad is not None
    print(f"model OK: decoder {n_dec / 1e6:.2f} M parameters; classification unchanged; gradients reach the encoder")


if __name__ == "__main__":
    test_paired_augment()
    test_model()
    if len(sys.argv) > 1:
        test_dataset(sys.argv[1])
    print("ALL SEGMENTATION TESTS PASSED")
