"""Bleed segmentation: BHSD slice dataset and a U-Net decoder on the classifier's ResNet encoder.

The classifier (ICHNet: ResNet-18 slice encoder -> BiLSTM across slices -> scan/slice heads) is kept exactly as it
is. A U-Net style decoder (Ronneberger et al., 2015) reads the encoder's feature maps at strides 2, 4, 8, 16 and 32
through skip connections and predicts 6 classes per pixel for every slice: background + the five subtypes
(epidural, intraparenchymal, intraventricular, subarachnoid, subdural). Classification and segmentation share
the encoder, so one forward pass over a scan gives the scan probability, the slice probabilities and the masks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data import window_stack
from .models import ICHNet, build_model

SEG_CLASSES = ["background", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
N_SEG = len(SEG_CLASSES)
ALL_WINDOWS = ("brain", "subdural", "bone")


# ----------------------------------------------------------------------------- data
def paired_augment(x: torch.Tensor, m: torch.Tensor, rng: np.random.Generator):
    """Same random flip / rotation / scale / shift for an image (C,H,W) and its label map (H,W).
    The image is resampled bilinearly, the labels with nearest neighbour so class ids stay valid.
    Ranges match augment.spatial_augment used for classification."""
    if rng.random() < 0.5:
        x, m = x.flip(-1), m.flip(-1)
    ang = np.deg2rad(rng.uniform(-15, 15)); sc = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.08, 0.08, 2)
    theta = torch.tensor([[np.cos(ang) / sc, -np.sin(ang) / sc, tx],
                          [np.sin(ang) / sc, np.cos(ang) / sc, ty]], dtype=torch.float32)[None]
    grid = F.affine_grid(theta, [1, *x.shape], align_corners=False)
    x = F.grid_sample(x[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    m = F.grid_sample(m[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
    return x, m.round().long()


class SliceSegDataset(Dataset):
    """One item = one axial slice of a BHSD volume with its label map.

    Returns dict(x=(3,H,W) float in [0,1] (3 CT windows, or the brain window repeated), mask=(H,W) long in 0..5,
    present=(5,) float (which subtypes appear on the slice), scan=int, z=int).
    Bleed slices are rare (about 1 in 4), so training uses `sample_weights()` with a WeightedRandomSampler to see
    bleed and non-bleed slices about equally often."""

    def __init__(self, manifest: pd.DataFrame, root: str, train: bool, multiwindow: bool = True, seed: int = 0):
        self.m = manifest.reset_index(drop=True)
        self.root, self.train, self.seed = Path(root), train, seed
        self.windows = ALL_WINDOWS if multiwindow else ("brain",)
        self.epoch = 0
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        idx, bleed = [], []
        for i, r in self.m.iterrows():
            with np.load(self.root / r["npz"]) as z:
                per_slice = (z["mask"] > 0).any((1, 2))
            idx += [(i, k) for k in range(len(per_slice))]
            bleed += per_slice.tolist()
        self.index = np.asarray(idx, dtype=np.int64)
        self.is_bleed = np.asarray(bleed, dtype=bool)

    def __len__(self):
        return len(self.index)

    def sample_weights(self, bleed_share: float = 0.5) -> torch.Tensor:
        """Per-slice weights so that bleed slices make up `bleed_share` of the sampled slices."""
        nb = max(int(self.is_bleed.sum()), 1); nn_ = max(int((~self.is_bleed).sum()), 1)
        w = np.where(self.is_bleed, bleed_share / nb, (1 - bleed_share) / nn_)
        return torch.as_tensor(w, dtype=torch.double)

    def _volume(self, i: int):
        if i not in self._cache:                       # volumes are small (about 40 x 224 x 224); keep them
            with np.load(self.root / self.m.loc[i, "npz"]) as z:
                self._cache[i] = (z["vol"], z["mask"])
        return self._cache[i]

    def __getitem__(self, j):
        i, k = (int(v) for v in self.index[j])
        vol, mask = self._volume(i)
        x = torch.from_numpy(window_stack(vol[k:k + 1].astype(np.float32), self.windows)[0])
        m = torch.from_numpy(mask[k].astype(np.int64))
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, j))
            x, m = paired_augment(x, m, rng)
        if len(self.windows) == 1:
            x = x.expand(3, -1, -1)
        present = torch.stack([(m == c).any() for c in range(1, N_SEG)]).float()
        return {"x": x.contiguous(), "mask": m, "present": present, "scan": torch.tensor(i), "z": torch.tensor(k)}


# ----------------------------------------------------------------------------- model
def resnet_features(enc: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Feature maps of a torchvision ResNet at strides 2, 4, 8, 16, 32 (for 224 px: 112, 56, 28, 14, 7)."""
    if not all(hasattr(enc, a) for a in ("conv1", "bn1", "layer1", "layer4")):
        raise NotImplementedError("the U-Net decoder needs a torchvision ResNet encoder")
    s2 = enc.relu(enc.bn1(enc.conv1(x)))
    s4 = enc.layer1(enc.maxpool(s2))
    s8 = enc.layer2(s4)
    s16 = enc.layer3(s8)
    s32 = enc.layer4(s16)
    return [s2, s4, s8, s16, s32]


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """Upsample x2, concatenate the skip connection, two 3x3 convs."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = ConvBlock(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetDecoder(nn.Module):
    """ResNet-18/34 channels (64, 64, 128, 256, 512) -> (N, n_classes, H, W) logits at the input resolution.
    About 3.1 M parameters with the default widths, against 11.2 M in the ResNet-18 encoder."""

    def __init__(self, enc_ch=(64, 64, 128, 256, 512), dec_ch=(256, 128, 64, 32), n_classes=N_SEG, dropout=0.1):
        super().__init__()
        e2, e4, e8, e16, e32 = enc_ch
        d16, d8, d4, d2 = dec_ch
        self.up16 = UpBlock(e32, e16, d16)
        self.up8 = UpBlock(d16, e8, d8)
        self.up4 = UpBlock(d8, e4, d4)
        self.up2 = UpBlock(d4, e2, d2)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(d2, n_classes, 1)

    def forward(self, feats, out_size):
        s2, s4, s8, s16, s32 = feats
        x = self.up16(s32, s16)
        x = self.up8(x, s8)
        x = self.up4(x, s4)
        x = self.up2(x, s2)
        x = self.head(self.drop(x))
        return F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)


class ICHSegNet(nn.Module):
    """The ICHNet classifier plus a segmentation decoder on its encoder.

    forward(x, mask)         -> (scan_logits, slice_logits), identical to ICHNet (used by the existing training,
                                evaluation and app code unchanged)
    segment(x2d)             -> (N, 6, H, W) logits for a batch of single slices (BHSD training)
    forward_all(x, mask)     -> (scan_logits, slice_logits, seg_logits (B,S,6,H,W)) with one encoder pass"""

    def __init__(self, base: ICHNet, dec_ch=(256, 128, 64, 32), dropout=0.1):
        super().__init__()
        self.base = base
        enc = base.encoder
        ch = (enc.conv1.out_channels, _out_ch(enc.layer1), _out_ch(enc.layer2), _out_ch(enc.layer3), _out_ch(enc.layer4))
        self.decoder = UNetDecoder(ch, dec_ch, N_SEG, dropout)

    # convenience handles so train.py helpers (param groups, freezing) see the same names
    @property
    def encoder(self):
        return self.base.encoder

    def forward(self, x, mask):
        return self.base(x, mask)

    def segment(self, x):
        return self.decoder(resnet_features(self.base.encoder, x), x.shape[-2:])

    def forward_all(self, x, mask):
        B, S = x.shape[:2]
        flat = x.flatten(0, 1)
        feats = resnet_features(self.base.encoder, flat)
        seg = self.decoder(feats, flat.shape[-2:]).view(B, S, N_SEG, *flat.shape[-2:])
        f = torch.flatten(self.base.encoder.avgpool(feats[-1]), 1)
        h = self.base.proj(f).view(B, S, -1)
        scan_logits, slice_logits = classify_from_features(self.base, h, mask)
        return scan_logits, slice_logits, seg


def _out_ch(layer: nn.Sequential) -> int:
    last = layer[-1]
    return (last.conv3 if hasattr(last, "conv3") else last.conv2).out_channels


def classify_from_features(base: ICHNet, h: torch.Tensor, mask: torch.Tensor):
    """ICHNet.forward after the encoder (h = projected slice features, (B,S,D)). Kept in step with models.py;
    tests/test_seg.py checks that forward_all gives the same logits as ICHNet.forward."""
    if base.seq_type == "bilstm":
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = base.seq(packed)
        h2, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        h = h + h2
    elif base.seq_type == "transformer":
        h = h + base.seq(base.pos(h), src_key_padding_mask=~mask)
    slice_logits = base.slice_head(h)
    a = base.attn(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
    pooled = (a.unsqueeze(-1) * h).sum(1)
    neg = torch.finfo(slice_logits.dtype).min / 2
    max_slice = slice_logits.masked_fill(~mask.unsqueeze(-1), neg).amax(1)
    return 0.5 * (base.scan_head(pooled) + max_slice), slice_logits


def build_seg_model(cfg: dict, pretrained: bool | None = None) -> ICHSegNet:
    return ICHSegNet(build_model(cfg, pretrained), dec_ch=tuple(cfg.get("dec_ch", (256, 128, 64, 32))),
                     dropout=cfg.get("dec_dropout", 0.1))


def from_classifier_checkpoint(path: str, device="cpu", **cfg_overrides) -> tuple[ICHSegNet, dict]:
    """Start a segmentation model from a trained classifier run (e.g. runs/tuned_bilstm_s0/best.pt): the encoder,
    sequence model and heads get the trained weights; the decoder starts fresh."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = {**ck["cfg"], **cfg_overrides}
    model = build_seg_model(cfg, pretrained=False)
    model.base.load_state_dict(ck["model"])
    return model, cfg


def load_seg_checkpoint(path: str, device="cpu") -> tuple[ICHSegNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_seg_model(ck["cfg"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model, ck["cfg"]
