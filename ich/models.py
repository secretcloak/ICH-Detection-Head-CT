"""Slice encoder + optional across-slice sequence model.

seq='none'        : per-slice CNN, scan score = max over slices (the baselines)
seq='bilstm'      : CNN features -> 2-layer BiLSTM over the slice axis (proposed model)
seq='transformer' : CNN features -> small transformer encoder over slices (alternative)"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torchvision

from .data import SUBTYPES

N_OUT = len(SUBTYPES)


# Local copy of the facebook/dinov2-small architecture, used when the Hub cannot be reached (offline evaluation,
# the prototype app). The weights then come from the trained checkpoint, so nothing is lost.
HF_FALLBACK_CONFIGS = {
    "facebook/dinov2-small": dict(model_type="dinov2", hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                                  mlp_ratio=4, image_size=518, patch_size=14, layerscale_value=1.0),
}


class HFViTEncoder(nn.Module):
    """A Hugging Face ViT backbone (e.g. DINOv2) used as the per-slice encoder.

    Input: (N,3,H,W) windowed CT in [0,1]. It is normalised with the ImageNet statistics the backbone was pretrained
    with. Output: [CLS token, mean of patch tokens] (the DINOv2 linear-probe feature), so num_features = 2 x width.
    The patch tokens are also reshaped to a (N,D,h,w) map and passed through `cam_layer` (an identity) so Grad-CAM
    can hook a spatial map exactly as it does on a CNN's last conv layer."""

    def __init__(self, name: str, pretrained: bool, grad_ckpt: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if pretrained:
            self.vit = AutoModel.from_pretrained(name)
        else:
            try:
                conf = AutoConfig.from_pretrained(name)
            except OSError:
                from transformers import CONFIG_MAPPING
                kw = dict(HF_FALLBACK_CONFIGS[name]); conf = CONFIG_MAPPING[kw.pop("model_type")](**kw)
            self.vit = AutoModel.from_config(conf)
        if grad_ckpt:
            self.vit.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        c = self.vit.config
        self.patch = c.patch_size
        self.n_prefix = 1 + int(getattr(c, "num_register_tokens", 0) or 0)
        self.num_features = 2 * c.hidden_size
        self.cam_layer = nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def layer_groups(self):
        """Parameter lists from the input end to the output end (embeddings, block 1..L, final norm), used for
        layer-wise learning-rate decay."""
        groups = [list(self.vit.embeddings.parameters())]
        groups += [list(b.parameters()) for b in self.vit.encoder.layer]
        seen = {id(p) for g in groups for p in g}
        groups.append([p for p in self.vit.parameters() if id(p) not in seen])
        return groups

    def forward(self, x):
        x = (x - self.mean) / self.std
        tok = self.vit(pixel_values=x).last_hidden_state            # (N, prefix + h*w, D), already layer-normed
        cls, pt = tok[:, 0], tok[:, self.n_prefix:]
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        fmap = self.cam_layer(pt.transpose(1, 2).reshape(pt.shape[0], -1, h, w))
        return torch.cat([cls, fmap.mean((2, 3))], 1)


def build_encoder(name: str, pretrained: bool):
    if name.startswith("hf:"):
        m = HFViTEncoder(name[3:], pretrained)
        return m, m.num_features
    if name.startswith("timm:"):
        import timm
        m = timm.create_model(name[5:], pretrained=pretrained, num_classes=0)
        return m, m.num_features
    if name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        d = m.fc.in_features; m.fc = nn.Identity(); return m, d
    if name == "resnet34":
        m = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        d = m.fc.in_features; m.fc = nn.Identity(); return m, d
    if name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        d = m.classifier[1].in_features; m.classifier = nn.Identity(); return m, d
    raise ValueError(name)


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class ICHNet(nn.Module):
    def __init__(self, encoder="resnet18", seq="bilstm", pretrained=True, hidden=256, dropout=0.3, seq_layers=2):
        super().__init__()
        self.encoder, d = build_encoder(encoder, pretrained)
        self.seq_type = seq
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
        if seq == "bilstm":
            self.seq = nn.LSTM(hidden, hidden // 2, num_layers=seq_layers, batch_first=True, bidirectional=True,
                               dropout=dropout if seq_layers > 1 else 0.0)
        elif seq == "transformer":
            self.pos = PositionalEncoding(hidden)
            layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=hidden * 2, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.seq = nn.TransformerEncoder(layer, num_layers=seq_layers)
        elif seq != "none":
            raise ValueError(seq)
        self.slice_head = nn.Linear(hidden, N_OUT)
        # scan head: attention pooling over slices + max of slice logits
        self.attn = nn.Linear(hidden, 1)
        self.scan_head = nn.Linear(hidden, N_OUT)

    def encode(self, x):            # x: (B,S,C,H,W) -> (B,S,D)
        B, S = x.shape[:2]
        f = self.encoder(x.flatten(0, 1))
        return self.proj(f).view(B, S, -1)

    def forward(self, x, mask):
        h = self.encode(x)
        if self.seq_type == "bilstm":
            lengths = mask.sum(1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.seq(packed)
            h2, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
            h = h + h2
        elif self.seq_type == "transformer":
            h = h + self.seq(self.pos(h), src_key_padding_mask=~mask)
        slice_logits = self.slice_head(h)                              # (B,S,6)
        a = self.attn(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        pooled = (a.unsqueeze(-1) * h).sum(1)
        neg = torch.finfo(slice_logits.dtype).min / 2
        max_slice = slice_logits.masked_fill(~mask.unsqueeze(-1), neg).amax(1)
        scan_logits = 0.5 * (self.scan_head(pooled) + max_slice)
        return scan_logits, slice_logits


def build_model(cfg: dict, pretrained: bool | None = None) -> ICHNet:
    """Build ICHNet from a run config. Older configs (interim runs) lack hidden/dropout/seq_layers: defaults apply."""
    return ICHNet(cfg["encoder"], cfg["seq"], cfg["pretrained"] if pretrained is None else pretrained,
                  hidden=cfg.get("hidden", 256), dropout=cfg.get("dropout", 0.3), seq_layers=cfg.get("seq_layers", 2))
