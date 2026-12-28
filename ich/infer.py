"""Single-scan inference helpers shared by the failure analysis and the demo app."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .augment import fit_slices
from .data import window_stack
from .dataset import ALL_WINDOWS


def prepare(vol_hu: np.ndarray, cfg: dict) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """HU volume (S,H,W) -> model input (1,S,C,H,W), mask (1,S), and the (possibly z-averaged) HU volume."""
    vol, _ = fit_slices(vol_hu.astype(np.float32), None, cfg["max_slices"])
    x = torch.from_numpy(window_stack(vol, ALL_WINDOWS if cfg["multiwindow"] else ("brain",)))
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    mask = torch.ones(1, x.shape[0], dtype=torch.bool)
    return x[None], mask, vol


def last_conv(model):
    """Last conv layer of a CNN encoder, used for Grad-CAM. For the HF ViT encoder it is the reshaped map of
    last-layer patch tokens. Other ViTs return None (no CAM)."""
    if hasattr(model.encoder, "cam_layer"):      # HF ViT encoder: patch-token map reshaped to (N,D,h,w)
        return model.encoder.cam_layer
    if hasattr(model.encoder, "blocks"):
        return None
    convs = [m for m in model.encoder.modules() if isinstance(m, torch.nn.Conv2d)]
    return convs[-1] if convs else None


def predict_with_cam(model, x, mask, device, cam_slices: list[int] | None = None, mc_dropout: int = 0,
                     cam_top: int = 1):
    """Returns scan probs (6,), slice 'any' probs (S,), {slice: CAM (H,W) in [0,1]} and optional MC-dropout std.
    Without cam_slices, the cam_top highest-scoring slices get a CAM."""
    model.eval()
    x, mask = x.to(device), mask.to(device)
    layer = last_conv(model); acts = {}
    h = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o)) if layer is not None else None
    hf = model.encoder.register_forward_hook(lambda m, i, o: acts.__setitem__("feat", o.detach()))
    cams = {}
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        scan_logits, slice_logits = model(x, mask)
        p_slice = torch.sigmoid(slice_logits[0, :, 0]).detach().cpu().numpy()
        if cam_slices is None:
            cam_slices = [int(k) for k in np.argsort(-p_slice)[:cam_top]]
        if layer is not None:
            a = acts["a"]; a.retain_grad()
            for k in cam_slices:
                a.grad = None; model.zero_grad(set_to_none=True)
                slice_logits[0, k, 0].backward(retain_graph=True)
                w = a.grad[k].mean((1, 2), keepdim=True)
                cam = F.relu((w * a[k]).sum(0))[None, None]
                cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear")[0, 0].detach().cpu().numpy()
                cams[k] = cam / (cam.max() + 1e-8)
    if h is not None:
        h.remove()
    hf.remove()
    p_scan = torch.sigmoid(scan_logits[0]).detach().cpu().numpy()
    std = None
    if mc_dropout:
        # Monte-Carlo dropout (Gal & Ghahramani, 2016): keep dropout active, BatchNorm frozen.
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
        # An encoder without dropout gives the same features on every pass, so they are computed only once.
        reuse = not any(isinstance(m, torch.nn.Dropout) for m in model.encoder.modules())
        if reuse:
            model.encoder.forward = lambda _x: acts["feat"]
        try:
            with torch.no_grad():
                samples = [torch.sigmoid(model(x, mask)[0][0, 0]).item() for _ in range(mc_dropout)]
        finally:
            if reuse:
                del model.encoder.forward            # back to the class method
        model.eval(); std = float(np.std(samples))
    return p_scan, p_slice, cams, std


def overlay(hu_slice: np.ndarray, cam: np.ndarray | None, alpha=0.45) -> np.ndarray:
    """Brain-window slice with a jet-coloured CAM overlay, uint8 RGB."""
    import cv2
    g = (np.clip((hu_slice - 0) / 80, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([g] * 3, -1)
    if cam is None:
        return rgb
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (rgb * (1 - alpha) + heat * alpha).astype(np.uint8)
