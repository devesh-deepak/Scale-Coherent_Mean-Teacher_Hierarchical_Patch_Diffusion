"""
Deterministic SR backbone for Approach A: Residual Diffusion on a Regression Base.

RRDBBackbone wraps the pretrained RealESRNet x4 (or x2) checkpoint from sota_models.py.
It handles the normalisation bridge between the diffusion pipeline ([-1, 1]) and
the RRDBNet expected range ([0, 1]).

Usage in training:
    backbone = build_backbone(scale=4, device=device)
    # LR is 256×256 bicubic-upsampled in [-1,1] — downsample to actual LR first
    lr_actual = F.interpolate(lr_bicubic, scale_factor=1/scale, mode='bicubic',
                              align_corners=False, antialias=True)
    x_base = backbone(lr_actual)  # → 256×256 in [-1,1]

Usage in inference:
    lr_patch = ...  # [1,3,H,W] actual LR tile in [-1,1]
    x_base_patch = backbone(lr_patch)  # [1,3,H*scale,W*scale] in [-1,1]
"""

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sota_models import RRDBNet, _WEIGHTS


class RRDBBackbone(nn.Module):
    """
    Wraps a pretrained RRDBNet for use as a frozen SR base.
    I/O convention: [-1, 1] tensors (matches training normalisation).
    The wrapped RRDBNet uses [0, 1] internally.
    """

    def __init__(self, rrdb: RRDBNet):
        super().__init__()
        self.net = rrdb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[-1,1] LR → [-1,1] SR (spatially upscaled by the backbone's built-in factor)."""
        x_01 = (x + 1.0) / 2.0
        sr_01 = self.net(x_01)
        return sr_01.mul(2.0).sub(1.0)


def build_backbone(
    scale: int = 4,
    weights_path: Optional[str] = None,
    device: str = "cuda",
    freeze: bool = True,
) -> RRDBBackbone:
    """
    Build a pretrained RRDB backbone.

    Args:
        scale:         SR scale factor (2 or 4). Used only to locate default weights.
        weights_path:  Explicit path to .pth checkpoint. Defaults to RealESRNet_x4plus.pth.
        device:        Target device.
        freeze:        If True, freeze all parameters and set eval mode.

    Returns:
        RRDBBackbone ready for inference.
    """
    if weights_path is None:
        weights_path = _WEIGHTS.get(("realesrnet", scale))

    rrdb = RRDBNet()

    if weights_path and os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = ckpt
        for k in ("params_ema", "params", "state_dict", "model"):
            if isinstance(state, dict) and k in state:
                state = state[k]
                break
        state = {k.replace("module.", ""): v for k, v in state.items()}
        try:
            rrdb.load_state_dict(state, strict=True)
        except RuntimeError:
            missing, unexpected = rrdb.load_state_dict(state, strict=False)
            print(f"[backbone] non-strict load: {len(missing)} missing, {len(unexpected)} unexpected")
        print(f"[backbone] Loaded RRDBNet weights from {weights_path}")
    else:
        print(f"[backbone] WARNING: no weights at {weights_path!r}. Using random initialisation.")

    rrdb = rrdb.to(device)

    if freeze:
        for p in rrdb.parameters():
            p.requires_grad_(False)
        rrdb.eval()
        print(f"[backbone] Frozen (eval mode, no grad).")

    return RRDBBackbone(rrdb)


@torch.no_grad()
def backbone_sr_patches(
    backbone: RRDBBackbone,
    lr_bicubic: torch.Tensor,
    scale: int,
) -> torch.Tensor:
    """
    Compute the full-resolution backbone output for a batch of training images.

    The training dataset returns LR images bicubically upsampled to IMAGE_SIZE×IMAGE_SIZE.
    We undo that upsampling to recover the actual LR, then run the backbone.

    Args:
        backbone:    Frozen RRDBBackbone.
        lr_bicubic:  [B, C, IMAGE_SIZE, IMAGE_SIZE] bicubic-upsampled LR in [-1, 1].
        scale:       SR scale factor (4 for ×4).

    Returns:
        x_base: [B, C, IMAGE_SIZE, IMAGE_SIZE] backbone output in [-1, 1].
    """
    target_h = lr_bicubic.shape[2] // scale
    target_w = lr_bicubic.shape[3] // scale
    lr_actual = F.interpolate(
        lr_bicubic, size=(target_h, target_w),
        mode="bicubic", align_corners=False, antialias=True
    )
    return backbone(lr_actual)
