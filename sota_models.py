"""
SOTA model loaders for the hierarchical SR benchmark.

Architecture definitions and weight loading match the verified implementations
from previous_code/WaSP_1/models/. All loaders accept [0,1] float tensors and
return [0,1] float tensors.

Models:
  - EDSR-baseline x2/x4  (official eugenesiow/edsr-base weights)
  - RealESRGAN x4         (xinntao/Real-ESRGAN GAN weights)
  - RealESRNet x4         (xinntao/Real-ESRGAN PSNR weights)
  - Swin2SR x2/x4         (caidas/swin2sr-classical-sr via HF Transformers)
  - SRCNN x2/x4           (Lornatang checkpoints — verified working)
  - Bicubic               (torch.nn.functional)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Paths ──────────────────────────────────────────────────────────────────────

_WEIGHTS = {
    ("edsr", 2): "/home/devesh/03/WaSP_1/models/pretrained/edsr_baseline_x2.pt",
    ("edsr", 4): "/home/devesh/03/WaSP_1/edsr_baseline_x4.pt",
    ("realesrgan", 4): "/home/devesh/03/WaSP_1/models/pretrained/RealESRGAN_x4plus.pth",
    ("realesrnet", 4): "/home/devesh/03/WaSP_1/models/pretrained/RealESRNet_x4plus.pth",
    ("swin2sr", 2): "/home/devesh/03/WaSP_1/models/pretrained/models--caidas--swin2sr-classical-sr-x2-64",
    ("swin2sr", 4): "/home/devesh/03/WaSP_1/models/pretrained/models--caidas--swin2sr-classical-sr-x4-64",
    ("srcnn", 2): "weights/sota/SRCNN/srcnn_x2-T91-7d6e0623.pth.tar",
    ("srcnn", 4): "weights/sota/SRCNN/srcnn_x4-T91-7c460643.pth.tar",
    ("hat", 2): "weights/sota/HAT/HAT-L_SRx2_ImageNet-pretrain.pth",
    ("hat", 4): "weights/sota/HAT/HAT-L_SRx4_ImageNet-pretrain.pth",
}

_HF_REPOS = {
    2: "caidas/swin2sr-classical-sr-x2-64",
    4: "caidas/swin2sr-classical-sr-x4-64",
}


# ══════════════════════════════════════════════════════════════════════════════
#  EDSR-baseline  (via super_image + WaSP verified checkpoints)
# ══════════════════════════════════════════════════════════════════════════════

# WaSP checkpoints use different input normalizations per scale:
#   x2: input [0,1] (sub_mean operates in [0,1] space)
#   x4: input [0,255] (sub_mean operates in [0,255] space)
_EDSR_INPUT_SCALE = {2: 1.0, 4: 255.0}


class EDSRWrapper(nn.Module):
    """Wraps super_image EdsrModel for consistent [0,1] float tensor I/O."""
    def __init__(self, hf_model, input_scale: float = 1.0):
        super().__init__()
        self.model = hf_model
        self.input_scale = input_scale  # multiply input before passing to model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x * self.input_scale)
        if self.input_scale > 1.0:
            out = out / self.input_scale
        return out.clamp(0, 1)


def build_edsr(scale: int, device: torch.device) -> nn.Module:
    path = _WEIGHTS.get(("edsr", scale))
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"EDSR x{scale} weight not found: {path}")

    from super_image import EdsrModel, EdsrConfig
    config = EdsrConfig(scale=scale)
    hf_model = EdsrModel(config)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("model", "state_dict", "net", "params"):
        if isinstance(ckpt, dict) and k in ckpt:
            ckpt = ckpt[k]; break
    ckpt = {k.replace("module.", ""): v for k, v in ckpt.items()}
    hf_model.load_state_dict(ckpt, strict=False)
    hf_model.eval()

    input_scale = _EDSR_INPUT_SCALE[scale]
    return EDSRWrapper(hf_model, input_scale).to(device).eval()


# ══════════════════════════════════════════════════════════════════════════════
#  RealESRGAN / RealESRNet  (RRDB × 23, xinntao keys)
# ══════════════════════════════════════════════════════════════════════════════

class _RDB(nn.Module):
    """Residual Dense Block — conv names match xinntao checkpoint keys."""
    def __init__(self, in_ch=64, growth_ch=32, beta=0.2):
        super().__init__()
        self.beta = beta
        self.conv1 = nn.Conv2d(in_ch + 0 * growth_ch, growth_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(in_ch + 1 * growth_ch, growth_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(in_ch + 2 * growth_ch, growth_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(in_ch + 3 * growth_ch, growth_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(in_ch + 4 * growth_ch, in_ch,    3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], 1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], 1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], 1))
        return x + self.beta * x5


class _RRDB(nn.Module):
    def __init__(self, in_ch=64, growth_ch=32, beta=0.2):
        super().__init__()
        self.rdb1 = _RDB(in_ch, growth_ch, beta)
        self.rdb2 = _RDB(in_ch, growth_ch, beta)
        self.rdb3 = _RDB(in_ch, growth_ch, beta)
        self.beta = beta

    def forward(self, x):
        return x + self.beta * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    """RRDBNet — layer names match xinntao/Real-ESRGAN checkpoint keys exactly."""
    def __init__(self, in_ch=3, out_ch=3, n_feats=64, n_blocks=23, growth_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(in_ch, n_feats, 3, 1, 1)
        self.body       = nn.Sequential(*[_RRDB(n_feats, growth_ch) for _ in range(n_blocks)])
        self.conv_body  = nn.Conv2d(n_feats, n_feats, 3, 1, 1)
        self.conv_up1   = nn.Conv2d(n_feats, n_feats, 3, 1, 1)
        self.conv_up2   = nn.Conv2d(n_feats, n_feats, 3, 1, 1)
        self.conv_hr    = nn.Conv2d(n_feats, n_feats, 3, 1, 1)
        self.conv_last  = nn.Conv2d(n_feats, out_ch, 3, 1, 1)
        self.lrelu      = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body = self.conv_body(self.body(feat))
        feat = feat + body
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat))).clamp(0, 1)


def _load_rrdb(path: str, n_blocks: int = 23) -> RRDBNet:
    model = RRDBNet(n_blocks=n_blocks)
    state = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("params_ema", "params", "state_dict", "model"):
        if isinstance(state, dict) and k in state:
            state = state[k]; break
    state = {k.replace("module.", ""): v for k, v in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        miss, unexp = model.load_state_dict(state, strict=False)
        print(f"  RRDBNet non-strict: {len(miss)} missing, {len(unexp)} unexpected")
    return model


def build_realesrgan(device: torch.device) -> nn.Module:
    path = _WEIGHTS[("realesrgan", 4)]
    return _load_rrdb(path).to(device).eval()


def build_realesrnet(device: torch.device) -> nn.Module:
    path = _WEIGHTS[("realesrnet", 4)]
    return _load_rrdb(path).to(device).eval()


# ══════════════════════════════════════════════════════════════════════════════
#  Swin2SR  (via HuggingFace Transformers — caidas/swin2sr-classical-sr)
# ══════════════════════════════════════════════════════════════════════════════

class Swin2SRWrapper(nn.Module):
    """Wraps HF Swin2SRForImageSuperResolution for [0,1] tensor I/O."""
    def __init__(self, hf_model, window_size=8, upscale=4):
        super().__init__()
        self.model = hf_model
        self.window_size = window_size
        self.upscale = upscale
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        out = self.model(pixel_values=x).reconstruction
        return out[:, :, :h * self.upscale, :w * self.upscale].clamp(0, 1)


def build_swin2sr(scale: int, device: torch.device) -> nn.Module:
    repo = _HF_REPOS[scale]
    cache_dir = _WEIGHTS[("swin2sr", scale)]
    print(f"  [Swin2SR x{scale}] Loading from {repo} (cache: {cache_dir}) ...")
    from transformers import Swin2SRForImageSuperResolution
    hf_model = Swin2SRForImageSuperResolution.from_pretrained(
        repo, cache_dir=os.path.dirname(cache_dir)
    )
    hf_model.eval()
    return Swin2SRWrapper(hf_model, window_size=8, upscale=scale).to(device).eval()


# ══════════════════════════════════════════════════════════════════════════════
#  SRCNN  (Lornatang T91 checkpoint — YCbCr Y-channel)
# ══════════════════════════════════════════════════════════════════════════════

class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 64, 9, padding=4), nn.ReLU(inplace=True))
        self.map      = nn.Sequential(nn.Conv2d(64, 32, 5, padding=2), nn.ReLU(inplace=True))
        self.reconstruction = nn.Conv2d(32, 1, 5, padding=2)

    def forward(self, x):
        return self.reconstruction(self.map(self.features(x)))


def build_srcnn(scale: int, device: torch.device) -> nn.Module:
    path = _WEIGHTS.get(("srcnn", scale))
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"SRCNN x{scale} weight not found: {path}")
    model = SRCNN()
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


# ══════════════════════════════════════════════════════════════════════════════
#  HAT  (Hybrid Attention Transformer — HAT-L pretrained weights)
# ══════════════════════════════════════════════════════════════════════════════

class HATBackbone(nn.Module):
    """
    Wraps the HAT model for [-1, 1] I/O used by the diffusion pipeline.

    HAT internally works in [0, 1] space (with mean subtraction).  This wrapper
    converts from the pipeline's [-1, 1] convention on input and back on output.
    """
    def __init__(self, hat_model: nn.Module):
        super().__init__()
        self.net = hat_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[-1, 1] LR input → [-1, 1] SR output."""
        x_01 = (x + 1.0) / 2.0          # [-1,1] → [0,1]
        sr_01 = self.net(x_01).clamp(0, 1)
        return sr_01.mul(2.0).sub(1.0)   # [0,1] → [-1,1]


def build_hat(scale: int, device: torch.device) -> HATBackbone:
    """Load pretrained HAT-L and return a frozen HATBackbone for [-1,1] I/O."""
    from hat_arch import HAT

    path = _WEIGHTS.get(("hat", scale))
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"HAT x{scale} weight not found: {path}")

    model = HAT(
        img_size=64, embed_dim=180,
        depths=[6]*12, num_heads=[6]*12,
        window_size=16, mlp_ratio=2., compress_ratio=3, squeeze_factor=30,
        conv_scale=0.01, overlap_ratio=0.5,
        upscale=scale, upsampler='pixelshuffle', img_range=1.,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("params_ema", "params", "state_dict", "model"):
        if isinstance(state, dict) and k in state:
            state = state[k]
            break
    missing, unexpected = model.load_state_dict(state, strict=False)
    miss_params = [k for k in missing if k in {n for n, _ in model.named_parameters()}]
    if miss_params:
        print(f"  [HAT] WARNING — {len(miss_params)} missing parameter(s): {miss_params[:5]}")
    if unexpected:
        print(f"  [HAT] WARNING — {len(unexpected)} unexpected key(s): {unexpected[:5]}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    backbone = HATBackbone(model).to(device)
    backbone.eval()
    print(f"  [HAT x{scale}] Loaded from {path}  ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
    return backbone
