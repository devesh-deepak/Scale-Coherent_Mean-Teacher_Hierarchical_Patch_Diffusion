"""
Benchmark runner: compare our hierarchical diffusion SR against SOTA methods.

Methods evaluated:
  x2: Bicubic, SRCNN, EDSR, Swin2SR, Ours
  x4: Bicubic, SRCNN, EDSR, RealESRNet, RealESRGAN, Swin2SR,
      Ours, Ours-Residual-RRDB, Ours-Residual-Swin2SR, Ours-Residual-HAT

Datasets: Set5, Set14, BSD100, Urban100  (+ Medical with --medical flag)
Metrics: PSNR-Y, SSIM-Y (on Y channel of YCbCr, 4-pixel border crop)

Usage:
  # Standard benchmark (Set5/Set14/BSD100/Urban100)
  python benchmark_sota.py --methods bicubic edsr swin2sr ours_residual_rrdb \\
      ours_residual_swin2sr ours_residual_hat --scales 4 --save-images

  # Medical dataset benchmark
  python benchmark_sota.py --medical --methods bicubic --scales 4 \\
      --medical-limit 200 --save-images
"""

import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity
from torchvision import transforms

from config import config
from diffusion import DiffusionFramework
from evaluate import load_model as load_ours_model
from evaluate import super_resolve_image as ours_super_resolve
from evaluate import load_residual_model, super_resolve_image_residual
from sota_models import (
    build_edsr,
    build_realesrgan,
    build_realesrnet,
    build_srcnn,
    build_swin2sr,
)


# ── Dataset roots ──────────────────────────────────────────────────────────────

BENCHMARKS = {
    "Set5":     "/home/devesh/obj2/o2/data/Set5",
    "Set14":    "/home/devesh/obj2/o2/data/Set14",
    "BSD100":   "/home/devesh/obj2/o2/data/BSD100",
    "Urban100": "/home/devesh/obj2/o2/data/Urban100",
}

# Medical dataset: flat directories, matching filenames in labeled_hr / labeled_lr
MEDICAL_DATASET = {
    "hr_dir": "/Data2/devesh/Data/labeled_hr",
    "lr_dir": "/Data2/devesh/Data/labeled_lr",
}

DEFAULT_OURS_CHECKPOINTS = {
    2: "checkpoints/div2k_x2/div2k_x2_best_checkpoint_epoch0470_psnr34.9921.pt",
    4: "checkpoints/div2k_x4/div2k_x4_best_checkpoint_epoch0400_psnr29.7723.pt",
}

# Medical model checkpoints
DEFAULT_MEDICAL_CHECKPOINTS = {
    "x2_ours":            "checkpoints/medical_brain_mri_x2/medical_brain_mri_x2_best_checkpoint_epoch0430_psnr38.5582.pt",
    "x4_residual_hat":    "checkpoints/medical_x4_residual_hat/medical_x4_residual_hat_best_checkpoint_epoch0440_psnr41.5641.pt",
    "x4_residual_swin2sr":"checkpoints/medical_x4_residual_swin2sr/medical_x4_residual_swin2sr_best_checkpoint_epoch0480_psnr41.1056.pt",
    "x4_v1":              "checkpoints/best_checkpoint_epoch0480_psnr37.5995.pt",
}

# Approach A checkpoints (populated after training with train_residual.py)
DEFAULT_RESIDUAL_CHECKPOINTS: dict = {
    2: None,
    4: None,
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _rgb_to_y(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB HWC → float64 Y channel."""
    f = rgb.astype(np.float64)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse <= 1e-12 else 20.0 * math.log10(data_range / math.sqrt(mse))


def compute_metrics(sr: Image.Image, hr: Image.Image, scale: int) -> Dict[str, float]:
    """PSNR-Y and SSIM-Y with scale-pixel border crop (standard SR protocol)."""
    if sr.size != hr.size:
        sr = sr.resize(hr.size, Image.BICUBIC)

    sr_rgb = np.asarray(sr.convert("RGB"))
    hr_rgb = np.asarray(hr.convert("RGB"))
    b = scale
    sr_y = _rgb_to_y(sr_rgb[b:-b, b:-b])
    hr_y = _rgb_to_y(hr_rgb[b:-b, b:-b])

    return {
        "psnr_y": _psnr(sr_y, hr_y),
        "ssim_y": float(structural_similarity(sr_y, hr_y, data_range=255.0)),
    }


# ── Dataset pairing ────────────────────────────────────────────────────────────

def pair_medical_images(hr_dir: str, lr_dir: str,
                        limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """Pair medical LR/HR by matching filename stem (labeled_XXXXX.png)."""
    hr_root = Path(hr_dir)
    lr_root = Path(lr_dir)
    hr_files = {p.stem: p for p in sorted(hr_root.iterdir())
                if p.suffix.lower() in IMAGE_EXTS}
    lr_files = {p.stem: p for p in sorted(lr_root.iterdir())
                if p.suffix.lower() in IMAGE_EXTS}
    pairs = [(str(lr_files[k]), str(hr_files[k]))
             for k in sorted(hr_files) if k in lr_files]
    if not pairs:
        raise RuntimeError(f"No paired images in {hr_dir} / {lr_dir}")
    if limit:
        pairs = pairs[:limit]
    return pairs


def pair_benchmark_images(dataset_root: str, scale: int) -> List[Tuple[str, str]]:
    root = Path(dataset_root)

    if scale == 2:
        # For x2: both LR and HR live in image_SRF_2
        srf_dir = root / f"image_SRF_{scale}"
        if not srf_dir.exists():
            raise FileNotFoundError(f"Missing: {srf_dir}")
        hr_files = {p.stem.replace(f"_SRF_{scale}_HR", ""): p
                    for p in srf_dir.iterdir()
                    if p.suffix.lower() in IMAGE_EXTS and "_HR" in p.name}
        lr_files = {p.stem.replace(f"_SRF_{scale}_LR", ""): p
                    for p in srf_dir.iterdir()
                    if p.suffix.lower() in IMAGE_EXTS and "_LR" in p.name}
    else:
        # For x4: HR in image_SRF_4, LR in LR_SRF_4
        hr_dir = root / f"image_SRF_{scale}"
        lr_dir = root / f"LR_SRF_{scale}"
        if not hr_dir.exists():
            raise FileNotFoundError(f"Missing: {hr_dir}")
        hr_files = {p.stem.replace(f"_SRF_{scale}_HR", ""): p
                    for p in hr_dir.iterdir()
                    if p.suffix.lower() in IMAGE_EXTS and "_HR" in p.name}
        lr_files = {}
        if lr_dir.exists():
            lr_files = {p.stem.replace(f"_SRF_{scale}_LR", ""): p
                        for p in lr_dir.iterdir()
                        if p.suffix.lower() in IMAGE_EXTS and "_LR" in p.name}

    pairs = [(str(lr_files[k]), str(hr_files[k]))
             for k in sorted(hr_files) if k in lr_files]
    if not pairs:
        raise RuntimeError(f"No LR/HR pairs in {dataset_root} for x{scale}")
    return pairs


# ── Runner classes ─────────────────────────────────────────────────────────────

class BicubicRunner:
    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        return lr.convert("RGB").resize(hr_size, Image.BICUBIC)


class SRCNNRunner:
    """SRCNN operates on the bicubic-upsampled Y channel."""
    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        bicubic = lr.convert("RGB").resize(hr_size, Image.BICUBIC)
        ycbcr = bicubic.convert("YCbCr")
        y, cb, cr = ycbcr.split()
        y_t = torch.from_numpy(np.asarray(y).astype(np.float32) / 255.0)
        y_t = y_t.unsqueeze(0).unsqueeze(0).to(self.device)
        sr_y = torch.clamp(self.model(y_t), 0.0, 1.0)
        sr_y = (sr_y.squeeze().cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.merge("YCbCr", (Image.fromarray(sr_y, "L"), cb, cr)).convert("RGB")


class TorchRunner:
    """Generic runner for models with [0,1] tensor I/O."""
    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        arr = np.asarray(lr.convert("RGB")).astype(np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        sr = self.model(x).clamp(0, 1)
        out = (sr.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        out_img = Image.fromarray(out, "RGB")
        if out_img.size != hr_size:
            out_img = out_img.resize(hr_size, Image.BICUBIC)
        return out_img


class OursRunner:
    """Tiled inference: splits LR into PATCH_SIZE patches, SR each, reassemble."""
    def __init__(self, checkpoint: str, device: torch.device, inference_steps: int, scale: int):
        config.DEVICE = str(device)
        config.NUM_INFERENCE_STEPS = inference_steps
        self.model = load_ours_model(checkpoint, config)
        self.diffusion = DiffusionFramework(config)
        self.device = device
        self.scale = scale
        self.lr_patch = config.PATCH_SIZE          # 64 — LR patch size
        self.hr_patch = config.PATCH_SIZE * scale  # 256 for x4, 128 for x2

    @torch.no_grad()
    def _sr_patch(self, lr_patch_t: torch.Tensor) -> torch.Tensor:
        """SR a single [1,3,lr_patch,lr_patch] normalised patch → [1,3,hr_patch,hr_patch]."""
        return ours_super_resolve(self.model, lr_patch_t, self.diffusion, config)

    @torch.no_grad()
    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        lr = lr.convert("RGB")
        lw, lh = lr.size
        p = self.lr_patch
        sp = self.hr_patch

        # Pad LR so dimensions are multiples of p
        pad_w = (p - lw % p) % p
        pad_h = (p - lh % p) % p
        if pad_w or pad_h:
            lr_padded = Image.new("RGB", (lw + pad_w, lh + pad_h), 0)
            lr_padded.paste(lr, (0, 0))
        else:
            lr_padded = lr
        pw, ph = lr_padded.size

        # Output canvas
        out_w, out_h = pw * self.scale, ph * self.scale
        canvas = np.zeros((out_h, out_w, 3), dtype=np.float32)

        to_tensor = transforms.ToTensor()
        normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        for row in range(0, ph, p):
            for col in range(0, pw, p):
                crop = lr_padded.crop((col, row, col + p, row + p))
                lr_t = normalize(to_tensor(crop)).unsqueeze(0).to(self.device)
                sr_t = self._sr_patch(lr_t)
                sr = ((sr_t[0] + 1.0) / 2.0).clamp(0, 1)
                sr_np = sr.permute(1, 2, 0).cpu().numpy()  # [sp,sp,3]
                # sr may not be exactly sp×sp — resize if needed
                if sr_np.shape[:2] != (sp, sp):
                    sr_pil = Image.fromarray((sr_np * 255).round().astype(np.uint8))
                    sr_pil = sr_pil.resize((sp, sp), Image.BICUBIC)
                    sr_np = np.array(sr_pil) / 255.0
                y0, x0 = row * self.scale, col * self.scale
                canvas[y0:y0 + sp, x0:x0 + sp] = sr_np

        # Crop canvas to the unpadded HR extent (lw*scale × lh*scale), then
        # resize to exact hr_size if the dataset HR is slightly different.
        crop_h, crop_w = lh * self.scale, lw * self.scale
        out_arr = (canvas[:crop_h, :crop_w] * 255).round().astype(np.uint8)
        out_img = Image.fromarray(out_arr, "RGB")
        if out_img.size != hr_size:
            out_img = out_img.resize(hr_size, Image.BICUBIC)
        return out_img


def _build_backbone(backbone_type: str, scale: int, device: torch.device,
                    backbone_weights: str = None):
    bt = backbone_type.lower()
    if bt == 'rrdb':
        from backbone import build_backbone
        return build_backbone(scale=scale, weights_path=backbone_weights,
                              device=str(device), freeze=True)
    elif bt == 'swin2sr':
        import torch.nn as nn
        raw = build_swin2sr(scale=scale, device=device)

        class Swin2SRBackbone(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
            def forward(self, x):
                x_01 = (x + 1.0) / 2.0
                sr_01 = self.net(x_01).clamp(0, 1)
                return sr_01.mul(2.0).sub(1.0)

        bb = Swin2SRBackbone(raw).to(device)
        bb.eval()
        for p in bb.parameters():
            p.requires_grad_(False)
        return bb
    elif bt == 'hat':
        from sota_models import build_hat
        return build_hat(scale=scale, device=device)
    else:
        raise ValueError(f"Unknown backbone_type: {backbone_type}")


class ResidualOursRunner:
    """
    Approach A inference runner: backbone + residual diffusion.

    backbone_type: 'rrdb' | 'swin2sr' | 'hat'
    Each LR image is tiled into lr_patch×lr_patch crops, each crop is processed
    by the backbone then the residual diffusion UNet, and tiles are assembled.
    """

    def __init__(self, checkpoint: str, device: torch.device, inference_steps: int, scale: int,
                 backbone_type: str = 'rrdb', backbone_weights: str = None):
        config.DEVICE = str(device)
        config.NUM_INFERENCE_STEPS = inference_steps
        self.model = load_residual_model(checkpoint, config)
        self.backbone = _build_backbone(backbone_type, scale, device, backbone_weights)
        self.diffusion = DiffusionFramework(config)
        self.device = device
        self.scale = scale
        self.lr_patch = config.PATCH_SIZE          # 64 — LR tile size
        self.hr_patch = config.PATCH_SIZE * scale  # 256 for ×4

    @torch.no_grad()
    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        lr = lr.convert("RGB")
        lw, lh = lr.size
        p = self.lr_patch
        sp = self.hr_patch

        # Pad LR to multiples of p
        pad_w = (p - lw % p) % p
        pad_h = (p - lh % p) % p
        if pad_w or pad_h:
            lr_pad = Image.new("RGB", (lw + pad_w, lh + pad_h), 0)
            lr_pad.paste(lr, (0, 0))
        else:
            lr_pad = lr
        pw, ph = lr_pad.size

        canvas = np.zeros((ph * self.scale, pw * self.scale, 3), dtype=np.float32)

        to_t = transforms.ToTensor()
        norm = transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)

        for row in range(0, ph, p):
            for col in range(0, pw, p):
                crop = lr_pad.crop((col, row, col + p, row + p))
                lr_t = norm(to_t(crop)).unsqueeze(0).to(self.device)

                sr_t = super_resolve_image_residual(
                    self.model, self.backbone, lr_t, self.diffusion, config)

                sr = ((sr_t[0] + 1.0) / 2.0).clamp(0, 1)
                sr_np = sr.permute(1, 2, 0).cpu().numpy()
                if sr_np.shape[:2] != (sp, sp):
                    sr_pil = Image.fromarray((sr_np * 255).round().astype(np.uint8))
                    sr_np = np.array(sr_pil.resize((sp, sp), Image.BICUBIC)) / 255.0

                y0, x0 = row * self.scale, col * self.scale
                canvas[y0:y0 + sp, x0:x0 + sp] = sr_np

        crop_h, crop_w = lh * self.scale, lw * self.scale
        out_arr = (canvas[:crop_h, :crop_w] * 255).round().astype(np.uint8)
        out_img = Image.fromarray(out_arr, "RGB")
        if out_img.size != hr_size:
            out_img = out_img.resize(hr_size, Image.BICUBIC)
        return out_img


# ── Runner factory ─────────────────────────────────────────────────────────────

def build_runner(method: str, scale: int, args, device: torch.device) -> Optional[object]:
    m = method.lower()

    if m == "bicubic":
        return BicubicRunner()

    if m == "ours":
        ckpt = args.ours_x2_checkpoint if scale == 2 else args.ours_x4_checkpoint
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] ours x{scale}: checkpoint not found: {ckpt}")
            return None
        return OursRunner(ckpt, device, args.ours_inference_steps, scale)

    if m == "ours_residual_rrdb":
        ckpt = args.residual_rrdb_checkpoint
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] ours_residual_rrdb x{scale}: {ckpt}"); return None
        return ResidualOursRunner(ckpt, device, args.ours_inference_steps, scale,
                                  backbone_type='rrdb', backbone_weights=args.backbone_weights)

    if m == "ours_residual_swin2sr":
        ckpt = args.residual_swin2sr_checkpoint
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] ours_residual_swin2sr x{scale}: {ckpt}"); return None
        return ResidualOursRunner(ckpt, device, args.ours_inference_steps, scale,
                                  backbone_type='swin2sr')

    if m == "ours_residual_hat":
        ckpt = args.residual_hat_checkpoint
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] ours_residual_hat x{scale}: {ckpt}"); return None
        return ResidualOursRunner(ckpt, device, args.ours_inference_steps, scale,
                                  backbone_type='hat')

    # Legacy name kept for backwards compatibility
    if m == "ours_residual":
        ckpt = (args.residual_x2_checkpoint if scale == 2 else args.residual_rrdb_checkpoint)
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] ours_residual x{scale}: {ckpt}"); return None
        return ResidualOursRunner(ckpt, device, args.ours_inference_steps, scale,
                                  backbone_type='rrdb', backbone_weights=args.backbone_weights)

    if m == "srcnn":
        try:
            return SRCNNRunner(build_srcnn(scale, device), device)
        except FileNotFoundError as e:
            print(f"  [skip] srcnn x{scale}: {e}"); return None

    if m == "edsr":
        try:
            return TorchRunner(build_edsr(scale, device), device)
        except FileNotFoundError as e:
            print(f"  [skip] edsr x{scale}: {e}"); return None

    if m == "swin2sr":
        if scale not in (2, 4):
            print(f"  [skip] swin2sr x{scale}: only x2/x4 supported"); return None
        try:
            return TorchRunner(build_swin2sr(scale, device), device)
        except Exception as e:
            print(f"  [skip] swin2sr x{scale}: {e}"); return None

    if m == "realesrgan":
        if scale != 4:
            print(f"  [skip] realesrgan x{scale}: only x4 supported"); return None
        return TorchRunner(build_realesrgan(device), device)

    if m == "realesrnet":
        if scale != 4:
            print(f"  [skip] realesrnet x{scale}: only x4 supported"); return None
        return TorchRunner(build_realesrnet(device), device)

    print(f"  [skip] unknown method: {method}"); return None


# ── CSV / Markdown output ──────────────────────────────────────────────────────

def write_csv(path: str, rows: List[Dict], fieldnames: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)


def write_markdown(path: str, rows: List[Dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("# SOTA Benchmark Summary\n\n")
        f.write("| Scale | Dataset | Method | Images | PSNR-Y (dB) | SSIM-Y |\n")
        f.write("|---:|---|---|---:|---:|---:|\n")
        for r in rows:
            f.write(f"| x{r['scale']} | {r['dataset']} | {r['method']} | "
                    f"{r['num_images']} | {r['psnr_y']:.4f} | {r['ssim_y']:.5f} |\n")


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+",
                   default=["bicubic", "srcnn", "edsr", "realesrnet", "realesrgan", "swin2sr", "ours"]
                   )
    p.add_argument("--scales", nargs="+", type=int, default=[2, 4])
    p.add_argument("--datasets", nargs="+", default=list(BENCHMARKS.keys()))
    p.add_argument("--output-dir", default="benchmark_results/sota")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--ours-x2-checkpoint", default=DEFAULT_OURS_CHECKPOINTS[2])
    p.add_argument("--ours-x4-checkpoint", default=DEFAULT_OURS_CHECKPOINTS[4])
    p.add_argument("--ours-inference-steps", type=int, default=50)
    # Approach A (residual diffusion) checkpoints — per backbone
    p.add_argument("--residual-rrdb-checkpoint",
                   default="checkpoints/div2k_x4_residual/div2k_x4_residual_best_checkpoint_epoch0890_psnr30.2202.pt",
                   help="Residual-RRDB x4 checkpoint (train_residual.py)")
    p.add_argument("--residual-swin2sr-checkpoint",
                   default="checkpoints/div2k_x4_residual_swin2sr/div2k_x4_residual_swin2sr_best_checkpoint_epoch0805_psnr30.3886.pt",
                   help="Residual-Swin2SR x4 checkpoint (train_residual_swin2sr.py)")
    p.add_argument("--residual-hat-checkpoint",
                   default="checkpoints/div2k_x4_residual_hat/div2k_x4_residual_hat_best_checkpoint_epoch0545_psnr29.9219.pt",
                   help="Residual-HAT x4 checkpoint (train_residual_hat.py)")
    # Legacy names kept for backwards compatibility
    p.add_argument("--residual-x2-checkpoint", default=DEFAULT_RESIDUAL_CHECKPOINTS[2])
    p.add_argument("--residual-x4-checkpoint", default=DEFAULT_RESIDUAL_CHECKPOINTS[4])
    p.add_argument("--backbone-weights", default=None,
                   help="Path to RealESRNet backbone .pth (for ours_residual_rrdb runner)")
    # Medical dataset benchmark
    p.add_argument("--medical", action="store_true",
                   help="Also run medical dataset benchmark")
    p.add_argument("--medical-hr-dir", default=MEDICAL_DATASET["hr_dir"])
    p.add_argument("--medical-lr-dir", default=MEDICAL_DATASET["lr_dir"])
    p.add_argument("--medical-limit", type=int, default=200,
                   help="Limit medical images evaluated (default 200 of 14580)")
    p.add_argument("--medical-x2-ours-checkpoint",
                   default=DEFAULT_MEDICAL_CHECKPOINTS["x2_ours"])
    p.add_argument("--medical-x4-residual-hat-checkpoint",
                   default=DEFAULT_MEDICAL_CHECKPOINTS["x4_residual_hat"])
    p.add_argument("--medical-x4-residual-swin2sr-checkpoint",
                   default=DEFAULT_MEDICAL_CHECKPOINTS["x4_residual_swin2sr"])
    p.add_argument("--medical-x4-v1-checkpoint",
                   default=DEFAULT_MEDICAL_CHECKPOINTS["x4_v1"])
    return p.parse_args()


# ── Medical dataset benchmark ──────────────────────────────────────────────────

def run_medical_benchmark(args, device: torch.device, out_dir: str,
                          per_image_rows: List[Dict], summary_rows: List[Dict]):
    """Evaluate all trained medical SR models on the labeled medical dataset."""

    # (method_label, scale, runner_factory)
    def _med_runner(label, scale, ckpt, backbone_type=None):
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] {label}: checkpoint not found: {ckpt}")
            return None
        if backbone_type:
            return ResidualOursRunner(ckpt, device, args.ours_inference_steps, scale,
                                      backbone_type=backbone_type)
        else:
            return OursRunner(ckpt, device, args.ours_inference_steps, scale)

    configs = [
        ("bicubic_x2",            2, None,  None),
        ("bicubic_x4",            4, None,  None),
        ("ours_x2",               2, args.medical_x2_ours_checkpoint,            None),
        ("ours_residual_hat_x4",  4, args.medical_x4_residual_hat_checkpoint,    "hat"),
        ("ours_residual_swin2sr_x4", 4, args.medical_x4_residual_swin2sr_checkpoint, "swin2sr"),
        ("ours_v1_x4",            4, args.medical_x4_v1_checkpoint,              None),
    ]

    try:
        pairs = pair_medical_images(args.medical_hr_dir, args.medical_lr_dir,
                                    limit=args.medical_limit)
    except RuntimeError as e:
        print(f"  [skip] medical: {e}"); return

    print(f"\n=== Medical dataset: {len(pairs)} images ===")

    for label, scale, ckpt, bbt in configs:
        print(f"\n--- Medical {label} ---")
        if label.startswith("bicubic"):
            runner = BicubicRunner()
        else:
            runner = _med_runner(label, scale, ckpt, bbt)
        if runner is None:
            continue

        dataset_rows: List[Dict] = []
        for idx, (lr_path, hr_path) in enumerate(pairs, 1):
            lr_img = Image.open(lr_path).convert("RGB")
            hr_img = Image.open(hr_path).convert("RGB")

            # For x2 we need a downsampled LR; medical labeled_lr is already 4× downsampled.
            # If evaluating x2, bicubic-downsample the HR and use that as LR.
            if scale == 2 and label != "bicubic_x2":
                w, h = hr_img.size
                lr_img = hr_img.resize((w // 2, h // 2), Image.BICUBIC)
            elif scale == 2 and label == "bicubic_x2":
                w, h = hr_img.size
                lr_small = hr_img.resize((w // 2, h // 2), Image.BICUBIC)
                sr_img = lr_small.resize(hr_img.size, Image.BICUBIC)
                metrics = compute_metrics(sr_img, hr_img, scale)
                image_id = Path(hr_path).stem
                row = {"scale": scale, "dataset": "Medical", "method": label,
                       "image": image_id, "lr_path": lr_path, "hr_path": hr_path, **metrics}
                per_image_rows.append(row)
                dataset_rows.append(row)
                print(f"    {idx:03d}/{len(pairs):03d} {image_id}: "
                      f"PSNR-Y={metrics['psnr_y']:.3f}  SSIM-Y={metrics['ssim_y']:.4f}")
                continue

            sr_img = runner(lr_img, hr_img.size)
            metrics = compute_metrics(sr_img, hr_img, scale)

            image_id = Path(hr_path).stem
            row = {"scale": scale, "dataset": "Medical", "method": label,
                   "image": image_id, "lr_path": lr_path, "hr_path": hr_path, **metrics}
            per_image_rows.append(row)
            dataset_rows.append(row)

            if args.save_images:
                save_dir = os.path.join(out_dir, "images", "medical", label)
                os.makedirs(save_dir, exist_ok=True)
                sr_img.save(os.path.join(save_dir, f"{image_id}.png"))

            print(f"    {idx:03d}/{len(pairs):03d} {image_id}: "
                  f"PSNR-Y={metrics['psnr_y']:.3f}  SSIM-Y={metrics['ssim_y']:.4f}")

        if dataset_rows:
            summary = {
                "scale": scale, "dataset": "Medical", "method": label,
                "num_images": len(dataset_rows),
                "psnr_y": float(np.mean([r["psnr_y"] for r in dataset_rows])),
                "ssim_y": float(np.mean([r["ssim_y"] for r in dataset_rows])),
            }
            summary_rows.append(summary)
            print(f"  [summary] {label} Medical: "
                  f"PSNR-Y={summary['psnr_y']:.4f}  SSIM-Y={summary['ssim_y']:.5f}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device(args.device)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output_dir, run_id)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    per_image_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for scale in args.scales:
        for method in args.methods:
            print(f"\n=== {method} x{scale} ===")
            runner = build_runner(method, scale, args, device)
            if runner is None:
                continue

            for dataset_name in args.datasets:
                root = BENCHMARKS.get(dataset_name, dataset_name)
                try:
                    pairs = pair_benchmark_images(root, scale)
                except (FileNotFoundError, RuntimeError) as e:
                    print(f"  [skip] {dataset_name}: {e}"); continue

                if args.limit:
                    pairs = pairs[:args.limit]

                print(f"  {dataset_name}: {len(pairs)} images")
                dataset_rows: List[Dict] = []

                for idx, (lr_path, hr_path) in enumerate(pairs, 1):
                    lr_img = Image.open(lr_path).convert("RGB")
                    hr_img = Image.open(hr_path).convert("RGB")
                    sr_img = runner(lr_img, hr_img.size)
                    metrics = compute_metrics(sr_img, hr_img, scale)

                    image_id = Path(hr_path).stem.replace(f"_SRF_{scale}_HR", "")
                    row = {"scale": scale, "dataset": dataset_name, "method": method,
                           "image": image_id, "lr_path": lr_path, "hr_path": hr_path,
                           **metrics}
                    per_image_rows.append(row)
                    dataset_rows.append(row)

                    if args.save_images:
                        save_dir = os.path.join(out_dir, "images", f"x{scale}", dataset_name, method)
                        os.makedirs(save_dir, exist_ok=True)
                        sr_img.save(os.path.join(save_dir, f"{image_id}.png"))

                    print(f"    {idx:03d}/{len(pairs):03d} {image_id}: "
                          f"PSNR-Y={metrics['psnr_y']:.3f}  SSIM-Y={metrics['ssim_y']:.4f}")

                if dataset_rows:
                    summary = {
                        "scale": scale, "dataset": dataset_name, "method": method,
                        "num_images": len(dataset_rows),
                        "psnr_y": float(np.mean([r["psnr_y"] for r in dataset_rows])),
                        "ssim_y": float(np.mean([r["ssim_y"] for r in dataset_rows])),
                    }
                    summary_rows.append(summary)
                    print(f"  [summary] {method} x{scale} {dataset_name}: "
                          f"PSNR-Y={summary['psnr_y']:.4f}  SSIM-Y={summary['ssim_y']:.5f}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.medical:
        run_medical_benchmark(args, device, out_dir, per_image_rows, summary_rows)

    write_csv(os.path.join(out_dir, "per_image_metrics.csv"), per_image_rows,
              ["scale", "dataset", "method", "image", "psnr_y", "ssim_y", "lr_path", "hr_path"])
    write_csv(os.path.join(out_dir, "summary_metrics.csv"), summary_rows,
              ["scale", "dataset", "method", "num_images", "psnr_y", "ssim_y"])
    write_markdown(os.path.join(out_dir, "summary_metrics.md"), summary_rows)

    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
