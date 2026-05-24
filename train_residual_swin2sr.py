"""
Training script for Approach A (Residual Diffusion) — Swin2SR backbone variant.

Identical to train_residual.py but replaces the RealESRNet RRDB backbone with the
pretrained Swin2SR (caidas/swin2sr-classical-sr) model, which typically gives
~1.3 dB higher PSNR on Set5 ×4 than RealESRNet.

Key difference vs train_residual.py:
  - Backbone: Swin2SR (HF Transformers) instead of RRDBNet.
  - Swin2SR expects actual LR input (not bicubic-upsampled). We still receive
    256×256 bicubic-upsampled LR from the dataloader, so backbone_sr_patches()
    is still needed to downsample back to actual LR before running the backbone.
  - backbone_sr_patches() is identical; only the backbone object changes.

Usage (example — DIV2K ×4):
  CUDA_VISIBLE_DEVICES=<GPU_UUID> \\
  python3 train_residual_swin2sr.py \\
    --experiment-name div2k_x4_residual_swin2sr \\
    --dataset-mode hr_only \\
    --scale-factor 4 \\
    --train-hr-dir /home/devesh/obj2/o2/data/DIV2K_train_HR/DIV2K_train_HR \\
    --val-hr-dir   /home/devesh/obj2/o2/data/DIV2K_valid_HR/DIV2K_valid_HR \\
    --num-labeled-samples 800 \\
    --num-unlabeled-samples 800 \\
    --num-epochs 500
"""

import os

REQUESTED_CUDA_VISIBLE_DEVICES = "MIG-2f219700-5dc6-59eb-81ef-2bb9414d3ec0"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", REQUESTED_CUDA_VISIBLE_DEVICES)

import argparse
import logging
import math
import random
import re
import time
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
from torch.utils.data import Subset
from torchvision import transforms

from config import config
from dataset import (
    HierarchicalPatchExtractor,
    SuperResolutionDataset,
    custom_collate_unlabeled,
)
from diffusion import DiffusionFramework
from model import ResidualHierarchicalUNet
from sota_models import Swin2SRWrapper, build_swin2sr


# ─────────────────────────────────────────────────────────────────────────────
# Swin2SR backbone wrapper ([-1,1] I/O, identical role to RRDBBackbone)
# ─────────────────────────────────────────────────────────────────────────────
class Swin2SRBackbone(nn.Module):
    """
    Wraps Swin2SRWrapper (which uses [0,1] I/O) to match the [-1,1] convention
    used throughout the diffusion pipeline.
    """
    def __init__(self, swin2sr: Swin2SRWrapper):
        super().__init__()
        self.net = swin2sr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[-1,1] LR → [-1,1] SR (upscaled by the model's built-in factor)."""
        x_01 = (x + 1.0) / 2.0
        sr_01 = self.net(x_01)
        return sr_01.mul(2.0).sub(1.0)


def build_swin2sr_backbone(scale: int, device: str, freeze: bool = True) -> Swin2SRBackbone:
    """Load pretrained Swin2SR and wrap it for [-1,1] I/O."""
    swin = build_swin2sr(scale=scale, device=torch.device(device))
    if freeze:
        for p in swin.parameters():
            p.requires_grad_(False)
        swin.eval()
        print(f"[backbone] Swin2SR x{scale} frozen (eval mode, no grad).")
    return Swin2SRBackbone(swin)


@torch.no_grad()
def backbone_sr_patches(backbone: Swin2SRBackbone, lr_bicubic: torch.Tensor, scale: int) -> torch.Tensor:
    """
    The dataloader returns LR images bicubically upsampled to IMAGE_SIZE×IMAGE_SIZE.
    Downsample back to actual LR, then run Swin2SR backbone.

    Args:
        backbone:    Frozen Swin2SRBackbone.
        lr_bicubic:  [B, C, IMAGE_SIZE, IMAGE_SIZE] bicubic-upsampled LR in [-1, 1].
        scale:       SR scale factor.

    Returns:
        x_base: [B, C, IMAGE_SIZE, IMAGE_SIZE] backbone output in [-1, 1].
    """
    target_h = lr_bicubic.shape[2] // scale
    target_w = lr_bicubic.shape[3] // scale
    lr_actual = F.interpolate(
        lr_bicubic, size=(target_h, target_w),
        mode="bicubic", align_corners=False, antialias=True,
    )
    return backbone(lr_actual)


# ─────────────────────────────────────────────────────────────────────────────
# Logger
# ─────────────────────────────────────────────────────────────────────────────
def setup_logger(log_dir: str, experiment_name: Optional[str] = None) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{experiment_name}_" if experiment_name else ""
    log_path = os.path.join(log_dir, f"{prefix}train_{run_id}.log")

    logger = logging.getLogger("residual_swin2sr")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                                      datefmt="%Y-%m-%d %H:%M:%S"))
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                                      datefmt="%H:%M:%S"))
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f"Log file: {log_path}")
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# EMA teacher
# ─────────────────────────────────────────────────────────────────────────────
class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    def update(self, model: nn.Module):
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply_shadow(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.backup[n] = p.data.clone()
                p.data.copy_(self.shadow[n])

    def restore(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.backup[n])
        self.backup = {}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_consistency_weight(epoch: int, cfg) -> float:
    if epoch >= cfg.CONSISTENCY_RAMPUP_EPOCHS:
        return cfg.CONSISTENCY_WEIGHT
    return cfg.CONSISTENCY_WEIGHT * (epoch / cfg.CONSISTENCY_RAMPUP_EPOCHS)


def calculate_psnr(t1, t2) -> float:
    t1 = torch.clamp((t1 + 1.0) / 2.0, 0, 1)
    t2 = torch.clamp((t2 + 1.0) / 2.0, 0, 1)
    mse = torch.mean((t1 - t2) ** 2)
    return 100.0 if mse < 1e-10 else 20 * math.log10(1.0 / math.sqrt(mse.item()))


def calculate_ssim(t1, t2) -> float:
    t1 = np.clip((t1.cpu().numpy() + 1.0) / 2.0, 0, 1).transpose(1, 2, 0)
    t2 = np.clip((t2.cpu().numpy() + 1.0) / 2.0, 0, 1).transpose(1, 2, 0)
    return ssim_fn(t1, t2, channel_axis=2, data_range=1.0)


def gpu_mem(device) -> str:
    a = torch.cuda.memory_allocated(device) / 1e9
    r = torch.cuda.memory_reserved(device) / 1e9
    return f"GPU alloc={a:.2f}GB res={r:.2f}GB"


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("._-") or "experiment"


def extract_aligned_patches(extractor, image, offsets):
    return [extractor.extract_patch(image, lv, offsets[lv]) for lv in range(extractor.num_levels)]


def build_splits(cfg, transform, logger):
    random.seed(42)
    if cfg.DATASET_MODE == "hr_only":
        hr_dir = cfg.TRAIN_HR_DIR or cfg.LABELED_HR_DIR
        full = SuperResolutionDataset(lr_dir=None, hr_dir=hr_dir, transform=transform,
                                      image_size=cfg.IMAGE_SIZE, scale_factor=cfg.LR_SCALE_FACTOR,
                                      generate_lr=True, return_hr=True)
        unl_full = SuperResolutionDataset(lr_dir=None, hr_dir=hr_dir, transform=transform,
                                           image_size=cfg.IMAGE_SIZE, scale_factor=cfg.LR_SCALE_FACTOR,
                                           generate_lr=True, return_hr=False)
        lab_idx = random.sample(range(len(full)), min(cfg.NUM_LABELED_SAMPLES, len(full)))
        unl_idx = random.sample(range(len(unl_full)), min(cfg.NUM_UNLABELED_SAMPLES, len(unl_full)))
        labeled = Subset(full, lab_idx)
        unlabeled = Subset(unl_full, unl_idx)
        if cfg.VAL_HR_DIR:
            vf = SuperResolutionDataset(lr_dir=None, hr_dir=cfg.VAL_HR_DIR, transform=transform,
                                        image_size=cfg.IMAGE_SIZE, scale_factor=cfg.LR_SCALE_FACTOR,
                                        generate_lr=True, return_hr=True)
            val_idx = random.sample(range(len(vf)), min(cfg.NUM_VAL_SAMPLES, len(vf)))
            val = Subset(vf, val_idx)
        else:
            remain = list(set(range(len(full))) - set(lab_idx))
            val_idx = random.sample(remain, min(cfg.NUM_VAL_SAMPLES, len(remain)))
            val = Subset(full, val_idx)
        logger.info(f"HR-only: train_hr={hr_dir} val={cfg.VAL_HR_DIR or '<held-out>'}")
    elif cfg.DATASET_MODE == "paired":
        full = SuperResolutionDataset(lr_dir=cfg.LABELED_LR_DIR, hr_dir=cfg.LABELED_HR_DIR,
                                       transform=transform, image_size=cfg.IMAGE_SIZE,
                                       scale_factor=cfg.LR_SCALE_FACTOR)
        unl_full = SuperResolutionDataset(lr_dir=cfg.UNLABELED_LR_DIR, hr_dir=None,
                                           transform=transform, image_size=cfg.IMAGE_SIZE,
                                           scale_factor=cfg.LR_SCALE_FACTOR)
        lab_idx = random.sample(range(len(full)), min(cfg.NUM_LABELED_SAMPLES, len(full)))
        unl_idx = random.sample(range(len(unl_full)), min(cfg.NUM_UNLABELED_SAMPLES, len(unl_full)))
        remain = list(set(range(len(full))) - set(lab_idx))
        val_idx = random.sample(remain, min(cfg.NUM_VAL_SAMPLES, len(remain)))
        labeled = Subset(full, lab_idx)
        unlabeled = Subset(unl_full, unl_idx)
        val = Subset(full, val_idx)
        logger.info(f"Paired: labeled_hr={cfg.LABELED_HR_DIR}")
    else:
        raise ValueError(f"Unknown DATASET_MODE: {cfg.DATASET_MODE}")

    logger.info(f"Split — labeled={len(labeled)} unlabeled={len(unlabeled)} val={len(val)}")
    return labeled, unlabeled, val


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_model(model, backbone, diffusion, val_loader, cfg, logger, num_samples=20):
    model.eval()
    extractor = HierarchicalPatchExtractor(cfg.NUM_HIERARCHY_LEVELS, cfg.PATCH_SIZE)
    psnr_vals, ssim_vals = [], []
    count = 0
    t0 = time.time()

    for lr_imgs, hr_imgs in val_loader:
        if count >= num_samples:
            break
        lr_imgs = lr_imgs.to(cfg.DEVICE)
        hr_imgs = hr_imgs.to(cfg.DEVICE)

        for i in range(min(lr_imgs.shape[0], num_samples - count)):
            x_base_full = backbone_sr_patches(backbone, lr_imgs[i:i+1], cfg.LR_SCALE_FACTOR)

            hr_patches, offsets = extractor.extract_nested_patches(hr_imgs[i])
            lr_patches = extract_aligned_patches(extractor, lr_imgs[i], offsets)
            x_base_patches = extract_aligned_patches(extractor, x_base_full[0], offsets)

            context = None
            sr_patch = None
            for lv in range(cfg.NUM_HIERARCHY_LEVELS):
                lr_p = lr_patches[lv].unsqueeze(0)
                xb_p = x_base_patches[lv].unsqueeze(0)
                lv_t = torch.tensor([lv], device=cfg.DEVICE)

                res_hat = diffusion.p_sample_loop_residual(
                    model, (1, cfg.IN_CHANNELS, cfg.PATCH_SIZE, cfg.PATCH_SIZE),
                    lr_p, xb_p, context, lv_t,
                    num_inference_steps=cfg.NUM_INFERENCE_STEPS,
                )
                sr_patch = (xb_p + res_hat).clamp(-1, 1)

                if lv < cfg.NUM_HIERARCHY_LEVELS - 1:
                    context = model.context_encoder(sr_patch)

            psnr_vals.append(calculate_psnr(sr_patch[0], hr_patches[-1]))
            ssim_vals.append(calculate_ssim(sr_patch[0], hr_patches[-1]))
            count += 1

    avg_p = float(np.mean(psnr_vals))
    avg_s = float(np.mean(ssim_vals))
    logger.info(
        f"EVAL | n={count} | PSNR={avg_p:.4f}±{np.std(psnr_vals):.4f} dB | "
        f"SSIM={avg_s:.5f} | elapsed={time.time()-t0:.1f}s"
    )
    return {"psnr": avg_p, "ssim": avg_s,
            "psnr_std": float(np.std(psnr_vals)), "ssim_std": float(np.std(ssim_vals)),
            "psnr_values": psnr_vals, "ssim_values": ssim_vals}


# ─────────────────────────────────────────────────────────────────────────────
# Train step
# ─────────────────────────────────────────────────────────────────────────────
def train_step(
    student, teacher, backbone, diffusion, extractor,
    labeled_batch, unlabeled_batch, optimizer, epoch, iteration, cfg
):
    student.train()
    teacher.eval()
    optimizer.zero_grad()

    lr_lab, hr_lab = labeled_batch
    lr_lab = lr_lab.to(cfg.DEVICE)
    hr_lab = hr_lab.to(cfg.DEVICE)
    lr_unl = unlabeled_batch.to(cfg.DEVICE) if unlabeled_batch is not None else None

    # ── Supervised residual loss ──────────────────────────────────────────────
    # Run backbone once for the entire labeled batch [B,C,H,W] → [B,C,H,W]
    sup_loss = torch.tensor(0.0, device=cfg.DEVICE)
    fid_loss_acc = 0.0

    x_base_full = backbone_sr_patches(backbone, lr_lab, cfg.LR_SCALE_FACTOR)

    B_lab = lr_lab.shape[0]
    _, _, H, W = hr_lab.shape
    coarsest_scale = extractor.get_scale_factor(0)
    coarsest_crop = coarsest_scale * extractor.patch_size
    base_y = random.randint(0, max(0, H - coarsest_crop))
    base_x = random.randint(0, max(0, W - coarsest_crop))

    P = extractor.patch_size
    context = None
    for lv in range(cfg.NUM_HIERARCHY_LEVELS):
        crop_lv = extractor.get_scale_factor(lv) * P

        def _cr(imgs, cy=base_y, cx=base_x, cl=crop_lv, ps=P):
            c = imgs[:, :, cy:cy + cl, cx:cx + cl]
            return F.interpolate(c, size=(ps, ps), mode="bilinear", align_corners=False) if cl != ps else c

        hp   = _cr(hr_lab)
        lr_p = _cr(lr_lab)
        xb_p = _cr(x_base_full)
        lv_t = torch.full((B_lab,), lv, device=cfg.DEVICE, dtype=torch.long)

        residual = hp - xb_p
        loss, info = diffusion.compute_residual_loss(
            student, residual, xb_p, lr_p,
            hr_patch=hp,
            context=context,
            level=lv_t,
            l1_weight=cfg.FIDELITY_L1_WEIGHT,
        )
        sup_loss = sup_loss + loss
        fid_loss_acc += info["fidelity_loss"]

        if lv < cfg.NUM_HIERARCHY_LEVELS - 1:
            with torch.no_grad():
                context = student.context_encoder(xb_p)

    sup_loss = sup_loss / cfg.NUM_HIERARCHY_LEVELS

    # ── Consistency loss on unlabeled data ────────────────────────────────────
    con_loss = torch.tensor(0.0, device=cfg.DEVICE)
    if lr_unl is not None and iteration % 10 == 0:
        n = min(2, lr_unl.shape[0])
        u_sub = lr_unl[:n]
        xb_full = backbone_sr_patches(backbone, u_sub, cfg.LR_SCALE_FACTOR)

        _, _, Hu, Wu = u_sub.shape
        uy = random.randint(0, max(0, Hu - coarsest_crop))
        ux = random.randint(0, max(0, Wu - coarsest_crop))

        for lv in range(cfg.NUM_HIERARCHY_LEVELS):
            crop_lv = extractor.get_scale_factor(lv) * P

            def _cru(imgs, cy=uy, cx=ux, cl=crop_lv, ps=P):
                c = imgs[:, :, cy:cy + cl, cx:cx + cl]
                return F.interpolate(c, size=(ps, ps), mode="bilinear", align_corners=False) if cl != ps else c

            lr_p = _cru(u_sub)
            xb_p = _cru(xb_full)
            lv_t = torch.full((n,), lv, device=cfg.DEVICE, dtype=torch.long)
            t = torch.randint(0, cfg.TIMESTEPS, (n,), device=cfg.DEVICE).long()
            noise = torch.randn(n, cfg.IN_CHANNELS, cfg.PATCH_SIZE, cfg.PATCH_SIZE,
                                device=cfg.DEVICE)

            with torch.no_grad():
                teacher_pred = teacher(noise, t, lr_p, xb_p, None, lv_t)
            student_pred = student(noise, t, lr_p, xb_p, None, lv_t)
            con_loss = con_loss + F.mse_loss(student_pred, teacher_pred)

        con_loss = con_loss / cfg.NUM_HIERARCHY_LEVELS

    lam = get_consistency_weight(epoch, cfg)
    total = sup_loss + lam * con_loss
    total.backward()
    if cfg.GRADIENT_CLIP > 0:
        torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.GRADIENT_CLIP)
    optimizer.step()

    return {
        "total_loss": total.item(),
        "supervised_loss": sup_loss.item(),
        "consistency_loss": con_loss.item(),
        "fidelity_loss": fid_loss_acc / cfg.NUM_HIERARCHY_LEVELS,
        "lambda": lam,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint
# ─────────────────────────────────────────────────────────────────────────────
def save_best_checkpoint(student, teacher, optimizer, epoch, eval_res, cfg, logger, best_psnr):
    cur = eval_res["psnr"]
    prefix = f"{cfg.EXPERIMENT_NAME}_"
    if cur <= best_psnr:
        logger.info(f"CKPT | epoch={epoch} PSNR={cur:.4f} <= best={best_psnr:.4f} — skip")
        return best_psnr
    for f in os.listdir(cfg.CHECKPOINT_DIR):
        if f.startswith(f"{prefix}best_checkpoint"):
            os.remove(os.path.join(cfg.CHECKPOINT_DIR, f))
    name = f"{prefix}best_checkpoint_epoch{epoch:04d}_psnr{cur:.4f}.pt"
    path = os.path.join(cfg.CHECKPOINT_DIR, name)
    torch.save({
        "epoch": epoch,
        "student_state_dict": student.state_dict(),
        "teacher_state_dict": teacher.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg,
        "psnr": cur,
        "ssim": eval_res["ssim"],
        "model_type": "ResidualHierarchicalUNet_Swin2SR",
    }, path)
    logger.info(f"CKPT | NEW BEST → {path}  (PSNR {best_psnr:.4f} → {cur:.4f} dB)")
    return cur


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def train(cfg):
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)

    logger = setup_logger(cfg.LOG_DIR, cfg.EXPERIMENT_NAME)

    logger.info("=" * 70)
    logger.info("Approach A: Residual Diffusion — Swin2SR Backbone — Training")
    logger.info(f"Experiment   : {cfg.EXPERIMENT_NAME}")
    logger.info(f"Scale factor : {cfg.LR_SCALE_FACTOR}x")
    logger.info(f"Device       : {cfg.DEVICE}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device  : {torch.cuda.get_device_name(cfg.DEVICE)}")
    logger.info(f"Image size   : {cfg.IMAGE_SIZE}×{cfg.IMAGE_SIZE}  patch={cfg.PATCH_SIZE}")
    logger.info(f"Diffusion T  : {cfg.TIMESTEPS}  (inference: {cfg.NUM_INFERENCE_STEPS})")
    logger.info(f"Epochs       : {cfg.NUM_EPOCHS}  lr={cfg.LEARNING_RATE}")
    logger.info(f"Fidelity λ_L1: {cfg.FIDELITY_L1_WEIGHT}  λ_LPIPS: {cfg.FIDELITY_LPIPS_WEIGHT}")
    logger.info(f"EMA momentum : {cfg.EMA_MOMENTUM}  consistency: {cfg.CONSISTENCY_WEIGHT}")
    logger.info("=" * 70)

    transform = transforms.Compose([
        transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    labeled, unlabeled, val = build_splits(cfg, transform, logger)

    labeled_loader = torch.utils.data.DataLoader(
        labeled, batch_size=cfg.BATCH_SIZE_LABELED,
        shuffle=True, num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY)
    unlabeled_loader = torch.utils.data.DataLoader(
        unlabeled, batch_size=cfg.BATCH_SIZE_UNLABELED,
        shuffle=True, num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY,
        collate_fn=custom_collate_unlabeled)
    val_loader = torch.utils.data.DataLoader(
        val, batch_size=cfg.BATCH_SIZE_LABELED,
        shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY)

    # ── Swin2SR backbone (frozen) ──────────────────────────────────────────────
    logger.info("Loading Swin2SR backbone...")
    backbone = build_swin2sr_backbone(
        scale=cfg.LR_SCALE_FACTOR,
        device=cfg.DEVICE,
        freeze=True,
    )

    # ── Models ─────────────────────────────────────────────────────────────────
    logger.info("Initialising ResidualHierarchicalUNet...")
    student = ResidualHierarchicalUNet(cfg).to(cfg.DEVICE)
    teacher = ResidualHierarchicalUNet(cfg).to(cfg.DEVICE)
    teacher.load_state_dict(student.state_dict())

    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    logger.info(f"Trainable params: {n_params:,} ({n_params/1e6:.1f}M)")

    ema = EMAModel(teacher, decay=cfg.EMA_MOMENTUM)
    diffusion = DiffusionFramework(cfg)
    extractor = HierarchicalPatchExtractor(cfg.NUM_HIERARCHY_LEVELS, cfg.PATCH_SIZE)

    optimizer = torch.optim.Adam(student.parameters(),
                                  lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.NUM_EPOCHS)
                 if cfg.LR_SCHEDULER == "cosine" else None)

    # ── Resume from checkpoint ─────────────────────────────────────────────────
    start_epoch = 0
    best_psnr = -float("inf")
    if getattr(cfg, "RESUME_CHECKPOINT", None):
        ckpt = torch.load(cfg.RESUME_CHECKPOINT, map_location=cfg.DEVICE, weights_only=False)
        student.load_state_dict(ckpt["student_state_dict"])
        teacher.load_state_dict(ckpt["teacher_state_dict"])
        # Do NOT restore optimizer state — we want a fresh LR schedule from lr=LEARNING_RATE.
        start_epoch = ckpt.get("epoch", 0)
        best_psnr = ckpt.get("psnr", -float("inf"))
        remaining = cfg.NUM_EPOCHS - start_epoch
        if cfg.LR_SCHEDULER == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining)
        logger.info(
            f"Resumed from {cfg.RESUME_CHECKPOINT} — epoch={start_epoch} "
            f"best_psnr={best_psnr:.4f} dB  (fresh lr schedule, T_max={remaining})"
        )

    # ── Training loop ──────────────────────────────────────────────────────────
    logger.info("Starting training...")
    wall_start = time.time()

    for epoch in range(start_epoch, cfg.NUM_EPOCHS):
        ep_start = time.time()
        logger.info(f"{'─'*70}")
        logger.info(f"EPOCH {epoch+1}/{cfg.NUM_EPOCHS}  lr={optimizer.param_groups[0]['lr']:.2e}  best_psnr={best_psnr:.4f}")

        lab_iter = iter(labeled_loader)
        unl_iter = iter(unlabeled_loader)
        n_iters = max(len(labeled_loader), len(unlabeled_loader))
        losses_log = []
        t_iter = time.time()

        for it in range(n_iters):
            try:
                lb = next(lab_iter)
            except StopIteration:
                lab_iter = iter(labeled_loader); lb = next(lab_iter)
            try:
                ub = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unlabeled_loader); ub = next(unl_iter)

            losses = train_step(
                student, teacher, backbone, diffusion, extractor,
                lb, ub, optimizer, epoch, it, cfg
            )
            losses_log.append(losses)
            ema.update(student)
            ema.apply_shadow()

            if (it + 1) % cfg.LOG_INTERVAL == 0 or (it + 1) == n_iters:
                pct = 100.0 * (it + 1) / n_iters
                avg_t = (time.time() - t_iter) / max(1, len(losses_log[-cfg.LOG_INTERVAL:]))
                eta = avg_t * (n_iters - it - 1)
                mem = gpu_mem(cfg.DEVICE) if torch.cuda.is_available() else "cpu"
                logger.info(
                    f"  ep={epoch+1:04d} it={it+1:04d}/{n_iters} ({pct:5.1f}%) | "
                    f"loss={losses['total_loss']:.5f} sup={losses['supervised_loss']:.5f} "
                    f"fid={losses['fidelity_loss']:.5f} con={losses['consistency_loss']:.5f} "
                    f"λ={losses['lambda']:.4f} | eta={eta:.0f}s | {mem}"
                )
            t_iter = time.time()

        ep_time = time.time() - ep_start
        avg_t_total = (time.time() - wall_start) / (epoch - start_epoch + 1)
        eta_run = avg_t_total * (cfg.NUM_EPOCHS - epoch - 1)
        all_sup = [l["supervised_loss"] for l in losses_log]
        logger.info(f"{'═'*70}")
        logger.info(f"EPOCH {epoch+1:04d} SUMMARY | time={ep_time:.1f}s | ETA={eta_run/3600:.2f}h | "
                    f"sup_avg={np.mean(all_sup):.6f}")

        if (epoch + 1) % cfg.EVAL_INTERVAL == 0:
            eval_res = evaluate_model(teacher, backbone, diffusion, val_loader, cfg, logger)
            best_psnr = save_best_checkpoint(
                student, teacher, optimizer, epoch + 1, eval_res, cfg, logger, best_psnr)

        if scheduler is not None:
            scheduler.step()

    logger.info("=" * 70)
    logger.info(f"Training done. Best PSNR: {best_psnr:.4f} dB")
    logger.info(f"Total wall time: {(time.time()-wall_start)/3600:.2f}h")
    logger.info("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Approach A residual diffusion SR training — Swin2SR backbone")
    p.add_argument("--experiment-name", default="div2k_x4_residual_swin2sr")
    p.add_argument("--dataset-name", default=config.DATASET_NAME)
    p.add_argument("--dataset-mode", choices=["paired", "hr_only"], default=config.DATASET_MODE)
    p.add_argument("--scale-factor", type=int, default=config.LR_SCALE_FACTOR)
    p.add_argument("--labeled-hr-dir", default=config.LABELED_HR_DIR)
    p.add_argument("--labeled-lr-dir", default=config.LABELED_LR_DIR)
    p.add_argument("--unlabeled-lr-dir", default=config.UNLABELED_LR_DIR)
    p.add_argument("--train-hr-dir", default=config.TRAIN_HR_DIR)
    p.add_argument("--val-hr-dir", default=config.VAL_HR_DIR)
    p.add_argument("--checkpoint-root", default="./checkpoints")
    p.add_argument("--log-root", default="./logs")
    p.add_argument("--output-root", default="./outputs")
    p.add_argument("--num-labeled-samples", type=int, default=config.NUM_LABELED_SAMPLES)
    p.add_argument("--num-unlabeled-samples", type=int, default=config.NUM_UNLABELED_SAMPLES)
    p.add_argument("--num-val-samples", type=int, default=config.NUM_VAL_SAMPLES)
    p.add_argument("--num-epochs", type=int, default=config.NUM_EPOCHS)
    p.add_argument("--fidelity-l1-weight", type=float, default=config.FIDELITY_L1_WEIGHT)
    p.add_argument("--fidelity-lpips-weight", type=float, default=config.FIDELITY_LPIPS_WEIGHT)
    p.add_argument("--resume-checkpoint", default=None,
                   help="Path to a saved .pt checkpoint to resume training from")
    return p.parse_args()


def apply_args(cfg, args):
    cfg.EXPERIMENT_NAME = sanitize(args.experiment_name)
    cfg.DATASET_NAME = args.dataset_name
    cfg.DATASET_MODE = args.dataset_mode
    cfg.LR_SCALE_FACTOR = args.scale_factor
    cfg.LABELED_HR_DIR = args.labeled_hr_dir
    cfg.LABELED_LR_DIR = args.labeled_lr_dir
    cfg.UNLABELED_LR_DIR = args.unlabeled_lr_dir
    cfg.TRAIN_HR_DIR = args.train_hr_dir
    cfg.VAL_HR_DIR = args.val_hr_dir
    cfg.CHECKPOINT_DIR = os.path.join(args.checkpoint_root, cfg.EXPERIMENT_NAME)
    cfg.LOG_DIR = os.path.join(args.log_root, cfg.EXPERIMENT_NAME)
    cfg.OUTPUT_DIR = os.path.join(args.output_root, cfg.EXPERIMENT_NAME)
    cfg.NUM_LABELED_SAMPLES = args.num_labeled_samples
    cfg.NUM_UNLABELED_SAMPLES = args.num_unlabeled_samples
    cfg.NUM_VAL_SAMPLES = args.num_val_samples
    cfg.NUM_EPOCHS = args.num_epochs
    cfg.FIDELITY_L1_WEIGHT = args.fidelity_l1_weight
    cfg.FIDELITY_LPIPS_WEIGHT = args.fidelity_lpips_weight
    cfg.RESUME_CHECKPOINT = args.resume_checkpoint
    cfg.USE_RESIDUAL_DIFFUSION = True


if __name__ == "__main__":
    apply_args(config, parse_args())
    train(config)
