"""
Main training script for hierarchical semi-supervised super-resolution
Implements Algorithm 1 from the paper
- Logging: detailed .log file (no TensorBoard)
- Checkpointing: best model only (based on PSNR)
- GPU: defaults to the requested MIG UUID via CUDA_VISIBLE_DEVICES before torch
      is imported. A shell-provided CUDA_VISIBLE_DEVICES value is respected.
"""

import os

# ── MUST be set before `import torch` so CUDA sees exactly this physical GPU ──
# Using UUID (not index) so partitioning / reordering cannot affect selection.
REQUESTED_CUDA_VISIBLE_DEVICES = "MIG-2f219700-5dc6-59eb-81ef-2bb9414d3ec0"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", REQUESTED_CUDA_VISIBLE_DEVICES)

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from typing import Optional
import math
import logging
import time
import argparse
import re

from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn

import random
from torch.utils.data import Subset
from dataset import SuperResolutionDataset, custom_collate_unlabeled
from torchvision import transforms

from config import config
from dataset import get_dataloaders, HierarchicalPatchExtractor
from model import HierarchicalUNet
from diffusion import DiffusionFramework

from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# Logger setup  (file + console)
# ─────────────────────────────────────────────────────────────────────────────
def setup_logger(log_dir: str, experiment_name: Optional[str] = None) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{experiment_name}_" if experiment_name else ""
    log_path = os.path.join(log_dir, f"{prefix}train_{run_id}.log")

    logger = logging.getLogger("hierarchical_sr")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # File handler — full detail
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))

    # Console handler — INFO and above
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                                      datefmt="%H:%M:%S"))

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info(f"Log file: {log_path}")
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# EMA Teacher
# ─────────────────────────────────────────────────────────────────────────────
class EMAModel:
    """Exponential Moving Average for model parameters"""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        """θ_ψ ← m * θ_ψ + (1 - m) * θ_φ"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.backup[name])
        self.backup = {}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_consistency_weight(epoch: int, config) -> float:
    if epoch >= config.CONSISTENCY_RAMPUP_EPOCHS:
        return config.CONSISTENCY_WEIGHT
    return config.CONSISTENCY_WEIGHT * (epoch / config.CONSISTENCY_RAMPUP_EPOCHS)


def calculate_psnr(img1, img2) -> float:
    """Tensors [C,H,W] in [-1,1] → PSNR (dB)"""
    img1 = torch.clamp((img1 + 1.0) / 2.0, 0, 1)
    img2 = torch.clamp((img2 + 1.0) / 2.0, 0, 1)
    mse = torch.mean((img1 - img2) ** 2)
    if mse < 1e-10:
        return 100.0
    return 20 * math.log10(1.0 / math.sqrt(mse.item()))


def calculate_ssim(img1, img2) -> float:
    """Tensors [C,H,W] in [-1,1] → SSIM"""
    img1 = np.clip((img1.cpu().numpy() + 1.0) / 2.0, 0, 1)
    img2 = np.clip((img2.cpu().numpy() + 1.0) / 2.0, 0, 1)
    img1 = np.transpose(img1, (1, 2, 0))
    img2 = np.transpose(img2, (1, 2, 0))
    return ssim_fn(img1, img2, channel_axis=2, data_range=1.0)


def gpu_memory_stats(device) -> str:
    """Return a compact GPU memory string."""
    alloc = torch.cuda.memory_allocated(device) / 1e9
    reserved = torch.cuda.memory_reserved(device) / 1e9
    return f"GPU mem alloc={alloc:.2f}GB reserved={reserved:.2f}GB"


def sanitize_experiment_name(name: str) -> str:
    """Keep experiment names filesystem-friendly."""
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return clean.strip("._-") or "experiment"


def extract_aligned_patches(patch_extractor, image, offsets):
    """Extract patches from image using offsets chosen from its paired image."""
    return [
        patch_extractor.extract_patch(image, level, offsets[level])
        for level in range(patch_extractor.num_levels)
    ]


def build_dataset_splits(config, transform, logger):
    """Create train/unlabeled/validation splits for paired or HR-only data."""
    if config.DATASET_MODE == 'hr_only':
        train_hr_dir = config.TRAIN_HR_DIR or config.LABELED_HR_DIR
        val_hr_dir = config.VAL_HR_DIR

        labeled_dataset_full = SuperResolutionDataset(
            lr_dir=None, hr_dir=train_hr_dir, transform=transform,
            image_size=config.IMAGE_SIZE, scale_factor=config.LR_SCALE_FACTOR,
            generate_lr=True, return_hr=True
        )
        unlabeled_dataset_full = SuperResolutionDataset(
            lr_dir=None, hr_dir=train_hr_dir, transform=transform,
            image_size=config.IMAGE_SIZE, scale_factor=config.LR_SCALE_FACTOR,
            generate_lr=True, return_hr=False
        )

        random.seed(42)
        labeled_indices = random.sample(
            range(len(labeled_dataset_full)),
            min(config.NUM_LABELED_SAMPLES, len(labeled_dataset_full))
        )
        unlabeled_indices = random.sample(
            range(len(unlabeled_dataset_full)),
            min(config.NUM_UNLABELED_SAMPLES, len(unlabeled_dataset_full))
        )

        labeled_dataset = Subset(labeled_dataset_full, labeled_indices)
        unlabeled_dataset = Subset(unlabeled_dataset_full, unlabeled_indices)

        if val_hr_dir:
            val_dataset_full = SuperResolutionDataset(
                lr_dir=None, hr_dir=val_hr_dir, transform=transform,
                image_size=config.IMAGE_SIZE, scale_factor=config.LR_SCALE_FACTOR,
                generate_lr=True, return_hr=True
            )
            val_indices = random.sample(
                range(len(val_dataset_full)),
                min(config.NUM_VAL_SAMPLES, len(val_dataset_full))
            )
            val_dataset = Subset(val_dataset_full, val_indices)
        else:
            remaining = list(set(range(len(labeled_dataset_full))) - set(labeled_indices))
            val_indices = random.sample(remaining, min(config.NUM_VAL_SAMPLES, len(remaining)))
            val_dataset = Subset(labeled_dataset_full, val_indices)

        logger.info(f"HR-only source — train_hr={train_hr_dir} val_hr={val_hr_dir or '<held-out train split>'}")
    elif config.DATASET_MODE == 'paired':
        labeled_dataset_full = SuperResolutionDataset(
            lr_dir=config.LABELED_LR_DIR, hr_dir=config.LABELED_HR_DIR,
            transform=transform, image_size=config.IMAGE_SIZE,
            scale_factor=config.LR_SCALE_FACTOR
        )
        unlabeled_dataset_full = SuperResolutionDataset(
            lr_dir=config.UNLABELED_LR_DIR, hr_dir=None,
            transform=transform, image_size=config.IMAGE_SIZE,
            scale_factor=config.LR_SCALE_FACTOR
        )

        random.seed(42)
        labeled_indices = random.sample(
            range(len(labeled_dataset_full)),
            min(config.NUM_LABELED_SAMPLES, len(labeled_dataset_full))
        )
        unlabeled_indices = random.sample(
            range(len(unlabeled_dataset_full)),
            min(config.NUM_UNLABELED_SAMPLES, len(unlabeled_dataset_full))
        )
        remaining = list(set(range(len(labeled_dataset_full))) - set(labeled_indices))
        val_indices = random.sample(remaining, min(config.NUM_VAL_SAMPLES, len(remaining)))

        labeled_dataset = Subset(labeled_dataset_full, labeled_indices)
        unlabeled_dataset = Subset(unlabeled_dataset_full, unlabeled_indices)
        val_dataset = Subset(labeled_dataset_full, val_indices)
        logger.info(
            f"Paired source — labeled_hr={config.LABELED_HR_DIR} "
            f"labeled_lr={config.LABELED_LR_DIR} unlabeled_lr={config.UNLABELED_LR_DIR}"
        )
    else:
        raise ValueError(f"Unknown DATASET_MODE: {config.DATASET_MODE}")

    return labeled_dataset_full, unlabeled_dataset_full, labeled_dataset, unlabeled_dataset, val_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_model(model, diffusion, dataloader, config, logger, num_samples=20):
    model.eval()
    psnr_values, ssim_values = [], []
    patch_extractor = HierarchicalPatchExtractor(config.NUM_HIERARCHY_LEVELS, config.PATCH_SIZE)
    sample_count = 0

    eval_start = time.time()
    for batch_idx, (lr_images, hr_images) in enumerate(dataloader):
        if sample_count >= num_samples:
            break
        lr_images = lr_images.to(config.DEVICE)
        hr_images = hr_images.to(config.DEVICE)

        for i in range(min(lr_images.shape[0], num_samples - sample_count)):
            hr_patches, offsets = patch_extractor.extract_nested_patches(hr_images[i])
            lr_patches = extract_aligned_patches(patch_extractor, lr_images[i], offsets)
            gt_patch = hr_patches[-1]

            context = None
            for level in range(config.NUM_HIERARCHY_LEVELS):
                level_tensor = torch.tensor([level], device=config.DEVICE)
                lr_patch = lr_patches[level].unsqueeze(0)
                sr_patch = diffusion.p_sample_loop(
                    model,
                    (1, config.IN_CHANNELS, config.PATCH_SIZE, config.PATCH_SIZE),
                    lr_patch,
                    context,
                    level_tensor,
                    num_inference_steps=config.NUM_INFERENCE_STEPS
                )
                if level < config.NUM_HIERARCHY_LEVELS - 1:
                    context = model.context_encoder(sr_patch)

            p = calculate_psnr(sr_patch[0], gt_patch)
            s = calculate_ssim(sr_patch[0], gt_patch)

            logger.debug(
                f"  [eval sample {sample_count+1:03d}] "
                f"PSNR={p:.3f} dB  SSIM={s:.5f}"
            )

            psnr_values.append(p)
            ssim_values.append(s)
            sample_count += 1

    elapsed = time.time() - eval_start
    avg_psnr = float(np.mean(psnr_values))
    avg_ssim = float(np.mean(ssim_values))
    std_psnr = float(np.std(psnr_values))
    std_ssim = float(np.std(ssim_values))
    min_psnr = float(np.min(psnr_values))
    max_psnr = float(np.max(psnr_values))

    logger.info(
        f"EVAL | samples={sample_count} | "
        f"PSNR={avg_psnr:.4f}±{std_psnr:.4f} dB "
        f"[min={min_psnr:.3f} max={max_psnr:.3f}] | "
        f"SSIM={avg_ssim:.5f}±{std_ssim:.5f} | "
        f"elapsed={elapsed:.1f}s"
    )

    return {
        'psnr': avg_psnr, 'ssim': avg_ssim,
        'psnr_std': std_psnr, 'ssim_std': std_ssim,
        'psnr_min': min_psnr, 'psnr_max': max_psnr,
        'psnr_values': psnr_values, 'ssim_values': ssim_values,
        'num_samples': sample_count, 'elapsed_s': elapsed,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Train step
# ─────────────────────────────────────────────────────────────────────────────
def train_step(student_model, teacher_model, diffusion, patch_extractor,
               labeled_batch, unlabeled_batch, optimizer, epoch, iteration, config):
    student_model.train()
    teacher_model.eval()
    optimizer.zero_grad()

    lr_labeled, hr_labeled = labeled_batch
    lr_labeled = lr_labeled.to(config.DEVICE)
    hr_labeled = hr_labeled.to(config.DEVICE)
    lr_unlabeled = unlabeled_batch.to(config.DEVICE) if unlabeled_batch is not None else None

    # ── Supervised loss ──────────────────────────────────────────────────────
    supervised_loss = 0.0
    for i in range(lr_labeled.shape[0]):
        patches, offsets = patch_extractor.extract_nested_patches(hr_labeled[i])
        lr_patches = extract_aligned_patches(patch_extractor, lr_labeled[i], offsets)
        context = None
        for level in range(config.NUM_HIERARCHY_LEVELS):
            patch = patches[level].unsqueeze(0)
            lr_patch = lr_patches[level].unsqueeze(0)
            level_tensor = torch.tensor([level], device=config.DEVICE)
            loss = diffusion.compute_loss(student_model, patch, lr_patch, context, level_tensor)
            supervised_loss += loss
            if level < config.NUM_HIERARCHY_LEVELS - 1:
                with torch.no_grad():
                    context = student_model.context_encoder(patch)
    supervised_loss = supervised_loss / (lr_labeled.shape[0] * config.NUM_HIERARCHY_LEVELS)

    # ── Consistency loss (every 10 iterations, 2 unlabeled samples) ──────────
    consistency_loss = 0.0
    if lr_unlabeled is not None and iteration % 10 == 0:
        num_s = min(2, lr_unlabeled.shape[0])
        u_sub = lr_unlabeled[:num_s]
        total = num_s * config.NUM_HIERARCHY_LEVELS
        noise_patches = torch.randn(total, config.IN_CHANNELS, config.PATCH_SIZE, config.PATCH_SIZE,
                                    device=config.DEVICE)
        t = torch.randint(0, config.TIMESTEPS, (total,), device=config.DEVICE).long()
        lr_cond_patches = []
        level_ids = []
        for i in range(num_s):
            u_patches, _ = patch_extractor.extract_nested_patches(u_sub[i])
            for level in range(config.NUM_HIERARCHY_LEVELS):
                lr_cond_patches.append(u_patches[level])
                level_ids.append(level)
        levels = torch.tensor(level_ids, device=config.DEVICE, dtype=torch.long)
        lr_cond = torch.stack(lr_cond_patches, dim=0)
        with torch.no_grad():
            teacher_pred = teacher_model(noise_patches, t, lr_cond, None, levels)
        student_pred = student_model(noise_patches, t, lr_cond, None, levels)
        consistency_loss = F.mse_loss(student_pred, teacher_pred)

    # ── Total loss ────────────────────────────────────────────────────────────
    lam = get_consistency_weight(epoch, config)
    total_loss = supervised_loss + lam * consistency_loss
    total_loss.backward()
    if config.GRADIENT_CLIP > 0:
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), config.GRADIENT_CLIP)
    optimizer.step()

    return {
        'total_loss': total_loss.item(),
        'supervised_loss': supervised_loss.item(),
        'consistency_loss': consistency_loss.item() if isinstance(consistency_loss, torch.Tensor) else float(consistency_loss),
        'lambda': lam,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Hierarchical HR generation (for logging only)
# ─────────────────────────────────────────────────────────────────────────────
def generate_hierarchical_hr(model, diffusion, lr_image, config):
    model.eval()
    context = None
    generated_patches = []
    patch_extractor = HierarchicalPatchExtractor(config.NUM_HIERARCHY_LEVELS, config.PATCH_SIZE)
    lr_patches, _ = patch_extractor.extract_nested_patches(lr_image[0])
    for level in range(config.NUM_HIERARCHY_LEVELS):
        level_tensor = torch.tensor([level], device=config.DEVICE)
        lr_patch = lr_patches[level].unsqueeze(0)
        patch = diffusion.p_sample_loop(
            model, (1, config.IN_CHANNELS, config.PATCH_SIZE, config.PATCH_SIZE),
            lr_patch, context, level_tensor,
            num_inference_steps=config.NUM_INFERENCE_STEPS
        )
        generated_patches.append(patch)
        if level < config.NUM_HIERARCHY_LEVELS - 1:
            context = model.context_encoder(patch)
    finest = generated_patches[-1]
    return F.interpolate(finest, size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
                         mode='bilinear', align_corners=False)


# ─────────────────────────────────────────────────────────────────────────────
# Save best checkpoint
# ─────────────────────────────────────────────────────────────────────────────
def save_best_checkpoint(student_model, teacher_model, optimizer, epoch,
                         eval_results, config, logger, best_psnr):
    current_psnr = eval_results['psnr']
    ckpt_prefix = f"{config.EXPERIMENT_NAME}_"
    if current_psnr <= best_psnr:
        logger.info(
            f"CKPT | epoch={epoch} | PSNR={current_psnr:.4f} <= best={best_psnr:.4f} — skipped"
        )
        return best_psnr

    # Remove previous best checkpoint file(s)
    for f in os.listdir(config.CHECKPOINT_DIR):
        if f.startswith(f"{ckpt_prefix}best_checkpoint"):
            old_path = os.path.join(config.CHECKPOINT_DIR, f)
            os.remove(old_path)
            logger.info(f"CKPT | Removed old best: {old_path}")

    ckpt_name = f"{ckpt_prefix}best_checkpoint_epoch{epoch:04d}_psnr{current_psnr:.4f}.pt"
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, ckpt_name)
    torch.save({
        'epoch': epoch,
        'student_state_dict': student_model.state_dict(),
        'teacher_state_dict': teacher_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'psnr': current_psnr,
        'ssim': eval_results['ssim'],
        'psnr_std': eval_results['psnr_std'],
        'ssim_std': eval_results['ssim_std'],
    }, ckpt_path)
    logger.info(
        f"CKPT | NEW BEST saved → {ckpt_path} "
        f"(PSNR {best_psnr:.4f} → {current_psnr:.4f} dB)"
    )
    return current_psnr


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────
def train(config):
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    logger = setup_logger(config.LOG_DIR, config.EXPERIMENT_NAME)

    # ── Device info ────────────────────────────────────────────────────────────
    device_str = str(config.DEVICE)
    logger.info("=" * 70)
    logger.info("Hierarchical Semi-Supervised Super-Resolution — Training Start")
    logger.info(f"Experiment      : {config.EXPERIMENT_NAME}")
    logger.info(f"Dataset         : {config.DATASET_NAME} ({config.DATASET_MODE}, {config.LR_SCALE_FACTOR}x)")
    logger.info(f"Device          : {device_str}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device     : {torch.cuda.get_device_name(config.DEVICE)}")
        logger.info(f"CUDA visible    : {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
        logger.info(f"VRAM total      : {torch.cuda.get_device_properties(config.DEVICE).total_memory / 1e9:.2f} GB")
    logger.info(f"Image size      : {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    logger.info(f"Patch size      : {config.PATCH_SIZE}x{config.PATCH_SIZE}")
    logger.info(f"Hierarchy lvls  : {config.NUM_HIERARCHY_LEVELS}")
    logger.info(f"Diffusion steps : {config.TIMESTEPS}  (inference: {config.NUM_INFERENCE_STEPS})")
    logger.info(f"Epochs          : {config.NUM_EPOCHS}")
    logger.info(f"LR              : {config.LEARNING_RATE}  scheduler={config.LR_SCHEDULER}")
    logger.info(f"Batch labeled   : {config.BATCH_SIZE_LABELED}   unlabeled: {config.BATCH_SIZE_UNLABELED}")
    logger.info(f"EMA momentum    : {config.EMA_MOMENTUM}")
    logger.info(f"Consistency λ   : {config.CONSISTENCY_WEIGHT}  rampup={config.CONSISTENCY_RAMPUP_EPOCHS}")
    logger.info(f"Gradient clip   : {config.GRADIENT_CLIP}")
    logger.info(f"Eval interval   : every {config.EVAL_INTERVAL} epochs")
    logger.info(f"Checkpoint dir  : {config.CHECKPOINT_DIR}  (best-only)")
    logger.info("=" * 70)

    # ── Datasets ───────────────────────────────────────────────────────────────
    logger.info("Loading datasets...")
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    (
        labeled_dataset_full,
        unlabeled_dataset_full,
        labeled_dataset,
        unlabeled_dataset,
        val_dataset,
    ) = build_dataset_splits(config, transform, logger)

    logger.info(
        f"Dataset split — labeled={len(labeled_dataset)} "
        f"unlabeled={len(unlabeled_dataset)} val={len(val_dataset)}"
    )
    logger.info(
        f"Full dataset  — labeled={len(labeled_dataset_full)} "
        f"unlabeled={len(unlabeled_dataset_full)}"
    )

    labeled_loader = torch.utils.data.DataLoader(
        labeled_dataset, batch_size=config.BATCH_SIZE_LABELED,
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY
    )
    unlabeled_loader = torch.utils.data.DataLoader(
        unlabeled_dataset, batch_size=config.BATCH_SIZE_UNLABELED,
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        collate_fn=custom_collate_unlabeled
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE_LABELED,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY
    )

    # ── Models ─────────────────────────────────────────────────────────────────
    logger.info("Initializing models...")
    student_model = HierarchicalUNet(config).to(config.DEVICE)
    teacher_model = HierarchicalUNet(config).to(config.DEVICE)
    teacher_model.load_state_dict(student_model.state_dict())

    num_params = sum(p.numel() for p in student_model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {num_params:,}  ({num_params/1e6:.1f}M)")

    ema       = EMAModel(teacher_model, decay=config.EMA_MOMENTUM)
    diffusion = DiffusionFramework(config)
    patch_extractor = HierarchicalPatchExtractor(config.NUM_HIERARCHY_LEVELS, config.PATCH_SIZE)

    optimizer = torch.optim.Adam(student_model.parameters(),
                                 lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
                 if config.LR_SCHEDULER == 'cosine' else None)

    # ── Training loop ──────────────────────────────────────────────────────────
    logger.info("Starting training...")
    global_step  = 0
    best_psnr    = -float('inf')
    eval_results = {}

    # Track overall training start for ETA
    train_wall_start = time.time()

    for epoch in range(config.NUM_EPOCHS):
        epoch_start = time.time()
        logger.info(f"{'─'*70}")
        logger.info(
            f"EPOCH {epoch+1}/{config.NUM_EPOCHS} START | "
            f"lr={optimizer.param_groups[0]['lr']:.6e} | "
            f"best_psnr_so_far={best_psnr:.4f} dB"
        )

        labeled_iter   = iter(labeled_loader)
        unlabeled_iter = iter(unlabeled_loader)
        num_iters      = max(len(labeled_loader), len(unlabeled_loader))
        epoch_losses   = []
        iter_times     = []
        iter_start     = time.time()

        # ── Iteration loop (no tqdm — single-line periodic log) ───────────────
        for iteration in range(num_iters):
            try:
                labeled_batch = next(labeled_iter)
            except StopIteration:
                labeled_iter  = iter(labeled_loader)
                labeled_batch = next(labeled_iter)

            try:
                unlabeled_batch = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter  = iter(unlabeled_loader)
                unlabeled_batch = next(unlabeled_iter)

            losses = train_step(
                student_model, teacher_model, diffusion, patch_extractor,
                labeled_batch, unlabeled_batch,
                optimizer, epoch, iteration, config
            )
            epoch_losses.append(losses)
            iter_times.append(time.time() - iter_start)
            iter_start = time.time()

            ema.update(student_model)
            ema.apply_shadow()

            # Single-line progress log every LOG_INTERVAL steps
            if (iteration + 1) % config.LOG_INTERVAL == 0 or (iteration + 1) == num_iters:
                done_pct   = 100.0 * (iteration + 1) / num_iters
                avg_iter_t = float(np.mean(iter_times[-config.LOG_INTERVAL:]))
                iters_left = num_iters - (iteration + 1)
                eta_epoch  = avg_iter_t * iters_left
                mem        = gpu_memory_stats(config.DEVICE) if torch.cuda.is_available() else "cpu"
                logger.info(
                    f"  ep={epoch+1:04d} iter={iteration+1:04d}/{num_iters} ({done_pct:5.1f}%) | "
                    f"loss={losses['total_loss']:.5f} "
                    f"sup={losses['supervised_loss']:.5f} "
                    f"con={losses['consistency_loss']:.5f} "
                    f"λ={losses['lambda']:.4f} | "
                    f"iter_t={avg_iter_t:.3f}s eta_epoch={eta_epoch:.0f}s | "
                    f"{mem}"
                )

            global_step += 1

        # ── Detailed epoch summary ─────────────────────────────────────────────
        epoch_elapsed  = time.time() - epoch_start
        epochs_done    = epoch + 1
        epochs_left    = config.NUM_EPOCHS - epochs_done
        avg_epoch_time = (time.time() - train_wall_start) / epochs_done
        eta_total      = avg_epoch_time * epochs_left

        all_total = [l['total_loss']       for l in epoch_losses]
        all_sup   = [l['supervised_loss']  for l in epoch_losses]
        all_con   = [l['consistency_loss'] for l in epoch_losses]

        logger.info(f"{'═'*70}")
        logger.info(
            f"EPOCH {epoch+1:04d}/{config.NUM_EPOCHS} SUMMARY"
        )
        logger.info(
            f"  Timing     : epoch={epoch_elapsed:.1f}s | "
            f"avg_iter={np.mean(iter_times):.3f}s | "
            f"throughput={num_iters/epoch_elapsed:.2f} iters/s | "
            f"ETA_run={eta_total/3600:.2f}h ({eta_total:.0f}s)"
        )
        logger.info(
            f"  Loss total : avg={np.mean(all_total):.6f} "
            f"min={np.min(all_total):.6f} "
            f"max={np.max(all_total):.6f} "
            f"std={np.std(all_total):.6f}"
        )
        logger.info(
            f"  Loss sup   : avg={np.mean(all_sup):.6f} "
            f"min={np.min(all_sup):.6f} "
            f"max={np.max(all_sup):.6f} "
            f"std={np.std(all_sup):.6f}"
        )
        logger.info(
            f"  Loss con   : avg={np.mean(all_con):.6f} "
            f"min={np.min(all_con):.6f} "
            f"max={np.max(all_con):.6f} "
            f"std={np.std(all_con):.6f}"
        )
        logger.info(
            f"  Optim      : lr={optimizer.param_groups[0]['lr']:.6e} | "
            f"lambda={float(np.mean([l['lambda'] for l in epoch_losses])):.4f} | "
            f"grad_clip={config.GRADIENT_CLIP}"
        )
        if torch.cuda.is_available():
            logger.info(f"  GPU mem    : {gpu_memory_stats(config.DEVICE)}")
        logger.info(
            f"  Progress   : epoch {epoch+1}/{config.NUM_EPOCHS} "
            f"({100.0 * (epoch + 1) / config.NUM_EPOCHS:.1f}%) | "
            f"global_step={global_step:,} | best_psnr={best_psnr:.4f} dB"
        )
        logger.info(f"{'═'*70}")

        # ── Evaluation ─────────────────────────────────────────────────────────
        if (epoch + 1) % config.EVAL_INTERVAL == 0:
            logger.info(f"Running evaluation at epoch {epoch+1}...")
            eval_results = evaluate_model(
                teacher_model, diffusion, val_loader, config, logger, num_samples=20
            )
            for idx, (pv, sv) in enumerate(zip(eval_results['psnr_values'],
                                               eval_results['ssim_values'])):
                logger.debug(
                    f"  val_sample={idx+1:03d} PSNR={pv:.4f} dB  SSIM={sv:.6f}"
                )

            best_psnr = save_best_checkpoint(
                student_model, teacher_model, optimizer,
                epoch + 1, eval_results, config, logger, best_psnr
            )

        # ── LR step ────────────────────────────────────────────────────────────
        if scheduler is not None:
            scheduler.step()

    logger.info("=" * 70)
    logger.info("Training completed!")
    logger.info(f"Best PSNR achieved : {best_psnr:.4f} dB")
    logger.info(f"Total wall time    : {(time.time()-train_wall_start)/3600:.2f}h")
    logger.info("=" * 70)


def parse_args():
    parser = argparse.ArgumentParser(description="Train hierarchical semi-supervised SR")
    parser.add_argument("--experiment-name", type=str, default=config.EXPERIMENT_NAME)
    parser.add_argument("--dataset-name", type=str, default=config.DATASET_NAME)
    parser.add_argument("--dataset-mode", type=str, choices=["paired", "hr_only"], default=config.DATASET_MODE)
    parser.add_argument("--scale-factor", type=int, default=config.LR_SCALE_FACTOR)

    parser.add_argument("--labeled-hr-dir", type=str, default=config.LABELED_HR_DIR)
    parser.add_argument("--labeled-lr-dir", type=str, default=config.LABELED_LR_DIR)
    parser.add_argument("--unlabeled-lr-dir", type=str, default=config.UNLABELED_LR_DIR)
    parser.add_argument("--train-hr-dir", type=str, default=config.TRAIN_HR_DIR)
    parser.add_argument("--val-hr-dir", type=str, default=config.VAL_HR_DIR)

    parser.add_argument("--checkpoint-root", type=str, default="./checkpoints")
    parser.add_argument("--log-root", type=str, default="./logs")
    parser.add_argument("--output-root", type=str, default="./outputs")

    parser.add_argument("--num-labeled-samples", type=int, default=config.NUM_LABELED_SAMPLES)
    parser.add_argument("--num-unlabeled-samples", type=int, default=config.NUM_UNLABELED_SAMPLES)
    parser.add_argument("--num-val-samples", type=int, default=config.NUM_VAL_SAMPLES)
    parser.add_argument("--num-epochs", type=int, default=config.NUM_EPOCHS)
    return parser.parse_args()


def apply_cli_overrides(config, args):
    config.EXPERIMENT_NAME = sanitize_experiment_name(args.experiment_name)
    config.DATASET_NAME = args.dataset_name
    config.DATASET_MODE = args.dataset_mode
    config.LR_SCALE_FACTOR = args.scale_factor

    config.LABELED_HR_DIR = args.labeled_hr_dir
    config.LABELED_LR_DIR = args.labeled_lr_dir
    config.UNLABELED_LR_DIR = args.unlabeled_lr_dir
    config.TRAIN_HR_DIR = args.train_hr_dir
    config.VAL_HR_DIR = args.val_hr_dir

    config.CHECKPOINT_DIR = os.path.join(args.checkpoint_root, config.EXPERIMENT_NAME)
    config.LOG_DIR = os.path.join(args.log_root, config.EXPERIMENT_NAME)
    config.OUTPUT_DIR = os.path.join(args.output_root, config.EXPERIMENT_NAME)

    config.NUM_LABELED_SAMPLES = args.num_labeled_samples
    config.NUM_UNLABELED_SAMPLES = args.num_unlabeled_samples
    config.NUM_VAL_SAMPLES = args.num_val_samples
    config.NUM_EPOCHS = args.num_epochs


if __name__ == '__main__':
    apply_cli_overrides(config, parse_args())
    train(config)
