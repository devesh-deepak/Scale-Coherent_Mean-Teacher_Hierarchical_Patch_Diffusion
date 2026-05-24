"""
Evaluation / inference for the hierarchical SR models.

Two model variants are supported:
  - HierarchicalUNet (v1): original model; load with load_model() / super_resolve_image().
  - ResidualHierarchicalUNet (Approach A): load with load_residual_model();
    full-image inference with super_resolve_image_residual().
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import argparse

from config import config
from model import HierarchicalUNet, ResidualHierarchicalUNet
from diffusion import DiffusionFramework
from dataset import HierarchicalPatchExtractor


def load_model(checkpoint_path: str, config):
    """Load trained model from checkpoint"""
    model = HierarchicalUNet(config).to(config.DEVICE)
    
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    
    # Training evaluates and checkpoints by EMA teacher quality, so prefer it
    # when both weights are present.
    if 'teacher_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['teacher_state_dict'])
    elif 'student_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['student_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


@torch.no_grad()
def super_resolve_image(model: HierarchicalUNet, lr_image: torch.Tensor,
                       diffusion: DiffusionFramework, config) -> torch.Tensor:
    """
    Perform super-resolution on a single LR image
    
    Args:
        model: Trained denoising model
        lr_image: Low-resolution input [1, C, H, W]
        diffusion: Diffusion framework
        config: Configuration object
        
    Returns:
        Super-resolved HR image [1, C, H, W]
    """
    model.eval()
    
    # Generate HR image hierarchically
    generated_patches = []
    context = None
    patch_extractor = HierarchicalPatchExtractor(
        config.NUM_HIERARCHY_LEVELS,
        config.PATCH_SIZE
    )
    lr_patches, _ = patch_extractor.extract_nested_patches(lr_image[0])
    
    for level in range(config.NUM_HIERARCHY_LEVELS):
        level_tensor = torch.tensor([level], device=config.DEVICE)
        lr_patch = lr_patches[level].unsqueeze(0)
        
        # Generate patch at this level
        patch_shape = (1, config.IN_CHANNELS, config.PATCH_SIZE, config.PATCH_SIZE)
        
        patch = diffusion.p_sample_loop(
            model,
            patch_shape,
            lr_patch,
            context,
            level_tensor,
            num_inference_steps=config.NUM_INFERENCE_STEPS
        )
        
        generated_patches.append(patch)
        
        # Encode as context for next level
        if level < config.NUM_HIERARCHY_LEVELS - 1:
            context = model.context_encoder(patch)
    
    # Reconstruct full HR image from finest level
    # In a complete implementation, you'd reconstruct from all patches
    finest_patch = generated_patches[-1]
    hr_image = torch.nn.functional.interpolate(
        finest_patch,
        size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
        mode='bilinear',
        align_corners=False
    )
    
    return hr_image


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized tensor to image array"""
    # Denormalize from [-1, 1] to [0, 1]
    tensor = (tensor + 1.0) / 2.0
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy
    image = tensor.cpu().numpy()
    image = np.transpose(image, (1, 2, 0))  # CHW -> HWC
    image = (image * 255).astype(np.uint8)
    
    return image


def evaluate_on_directory(checkpoint_path: str, input_dir: str, output_dir: str, config):
    """
    Evaluate model on all images in a directory
    
    Args:
        checkpoint_path: Path to model checkpoint
        input_dir: Directory containing LR images
        output_dir: Directory to save SR images
        config: Configuration object
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = load_model(checkpoint_path, config)
    diffusion = DiffusionFramework(config)
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Get list of images
    image_files = [f for f in os.listdir(input_dir) 
                  if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
    
    print(f"Processing {len(image_files)} images...")
    
    for img_file in tqdm(image_files):
        # Load and preprocess image
        img_path = os.path.join(input_dir, img_file)
        lr_image = Image.open(img_path).convert('RGB')
        lr_tensor = transform(lr_image).unsqueeze(0).to(config.DEVICE)
        
        # Super-resolve
        hr_tensor = super_resolve_image(model, lr_tensor, diffusion, config)
        
        # Convert to image and save
        hr_image = denormalize(hr_tensor[0])
        hr_pil = Image.fromarray(hr_image)
        
        output_path = os.path.join(output_dir, f'sr_{img_file}')
        hr_pil.save(output_path)
    
    print(f"Results saved to {output_dir}")


def evaluate_single_image(checkpoint_path: str, input_path: str, output_path: str, config):
    """
    Evaluate model on a single image
    
    Args:
        checkpoint_path: Path to model checkpoint
        input_path: Path to input LR image
        output_path: Path to save SR image
        config: Configuration object
    """
    # Load model
    print("Loading model...")
    model = load_model(checkpoint_path, config)
    diffusion = DiffusionFramework(config)
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Load and preprocess image
    print(f"Processing {input_path}...")
    lr_image = Image.open(input_path).convert('RGB')
    lr_tensor = transform(lr_image).unsqueeze(0).to(config.DEVICE)
    
    # Super-resolve
    hr_tensor = super_resolve_image(model, lr_tensor, diffusion, config)
    
    # Convert to image and save
    hr_image = denormalize(hr_tensor[0])
    hr_pil = Image.fromarray(hr_image)
    hr_pil.save(output_path)
    
    print(f"Result saved to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Approach A: Residual model inference
# ─────────────────────────────────────────────────────────────────────────────

def load_residual_model(checkpoint_path: str, cfg) -> ResidualHierarchicalUNet:
    """Load a ResidualHierarchicalUNet checkpoint (Approach A)."""
    model = ResidualHierarchicalUNet(cfg).to(cfg.DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=cfg.DEVICE, weights_only=False)
    if "teacher_state_dict" in ckpt:
        model.load_state_dict(ckpt["teacher_state_dict"])
    elif "student_state_dict" in ckpt:
        model.load_state_dict(ckpt["student_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


@torch.no_grad()
def super_resolve_image_residual(
    model: ResidualHierarchicalUNet,
    backbone,
    lr_image: torch.Tensor,
    diffusion: DiffusionFramework,
    cfg,
) -> torch.Tensor:
    """
    Approach A full-image SR inference.

    Steps:
      1. Backbone: LR → x_base (HR-resolution estimate).
      2. Hierarchical residual diffusion on patches from x_base.
      3. Final SR = x_base + predicted residual.

    Args:
        model:     ResidualHierarchicalUNet (EMA teacher).
        backbone:  RRDBBackbone (frozen).
        lr_image:  [1, C, H_lr, W_lr] actual LR in [-1, 1].
        diffusion: DiffusionFramework instance.
        cfg:       Config object.

    Returns:
        SR image [1, C, H_hr, W_hr] in [-1, 1].
    """
    model.eval()
    patch_extractor = HierarchicalPatchExtractor(cfg.NUM_HIERARCHY_LEVELS, cfg.PATCH_SIZE)

    # ── Step 1: backbone produces full-resolution base estimate ──────────────
    x_base_full = backbone(lr_image)  # [1, C, H_hr, W_hr]  in [-1, 1]

    # ── Step 2: bicubic-upsample LR to x_base resolution for diffusion cond ─
    hr_h, hr_w = x_base_full.shape[2], x_base_full.shape[3]
    lr_up = F.interpolate(lr_image, size=(hr_h, hr_w), mode="bicubic", align_corners=False)

    # ── Step 3: hierarchical residual diffusion ──────────────────────────────
    # For images that fit a single patch-set (training resolution), run one pass.
    # For larger inputs, run patch-by-patch and assemble.
    patch_sz = cfg.PATCH_SIZE  # 64 — size of patches in HR space

    if hr_h <= patch_sz * 4 and hr_w <= patch_sz * 4:
        # Single-pass hierarchical inference (training-scale images)
        xb_patches, offsets = patch_extractor.extract_nested_patches(x_base_full[0])
        lr_patches = [
            patch_extractor.extract_patch(lr_up[0], lv, offsets[lv])
            for lv in range(cfg.NUM_HIERARCHY_LEVELS)
        ]

        context = None
        sr_patch_finest = None
        for lv in range(cfg.NUM_HIERARCHY_LEVELS):
            lr_p = lr_patches[lv].unsqueeze(0)
            xb_p = xb_patches[lv].unsqueeze(0)
            lv_t = torch.tensor([lv], device=cfg.DEVICE)

            res_hat = diffusion.p_sample_loop_residual(
                model, (1, cfg.IN_CHANNELS, patch_sz, patch_sz),
                lr_p, xb_p, context, lv_t,
                num_inference_steps=cfg.NUM_INFERENCE_STEPS,
            )
            sr_patch_finest = (xb_p + res_hat).clamp(-1.0, 1.0)

            if lv < cfg.NUM_HIERARCHY_LEVELS - 1:
                context = model.context_encoder(sr_patch_finest)

        # Embed the refined finest patch back into x_base_full
        y0 = offsets[-1][0] if offsets else 0
        x0 = offsets[-1][1] if offsets else 0
        output = x_base_full.clone()
        output[0, :, y0:y0 + patch_sz, x0:x0 + patch_sz] = sr_patch_finest[0]
        return output

    # ── Non-overlapping tiled inference for full benchmark images ────────────
    # Tile x_base (HR space) into patch_sz × patch_sz tiles.
    # Each tile gets its own diffusion pass. Coarse context is shared per-tile.
    canvas = x_base_full.clone()  # start from backbone base, refine tile by tile

    for row in range(0, hr_h, patch_sz):
        for col in range(0, hr_w, patch_sz):
            r_end = min(row + patch_sz, hr_h)
            c_end = min(col + patch_sz, hr_w)
            h, w = r_end - row, c_end - col

            # Pad to patch_sz if needed (edge tiles)
            xb_tile = x_base_full[:, :, row:r_end, col:c_end]
            lr_tile = lr_up[:, :, row:r_end, col:c_end]
            if h < patch_sz or w < patch_sz:
                xb_tile = F.pad(xb_tile, (0, patch_sz - w, 0, patch_sz - h), mode="reflect")
                lr_tile = F.pad(lr_tile, (0, patch_sz - w, 0, patch_sz - h), mode="reflect")

            # For tiled inference, context is None (each tile is independent at coarsest level)
            # Run three hierarchy levels on the tile itself
            context = None
            for lv in range(cfg.NUM_HIERARCHY_LEVELS):
                lv_t = torch.tensor([lv], device=cfg.DEVICE)
                res_hat = diffusion.p_sample_loop_residual(
                    model, (1, cfg.IN_CHANNELS, patch_sz, patch_sz),
                    lr_tile, xb_tile, context, lv_t,
                    num_inference_steps=cfg.NUM_INFERENCE_STEPS,
                )
                sr_tile = (xb_tile + res_hat).clamp(-1.0, 1.0)
                if lv < cfg.NUM_HIERARCHY_LEVELS - 1:
                    context = model.context_encoder(sr_tile)

            canvas[0, :, row:r_end, col:c_end] = sr_tile[0, :, :h, :w]

    return canvas


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate hierarchical super-resolution model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, required=True, help='Output image or directory')
    parser.add_argument('--mode', type=str, choices=['single', 'directory'], default='single',
                       help='Evaluation mode')
    parser.add_argument('--residual', action='store_true',
                        help='Use Approach A residual model (ResidualHierarchicalUNet)')
    parser.add_argument('--backbone-weights', type=str, default=None)

    args = parser.parse_args()

    if args.residual:
        from backbone import build_backbone
        bbone = build_backbone(scale=config.LR_SCALE_FACTOR,
                               weights_path=args.backbone_weights,
                               device=config.DEVICE)
        model_r = load_residual_model(args.checkpoint, config)
        diffusion_r = DiffusionFramework(config)
        # Single image only for now
        transform_r = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
        ])
        lr_img = Image.open(args.input).convert('RGB')
        lr_t = transform_r(lr_img).unsqueeze(0).to(config.DEVICE)
        sr_t = super_resolve_image_residual(model_r, bbone, lr_t, diffusion_r, config)
        out = denormalize(sr_t[0])
        Image.fromarray(out).save(args.output)
        print(f"Saved to {args.output}")
    elif args.mode == 'single':
        evaluate_single_image(args.checkpoint, args.input, args.output, config)
    else:
        evaluate_on_directory(args.checkpoint, args.input, args.output, config)
