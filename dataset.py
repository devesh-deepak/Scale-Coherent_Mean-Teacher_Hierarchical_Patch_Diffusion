"""
PyTorch Dataset classes for loading labeled and unlabeled data
Handles hierarchical patch extraction for training
"""

import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, Optional, List
import random

class SuperResolutionDataset(Dataset):
    """Base dataset class for super-resolution"""
    
    def __init__(self, lr_dir: Optional[str] = None, hr_dir: Optional[str] = None,
                 transform=None, image_size: int = 256, scale_factor: int = 4,
                 generate_lr: bool = False, return_hr: Optional[bool] = None):
        """
        Args:
            lr_dir: Directory containing low-resolution images
            hr_dir: Directory containing high-resolution images (None for unlabeled)
            transform: Transformations to apply
            image_size: Size to resize images to
            scale_factor: Downsampling factor when generating LR from HR
            generate_lr: If True, create LR images from HR on the fly
            return_hr: If False, return only LR tensors even when hr_dir is set
        """
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.transform = transform
        self.image_size = image_size
        self.scale_factor = scale_factor
        self.generate_lr = generate_lr
        self.is_labeled = (hr_dir is not None) if return_hr is None else return_hr
        
        image_exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')

        if self.generate_lr:
            if hr_dir is None:
                raise ValueError("hr_dir is required when generate_lr=True")
            self.hr_images = sorted([f for f in os.listdir(hr_dir) if f.endswith(image_exts)])
            self.lr_images = self.hr_images
        else:
            if lr_dir is None:
                raise ValueError("lr_dir is required when generate_lr=False")
            self.lr_images = sorted([f for f in os.listdir(lr_dir) if f.endswith(image_exts)])
            if self.is_labeled:
                self.hr_images = sorted([f for f in os.listdir(hr_dir) if f.endswith(image_exts)])

        if self.is_labeled:
            assert len(self.lr_images) == len(self.hr_images), \
                "Number of LR and HR images must match"
    
    def __len__(self) -> int:
        return len(self.lr_images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.generate_lr:
            hr_path = os.path.join(self.hr_dir, self.hr_images[idx])
            source_hr = Image.open(hr_path).convert('RGB')
            lr_image = self._create_lr_image(source_hr)
            hr_image = source_hr if self.is_labeled else None
        else:
            # Load LR image
            lr_path = os.path.join(self.lr_dir, self.lr_images[idx])
            lr_image = Image.open(lr_path).convert('RGB')
            
            # Load HR image if labeled
            hr_image = None
            if self.is_labeled:
                hr_path = os.path.join(self.hr_dir, self.hr_images[idx])
                hr_image = Image.open(hr_path).convert('RGB')

        # Apply transformations
        if self.transform:
            lr_image = self.transform(lr_image)
            if hr_image is not None:
                hr_image = self.transform(hr_image)
        else:
            # Default transformation
            to_tensor = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            lr_image = to_tensor(lr_image)
            if hr_image is not None:
                hr_image = to_tensor(hr_image)
        
        if self.is_labeled:
            return lr_image, hr_image
        else:
            return lr_image

    def _create_lr_image(self, hr_image: Image.Image) -> Image.Image:
        """Create bicubic degraded LR image and resize it back to model size."""
        hr_image = hr_image.resize((self.image_size, self.image_size), Image.BICUBIC)
        lr_size = (
            self.image_size // self.scale_factor,
            self.image_size // self.scale_factor,
        )
        lr_image = hr_image.resize(lr_size, Image.BICUBIC)
        return lr_image.resize((self.image_size, self.image_size), Image.BICUBIC)


class HierarchicalPatchExtractor:
    """
    Extract hierarchical patches from images as described in the paper
    Implements the Π(x, l, δ) function
    """
    
    def __init__(self, num_levels: int, patch_size: int):
        """
        Args:
            num_levels: L (number of hierarchy levels)
            patch_size: r (size of extracted patches)
        """
        self.num_levels = num_levels
        self.patch_size = patch_size
    
    def get_scale_factor(self, level: int) -> int:
        """Calculate scale factor: s_l = 2^((L-1)-l)"""
        return 2 ** ((self.num_levels - 1) - level)
    
    def extract_patch(self, image: torch.Tensor, level: int, 
                     offset: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        Extract patch at given level with specified offset
        
        Args:
            image: Input image tensor [C, H, W]
            level: Hierarchy level (0 to L-1)
            offset: Top-left (y, x) offset for crop. If None, random offset is used
            
        Returns:
            Extracted and downsampled patch [C, r, r]
        """
        C, H, W = image.shape
        scale_factor = self.get_scale_factor(level)
        crop_size = scale_factor * self.patch_size
        
        # Generate random offset if not provided
        if offset is None:
            max_y = max(0, H - crop_size)
            max_x = max(0, W - crop_size)
            offset = (random.randint(0, max_y), random.randint(0, max_x))
        
        y, x = offset
        
        # Crop the image
        cropped = image[:, y:y+crop_size, x:x+crop_size]
        
        # Downsample to patch_size x patch_size
        if crop_size != self.patch_size:
            cropped = torch.nn.functional.interpolate(
                cropped.unsqueeze(0), 
                size=(self.patch_size, self.patch_size),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)
        
        return cropped
    
    def extract_patches_batch(self, images: torch.Tensor, level: int) -> torch.Tensor:
        """
        Extracts patches from a batch of images at a specific level.
        Uses a consistent random offset for all images in the batch.

        Args:
            images: Input image tensor batch [B, C, H, W]
            level: Hierarchy level (0 to L-1)

        Returns:
            Extracted and downsampled patches [B, C, r, r]
        """
        B, C, H, W = images.shape
        scale_factor = self.get_scale_factor(level)
        crop_size = scale_factor * self.patch_size

        # Generate a single random offset for the entire batch
        max_y = max(0, H - crop_size)
        max_x = max(0, W - crop_size)
        # y = random.randint(0, max_y)
        # x = random.randint(0, max_x)

        if max_y == 0 or max_x == 0:
            # Image too small, just resize
            return torch.nn.functional.interpolate(
                images,
                size=(self.patch_size, self.patch_size),
                mode='bilinear',
                align_corners=False
            )
        
        # Use same offset for entire batch for consistency
        y = torch.randint(0, max_y + 1, (1,)).item()
        x = torch.randint(0, max_x + 1, (1,)).item()

        # Crop all images in the batch
        cropped = images[:, :, y:y+crop_size, x:x+crop_size]

        # Downsample to patch_size x patch_size
        if crop_size != self.patch_size:
            # Use interpolate for batch processing
            cropped = torch.nn.functional.interpolate(
                cropped, size=(self.patch_size, self.patch_size), mode='bilinear', align_corners=False
            )
        return cropped

    def extract_nested_patches(self, image: torch.Tensor) -> Tuple[List[torch.Tensor], List[Tuple[int, int]]]:
        """
        Extract nested patches at all hierarchy levels with consistent spatial alignment
        
        Args:
            image: Input image tensor [C, H, W]
            
        Returns:
            patches: List of patches for each level
            offsets: List of offsets used for each level
        """
        patches = []
        offsets = []
        
        C, H, W = image.shape
        # The offset must be chosen based on the largest crop size, which is at level 0 (coarsest)
        coarsest_scale = self.get_scale_factor(0)
        coarsest_crop_size = coarsest_scale * self.patch_size
        
        # Ensure the random offset is valid for the largest crop
        max_y = max(0, H - coarsest_crop_size)
        max_x = max(0, W - coarsest_crop_size)
        base_offset = (random.randint(0, max_y), random.randint(0, max_x))
        
        # Extract patches at all levels with consistent alignment
        for level in range(self.num_levels):
            # Use the same top-left corner for all levels.
            # The extract_patch function will handle the different crop sizes.
            offset = (base_offset[0], base_offset[1])
            
            patch = self.extract_patch(image, level, offset)
            patches.append(patch)
            offsets.append(offset)
        
        return patches, offsets

def custom_collate_unlabeled(batch):
    """Custom collate for unlabeled data that only has LR images"""
    return torch.stack(batch)

def get_dataloaders(config):
    """
    Create dataloaders for labeled and unlabeled data
    
    Args:
        config: Configuration object
        
    Returns:
        labeled_loader, unlabeled_loader
    """
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Create datasets
    labeled_dataset = SuperResolutionDataset(
        lr_dir=config.LABELED_LR_DIR,
        hr_dir=config.LABELED_HR_DIR,
        transform=transform,
        image_size=config.IMAGE_SIZE
    )
    
    unlabeled_dataset = SuperResolutionDataset(
        lr_dir=config.UNLABELED_LR_DIR,
        hr_dir=None,
        transform=transform,
        image_size=config.IMAGE_SIZE
    )
    
    # Create dataloaders
    labeled_loader = torch.utils.data.DataLoader(
        labeled_dataset,
        batch_size=config.BATCH_SIZE_LABELED,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    unlabeled_loader = torch.utils.data.DataLoader(
        unlabeled_dataset,
        batch_size=config.BATCH_SIZE_UNLABELED,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        collate_fn=custom_collate_unlabeled  # Add custom collate
    )
    
    return labeled_loader, unlabeled_loader
