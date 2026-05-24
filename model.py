"""
Neural network architectures for hierarchical super-resolution
Includes U-Net with context encoding for diffusion model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List, Tuple


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal embeddings for timestep encoding"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with group normalization and time embedding"""
    
    def __init__(self, in_channels: int, out_channels: int, 
                 time_emb_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1) \
            if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        h = self.block2(h)
        
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """Self-attention block with group normalization"""
    
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        
        # Reshape for multi-head attention
        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, B, heads, HW, dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention
        scale = (C // self.num_heads) ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        
        # Apply attention to values
        h = torch.matmul(attn, v)
        h = h.permute(0, 1, 3, 2).reshape(B, C, H, W)
        
        h = self.proj_out(h)
        return x + h


class DownBlock(nn.Module):
    """Downsampling block with residual connections"""
    
    def __init__(self, in_channels: int, out_channels: int, 
                 time_emb_dim: int, num_res_blocks: int = 2,
                 dropout: float = 0.1, use_attention: bool = False):
        super().__init__()
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(
                in_channels if i == 0 else out_channels,
                out_channels,
                time_emb_dim,
                dropout
            ) for i in range(num_res_blocks)
        ])
        
        self.attention = AttentionBlock(out_channels) if use_attention else None
        self.downsample = nn.Conv2d(out_channels, out_channels, 
                                    kernel_size=4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for res_block in self.res_blocks:
            x = res_block(x, time_emb)
        
        if self.attention is not None:
            x = self.attention(x)
        
        skip = x
        x = self.downsample(x)
        
        return x, skip


class UpBlock(nn.Module):
    """Upsampling block with residual connections"""
    
    def __init__(self, in_channels: int, out_channels: int,
                 time_emb_dim: int, num_res_blocks: int = 2,
                 dropout: float = 0.1, use_attention: bool = False):
        super().__init__()
        
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels,
                                           kernel_size=4, stride=2, padding=1)
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(
                out_channels * 2 if i == 0 else out_channels,  # *2 for skip connection
                out_channels,
                time_emb_dim,
                dropout
            ) for i in range(num_res_blocks)
        ])
        
        self.attention = AttentionBlock(out_channels) if use_attention else None
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor, 
                time_emb: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        
        for res_block in self.res_blocks:
            x = res_block(x, time_emb)
        
        if self.attention is not None:
            x = self.attention(x)
        
        return x


class ContextEncoder(nn.Module):
    """
    Context encoder E_φ that encodes coarser level patches.
    Implements Eq. (7): c^(l-1) = E_φ(p^(l-1))
    Returns a global context vector [B, out_channels] (original interface).
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels // 2),
            nn.SiLU(),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Patch from coarser level [B, C, H, W]
        Returns:
            context: Context vector [B, out_channels]
        """
        context = self.encoder(x)
        return context.squeeze(-1).squeeze(-1)


class SpatialContextEncoder(nn.Module):
    """
    Improved context encoder that preserves spatial structure (Approach A).
    Returns a spatial feature map [B, out_channels, H, W] so that coarse-level
    geometry is propagated to the finer diffusion level via feature injection
    rather than a global average.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels // 2),
            nn.SiLU(),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Patch from coarser level [B, C, H, W]
        Returns:
            context: Spatial feature map [B, out_channels, H, W]
        """
        return self.encoder(x)


class HierarchicalUNet(nn.Module):
    """
    U-Net model for noise prediction with hierarchical context conditioning
    Implements ε_θ(p_t^(l), t, x_LR, c^(l-1), l)
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        self.in_channels = config.IN_CHANNELS
        self.model_channels = config.MODEL_CHANNELS
        self.num_res_blocks = config.NUM_RES_BLOCKS
        self.channel_mult = config.CHANNEL_MULT
        self.dropout = config.DROPOUT
        self.patch_size = config.PATCH_SIZE
        
        # Time embedding
        time_emb_dim = self.model_channels * 4
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(self.model_channels),
            nn.Linear(self.model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # Level embedding (to condition on hierarchy level)
        self.level_embed = nn.Embedding(config.NUM_HIERARCHY_LEVELS, time_emb_dim)
        
        # Context encoder
        self.context_encoder = ContextEncoder(self.in_channels, time_emb_dim)
        
        # LR image conditioning encoder
        self.lr_encoder = nn.Sequential(
            nn.Conv2d(self.in_channels, self.model_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.model_channels),
            nn.SiLU()
        )
        
        # Input projection
        self.input_proj = nn.Conv2d(self.in_channels, self.model_channels, 
                                     kernel_size=3, padding=1)
        
        # Downsampling path
        self.down_blocks = nn.ModuleList()
        channels = [self.model_channels]
        current_channels = self.model_channels
        
        for i, mult in enumerate(self.channel_mult):
            out_channels = self.model_channels * mult
            use_attn = (self.patch_size // (2 ** i)) in config.ATTENTION_RESOLUTIONS
            
            self.down_blocks.append(
                DownBlock(
                    current_channels,
                    out_channels,
                    time_emb_dim,
                    self.num_res_blocks,
                    self.dropout,
                    use_attn
                )
            )
            channels.append(out_channels)
            current_channels = out_channels
        
        # Middle blocks
        self.middle_blocks = nn.ModuleList([
            ResidualBlock(current_channels, current_channels, time_emb_dim, self.dropout),
            AttentionBlock(current_channels),
            ResidualBlock(current_channels, current_channels, time_emb_dim, self.dropout)
        ])
        
        # Upsampling path
        self.up_blocks = nn.ModuleList()
        
        for i, mult in enumerate(reversed(self.channel_mult)):
            out_channels = self.model_channels * mult
            skip_channels = channels.pop()
            use_attn = (self.patch_size // (2 ** (len(self.channel_mult) - i - 1))) in config.ATTENTION_RESOLUTIONS
            
            self.up_blocks.append(
                UpBlock(
                    current_channels,
                    out_channels,
                    time_emb_dim,
                    self.num_res_blocks,
                    self.dropout,
                    use_attn
                )
            )
            current_channels = out_channels
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.GroupNorm(8, current_channels),
            nn.SiLU(),
            nn.Conv2d(current_channels, self.in_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, noisy_patch: torch.Tensor, timestep: torch.Tensor,
                lr_image: torch.Tensor, context: Optional[torch.Tensor] = None,
                level: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of the denoising network
        
        Args:
            noisy_patch: Noisy patch p_t^(l) [B, C, H, W]
            timestep: Diffusion timestep t [B]
            lr_image: Conditioning LR image x_LR [B, C, H, W]
            context: Context from coarser level c^(l-1) [B, dim] (None for level 0)
            level: Hierarchy level l [B]
            
        Returns:
            Predicted noise ε [B, C, H, W]
        """
        # Time embedding
        time_emb = self.time_embed(timestep)
        
        # Add level embedding if provided
        if level is not None:
            level_emb = self.level_embed(level)
            time_emb = time_emb + level_emb
        
        # Add context embedding if provided
        if context is not None:
            time_emb = time_emb + context
        
        # Encode LR image and resize to patch size
        lr_cond = self.lr_encoder(lr_image)
        lr_cond = F.interpolate(lr_cond, size=(noisy_patch.shape[2], noisy_patch.shape[3]),
                                mode='bilinear', align_corners=False)
        
        # Input projection and add LR conditioning
        x = self.input_proj(noisy_patch)
        x = x + lr_cond
        
        # Downsampling
        skips = []
        for down_block in self.down_blocks:
            x, skip = down_block(x, time_emb)
            skips.append(skip)
        
        # Middle
        for middle_block in self.middle_blocks:
            if isinstance(middle_block, AttentionBlock):
                x = middle_block(x)
            else:
                x = middle_block(x, time_emb)
        
        # Upsampling
        for up_block in self.up_blocks:
            skip = skips.pop()
            x = up_block(x, skip, time_emb)
        
        # Output
        noise_pred = self.output_proj(x)

        return noise_pred


# ─────────────────────────────────────────────────────────────────────────────
# Approach A: Residual Diffusion U-Net
# ─────────────────────────────────────────────────────────────────────────────

class ResidualHierarchicalUNet(nn.Module):
    """
    Noise-prediction U-Net for Approach A (residual diffusion on a regression backbone).

    Key differences from HierarchicalUNet:
    - Predicts noise on the RESIDUAL r = x_HR - x_base (not on x_HR directly).
    - Input: [noisy_residual || x_base] concatenated (2 * IN_CHANNELS).
    - Context from coarser level is a SPATIAL feature map [B, C, H, W]
      (SpatialContextEncoder), injected into initial feature map — carries geometry.
    - LR image conditioning unchanged (additive to initial features).
    """

    def __init__(self, config):
        super().__init__()

        self.config = config
        in_channels = config.IN_CHANNELS       # 3
        self.model_channels = config.MODEL_CHANNELS
        self.channel_mult = config.CHANNEL_MULT
        self.num_res_blocks = config.NUM_RES_BLOCKS
        self.dropout = config.DROPOUT
        self.patch_size = config.PATCH_SIZE

        time_emb_dim = self.model_channels * 4

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(self.model_channels),
            nn.Linear(self.model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Level embedding
        self.level_embed = nn.Embedding(config.NUM_HIERARCHY_LEVELS, time_emb_dim)

        # Spatial context encoder (coarse-level geometry → fine-level conditioning)
        self.context_encoder = SpatialContextEncoder(in_channels, self.model_channels)

        # Project spatial context to model_channels for additive feature injection
        self.context_proj = nn.Conv2d(self.model_channels, self.model_channels, kernel_size=1)

        # LR patch conditioning encoder (same as original)
        self.lr_encoder = nn.Sequential(
            nn.Conv2d(in_channels, self.model_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.model_channels),
            nn.SiLU(),
        )

        # Input projection: [noisy_residual (3ch) | x_base (3ch)] → 2 * IN_CHANNELS → model_channels
        self.input_proj = nn.Conv2d(in_channels * 2, self.model_channels, kernel_size=3, padding=1)

        # Downsampling path
        self.down_blocks = nn.ModuleList()
        channels = [self.model_channels]
        current_channels = self.model_channels

        for i, mult in enumerate(self.channel_mult):
            out_ch = self.model_channels * mult
            use_attn = (self.patch_size // (2 ** i)) in config.ATTENTION_RESOLUTIONS
            self.down_blocks.append(
                DownBlock(current_channels, out_ch, time_emb_dim,
                          self.num_res_blocks, self.dropout, use_attn)
            )
            channels.append(out_ch)
            current_channels = out_ch

        # Middle blocks
        self.middle_blocks = nn.ModuleList([
            ResidualBlock(current_channels, current_channels, time_emb_dim, self.dropout),
            AttentionBlock(current_channels),
            ResidualBlock(current_channels, current_channels, time_emb_dim, self.dropout),
        ])

        # Upsampling path
        self.up_blocks = nn.ModuleList()
        for i, mult in enumerate(reversed(self.channel_mult)):
            out_ch = self.model_channels * mult
            channels.pop()
            use_attn = (self.patch_size // (2 ** (len(self.channel_mult) - i - 1))) in config.ATTENTION_RESOLUTIONS
            self.up_blocks.append(
                UpBlock(current_channels, out_ch, time_emb_dim,
                        self.num_res_blocks, self.dropout, use_attn)
            )
            current_channels = out_ch

        # Output projection
        self.output_proj = nn.Sequential(
            nn.GroupNorm(8, current_channels),
            nn.SiLU(),
            nn.Conv2d(current_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        noisy_residual: torch.Tensor,             # [B, C, H, W]  noisy r_t
        timestep: torch.Tensor,                    # [B]
        lr_image: torch.Tensor,                    # [B, C, H, W]  LR conditioning
        x_base: torch.Tensor,                      # [B, C, H, W]  backbone estimate
        context: Optional[torch.Tensor] = None,   # [B, C, H', W'] spatial from coarser level
        level: Optional[torch.Tensor] = None,     # [B]
    ) -> torch.Tensor:
        """
        Returns:
            Predicted noise [B, C, H, W] on the residual r = x_HR - x_base.
        """
        # Time + level embeddings
        time_emb = self.time_embed(timestep)
        if level is not None:
            time_emb = time_emb + self.level_embed(level)

        # LR conditioning (additive, same resolution as patch)
        lr_cond = self.lr_encoder(lr_image)
        lr_cond = F.interpolate(lr_cond, size=noisy_residual.shape[2:],
                                mode="bilinear", align_corners=False)

        # Input: concatenate noisy residual and backbone base estimate
        x = self.input_proj(torch.cat([noisy_residual, x_base], dim=1))
        x = x + lr_cond

        # Spatial context from coarser level (geometry-preserving)
        if context is not None:
            ctx = F.interpolate(context, size=x.shape[2:],
                                mode="bilinear", align_corners=False)
            x = x + self.context_proj(ctx)

        # Downsampling
        skips = []
        for down_block in self.down_blocks:
            x, skip = down_block(x, time_emb)
            skips.append(skip)

        # Middle
        for block in self.middle_blocks:
            x = block(x) if isinstance(block, AttentionBlock) else block(x, time_emb)

        # Upsampling
        for up_block in self.up_blocks:
            x = up_block(x, skips.pop(), time_emb)

        return self.output_proj(x)
