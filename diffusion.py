"""
Diffusion process helper class
Implements forward and reverse diffusion processes
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple
from tqdm import tqdm


class DiffusionFramework:
    """
    Helper class for diffusion process operations
    Implements forward process q(x_t | x_0) and sampling procedures
    """
    
    def __init__(self, config):
        self.config = config
        self.timesteps = config.TIMESTEPS
        self.device = config.DEVICE
        
        # Create beta schedule
        if config.BETA_SCHEDULE == 'linear':
            self.betas = torch.linspace(config.BETA_START, config.BETA_END, 
                                       self.timesteps, device=self.device)
        elif config.BETA_SCHEDULE == 'cosine':
            self.betas = self._cosine_beta_schedule()
        else:
            raise ValueError(f"Unknown beta schedule: {config.BETA_SCHEDULE}")
        
        # Precompute diffusion parameters
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=self.device), 
                                               self.alphas_cumprod[:-1]])
        
        # For forward process q(x_t | x_0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # For reverse process p(x_{t-1} | x_t)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    
    def _cosine_beta_schedule(self, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule as proposed in Improved DDPM"""
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, 
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion process: q(x_t | x_0)
        Implements Eq. (3): x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        
        Args:
            x_start: Clean image x_0 [B, C, H, W]
            t: Timestep [B]
            noise: Optional noise tensor (sampled if not provided)
            
        Returns:
            Noisy image x_t [B, C, H, W]
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor,
                 lr_image: torch.Tensor, context: Optional[torch.Tensor] = None,
                 level: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Single step of reverse diffusion: p(x_{t-1} | x_t)
        
        Args:
            model: Denoising model
            x_t: Noisy image at timestep t [B, C, H, W]
            t: Current timestep [B]
            lr_image: Conditioning LR image [B, C, H, W]
            context: Context from coarser level (optional)
            level: Hierarchy level (optional)
            
        Returns:
            x_{t-1}: Denoised image at timestep t-1 [B, C, H, W]
        """
        # Predict noise
        noise_pred = model(x_t, t, lr_image, context, level)
        
        # Compute coefficients
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x_t.shape)
        betas_t = self._extract(self.betas, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        
        # Compute mean: μ = (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps)
        model_mean = sqrt_recip_alphas_t * (x_t - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t)
        
        if t[0].item() == 0:
            return model_mean
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, x_t.shape)
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    def ddim_sample(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor,
                    prev_timestep: int, lr_image: torch.Tensor,
                    context: Optional[torch.Tensor] = None,
                    level: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Single deterministic DDIM step from t to prev_timestep."""
        noise_pred = model(x_t, t, lr_image, context, level)

        alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

        pred_x0 = (x_t - sqrt_one_minus_alpha_bar_t * noise_pred) / sqrt_alpha_bar_t
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

        if prev_timestep < 0:
            return pred_x0

        prev_t = torch.full_like(t, prev_timestep)
        alpha_bar_prev = self._extract(self.alphas_cumprod, prev_t, x_t.shape)

        direction = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev, min=0.0)) * noise_pred
        return torch.sqrt(alpha_bar_prev) * pred_x0 + direction
    
    @torch.no_grad()
    def p_sample_loop(self, model: nn.Module, shape: Tuple, lr_image: torch.Tensor,
                      context: Optional[torch.Tensor] = None, 
                      level: Optional[torch.Tensor] = None,
                      num_inference_steps: Optional[int] = None) -> torch.Tensor:
        """
        Full reverse diffusion sampling loop
        
        Args:
            model: Denoising model
            shape: Shape of output [B, C, H, W]
            lr_image: Conditioning LR image [B, C, H, W]
            context: Context from coarser level (optional)
            level: Hierarchy level (optional)
            num_inference_steps: Number of sampling steps (use fewer for faster inference)
            
        Returns:
            Generated sample [B, C, H, W]
        """
        device = self.device
        b = shape[0]
        
        # Start from pure noise
        img = torch.randn(shape, device=device)
        
        # Full DDPM sampling uses every adjacent reverse step. Subsampled inference
        # must jump with a DDIM update; applying a one-step DDPM update to sparse
        # timesteps leaves most of the original noise in the sample.
        if num_inference_steps is None or num_inference_steps >= self.timesteps:
            for t in range(self.timesteps - 1, -1, -1):
                t_batch = torch.full((b,), t, device=device, dtype=torch.long)
                img = self.p_sample(model, img, t_batch, lr_image, context, level)
        else:
            num_inference_steps = max(1, int(num_inference_steps))
            timesteps = np.linspace(self.timesteps - 1, 0, num_inference_steps, dtype=int)

            for idx, t in enumerate(timesteps):
                prev_t = int(timesteps[idx + 1]) if idx + 1 < len(timesteps) else -1
                t_batch = torch.full((b,), int(t), device=device, dtype=torch.long)
                img = self.ddim_sample(model, img, t_batch, prev_t, lr_image, context, level)
        
        return img
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        """Extract values from a at indices t and reshape to match x_shape"""
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def compute_loss(self, model: nn.Module, x_start: torch.Tensor,
                    lr_image: torch.Tensor, context: Optional[torch.Tensor] = None,
                    level: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute diffusion loss for training.
        Implements L_simple from Eq. (5).

        Args:
            model:    Denoising model (HierarchicalUNet)
            x_start:  Clean patch p_0^(l) [B, C, H, W]
            lr_image: Conditioning LR image [B, C, H, W]
            context:  Context from coarser level (optional) [B, D] or [B, C, H, W]
            level:    Hierarchy level (optional) [B]

        Returns:
            Scalar loss value.
        """
        batch_size = x_start.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        noise_pred = model(x_noisy, t, lr_image, context, level)
        return torch.nn.functional.mse_loss(noise_pred, noise)

    # ── Approach A: residual diffusion helpers ────────────────────────────────

    def compute_residual_loss(
        self,
        model: nn.Module,
        residual: torch.Tensor,
        x_base: torch.Tensor,
        lr_image: torch.Tensor,
        hr_patch: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        level: Optional[torch.Tensor] = None,
        l1_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the residual diffusion training loss for ResidualHierarchicalUNet.

        L_total = L_diff + l1_weight * L_fidelity

        L_diff    = MSE(ε_pred, ε)  on the residual r = x_HR - x_base.
        L_fidelity = L1(x_base + r̂_0, x_HR)  where r̂_0 is the DDPM x0-prediction
                    from the current noise estimate (no extra forward pass).

        Args:
            model:      ResidualHierarchicalUNet
            residual:   Clean residual r = x_HR - x_base  [B, C, H, W]
            x_base:     Backbone base estimate             [B, C, H, W]
            lr_image:   LR conditioning patch              [B, C, H, W]
            hr_patch:   Original HR patch (needed for fidelity loss) [B, C, H, W]
            context:    Spatial context from coarser level (optional)
            level:      Hierarchy level tensor (optional)
            l1_weight:  Weight for the L1 fidelity term (0 → disabled)

        Returns:
            (total_loss, info_dict) where info_dict contains sub-loss values.
        """
        B = residual.shape[0]
        t = torch.randint(0, self.timesteps, (B,), device=self.device).long()
        noise = torch.randn_like(residual)
        noisy_residual = self.q_sample(residual, t, noise)

        noise_pred = model(noisy_residual, t, lr_image, x_base, context, level)
        diff_loss = torch.nn.functional.mse_loss(noise_pred, noise)
        info = {"diff_loss": diff_loss.item(), "fidelity_loss": 0.0}

        if l1_weight > 0.0 and hr_patch is not None:
            # x0 estimate from DDPM reparameterisation (no extra model forward)
            sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, residual.shape)
            sqrt_oneminus_ac = self._extract(self.sqrt_one_minus_alphas_cumprod, t, residual.shape)
            pred_r0 = (noisy_residual - sqrt_oneminus_ac * noise_pred) / sqrt_ac.clamp(min=1e-6)
            pred_r0 = pred_r0.clamp(-2.0, 2.0)
            pred_hr = (x_base + pred_r0).clamp(-1.0, 1.0)
            fidelity_loss = torch.nn.functional.l1_loss(pred_hr, hr_patch)
            info["fidelity_loss"] = fidelity_loss.item()
            diff_loss = diff_loss + l1_weight * fidelity_loss

        return diff_loss, info

    @torch.no_grad()
    def p_sample_loop_residual(
        self,
        model: nn.Module,
        shape: Tuple,
        lr_image: torch.Tensor,
        x_base: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        level: Optional[torch.Tensor] = None,
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Full DDIM reverse-diffusion loop for ResidualHierarchicalUNet.

        Returns:
            Predicted residual r̂_0 [B, C, H, W] in [-1, 1].
        """
        device = self.device
        b = shape[0]
        img = torch.randn(shape, device=device)

        if num_inference_steps is None or num_inference_steps >= self.timesteps:
            timesteps_arr = list(range(self.timesteps - 1, -1, -1))
            use_ddim = False
        else:
            num_inference_steps = max(1, int(num_inference_steps))
            timesteps_arr = list(np.linspace(self.timesteps - 1, 0, num_inference_steps, dtype=int))
            use_ddim = True

        for idx, t in enumerate(timesteps_arr):
            t_batch = torch.full((b,), int(t), device=device, dtype=torch.long)
            noise_pred = model(img, t_batch, lr_image, x_base, context, level)

            if use_ddim:
                prev_t = int(timesteps_arr[idx + 1]) if idx + 1 < len(timesteps_arr) else -1
                alpha_bar = self._extract(self.alphas_cumprod, t_batch, img.shape)
                pred_x0 = (img - (1 - alpha_bar).sqrt() * noise_pred) / alpha_bar.sqrt().clamp(min=1e-6)
                pred_x0 = pred_x0.clamp(-1.0, 1.0)
                if prev_t < 0:
                    img = pred_x0
                else:
                    prev_t_batch = torch.full((b,), prev_t, device=device, dtype=torch.long)
                    alpha_bar_prev = self._extract(self.alphas_cumprod, prev_t_batch, img.shape)
                    img = alpha_bar_prev.sqrt() * pred_x0 + (1 - alpha_bar_prev).clamp(min=0).sqrt() * noise_pred
            else:
                sqrt_recip = self._extract(self.sqrt_recip_alphas, t_batch, img.shape)
                betas_t = self._extract(self.betas, t_batch, img.shape)
                sqrt_om_ac = self._extract(self.sqrt_one_minus_alphas_cumprod, t_batch, img.shape)
                mean = sqrt_recip * (img - betas_t * noise_pred / sqrt_om_ac)
                if t == 0:
                    img = mean
                else:
                    var = self._extract(self.posterior_variance, t_batch, img.shape)
                    img = mean + var.sqrt() * torch.randn_like(img)

        return img
