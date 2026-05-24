"""
Configuration file for Hierarchical Semi-Supervised Super-Resolution
Contains all hyperparameters and settings for the model
"""

import torch

class Config:
    # Experiment metadata
    EXPERIMENT_NAME = 'medical_brain_mri_x4'
    DATASET_NAME = 'NIfTI Brain MRI'
    DATASET_MODE = 'paired'  # 'paired' uses LR/HR dirs; 'hr_only' generates LR from HR
    LR_SCALE_FACTOR = 4

    # Data directories
    DATA_DIR = './Data2/devesh/Data'
    LABELED_HR_DIR = '/Data2/devesh/Data/labeled_hr'
    LABELED_LR_DIR = '/Data2/devesh/Data/labeled_lr'
    UNLABELED_LR_DIR = '/Data2/devesh/Data/unlabeled_lr'
    TRAIN_HR_DIR = None
    VAL_HR_DIR = None
    NUM_LABELED_SAMPLES = 500
    NUM_UNLABELED_SAMPLES = 1500
    NUM_VAL_SAMPLES = 100
    
    # Output directories
    CHECKPOINT_DIR = './checkpoints'
    OUTPUT_DIR = './outputs'
    LOG_DIR = './logs'
    
    # Model architecture parameters
    IMAGE_SIZE = 256  # Size of HR images
    PATCH_SIZE = 64   # Size of patches (r x r)
    NUM_HIERARCHY_LEVELS = 3  # L (number of pyramid levels)
    IN_CHANNELS = 3   # RGB images
    MODEL_CHANNELS = 128  # Base channel dimension for U-Net
    NUM_RES_BLOCKS = 2  # Number of residual blocks per level
    ATTENTION_RESOLUTIONS = [16, 8]  # Resolutions to apply attention
    CHANNEL_MULT = [1, 2, 4, 8]  # Channel multipliers at each U-Net level
    DROPOUT = 0.1
    
    # Diffusion parameters
    TIMESTEPS = 1000  # T (number of diffusion timesteps)
    BETA_SCHEDULE = 'linear'  # 'linear' or 'cosine'
    BETA_START = 0.0001
    BETA_END = 0.02
    
    # Training parameters
    BATCH_SIZE_LABELED = 4  # BL
    BATCH_SIZE_UNLABELED = 8  # BU
    NUM_EPOCHS = 500
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.0
    
    # Semi-supervised learning parameters
    EMA_MOMENTUM = 0.999  # m (momentum coefficient for teacher)
    CONSISTENCY_WEIGHT = 1.0  # λ (consistency loss weight)
    CONSISTENCY_RAMPUP_EPOCHS = 100  # Gradually increase λ
    
    # Optimization
    OPTIMIZER = 'Adam'
    LR_SCHEDULER = 'cosine'
    WARMUP_EPOCHS = 10
    GRADIENT_CLIP = 1.0
    
    # Hardware
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Logging and checkpointing
    LOG_INTERVAL = 100  # Log every N iterations
    SAVE_INTERVAL = 10  # Save checkpoint every N epochs
    EVAL_INTERVAL = 5   # Evaluate every N epochs
    
    # Evaluation
    NUM_INFERENCE_STEPS = 50  # Faster sampling during inference

    # ── Approach A: Residual Diffusion on a Regression Backbone ──────────────
    # Set USE_RESIDUAL_DIFFUSION=True to activate the new training pipeline.
    USE_RESIDUAL_DIFFUSION = False

    # Path to pretrained RealESRNet x4plus backbone weights.
    # None → uses default path from sota_models._WEIGHTS[("realesrnet", scale)].
    BACKBONE_WEIGHTS_PATH = None

    # Freeze backbone during diffusion training (recommended: True).
    BACKBONE_FREEZE = True

    # L1 fidelity loss weight λ.  0 → disabled.
    FIDELITY_L1_WEIGHT = 0.1

    # LPIPS perceptual loss weight μ.  0 → disabled (requires lpips package).
    FIDELITY_LPIPS_WEIGHT = 0.0

    @staticmethod
    def get_scale_factor(level, num_levels):
        """Calculate scale factor for a given hierarchy level"""
        return 2 ** ((num_levels - 1) - level)

config = Config()
