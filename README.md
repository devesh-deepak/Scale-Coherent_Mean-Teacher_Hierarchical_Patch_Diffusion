# Hierarchical Patch Diffusion for Label-Efficient Super-Resolution

Reference implementation of **Scale-Coherent Mean-Teacher Hierarchical Patch Diffusion for Label-Efficient Medical Image Super-Resolution**.

The framework combines a hierarchical patch-based diffusion architecture with a mean-teacher semi-supervised consistency objective. The denoiser operates on small `r x r` patches across `L` discrete scale levels and is conditioned on a deep-context-fusion vector that propagates coarse-to-fine structure. A teacher (EMA of the student) provides pseudo-labels on unlabeled data, with the consistency loss evaluated in the diffusion noise space at every timestep and hierarchy level via a shared patch operator with nested offsets.

## Repository layout

```
backbone.py                  Regression backbone wrapper (Approach A)
config.py                    All hyperparameters
dataset.py                   Paired / HR-only data pipelines
diffusion.py                 Forward / reverse DDPM utilities
model.py                     Hierarchical U-Net denoiser
train.py                     Main semi-supervised training loop
evaluate.py                  PSNR / SSIM evaluation
benchmark_sota.py            Benchmark against SOTA SR baselines
sota_models.py               Baseline wrappers (RealESRGAN, etc.)
generate_qualitative.py      Qualitative sample generation
qualitative_eval.py          Standard-benchmark qualitative panels
qualitative_eval_medical.py  Medical-dataset qualitative panels
preprocessing.py             Dataset preparation utilities
hat_arch.py                  HAT architecture (for residual variant)
train_residual.py            Residual-diffusion training on RRDB backbone
train_residual_hat.py        Residual-diffusion training on HAT backbone
train_residual_swin2sr.py    Residual-diffusion training on Swin2SR backbone
third_party/ResShift/        Upstream ResShift source (without weights/assets)
```

## Setup

```bash
conda create -n hsr python=3.10 -y
conda activate hsr
pip install torch torchvision  # match your CUDA
pip install numpy pillow scikit-image tqdm einops
# Optional, for residual variants:
pip install lpips
```

## Data

Set the data paths in `config.py`:

```python
LABELED_HR_DIR   = '/path/to/labeled_hr'
LABELED_LR_DIR   = '/path/to/labeled_lr'
UNLABELED_LR_DIR = '/path/to/unlabeled_lr'
```

`DATASET_MODE = 'paired'` expects matched LR/HR directories; `'hr_only'` synthesises LR with bicubic downsampling.

## Training

```bash
python train.py
```

Defaults from `config.py`: `L = 3` levels, `r = 64` patch resolution, base width 128 (mults `{1,2,4,8}`), `T = 1000` diffusion steps with linear `beta` schedule, Adam `lr = 1e-4`, cosine annealing with 10-epoch warmup, `B_L = 4`, `B_U = 8`, EMA momentum `m = 0.999`, consistency weight linearly ramped over 100 epochs, 500 total epochs.

Checkpoints, logs, and outputs are written under `./checkpoints`, `./logs`, `./outputs` (excluded from version control).

## Evaluation

```bash
python evaluate.py           # PSNR / SSIM on the validation split
python benchmark_sota.py     # Comparison against SR baselines
python qualitative_eval.py   # Standard-benchmark panels
python qualitative_eval_medical.py
```

Inference uses an accelerated 50-step schedule by default (`NUM_INFERENCE_STEPS` in `config.py`).

## Residual variants

`USE_RESIDUAL_DIFFUSION = True` in `config.py` activates Approach A: diffusion runs on the residual between a frozen regression backbone (RRDB, HAT, or Swin2SR) and the HR target. Use the corresponding `train_residual*.py` script.

## License

Provided for academic and research use. `third_party/ResShift/` retains its upstream license.
