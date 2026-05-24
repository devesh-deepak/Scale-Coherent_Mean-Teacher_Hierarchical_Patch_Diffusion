"""
Qualitative evaluation for medical images (CT Lung + COVID-19 X-Ray).

Takes HR images from qualitative_results_EM/medical_image/, creates x4
bicubic LR, runs all SR methods, and saves panels to qualitative_results_EM/
using the same layout as qualitative_eval.py:

  LABEL_BAR | TILE_H | ROW_GAP | CROP_H | ROW_GAP | ERR_H | METRIC_BAR

Methods (columns):
  HR (GT) | Bicubic | SRCNN | EDSR | Swin2SR | ResShift-bicsr | LDM-SR
  | Ours-Swin2SR | Ours-HAT

"Ours" uses the *medical*-trained checkpoints (CT Lung / COVID-19 x4).

Usage:
  CUDA_VISIBLE_DEVICES=GPU-494e58c5-04f6-cd47-44b4-50803c2dfacb \\
    conda run -n o2_1 python3 qualitative_eval_medical.py \\
      [--image-dir qualitative_results_EM/medical_image] \\
      [--output-dir qualitative_results_EM] \\
      [--inference-steps 50]
"""

import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from benchmark_sota import (
    BicubicRunner, SRCNNRunner, TorchRunner, ResidualOursRunner,
    build_edsr, build_srcnn, build_swin2sr,
)

SCALE = 4
RESSHIFT_DIR = Path(__file__).parent / "third_party" / "ResShift"

# ── Medical checkpoints ───────────────────────────────────────────────────────

MEDICAL_CKPTS = {
    "Ours-Swin2SR":
        "checkpoints/medical_x4_residual_swin2sr/"
        "medical_x4_residual_swin2sr_best_checkpoint_epoch0480_psnr41.1056.pt",
    "Ours-HAT":
        "checkpoints/medical_x4_residual_hat/"
        "medical_x4_residual_hat_best_checkpoint_epoch0440_psnr41.5641.pt",
}

# ── Layout constants (identical to qualitative_eval.py) ──────────────────────

TILE_W    = 256
TILE_H    = 256
CROP_H    = 192
ERR_H     = 192
LABEL_BAR = 38
METRIC_BAR = 44
GAP       = 3
ROW_GAP   = 4
CROP_FRAC = 0.35

METHOD_ORDER = [
    "SRCNN", "EDSR", "Swin2SR",
    "ResShift-bicsr", "LDM-SR",
    "Ours-Swin2SR", "Ours-HAT",
]


# ── Metric helpers ────────────────────────────────────────────────────────────

def _rgb_to_y(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float64)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse <= 1e-12 else 20.0 * math.log10(255.0 / math.sqrt(mse))


def psnr_ssim(sr: Image.Image, hr: Image.Image) -> Tuple[float, float]:
    from skimage.metrics import structural_similarity
    if sr.size != hr.size:
        sr = sr.resize(hr.size, Image.BICUBIC)
    sr_rgb = np.asarray(sr.convert("RGB"))
    hr_rgb = np.asarray(hr.convert("RGB"))
    b = SCALE
    sr_y = _rgb_to_y(sr_rgb[b:-b, b:-b])
    hr_y = _rgb_to_y(hr_rgb[b:-b, b:-b])
    return _psnr(sr_y, hr_y), float(structural_similarity(sr_y, hr_y, data_range=255.0))


# ── Jet colormap (pure numpy) ─────────────────────────────────────────────────

def _jet(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).round().astype(np.uint8)


def error_map(sr: Image.Image, hr: Image.Image,
              out_size: Tuple[int, int]) -> Image.Image:
    if sr.size != hr.size:
        sr = sr.resize(hr.size, Image.BICUBIC)
    sr_f = np.asarray(sr.convert("RGB")).astype(np.float32) / 255.0
    hr_f = np.asarray(hr.convert("RGB")).astype(np.float32) / 255.0
    err  = np.abs(sr_f - hr_f).mean(axis=2)
    err  = err / max(err.max(), 1e-6)
    return Image.fromarray(_jet(err), "RGB").resize(out_size, Image.LANCZOS)


# ── Font helpers ──────────────────────────────────────────────────────────────

def _try_font(size: int) -> ImageFont.FreeTypeFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _center_text(draw, text, font, tile_x, bar_y, bar_h, bar_w,
                 fg=(20, 20, 20), shadow=(255, 255, 255)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = tile_x + (bar_w - tw) // 2
    y = bar_y  + (bar_h - th) // 2
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        draw.text((x + dx, y + dy), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=fg)


def pick_crop_box(hr_img: Image.Image) -> Tuple[int, int, int, int]:
    """Find the highest-variance region, biased slightly off-centre."""
    hr_w, hr_h = hr_img.size
    arr = np.array(hr_img.convert("RGB")).astype(np.float32)
    cw = max(32, int(hr_w * CROP_FRAC))
    ch = max(32, int(hr_h * CROP_FRAC))
    # Search only the off-centre zone: exclude the middle 20% band
    margin_x = int(hr_w * 0.15)
    margin_y = int(hr_h * 0.15)
    step = max(4, min(hr_w, hr_h) // 40)
    best_var, best_x, best_y = -1.0, margin_x, margin_y
    for y0 in range(margin_y, hr_h - ch - margin_y, step):
        for x0 in range(margin_x, hr_w - cw - margin_x, step):
            # Skip if crop is too close to exact centre
            cx_dist = abs((x0 + cw // 2) - hr_w // 2)
            cy_dist = abs((y0 + ch // 2) - hr_h // 2)
            if cx_dist < hr_w * 0.12 and cy_dist < hr_h * 0.12:
                continue
            v = arr[y0:y0 + ch, x0:x0 + cw].std()
            if v > best_var:
                best_var = v
                best_x, best_y = x0, y0
    return best_x, best_y, best_x + cw, best_y + ch


def _draw_crop_indicator(draw: ImageDraw.Draw,
                         crop_box: Tuple[int, int, int, int],
                         hr_w: int, hr_h: int,
                         tile_x: int, tile_y: int,
                         color=(255, 50, 50), lw: int = 2) -> None:
    """Draw a red rectangle on the full-image tile marking the crop region."""
    bx0, by0, bx1, by1 = crop_box
    sx = TILE_W / hr_w
    sy = TILE_H / hr_h
    rx0 = tile_x + int(bx0 * sx)
    ry0 = tile_y + int(by0 * sy)
    rx1 = tile_x + int(bx1 * sx)
    ry1 = tile_y + int(by1 * sy)
    rx0 = max(tile_x, rx0);               ry0 = max(tile_y, ry0)
    rx1 = min(tile_x + TILE_W - 1, rx1);  ry1 = min(tile_y + TILE_H - 1, ry1)
    for d in range(lw):
        draw.rectangle([rx0 - d, ry0 - d, rx1 + d, ry1 + d], outline=color)


# ── Panel builder ─────────────────────────────────────────────────────────────

def make_panel(tiles: List[Tuple[str, Image.Image, float, float]],
               hr_img: Image.Image) -> Image.Image:
    n = len(tiles)
    total_w = n * TILE_W + (n - 1) * GAP
    total_h = LABEL_BAR + TILE_H + ROW_GAP + CROP_H + ROW_GAP + ERR_H + METRIC_BAR

    BG = BAR_BG = MET_BG = (255, 255, 255)
    canvas = Image.new("RGB", (total_w, total_h), BG)
    draw   = ImageDraw.Draw(canvas)
    font_lbl = _try_font(20)
    font_met = _try_font(13)

    hr_w, hr_h = hr_img.size
    crop_box = pick_crop_box(hr_img)        # (x0,y0,x1,y1) in HR pixels
    hr_crop  = hr_img.crop(crop_box).resize((TILE_W, CROP_H), Image.LANCZOS)

    REF = {"HR (GT)", "Bicubic"}
    y_lbl  = 0
    y_full = LABEL_BAR
    y_crop = LABEL_BAR + TILE_H + ROW_GAP
    y_err  = LABEL_BAR + TILE_H + ROW_GAP + CROP_H + ROW_GAP
    y_met  = LABEL_BAR + TILE_H + ROW_GAP + CROP_H + ROW_GAP + ERR_H

    for col, (name, img, psnr, ssim) in enumerate(tiles):
        cx = col * (TILE_W + GAP)

        # ── Label bar ────────────────────────────────────────────────────────
        draw.rectangle([cx, y_lbl, cx + TILE_W - 1, y_lbl + LABEL_BAR - 1], fill=BAR_BG)
        _center_text(draw, name, font_lbl,
                     tile_x=cx, bar_y=y_lbl, bar_h=LABEL_BAR, bar_w=TILE_W)

        # ── Full image ───────────────────────────────────────────────────────
        full_tile = img.convert("RGB").resize((TILE_W, TILE_H), Image.LANCZOS)
        canvas.paste(full_tile, (cx, y_full))

        # ── Red crop indicator on full-image tile ───────────────────────────
        _draw_crop_indicator(draw, crop_box, hr_w, hr_h,
                             tile_x=cx, tile_y=y_full)

        # ── Zoomed crop ──────────────────────────────────────────────────────
        sr_crop = img.convert("RGB").crop(crop_box).resize((TILE_W, CROP_H), Image.LANCZOS)
        canvas.paste(sr_crop, (cx, y_crop))

        # ── Error map ────────────────────────────────────────────────────────
        if name in REF:
            em = sr_crop.convert("L").convert("RGB")
        else:
            em = error_map(sr_crop, hr_crop, out_size=(TILE_W, ERR_H))
        canvas.paste(em, (cx, y_err))

        # ── Metric bar ───────────────────────────────────────────────────────
        draw.rectangle([cx, y_met, cx + TILE_W - 1, y_met + METRIC_BAR - 1], fill=MET_BG)
        if name not in REF:
            for i, line in enumerate([f"PSNR: {psnr:.2f} dB", f"SSIM: {ssim:.4f}"]):
                _center_text(draw, line, font_met,
                             tile_x=cx, bar_y=y_met + i * (METRIC_BAR // 2),
                             bar_h=METRIC_BAR // 2, bar_w=TILE_W)

    return canvas


# ── ResShift runner ───────────────────────────────────────────────────────────

class ResShiftRunner:
    def __init__(self, task: str = "bicsr"):
        self.task = task
        if not RESSHIFT_DIR.exists():
            raise FileNotFoundError(f"ResShift not found at {RESSHIFT_DIR}.")

    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        with tempfile.TemporaryDirectory() as tmp:
            lr_path = os.path.join(tmp, "lr.png")
            out_dir  = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            lr.convert("RGB").save(lr_path)

            max_side = max(lr.size)
            chop_size = "64" if max_side > 128 else "256"

            cmd = [sys.executable, "inference_resshift.py",
                   "-i", lr_path, "-o", out_dir,
                   "--task", self.task, "--scale", str(SCALE),
                   "--chop_size", chop_size]

            env = os.environ.copy()
            env["PYTHONPATH"] = str(RESSHIFT_DIR) + os.pathsep + env.get("PYTHONPATH", "")
            result = subprocess.run(cmd, cwd=str(RESSHIFT_DIR), env=env,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ResShift ({self.task}) failed:\n{result.stderr[-2000:]}")

            out_files = sorted(Path(out_dir).glob("*.png")) + sorted(Path(out_dir).glob("*.jpg"))
            if not out_files:
                raise RuntimeError(f"ResShift produced no output.\n{result.stderr[-1000:]}")
            sr = Image.open(out_files[0]).convert("RGB")
            if sr.size != hr_size:
                sr = sr.resize(hr_size, Image.BICUBIC)
            return sr


# ── LDM-SR runner ────────────────────────────────────────────────────────────

class LDMSRRunner:
    LDM_INPUT_SIZE = 128

    def __init__(self, device: torch.device, num_inference_steps: int = 100):
        from diffusers import LDMSuperResolutionPipeline
        self.pipe = LDMSuperResolutionPipeline.from_pretrained(
            "CompVis/ldm-super-resolution-4x-openimages").to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps = num_inference_steps

    def _sr_patch(self, patch: Image.Image) -> Image.Image:
        p128 = patch.resize((self.LDM_INPUT_SIZE, self.LDM_INPUT_SIZE), Image.BICUBIC)
        return self.pipe(p128, num_inference_steps=self.steps, eta=1.0).images[0]

    def __call__(self, lr: Image.Image, hr_size: Tuple[int, int]) -> Image.Image:
        lw, lh = lr.size
        p  = self.LDM_INPUT_SIZE
        sp = p * SCALE
        pad_w = (p - lw % p) % p
        pad_h = (p - lh % p) % p
        lr_pad = lr
        if pad_w or pad_h:
            lr_pad = Image.new("RGB", (lw + pad_w, lh + pad_h), 0)
            lr_pad.paste(lr, (0, 0))
        pw, ph = lr_pad.size
        canvas = np.zeros((ph * SCALE, pw * SCALE, 3), dtype=np.uint8)
        for row in range(0, ph, p):
            for col in range(0, pw, p):
                crop = lr_pad.crop((col, row, col + p, row + p))
                tile = self._sr_patch(crop)
                canvas[row * SCALE: row * SCALE + sp,
                       col * SCALE: col * SCALE + sp] = np.asarray(tile.convert("RGB"))
        out = Image.fromarray(canvas[:lh * SCALE, :lw * SCALE])
        if out.size != hr_size:
            out = out.resize(hr_size, Image.BICUBIC)
        return out


# ── Runner factory ────────────────────────────────────────────────────────────

def build_runners(device: torch.device, inference_steps: int) -> Dict[str, object]:
    runners: Dict[str, object] = {}
    runners["Bicubic"] = BicubicRunner()

    try:
        runners["SRCNN"] = SRCNNRunner(build_srcnn(SCALE, device), device)
    except Exception as e:
        print(f"  [skip] SRCNN: {e}")

    try:
        runners["EDSR"] = TorchRunner(build_edsr(SCALE, device), device)
    except Exception as e:
        print(f"  [skip] EDSR: {e}")

    try:
        runners["Swin2SR"] = TorchRunner(build_swin2sr(SCALE, device), device)
    except Exception as e:
        print(f"  [skip] Swin2SR: {e}")

    try:
        runners["ResShift-bicsr"] = ResShiftRunner(task="bicsr")
        print("  [ok] ResShift-bicsr")
    except Exception as e:
        print(f"  [skip] ResShift-bicsr: {e}")

    try:
        runners["LDM-SR"] = LDMSRRunner(device, inference_steps)
        print("  [ok] LDM-SR")
    except Exception as e:
        print(f"  [skip] LDM-SR: {e}")

    # Medical-trained Ours variants (no RRDB — not trained on medical data)
    for label, bbt, ck_key in [
        ("Ours-Swin2SR", "swin2sr", "Ours-Swin2SR"),
        ("Ours-HAT",     "hat",     "Ours-HAT"),
    ]:
        ckpt = MEDICAL_CKPTS.get(ck_key)
        if not ckpt or not os.path.exists(ckpt):
            print(f"  [skip] {label}: checkpoint not found ({ckpt})")
            continue
        try:
            runners[label] = ResidualOursRunner(
                ckpt, device, inference_steps, SCALE, backbone_type=bbt)
            print(f"  [ok] {label} (medical ckpt)")
        except Exception as e:
            print(f"  [skip] {label}: {e}")

    return runners


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", default="qualitative_results_EM/medical_image")
    p.add_argument("--output-dir", default="qualitative_results_EM")
    p.add_argument("--inference-steps", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    os.makedirs(args.output_dir, exist_ok=True)

    print("\nLoading runners...")
    runners = build_runners(device, args.inference_steps)
    print(f"  Active: {[k for k in runners if k != 'Bicubic']}")

    img_dir = Path(args.image_dir)
    image_files = sorted([
        f for f in img_dir.iterdir()
        if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ])
    if not image_files:
        print(f"No images found in {img_dir}"); return

    print(f"\nProcessing {len(image_files)} medical images from {img_dir}")

    for img_path in image_files:
        image_id = img_path.stem.replace(".jpg", "")  # handle .jpg.jpeg filenames
        print(f"\n{'='*60}")
        print(f"[{image_id}]  {img_path.name}")
        print(f"{'='*60}")

        hr_img = Image.open(img_path).convert("RGB")
        hr_w, hr_h = hr_img.size

        # Crop to exact multiple of SCALE so LR→HR round-trips cleanly
        hr_w_c = (hr_w // SCALE) * SCALE
        hr_h_c = (hr_h // SCALE) * SCALE
        hr_img = hr_img.crop((0, 0, hr_w_c, hr_h_c))
        hr_w, hr_h = hr_img.size

        # Create LR by bicubic downsampling
        lr_img = hr_img.resize((hr_w // SCALE, hr_h // SCALE), Image.BICUBIC)
        print(f"  HR: {hr_w}×{hr_h}   LR: {lr_img.width}×{lr_img.height}")

        # Bicubic upsampled baseline
        lr_up = lr_img.resize((hr_w, hr_h), Image.BICUBIC)
        bic_psnr, bic_ssim = psnr_ssim(lr_up, hr_img)
        print(f"  Bicubic: PSNR={bic_psnr:.2f} dB  SSIM={bic_ssim:.4f}")

        tiles = [
            ("HR (GT)", hr_img, float("inf"), 1.0),
            ("Bicubic", lr_up,  bic_psnr,     bic_ssim),
        ]

        for method in METHOD_ORDER:
            if method not in runners:
                continue
            print(f"  [{method}] ...", end="", flush=True)
            try:
                sr_img = runners[method](lr_img, hr_img.size)
                p, s = psnr_ssim(sr_img, hr_img)
                tiles.append((method, sr_img, p, s))
                print(f"  PSNR={p:.2f} dB  SSIM={s:.4f}")
            except Exception as e:
                print(f"  ERROR: {e}")

        panel = make_panel(tiles, hr_img)
        out_path = os.path.join(
            args.output_dir,
            f"Medical_{image_id}_x{SCALE}_comparison.png"
        )
        panel.save(out_path)
        print(f"  → Saved: {out_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
