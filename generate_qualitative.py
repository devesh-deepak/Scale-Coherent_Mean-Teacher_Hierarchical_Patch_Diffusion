"""
Generate qualitative SR comparison figures.

Creates side-by-side visual comparisons for a selection of images showing:
  LR (bicubic up) | EDSR | RealESRGAN | Swin2SR | Ours | HR (ground truth)

Also generates zoomed-in patch comparisons for fine-detail analysis.

Usage:
  python generate_qualitative.py \
      --benchmark-dir benchmark_results/sota/<run_id> \
      --output-dir benchmark_results/qualitative \
      [--num-images 5]
"""

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ── Config ─────────────────────────────────────────────────────────────────────

# Images selected for qualitative comparison (one per dataset, picked for variety)
SELECTED = {
    "Set5":     {"image_id": "img_003", "scale": 4},   # butterfly — fine texture
    "Set14":    {"image_id": "img_003", "scale": 4},   # comic — sharp edges
    "BSD100":   {"image_id": "img_043", "scale": 4},   # natural scene
    "Urban100": {"image_id": "img_004", "scale": 4},   # building — repetitive structure
}

# Methods to show in the comparison strip (left to right)
STRIP_METHODS = ["bicubic", "srcnn", "edsr", "realesrgan", "swin2sr", "ours"]
METHOD_LABELS = {
    "bicubic":   "Bicubic",
    "srcnn":     "SRCNN",
    "edsr":      "EDSR-baseline",
    "realesrgan":"RealESRGAN",
    "swin2sr":   "Swin2SR",
    "ours":      "Ours (Hier. Diff.)",
}

PATCH_SIZE = 64        # zoomed patch crop from HR
LABEL_HEIGHT = 28      # pixels for method label bar


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_font(size: int = 16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def add_label(img: Image.Image, text: str, font) -> Image.Image:
    """Add a white label bar below the image."""
    bar = Image.new("RGB", (img.width, LABEL_HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(bar)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = max(0, (img.width - tw) // 2)
    y = max(0, (LABEL_HEIGHT - th) // 2)
    draw.text((x, y), text, fill=(30, 30, 30), font=font)
    combined = Image.new("RGB", (img.width, img.height + LABEL_HEIGHT))
    combined.paste(img, (0, 0))
    combined.paste(bar, (0, img.height))
    return combined


def add_border(img: Image.Image, colour=(180, 180, 180), width=2) -> Image.Image:
    arr = np.asarray(img).copy()
    arr[:width, :] = colour
    arr[-width:, :] = colour
    arr[:, :width] = colour
    arr[:, -width:] = colour
    return Image.fromarray(arr)


def make_strip(panels: List[Tuple[Image.Image, str]], target_h: int = 256, font=None) -> Image.Image:
    """Resize all panels to the same height, add labels, stitch horizontally."""
    if font is None:
        font = load_font(14)
    resized = []
    for img, label in panels:
        ratio = target_h / img.height
        w = int(img.width * ratio)
        img = img.resize((w, target_h), Image.BICUBIC)
        img = add_label(img, label, font)
        img = add_border(img)
        resized.append(img)

    total_w = sum(im.width for im in resized) + 4 * (len(resized) - 1)
    total_h = max(im.height for im in resized)
    strip = Image.new("RGB", (total_w, total_h), (220, 220, 220))
    x = 0
    for im in resized:
        strip.paste(im, (x, 0))
        x += im.width + 4
    return strip


def make_patch_comparison(panels: List[Tuple[Image.Image, str]], patch_box: Tuple[int,int,int,int],
                           zoom: int = 3, font=None) -> Image.Image:
    """Crop and zoom patch from each panel, stitch into a strip."""
    if font is None:
        font = load_font(14)
    zoomed = []
    for img, label in panels:
        # Scale patch_box to img size (panels may have different resolutions)
        patch = img.crop(patch_box)
        w, h = patch.width * zoom, patch.height * zoom
        patch = patch.resize((w, h), Image.NEAREST)
        patch = add_label(patch, label, font)
        patch = add_border(patch, colour=(255, 100, 0), width=3)
        zoomed.append(patch)

    total_w = sum(p.width for p in zoomed) + 4 * (len(zoomed) - 1)
    total_h = max(p.height for p in zoomed)
    strip = Image.new("RGB", (total_w, total_h), (220, 220, 220))
    x = 0
    for p in zoomed:
        strip.paste(p, (x, 0))
        x += p.width + 4
    return strip


# ── Main ───────────────────────────────────────────────────────────────────────

def find_run_dir(benchmark_dir: str) -> str:
    """If benchmark_dir is a parent, pick the most recent run subfolder."""
    p = Path(benchmark_dir)
    if (p / "summary_metrics.csv").exists():
        return str(p)
    candidates = sorted(p.iterdir(), reverse=True)
    for c in candidates:
        if (c / "summary_metrics.csv").exists():
            return str(c)
    raise FileNotFoundError(f"No benchmark results found under {benchmark_dir}")


def load_sr_images(run_dir: str, scale: int, dataset: str,
                   image_id: str) -> dict:
    """Return {method: PIL.Image} for the given image across all available methods."""
    images_root = Path(run_dir) / "images" / f"x{scale}" / dataset
    result = {}
    if not images_root.exists():
        return result
    for method_dir in sorted(images_root.iterdir()):
        img_path = method_dir / f"{image_id}.png"
        if img_path.exists():
            result[method_dir.name] = Image.open(img_path).convert("RGB")
    return result


def load_hr(scale: int, dataset: str, image_id: str) -> Image.Image:
    from benchmark_sota import BENCHMARKS, pair_benchmark_images
    pairs = pair_benchmark_images(BENCHMARKS[dataset], scale)
    for lr_p, hr_p in pairs:
        pid = Path(hr_p).stem.replace(f"_SRF_{scale}_HR", "")
        if pid == image_id:
            return Image.open(hr_p).convert("RGB")
    raise FileNotFoundError(f"HR image not found: {dataset}/{image_id}")


def generate(benchmark_dir: str, output_dir: str, num_images: int):
    os.makedirs(output_dir, exist_ok=True)
    run_dir = find_run_dir(benchmark_dir)
    font_lg = load_font(16)
    font_sm = load_font(13)
    print(f"Using run: {run_dir}")

    for dataset, cfg in SELECTED.items():
        image_id = cfg["image_id"]
        scale = cfg["scale"]
        print(f"\n{dataset} / {image_id} (x{scale})")

        sr_dict = load_sr_images(run_dir, scale, dataset, image_id)
        if not sr_dict:
            print(f"  No SR images found — was --save-images used?")
            continue

        try:
            hr = load_hr(scale, dataset, image_id)
        except FileNotFoundError as e:
            print(f"  {e}"); continue

        # ── Full-image strip ──────────────────────────────────────────────────
        panels = []
        for m in STRIP_METHODS:
            if m == "hr":
                panels.append((hr, "Ground Truth (HR)"))
            elif m in sr_dict:
                panels.append((sr_dict[m], METHOD_LABELS.get(m, m)))
        panels.append((hr, "Ground Truth (HR)"))

        strip = make_strip(panels, target_h=256, font=font_lg)
        out_path = os.path.join(output_dir, f"{dataset}_x{scale}_{image_id}_strip.png")
        strip.save(out_path)
        print(f"  Saved: {out_path}")

        # ── Zoomed patch strip ───────────────────────────────────────────────
        # Choose a 64×64 patch from the centre-right of the HR image
        W, H = hr.size
        cx, cy = int(W * 0.65), int(H * 0.35)
        ps = PATCH_SIZE
        box = (cx - ps // 2, cy - ps // 2, cx + ps // 2, cy + ps // 2)
        # Clamp to image bounds
        box = (max(0, box[0]), max(0, box[1]),
               min(W, box[2]), min(H, box[3]))

        patch_panels = []
        for m in STRIP_METHODS:
            if m in sr_dict:
                patch_panels.append((sr_dict[m], METHOD_LABELS.get(m, m)))
        patch_panels.append((hr, "Ground Truth (HR)"))

        patch_strip = make_patch_comparison(patch_panels, box, zoom=3, font=font_sm)
        patch_path = os.path.join(output_dir, f"{dataset}_x{scale}_{image_id}_patch.png")
        patch_strip.save(patch_path)
        print(f"  Saved: {patch_path}")

    print(f"\nAll qualitative figures saved to: {output_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", default="benchmark_results/sota",
                   help="Parent dir or specific run dir with summary_metrics.csv")
    p.add_argument("--output-dir", default="benchmark_results/qualitative")
    p.add_argument("--num-images", type=int, default=5)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(args.benchmark_dir, args.output_dir, args.num_images)
