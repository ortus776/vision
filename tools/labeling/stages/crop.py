#!/usr/bin/env python3
"""Stage 2: Extract configurable central crops (default 640x640) as lossless PNG."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import random

from PIL import Image
from tqdm import tqdm

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    list_images,
    open_rgb_image,
    save_png,
    write_json_atomic,
)


@dataclass
class CropConfig:
    input_dir: Path
    output_dir: Path
    crop_width: int = 640
    crop_height: int = 640
    workers: int = field(default_factory=lambda: min(8, os.cpu_count() or 4))
    overwrite: bool = False
    limit: int = 0
    png_compress_level: int = 4
    report_path: Path | None = None
    preview_path: Path | None = None
    preview_count: int = 5
    seed: int = 42


@dataclass
class CropReport:
    input_dir: str
    output_dir: str
    crop_width: int
    crop_height: int
    total_found: int = 0
    saved: int = 0
    skipped_existing: int = 0
    skipped_too_small: int = 0
    errors: int = 0
    verified_bad_size: int = 0
    error_details: list[dict[str, str]] = field(default_factory=list)


def compute_center_crop_box(
    width: int,
    height: int,
    crop_width: int,
    crop_height: int,
) -> tuple[int, int, int, int]:
    """Compute (left, top, right, bottom) central crop coordinates."""
    if crop_width <= 0 or crop_height <= 0:
        raise ValueError(f"Crop dimensions must be positive, got {crop_width}x{crop_height}")
    if width < crop_width or height < crop_height:
        raise ValueError(f"Image {width}x{height} is smaller than crop {crop_width}x{crop_height}")
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return (left, top, left + crop_width, top + crop_height)


def center_crop_image(
    img: Image.Image,
    crop_width: int = 640,
    crop_height: int = 640,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Return central crop and its (left, top, right, bottom) box."""
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    box = compute_center_crop_box(rgb.size[0], rgb.size[1], crop_width, crop_height)
    return rgb.crop(box), box


def _save_preview(
    samples: list[tuple[Path, Path, tuple[int, int, int, int]]],
    preview_path: Path,
) -> None:
    if not samples:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    rows = len(samples)
    fig, axes = plt.subplots(rows, 2, figsize=(13, 4.2 * rows))
    if rows == 1:
        axes = [axes]

    for ax_row, (src_path, dst_path, (left, top, right, bottom)) in zip(axes, samples):
        src_img = open_rgb_image(src_path)
        with Image.open(dst_path) as crop_img:
            ax_row[0].imshow(src_img)
            rect = patches.Rectangle(
                (left, top),
                right - left,
                bottom - top,
                linewidth=2,
                edgecolor="red",
                facecolor="none",
            )
            ax_row[0].add_patch(rect)
            ax_row[0].set_title(
                f"{src_path.name} ({src_img.size[0]}x{src_img.size[1]})",
                fontsize=9,
            )
            ax_row[0].axis("off")

            ax_row[1].imshow(crop_img)
            ax_row[1].set_title(
                f"Center crop: {crop_img.size[0]}x{crop_img.size[1]} (PNG)",
                fontsize=9,
            )
            ax_row[1].axis("off")

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(preview_path, dpi=120)
    plt.close(fig)


def run_crop(cfg: CropConfig, *, show_progress: bool = True) -> CropReport:
    """Execute Stage 2 (central crop -> PNG)."""
    if not cfg.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {cfg.input_dir}")
    if cfg.crop_width <= 0 or cfg.crop_height <= 0:
        raise ValueError(f"Invalid crop size: {cfg.crop_width}x{cfg.crop_height}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    all_images = list_images(cfg.input_dir)
    if cfg.limit > 0:
        all_images = all_images[: cfg.limit]

    report = CropReport(
        input_dir=str(cfg.input_dir.resolve()),
        output_dir=str(cfg.output_dir.resolve()),
        crop_width=cfg.crop_width,
        crop_height=cfg.crop_height,
        total_found=len(all_images),
    )

    tasks: list[tuple[Path, Path]] = []
    for src_path in all_images:
        dst_path = cfg.output_dir / f"{src_path.stem}.png"
        if not cfg.overwrite and dst_path.is_file():
            report.skipped_existing += 1
            continue
        tasks.append((src_path, dst_path))

    saved_samples: list[tuple[Path, Path, tuple[int, int, int, int]]] = []

    def _process_one(
        item: tuple[Path, Path],
    ) -> tuple[Path, Path, tuple[int, int, int, int] | None, str | None, bool]:
        src_path, dst_path = item
        try:
            img = open_rgb_image(src_path)
            if img.size[0] < cfg.crop_width or img.size[1] < cfg.crop_height:
                return src_path, dst_path, None, f"too_small: {img.size[0]}x{img.size[1]}", True
            crop, box = center_crop_image(img, cfg.crop_width, cfg.crop_height)
            save_png(crop, dst_path, compress_level=cfg.png_compress_level)
            return src_path, dst_path, box, None, False
        except Exception as exc:
            return src_path, dst_path, None, str(exc), False

    if tasks:
        workers = max(1, cfg.workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process_one, t) for t in tasks]
            pbar = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Stage 2: Center crop {cfg.crop_width}x{cfg.crop_height}",
                unit="img",
                disable=not show_progress,
            )
            for fut in pbar:
                src_path, dst_path, box, err, too_small = fut.result()
                if err is None and box is not None:
                    report.saved += 1
                    saved_samples.append((src_path, dst_path, box))
                elif too_small:
                    report.skipped_too_small += 1
                    report.error_details.append({"file": src_path.name, "error": err or "too_small"})
                else:
                    report.errors += 1
                    report.error_details.append({"file": src_path.name, "error": err or "unknown"})

    # Verify saved output dimensions
    for _, dst_path, _ in saved_samples:
        with Image.open(dst_path) as im:
            if im.size != (cfg.crop_width, cfg.crop_height):
                report.verified_bad_size += 1

    report_path = cfg.report_path or (cfg.output_dir / "crop_report.json")
    write_json_atomic(report_path, asdict(report))

    if cfg.preview_path and saved_samples:
        rng = random.Random(cfg.seed)
        k = min(cfg.preview_count, len(saved_samples))
        _save_preview(rng.sample(saved_samples, k), cfg.preview_path)

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: Extract central crops (default 640x640) as PNG.")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "01_downscaled",
        help="Input directory with downscaled frames.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "02_crops",
        help="Output directory for cropped PNG frames.",
    )
    p.add_argument("--crop-size", type=int, default=640, help="Square crop size (default: 640).")
    p.add_argument("--crop-width", type=int, default=None, help="Override crop width.")
    p.add_argument("--crop-height", type=int, default=None, help="Override crop height.")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing crops.")
    p.add_argument("--limit", type=int, default=0, help="Limit number of input images (0 = all).")
    p.add_argument("--png-compress-level", type=int, default=4, help="PNG compression level 0..9 (lossless).")
    p.add_argument("--report", type=Path, default=None, help="Path for JSON report.")
    p.add_argument("--preview", type=Path, default=None, help="Optional side-by-side preview PNG.")
    p.add_argument("--preview-count", type=int, default=5, help="Number of samples in preview.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    crop_w = args.crop_width if args.crop_width is not None else args.crop_size
    crop_h = args.crop_height if args.crop_height is not None else args.crop_size
    cfg = CropConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        crop_width=crop_w,
        crop_height=crop_h,
        workers=args.workers,
        overwrite=args.overwrite,
        limit=args.limit,
        png_compress_level=args.png_compress_level,
        report_path=args.report,
        preview_path=args.preview,
        preview_count=args.preview_count,
    )
    report = run_crop(cfg)
    print(
        f"\n[Stage 2: Crop {crop_w}x{crop_h}] found={report.total_found} | saved={report.saved} | "
        f"skipped_existing={report.skipped_existing} | too_small={report.skipped_too_small} | "
        f"bad_size={report.verified_bad_size} | errors={report.errors}"
    )
    return 0 if report.errors == 0 and report.verified_bad_size == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
