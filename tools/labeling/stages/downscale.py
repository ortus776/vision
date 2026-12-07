#!/usr/bin/env python3
"""Stage 1: Filter images by aspect ratio / min height and downscale to 1080p PNG."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import random

from PIL import Image
from tqdm import tqdm

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    config_from_args,
    dedupe_image_stems,
    list_images,
    open_rgb_image,
    preview_figure,
    read_image_size,
    save_png,
    write_json_atomic,
)


@dataclass
class DownscaleConfig:
    input_dir: Path
    output_dir: Path
    aspect_target: float = 16 / 9
    aspect_tol: float = 0.01
    min_height: int = 721
    target_height: int = 1080
    min_scaled_width: int = 640
    min_scaled_height: int = 640
    workers: int = field(default_factory=lambda: min(8, os.cpu_count() or 4))
    overwrite: bool = False
    limit: int = 0
    png_compress_level: int = 4
    report_path: Path | None = None
    preview_path: Path | None = None
    preview_count: int = 6
    seed: int = 42


@dataclass
class FrameEligibility:
    keep: bool
    width: int
    height: int
    aspect_ratio: float
    scaled_width: int
    scaled_height: int
    action: str
    reasons: list[str]


@dataclass
class DownscaleReport:
    input_dir: str
    output_dir: str
    total_found: int = 0
    eligible: int = 0
    saved: int = 0
    skipped_existing: int = 0
    skipped_ineligible: int = 0
    corrupted: int = 0
    errors: int = 0
    accepted_resolutions: dict[str, int] = field(default_factory=dict)
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    error_details: list[dict[str, str]] = field(default_factory=list)


def calc_scaled_size(width: int, height: int, target_height: int) -> tuple[int, int]:
    """Return (width, height) after downscaling to target_height without upscaling."""
    if height <= target_height:
        return width, height
    return round(width * (target_height / height)), target_height


def evaluate_frame_eligibility(
    width: int,
    height: int,
    *,
    aspect_target: float = 16 / 9,
    aspect_tol: float = 0.01,
    min_height: int = 721,
    target_height: int = 1080,
    min_scaled_width: int = 640,
    min_scaled_height: int = 640,
) -> FrameEligibility:
    """Check whether a frame passes aspect ratio, minimum resolution, and crop-fit criteria."""
    if width <= 0 or height <= 0:
        return FrameEligibility(False, width, height, 0.0, 0, 0, "skip", ["invalid_dimensions"])

    ar = width / height
    scaled_w, scaled_h = calc_scaled_size(width, height, target_height)
    reasons: list[str] = []
    if abs(ar - aspect_target) > aspect_tol:
        reasons.append(f"aspect_ratio={ar:.4f} (expected {aspect_target:.4f}+/-{aspect_tol})")
    if height < min_height:
        reasons.append(f"height={height} < {min_height}")
    if scaled_w < min_scaled_width or scaled_h < min_scaled_height:
        reasons.append(f"scaled={scaled_w}x{scaled_h} < {min_scaled_width}x{min_scaled_height}")

    keep = not reasons
    action = ("downscale" if height > target_height else "keep_size") if keep else "skip"
    return FrameEligibility(keep, width, height, round(ar, 4), scaled_w, scaled_h, action, reasons)


def downscale_image(img: Image.Image, target_height: int = 1080) -> tuple[Image.Image, str]:
    """Downscale RGB image to target_height with LANCZOS; leave smaller images untouched."""
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    w, h = rgb.size
    if h > target_height:
        return rgb.resize(calc_scaled_size(w, h, target_height), Image.Resampling.LANCZOS), "downscale"
    return rgb, "keep_size"


def _save_preview(samples: list[tuple[Path, str, tuple[int, int]]], preview_path: Path) -> None:
    if not samples:
        return
    cols = min(2, len(samples))
    rows = (len(samples) + cols - 1) // cols
    with preview_figure(rows, cols, (7 * cols, 4.2 * rows), preview_path) as grid:
        axes = [ax for row in grid for ax in row]
        for ax, (out_path, src_res, dst_size) in zip(axes, samples):
            with Image.open(out_path) as im:
                ax.imshow(im)
            ax.set_title(f"{out_path.name}\n{src_res} -> {dst_size[0]}x{dst_size[1]} (PNG)", fontsize=9)
            ax.axis("off")
        for ax in axes[len(samples) :]:
            ax.axis("off")


def run_downscale(cfg: DownscaleConfig, *, show_progress: bool = True) -> DownscaleReport:
    """Execute Stage 1 (aspect ratio filter + 1080p downscale -> PNG)."""
    if not cfg.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {cfg.input_dir}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    all_images = list_images(cfg.input_dir)
    if cfg.limit > 0:
        all_images = all_images[: cfg.limit]

    report = DownscaleReport(
        input_dir=str(cfg.input_dir.resolve()),
        output_dir=str(cfg.output_dir.resolve()),
        total_found=len(all_images),
    )
    all_images, collisions = dedupe_image_stems(all_images)
    report.errors += len(collisions)
    report.error_details.extend(collisions)

    accepted_counter: Counter[str] = Counter()
    skip_reason_counter: Counter[str] = Counter()
    tasks: list[tuple[Path, Path, FrameEligibility]] = []

    for src_path in tqdm(all_images, desc="Stage 1: Scan resolutions", unit="img", disable=not show_progress):
        try:
            w, h = read_image_size(src_path)
        except Exception as exc:
            report.corrupted += 1
            report.error_details.append({"file": src_path.name, "error": f"corrupted: {exc}"})
            continue

        elig = evaluate_frame_eligibility(
            w,
            h,
            aspect_target=cfg.aspect_target,
            aspect_tol=cfg.aspect_tol,
            min_height=cfg.min_height,
            target_height=cfg.target_height,
            min_scaled_width=cfg.min_scaled_width,
            min_scaled_height=cfg.min_scaled_height,
        )
        if not elig.keep:
            report.skipped_ineligible += 1
            skip_reason_counter["; ".join(elig.reasons)] += 1
            continue

        report.eligible += 1
        accepted_counter[f"{elig.width}x{elig.height} -> {elig.scaled_width}x{elig.scaled_height}"] += 1
        dst_path = cfg.output_dir / f"{src_path.stem}.png"
        if not cfg.overwrite and dst_path.is_file():
            report.skipped_existing += 1
            continue
        tasks.append((src_path, dst_path, elig))

    saved_samples: list[tuple[Path, str, tuple[int, int]]] = []

    def _process_one(item: tuple[Path, Path, FrameEligibility]) -> tuple[Path, str, tuple[int, int] | None, str | None]:
        src_path, dst_path, elig = item
        try:
            scaled, _ = downscale_image(open_rgb_image(src_path), target_height=cfg.target_height)
            save_png(scaled, dst_path, compress_level=cfg.png_compress_level)
            return dst_path, f"{elig.width}x{elig.height}", scaled.size, None
        except Exception as exc:
            return dst_path, f"{elig.width}x{elig.height}", None, str(exc)

    if tasks:
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            futures = [pool.submit(_process_one, t) for t in tasks]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Stage 1: Downscale -> PNG",
                unit="img",
                disable=not show_progress,
            ):
                dst_path, src_res, dst_size, err = fut.result()
                if err is None and dst_size is not None:
                    report.saved += 1
                    saved_samples.append((dst_path, src_res, dst_size))
                else:
                    report.errors += 1
                    report.error_details.append({"file": dst_path.name, "error": err or "unknown"})

    report.accepted_resolutions = dict(accepted_counter.most_common())
    report.skipped_reasons = dict(skip_reason_counter.most_common())
    write_json_atomic(cfg.report_path or (cfg.output_dir / "downscale_report.json"), asdict(report))

    if cfg.preview_path and saved_samples:
        chosen = random.Random(cfg.seed).sample(saved_samples, min(cfg.preview_count, len(saved_samples)))
        _save_preview(chosen, cfg.preview_path)

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: Filter 16:9 (>720p) frames and downscale to 1080p PNG.")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT / "pipeline" / "01_downscaled")
    p.add_argument("--aspect-target", type=float, default=16 / 9)
    p.add_argument("--aspect-tol", type=float, default=0.01)
    p.add_argument("--min-height", type=int, default=721)
    p.add_argument("--target-height", type=int, default=1080)
    p.add_argument("--min-scaled-width", type=int, default=640)
    p.add_argument("--min-scaled-height", type=int, default=640)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--png-compress-level", type=int, default=4)
    p.add_argument("--report", dest="report_path", type=Path, default=None)
    p.add_argument("--preview", dest="preview_path", type=Path, default=None)
    p.add_argument("--preview-count", type=int, default=6)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    report = run_downscale(config_from_args(DownscaleConfig, parse_args(argv)))
    print(
        f"\n[Stage 1: Downscale] found={report.total_found} | eligible={report.eligible} | "
        f"saved={report.saved} | skipped_existing={report.skipped_existing} | "
        f"ineligible={report.skipped_ineligible} | corrupted={report.corrupted} | errors={report.errors}"
    )
    return 0 if report.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
