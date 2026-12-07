"""Tests for Stage 2: Central Crop."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from tools.labeling.stages.crop import (
    CropConfig,
    center_crop_image,
    compute_center_crop_box,
    run_crop,
)


def test_compute_center_crop_box() -> None:
    assert compute_center_crop_box(1920, 1080, 640, 640) == (640, 220, 1280, 860)
    assert compute_center_crop_box(1920, 1080, 800, 600) == (560, 240, 1360, 840)
    with pytest.raises(ValueError):
        compute_center_crop_box(500, 500, 640, 640)


def test_center_crop_exact_pixel_alignment_and_lossless_png(tmp_path: Path) -> None:
    src_dir = tmp_path / "downscaled"
    out_dir = tmp_path / "crops"
    preview_path = tmp_path / "crop_preview.png"
    src_dir.mkdir()

    # Create 1920x1080 image with a unique bright marker at the exact center pixel (960, 540)
    img = Image.new("RGB", (1920, 1080), color=(20, 30, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle([950, 530, 970, 550], fill=(255, 0, 128))
    img.save(src_dir / "frame_01.png", format="PNG")

    # Too-small image should be skipped gracefully
    Image.new("RGB", (400, 400), color=(0, 0, 0)).save(src_dir / "too_small.png", format="PNG")

    cfg = CropConfig(
        input_dir=src_dir,
        output_dir=out_dir,
        crop_width=640,
        crop_height=640,
        workers=2,
        preview_path=preview_path,
    )
    report = run_crop(cfg, show_progress=False)

    assert report.total_found == 2
    assert report.saved == 1
    assert report.skipped_too_small == 1
    assert report.verified_bad_size == 0
    assert report.errors == 0

    crop_path = out_dir / "frame_01.png"
    assert crop_path.is_file()
    with Image.open(crop_path) as cropped:
        assert cropped.format == "PNG"
        assert cropped.size == (640, 640)
        # Exact lossless pixel value at center (320, 320) corresponds to (640+320, 220+320) = (960, 540)
        assert cropped.getpixel((320, 320)) == (255, 0, 128)
        assert cropped.getpixel((0, 0)) == (20, 30, 40)

    assert preview_path.is_file()


def test_custom_non_square_crop_size() -> None:
    img = Image.new("RGB", (1920, 1080), color=(10, 20, 30))
    cropped, box = center_crop_image(img, crop_width=512, crop_height=384)
    assert cropped.size == (512, 384)
    assert box == (704, 348, 1216, 732)


def test_crop_regenerates_mismatched_size_and_reports_stem_collision(tmp_path: Path) -> None:
    src_dir = tmp_path / "downscaled"
    out_dir = tmp_path / "crops"
    src_dir.mkdir()
    Image.new("RGB", (1920, 1080), color=(15, 25, 35)).save(src_dir / "frame.png")

    r1 = run_crop(CropConfig(input_dir=src_dir, output_dir=out_dir, crop_width=640, crop_height=640), show_progress=False)
    assert r1.saved == 1
    # Re-running with new size 512x512 without overwrite must NOT keep stale 640x640
    r2 = run_crop(CropConfig(input_dir=src_dir, output_dir=out_dir, crop_width=512, crop_height=512), show_progress=False)
    assert r2.saved == 1 and r2.skipped_existing == 0
    with Image.open(out_dir / "frame.png") as im:
        assert im.size == (512, 512)

    # Stem collision (frame.jpg + frame.png) must be flagged before thread pool
    Image.new("RGB", (1920, 1080), color=(50, 60, 70)).save(src_dir / "frame.jpg")
    r3 = run_crop(CropConfig(input_dir=src_dir, output_dir=out_dir, crop_width=512, crop_height=512), show_progress=False)
    assert r3.errors == 1 and any("stem_collision" in d["error"] for d in r3.error_details)
