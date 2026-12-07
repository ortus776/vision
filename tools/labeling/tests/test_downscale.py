"""Tests for Stage 1: Downscale."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tools.labeling.stages.downscale import (
    DownscaleConfig,
    calc_scaled_size,
    evaluate_frame_eligibility,
    run_downscale,
)


def test_calc_scaled_size() -> None:
    assert calc_scaled_size(2560, 1440, 1080) == (1920, 1080)
    assert calc_scaled_size(3840, 2160, 1080) == (1920, 1080)
    assert calc_scaled_size(1920, 1080, 1080) == (1920, 1080)
    # Never upscales
    assert calc_scaled_size(1600, 900, 1080) == (1600, 900)
    # Near-16:9 tolerance rounding
    assert calc_scaled_size(2559, 1440, 1080) == (1919, 1080)


def test_evaluate_frame_eligibility() -> None:
    assert evaluate_frame_eligibility(2560, 1440).keep is True
    assert evaluate_frame_eligibility(2559, 1440).keep is True
    assert evaluate_frame_eligibility(1920, 1080).action == "keep_size"

    # 720p must be rejected by default (min_height=721)
    r_720 = evaluate_frame_eligibility(1280, 720)
    assert r_720.keep is False
    assert any("height=720" in r for r in r_720.reasons)

    # Non-16:9 must be rejected
    r_43 = evaluate_frame_eligibility(1600, 1200)
    assert r_43.keep is False
    assert any("aspect_ratio" in r for r in r_43.reasons)


def test_run_downscale_saves_lossless_png_and_skips_ineligible(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "downscaled"
    preview_path = tmp_path / "preview.png"
    raw_dir.mkdir()

    # Eligible 1440p -> 1920x1080 PNG
    Image.new("RGB", (2560, 1440), color=(10, 120, 200)).save(raw_dir / "ok_1440p.jpg", quality=95)
    # Eligible 1080p -> 1920x1080 PNG (no resize)
    Image.new("RGB", (1920, 1080), color=(40, 80, 120)).save(raw_dir / "ok_1080p.jpg", quality=95)
    # Ineligible 720p
    Image.new("RGB", (1280, 720), color=(255, 0, 0)).save(raw_dir / "skip_720p.jpg")
    # Ineligible 4:3
    Image.new("RGB", (1440, 1080), color=(0, 255, 0)).save(raw_dir / "skip_4x3.jpg")
    # Corrupted file
    (raw_dir / "broken.jpg").write_bytes(b"not-a-valid-image")

    cfg = DownscaleConfig(
        input_dir=raw_dir,
        output_dir=out_dir,
        workers=2,
        preview_path=preview_path,
    )
    report = run_downscale(cfg, show_progress=False)

    assert report.total_found == 5
    assert report.eligible == 2
    assert report.saved == 2
    assert report.skipped_ineligible == 2
    assert report.corrupted == 1
    assert report.errors == 0

    out_1440 = out_dir / "ok_1440p.png"
    out_1080 = out_dir / "ok_1080p.png"
    assert out_1440.is_file()
    assert out_1080.is_file()
    assert not (out_dir / "skip_720p.png").exists()
    assert not (out_dir / "skip_4x3.png").exists()

    with Image.open(out_1440) as im:
        assert im.format == "PNG"
        assert im.size == (1920, 1080)

    assert preview_path.is_file()
    report_json = json.loads((out_dir / "downscale_report.json").read_text(encoding="utf-8"))
    assert report_json["saved"] == 2

    # Second run without overwrite skips existing
    report2 = run_downscale(cfg, show_progress=False)
    assert report2.saved == 0
    assert report2.skipped_existing == 2


def test_downscale_reports_stem_collision_without_racing(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "downscaled"
    raw_dir.mkdir()
    Image.new("RGB", (1920, 1080), color=(10, 20, 30)).save(raw_dir / "dup.jpg")
    Image.new("RGB", (1920, 1080), color=(40, 50, 60)).save(raw_dir / "dup.png")

    report = run_downscale(DownscaleConfig(input_dir=raw_dir, output_dir=out_dir, workers=2), show_progress=False)
    assert report.saved == 1
    assert report.errors == 1
    assert any("stem_collision" in d["error"] for d in report.error_details)
