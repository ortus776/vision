"""Tests for Stage 3: Perceptual-hash deduplication."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from tools.labeling.stages.deduplicate import DeduplicateConfig, run_deduplicate


def _make_patterned_image(seed: int, size: tuple[int, int] = (256, 256)) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Create structured low-frequency blocks so phash distinguishes different scenes cleanly
    grid = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize(size, Image.Resampling.BILINEAR)
    return img


def test_deduplicate_moves_duplicates_and_prefers_annotated(tmp_path: Path) -> None:
    crops_dir = tmp_path / "crops"
    dups_dir = tmp_path / "duplicates"
    preview_path = tmp_path / "dedup_preview.png"
    crops_dir.mkdir()

    scene_a = _make_patterned_image(101)
    scene_b = _make_patterned_image(202)

    # Exact duplicate pair: z_annotated.png has annotation -> must be KEPT over a_unannotated.png
    scene_a.save(crops_dir / "a_unannotated.png", format="PNG")
    scene_a.save(crops_dir / "z_annotated.png", format="PNG")
    (crops_dir / "z_annotated.json").write_text('{"shapes": []}', encoding="utf-8")

    # Distinct image must remain untouched
    scene_b.save(crops_dir / "b_distinct.png", format="PNG")

    # Dry run first must not move files
    dry_cfg = DeduplicateConfig(
        input_dir=crops_dir,
        duplicates_dir=dups_dir,
        max_hamming_dist=4,
        action="dry_run",
        preview_path=preview_path,
    )
    dry_report = run_deduplicate(dry_cfg, show_progress=False)
    assert dry_report.duplicates_found == 1
    assert dry_report.processed_images == 0
    assert (crops_dir / "a_unannotated.png").is_file()
    assert preview_path.is_file()

    # Move mode should move a_unannotated.png and keep z_annotated.png
    move_cfg = DeduplicateConfig(
        input_dir=crops_dir,
        duplicates_dir=dups_dir,
        max_hamming_dist=4,
        action="move",
    )
    move_report = run_deduplicate(move_cfg, show_progress=False)
    assert move_report.duplicates_found == 1
    assert move_report.processed_images == 1
    assert move_report.unique_remaining == 2
    assert (crops_dir / "z_annotated.png").is_file()
    assert (crops_dir / "z_annotated.json").is_file()
    assert (crops_dir / "b_distinct.png").is_file()
    assert not (crops_dir / "a_unannotated.png").exists()
    assert (dups_dir / "a_unannotated.png").is_file()


def test_deduplicate_protects_annotated_duplicates_by_default(tmp_path: Path) -> None:
    crops_dir = tmp_path / "crops"
    dups_dir = tmp_path / "duplicates"
    crops_dir.mkdir()

    scene = _make_patterned_image(7)
    for name in ("img1", "img2"):
        scene.save(crops_dir / f"{name}.png", format="PNG")
        (crops_dir / f"{name}.json").write_text('{"shapes": []}', encoding="utf-8")

    cfg = DeduplicateConfig(
        input_dir=crops_dir,
        duplicates_dir=dups_dir,
        action="move",
        include_annotated=False,
    )
    report = run_deduplicate(cfg, show_progress=False)
    assert report.duplicates_found == 1
    assert report.skipped_annotated_duplicates == 1
    assert report.processed_images == 0
    assert (crops_dir / "img1.png").is_file()
    assert (crops_dir / "img2.png").is_file()
