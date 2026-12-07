"""End-to-end tests for the modular pipeline orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest

from tools.labeling.pipeline import PipelineConfig, pipeline_has_errors, run_pipeline


def _make_scene(seed: int, size: tuple[int, int]) -> Image.Image:
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
    return Image.fromarray(grid, mode="RGB").resize(size, Image.Resampling.BILINEAR)


class MockDecisionsClient:
    def __init__(self, probs: dict[int, tuple[float, float]]) -> None:
        self._probs = probs
        self._idx = 0
        self.decisions = self

    async def create(self, *, model: str, input: Any, questions: Any) -> Any:
        p_player, p_unusable = self._probs[self._idx]
        self._idx += 1
        return SimpleNamespace(
            model=model,
            answers=[
                SimpleNamespace(type="predicate", name="has_player", probability=p_player),
                SimpleNamespace(type="predicate", name="is_unusable", probability=p_unusable),
            ],
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=0,
                total_tokens=100,
                input_tokens_details=SimpleNamespace(cached_tokens=50),
            ),
        )


class MockResponsesClient:
    def __init__(self) -> None:
        self.responses = self
        self.count = 0

    async def parse(self, *, model: str, instructions: str, input: Any, reasoning: Any, text_format: Any) -> Any:
        self.count += 1
        parsed = text_format.model_validate(
            {
                "discard_frame": False,
                "discard_reason": "",
                "boxes": [{"label": "player", "x_min": 300, "y_min": 300, "x_max": 600, "y_max": 700}],
            }
        )
        return SimpleNamespace(
            output_parsed=parsed,
            output_text=None,
            status="completed",
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=50,
                total_tokens=450,
                input_tokens_details=SimpleNamespace(cached_tokens=200),
            ),
        )


def test_full_pipeline_end_to_end_png_and_optional_dedup(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    work_dir = tmp_path / "work"
    rules_path = tmp_path / "rules.md"
    raw_dir.mkdir()
    rules_path.write_text("# Rules\nLabel players.", encoding="utf-8")

    # 3 distinct 1440p scenes + 1 exact duplicate + 1 ineligible 720p frame
    scene_1 = _make_scene(1, (2560, 1440))
    scene_2 = _make_scene(2, (2560, 1440))
    scene_3 = _make_scene(3, (2560, 1440))
    scene_1.save(raw_dir / "01_scene1.jpg", quality=95)
    scene_1.save(raw_dir / "02_scene1_dup.jpg", quality=95)
    scene_2.save(raw_dir / "03_scene2_empty.jpg", quality=95)
    scene_3.save(raw_dir / "04_scene3_menu.jpg", quality=95)
    _make_scene(4, (1280, 720)).save(raw_dir / "05_too_small_720p.jpg", quality=95)

    # After downscale (4 pngs) -> crop (4 pngs) -> dedup (3 unique pngs left: 01, 03, 04)
    decision_client = MockDecisionsClient(
        {
            0: (0.90, 0.02),  # 01_scene1.png -> positive
            1: (0.05, 0.04),  # 03_scene2_empty.png -> discard_low_prob (with keep_empty_ratio=0.0)
            2: (0.02, 0.92),  # 04_scene3_menu.png -> discard_unusable
        }
    )
    responses_client = MockResponsesClient()

    cfg = PipelineConfig(
        raw_dir=raw_dir,
        work_dir=work_dir,
        rules_path=rules_path,
        crop_width=512,
        crop_height=512,
        keep_empty_ratio=0.0,
        decision_concurrency=1,
        label_concurrency=1,
        generate_previews=True,
    )
    results = run_pipeline(
        cfg,
        decision_client=decision_client,
        responses_client=responses_client,
        show_progress=False,
    )

    assert results["stages_executed"] == ["downscale", "crop", "deduplicate", "filter", "label"]
    assert results["reports"]["downscale"]["saved"] == 4
    assert results["reports"]["downscale"]["skipped_ineligible"] == 1
    assert results["reports"]["crop"]["saved"] == 4
    assert results["reports"]["deduplicate"]["duplicates_found"] == 1
    assert results["reports"]["deduplicate"]["processed_images"] == 1
    assert results["reports"]["filter"]["kept_positive"] == 1
    assert results["reports"]["filter"]["discarded_low_prob"] == 1
    assert results["reports"]["filter"]["discarded_unusable"] == 1
    assert results["reports"]["label"]["processed"] == 1
    assert responses_client.count == 1

    # Verify 1080p PNGs are preserved for reuse with other crop sizes
    downscaled_pngs = list((work_dir / "01_downscaled").glob("*.png"))
    assert len(downscaled_pngs) == 4
    with Image.open(downscaled_pngs[0]) as im:
        assert im.format == "PNG"
        assert im.size == (1920, 1080)

    # Verify kept crop is 512x512 PNG and has X-AnyLabeling JSON
    kept_img = work_dir / "03_filtered" / "keep" / "01_scene1.png"
    kept_json = work_dir / "03_filtered" / "keep" / "01_scene1.json"
    assert kept_img.is_file()
    assert kept_json.is_file()
    with Image.open(kept_img) as im:
        assert im.format == "PNG"
        assert im.size == (512, 512)
    doc = json.loads(kept_json.read_text(encoding="utf-8"))
    assert len(doc["shapes"]) == 1
    assert doc["imageWidth"] == 512

    # Verify previews were generated
    assert (work_dir / "previews" / "01_downscale_preview.png").is_file()
    assert (work_dir / "previews" / "02_crop_preview.png").is_file()
    assert (work_dir / "previews" / "03_deduplicate_preview.png").is_file()
    assert (work_dir / "previews" / "04_filter_decision_preview.png").is_file()
    assert (work_dir / "previews" / "05_label_responses_preview.png").is_file()
    assert (work_dir / "pipeline_report.json").is_file()


def test_pipeline_skip_dedup_option(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    work_dir = tmp_path / "work"
    raw_dir.mkdir()
    scene = _make_scene(9, (1920, 1080))
    scene.save(raw_dir / "a.jpg")
    scene.save(raw_dir / "b.jpg")

    cfg = PipelineConfig(
        raw_dir=raw_dir,
        work_dir=work_dir,
        stages=["downscale", "crop", "deduplicate"],
        skip_dedup=True,
    )
    results = run_pipeline(cfg, show_progress=False)
    assert results["stages_executed"] == ["downscale", "crop"]
    assert "deduplicate" not in results["reports"]
    assert len(list((work_dir / "02_crops").glob("*.png"))) == 2


def test_pipeline_skip_labeled_dir_dry_run_guard_and_fresh_crop_routing(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    work_dir = tmp_path / "work"
    labeled_dir = tmp_path / "labeled_crops"
    rules_path = tmp_path / "rules.md"
    raw_dir.mkdir()
    labeled_dir.mkdir()
    rules_path.write_text("# Rules", encoding="utf-8")

    _make_scene(11, (1920, 1080)).save(raw_dir / "01_already.jpg")
    _make_scene(12, (1920, 1080)).save(raw_dir / "02_new.jpg")
    (labeled_dir / "01_already.json").write_text('{"shapes": []}', encoding="utf-8")

    # Guard: filter dry_run + label must fail explicitly instead of labeling unfiltered crops
    with pytest.raises(ValueError, match="filter_action='dry_run'"):
        run_pipeline(
            PipelineConfig(
                raw_dir=raw_dir,
                work_dir=work_dir,
                rules_path=rules_path,
                stages=["filter", "label"],
                filter_action="dry_run",
            ),
            show_progress=False,
        )

    # skip_labeled_dir skips 01_already in both filter and label (only 02_new calls APIs)
    dec_client = MockDecisionsClient({0: (0.95, 0.01)})
    resp_client = MockResponsesClient()
    res = run_pipeline(
        PipelineConfig(
            raw_dir=raw_dir,
            work_dir=work_dir,
            rules_path=rules_path,
            skip_dedup=True,
            skip_labeled_dir=labeled_dir,
            decision_concurrency=1,
            label_concurrency=1,
        ),
        decision_client=dec_client,
        responses_client=resp_client,
        show_progress=False,
    )
    assert not pipeline_has_errors(res)
    assert res["reports"]["filter"]["skipped_labeled"] == 1
    assert res["reports"]["filter"]["api_calls"] == 1
    assert resp_client.count == 1
    assert (work_dir / "03_filtered" / "keep" / "02_new.json").is_file()

    # Running crop+label with new crop_size=512 (without filter) must label fresh 02_crops, not stale 640x640 keep/
    resp_client2 = MockResponsesClient()
    run_pipeline(
        PipelineConfig(
            raw_dir=raw_dir,
            work_dir=work_dir,
            rules_path=rules_path,
            stages=["crop", "label"],
            crop_width=512,
            crop_height=512,
            skip_labeled_dir=labeled_dir,
            label_concurrency=1,
        ),
        responses_client=resp_client2,
        show_progress=False,
    )
    # 01_already skipped by skip_labeled_dir; 02_new in 02_crops is freshly labeled at 512x512
    assert resp_client2.count == 1
    doc = json.loads((work_dir / "02_crops" / "02_new.json").read_text(encoding="utf-8"))
    assert doc["imageWidth"] == 512 and doc["imageHeight"] == 512

    assert pipeline_has_errors({"reports": {"crop": {"errors": 1}}}) is True
    assert pipeline_has_errors({"reports": {"deduplicate": {"errors": [{"file": "x"}]}}}) is True
    assert pipeline_has_errors({"reports": {"crop": {"errors": 0, "verified_bad_size": 1}}}) is True
