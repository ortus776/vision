"""Tests for shared local utilities, OpenAI helpers, and CLI -> Config wiring."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openai
from PIL import Image
import pytest

from tools.labeling.common import (
    atomic_write_path,
    binary_prf,
    config_from_args,
    encode_image_data_uri,
    normalize_classes,
    normalize_shape_box,
    read_image_size,
)
from tools.labeling.openai_utils import (
    accumulate_usage,
    call_with_retries,
    is_retryable,
    managed_openai_client,
)
from tools.labeling import pipeline
from tools.labeling.stages import crop, deduplicate, downscale, export_yolo, filter_decision, label_responses


def test_atomic_write_path_cleans_tmp_on_error(tmp_path: Path) -> None:
    dst = tmp_path / "out.txt"
    dst.write_text("original", encoding="utf-8")

    with pytest.raises(RuntimeError, match="boom"):
        with atomic_write_path(dst) as tmp:
            tmp.write_text("partial", encoding="utf-8")
            raise RuntimeError("boom")

    assert dst.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob("*.tmp"))


def test_exif_aware_image_size_and_data_uri(tmp_path: Path) -> None:
    img_path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (120, 80), color=(10, 20, 30))
    exif = img.getexif()
    exif[274] = 6  # 90-degree CW rotation swaps reported width/height
    img.save(img_path, format="JPEG", exif=exif)

    assert read_image_size(img_path) == (80, 120)
    w, h, uri = encode_image_data_uri(img_path)
    assert (w, h) == (80, 120)
    assert uri.startswith("data:image/jpeg;base64,")


def test_normalize_helpers_and_binary_prf() -> None:
    assert normalize_classes(["player, enemy", "player", " knocked "]) == ["player", "enemy", "knocked"]
    with pytest.raises(ValueError):
        normalize_classes([" , "])

    assert normalize_shape_box({"label": " player ", "points": [[50, 80], [10, 20]]}) == (
        "player",
        (10.0, 20.0, 50.0, 80.0),
    )
    assert normalize_shape_box({"label": "player", "points": [[10, 20]]}) is None

    assert binary_prf(0, 0, 0) == (0.0, 0.0, 0.0)
    assert binary_prf(3, 1, 2) == (0.75, 0.6, 0.6667)


def test_config_from_args_ignores_extra_fields_and_applies_overrides() -> None:
    @dataclass
    class DummyCfg:
        a: int
        b: str = "x"

    ns = SimpleNamespace(a=1, b="y", extra_cli_only=True)
    cfg = config_from_args(DummyCfg, ns, b="override")
    assert cfg == DummyCfg(a=1, b="override")


def test_openai_utils_retries_usage_and_managed_client(monkeypatch: Any) -> None:
    assert is_retryable(TimeoutError("slow")) is True
    assert is_retryable(ValueError("bad input")) is False

    resp_429 = SimpleNamespace(status_code=429, headers={"retry-after": "0"})
    resp_400 = SimpleNamespace(status_code=400, headers={})
    err_429 = openai.APIStatusError.__new__(openai.APIStatusError)
    err_429.status_code = 429
    err_429.response = resp_429
    err_400 = openai.APIStatusError.__new__(openai.APIStatusError)
    err_400.status_code = 400
    err_400.response = resp_400
    assert is_retryable(err_429) is True
    assert is_retryable(err_400) is False

    async def _no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    attempts = 0

    async def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TimeoutError("transient")
        return "ok"

    assert asyncio.run(call_with_retries(_flaky, name="frame.png", max_retries=3)) == "ok"
    assert attempts == 3

    async def _permanent() -> str:
        raise ValueError("fatal")

    with pytest.raises(ValueError, match="fatal"):
        asyncio.run(call_with_retries(_permanent, name="frame.png", max_retries=3))

    # accumulate_usage supports both SDK objects and raw Batch API dicts
    stats = SimpleNamespace(input_tokens=0, output_tokens=0, total_tokens=0, cached_tokens=0)
    accumulate_usage(stats, None)
    accumulate_usage(
        stats,
        SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
            input_tokens_details=SimpleNamespace(cached_tokens=40),
        ),
    )
    accumulate_usage(
        stats,
        {
            "input_tokens": 50,
            "output_tokens": 10,
            "total_tokens": 60,
            "input_tokens_details": {"cached_tokens": 15},
        },
    )
    assert (stats.input_tokens, stats.output_tokens, stats.total_tokens, stats.cached_tokens) == (150, 30, 180, 55)

    # managed_openai_client yields injected client without closing it
    closed = False

    class DummyClient:
        async def close(self) -> None:
            nonlocal closed
            closed = True

    async def _use_injected() -> Any:
        injected = DummyClient()
        async with managed_openai_client(injected) as c:
            assert c is injected
        return closed

    assert asyncio.run(_use_injected()) is False


def test_cli_parse_args_maps_cleanly_to_stage_configs(tmp_path: Path) -> None:
    rep = tmp_path / "r.json"
    prev = tmp_path / "p.png"
    html_rep = tmp_path / "g.html"
    rules = tmp_path / "rules.md"

    ds_cfg = config_from_args(downscale.DownscaleConfig, downscale.parse_args(["--report", str(rep), "--preview", str(prev)]))
    assert ds_cfg.report_path == rep and ds_cfg.preview_path == prev

    crop_args = crop.parse_args(["--crop-size", "512", "--report", str(rep), "--preview", str(prev)])
    crop_cfg = config_from_args(
        crop.CropConfig,
        crop_args,
        crop_width=crop_args.crop_width or crop_args.crop_size,
        crop_height=crop_args.crop_height or crop_args.crop_size,
    )
    assert (crop_cfg.crop_width, crop_cfg.crop_height, crop_cfg.report_path) == (512, 512, rep)

    dedup_cfg = config_from_args(deduplicate.DeduplicateConfig, deduplicate.parse_args(["--report", str(rep), "--preview", str(prev)]))
    assert dedup_cfg.report_path == rep and dedup_cfg.preview_path == prev

    filt_cfg = config_from_args(
        filter_decision.FilterDecisionConfig,
        filter_decision.parse_args(["--report", str(rep), "--preview", str(prev), "--html-report", str(html_rep)]),
    )
    assert (filt_cfg.report_path, filt_cfg.preview_path, filt_cfg.html_report_path) == (rep, prev, html_rep)

    lbl_cfg = config_from_args(
        label_responses.LabelResponsesConfig,
        label_responses.parse_args(["--rules", str(rules), "--report", str(rep), "--preview", str(prev)]),
    )
    assert (lbl_cfg.rules_path, lbl_cfg.report_path, lbl_cfg.preview_path, lbl_cfg.import_batch_results) == (
        rules,
        rep,
        prev,
        [],
    )

    exp_args = export_yolo.parse_args(["--allow-unchecked", "--label-map", "person=player", "--report", str(rep)])
    exp_cfg = config_from_args(
        export_yolo.ExportYoloConfig,
        exp_args,
        label_map=export_yolo.parse_label_map(exp_args.label_map),
        require_checked=not exp_args.allow_unchecked,
    )
    assert exp_cfg.require_checked is False and exp_cfg.label_map == {"person": "player"} and exp_cfg.report_path == rep

    pipe_args = pipeline.parse_args(["--rules", str(rules), "--crop-size", "512", "--skip-dedup"])
    pipe_cfg = config_from_args(
        pipeline.PipelineConfig,
        pipe_args,
        crop_width=pipe_args.crop_width or pipe_args.crop_size,
        crop_height=pipe_args.crop_height or pipe_args.crop_size,
    )
    assert (pipe_cfg.rules_path, pipe_cfg.crop_width, pipe_cfg.crop_height, pipe_cfg.skip_dedup) == (
        rules,
        512,
        512,
        True,
    )
