"""Tests for Stage 5: OpenAI Responses API Auto-Labeling."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from tools.labeling.stages.label_responses import (
    LabelResponsesConfig,
    build_instructions,
    build_schema,
    evaluate_against_labeled_dir,
    run_label_responses,
    to_x_anylabeling_json,
)


class FakeResponsesAPI:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads
        self.calls: list[dict[str, Any]] = []

    async def parse(self, *, model: str, instructions: str, input: Any, reasoning: Any, text_format: Any) -> Any:
        idx = len(self.calls)
        self.calls.append({"model": model, "instructions": instructions, "input": input, "reasoning": reasoning})
        data = self.payloads[idx % len(self.payloads)]
        parsed = text_format.model_validate(data)
        return SimpleNamespace(
            output_parsed=parsed,
            output_text=None,
            status="completed",
            usage=SimpleNamespace(
                input_tokens=500,
                output_tokens=80,
                total_tokens=580,
                input_tokens_details=SimpleNamespace(cached_tokens=300),
            ),
        )


class FakeOpenAIClient:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.responses = FakeResponsesAPI(payloads)


def test_to_x_anylabeling_json_scaling_clamping_and_discard() -> None:
    schema = build_schema(["player"])

    valid_ann = schema.model_validate(
        {
            "discard_frame": False,
            "discard_reason": "",
            "boxes": [
                {"label": "player", "x_min": 250, "y_min": 500, "x_max": 750, "y_max": 1000},
                # Tiny 1px box should be dropped (< 2px)
                {"label": "player", "x_min": 100, "y_min": 100, "x_max": 101, "y_max": 101},
            ],
        }
    )
    doc, count = to_x_anylabeling_json(valid_ann, "crop.png", 640, 640)
    assert count == 1
    assert doc["checked"] is False
    assert doc["imageWidth"] == 640
    assert doc["imageHeight"] == 640
    assert doc["shapes"][0]["points"] == [[160.0, 320.0], [480.0, 640.0]]

    discard_ann = schema.model_validate(
        {
            "discard_frame": True,
            "discard_reason": "motion blur",
            "boxes": [{"label": "player", "x_min": 0, "y_min": 0, "x_max": 500, "y_max": 500}],
        }
    )
    doc_d, count_d = to_x_anylabeling_json(discard_ann, "blur.png", 640, 640)
    assert count_d == 0
    assert doc_d["checked"] == "failed"
    assert doc_d["description"] == "motion blur"
    assert doc_d["shapes"] == []


def test_run_label_responses_writes_json_skips_existing_and_renders_preview(tmp_path: Path) -> None:
    images_dir = tmp_path / "keep"
    images_dir.mkdir()
    rules_path = tmp_path / "rules.md"
    rules_path.write_text("# Test PUBG Rules\nLabel living players.", encoding="utf-8")
    preview_path = tmp_path / "bbox_preview.png"

    Image.new("RGB", (640, 640), color=(30, 40, 50)).save(images_dir / "01_new.png", format="PNG")
    Image.new("RGB", (640, 640), color=(60, 70, 80)).save(images_dir / "02_already.png", format="PNG")
    (images_dir / "02_already.json").write_text('{"shapes": []}', encoding="utf-8")
    Image.new("RGB", (640, 640), color=(90, 90, 90)).save(images_dir / "03_blur.png", format="PNG")

    fake_client = FakeOpenAIClient(
        [
            {
                "discard_frame": False,
                "discard_reason": "",
                "boxes": [{"label": "player", "x_min": 200, "y_min": 200, "x_max": 400, "y_max": 500}],
            },
            {
                "discard_frame": True,
                "discard_reason": "heavy motion blur",
                "boxes": [],
            },
        ]
    )

    cfg = LabelResponsesConfig(
        images_dir=images_dir,
        rules_path=rules_path,
        concurrency=1,
        preview_path=preview_path,
    )
    stats = run_label_responses(cfg, client=fake_client, show_progress=False)

    assert stats.total == 3
    assert stats.skipped == 1
    assert stats.processed == 1
    assert stats.failed == 1
    assert stats.errors == 0
    assert stats.boxes == 1
    assert stats.cached_tokens == 600
    assert len(fake_client.responses.calls) == 2

    doc_1 = json.loads((images_dir / "01_new.json").read_text(encoding="utf-8"))
    assert len(doc_1["shapes"]) == 1
    assert doc_1["imagePath"] == "01_new.png"

    doc_3 = json.loads((images_dir / "03_blur.json").read_text(encoding="utf-8"))
    assert doc_3["checked"] == "failed"
    assert preview_path.is_file()


def test_run_label_responses_dry_run_batch(tmp_path: Path) -> None:
    images_dir = tmp_path / "keep"
    images_dir.mkdir()
    rules_path = tmp_path / "rules.md"
    rules_path.write_text("# Rules", encoding="utf-8")
    batch_out = tmp_path / "batch.jsonl"

    Image.new("RGB", (640, 640), color=(10, 20, 30)).save(images_dir / "sample.png", format="PNG")

    cfg = LabelResponsesConfig(
        images_dir=images_dir,
        rules_path=rules_path,
        dry_run_batch=True,
        batch_output=batch_out,
    )
    stats = run_label_responses(cfg, show_progress=False)
    assert stats.processed == 1
    lines = batch_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    req = json.loads(lines[0])
    assert req["url"] == "/v1/responses"
    assert req["custom_id"] == "sample.png"


def test_strip_hotkeys_section_and_postprocess_boxes() -> None:
    rules = (
        "# Rules\n\n## 1. Classes\nLabel player.\n\n---\n\n"
        "## 5. Основные горячие клавиши (X-AnyLabeling)\n| D / A | next |\n"
    )
    inst = build_instructions(rules, ["player"])
    assert "Label player." in inst
    assert "горячие клавиши" not in inst
    assert "D / A" not in inst

    schema = build_schema(["player"])
    ann = schema.model_validate(
        {
            "discard_frame": False,
            "discard_reason": "",
            "boxes": [
                # Reversed coordinates must normalize instead of dropping
                {"label": "player", "x_min": 500, "y_min": 600, "x_max": 200, "y_max": 100},
                # Near-identical duplicate (IoU > 0.85) must be suppressed
                {"label": "player", "x_min": 202, "y_min": 102, "x_max": 498, "y_max": 598},
                # Distinct second player kept
                {"label": "player", "x_min": 700, "y_min": 200, "x_max": 850, "y_max": 500},
            ],
        }
    )
    doc, count = to_x_anylabeling_json(
        ann,
        "f.png",
        1000,
        1000,
        provenance={"auto_labeled": True, "model": "gpt-6.1-terra"},
    )
    assert count == 2
    assert doc["shapes"][0]["points"] == [[200.0, 100.0], [500.0, 600.0]]
    assert doc["flags"] == {"auto_labeled": True, "model": "gpt-6.1-terra"}


def test_empty_pending_skips_api_key_and_detail_propagates(tmp_path: Path, monkeypatch: Any) -> None:
    images_dir = tmp_path / "keep"
    images_dir.mkdir()
    rules_path = tmp_path / "rules.md"
    rules_path.write_text("# Rules", encoding="utf-8")
    Image.new("RGB", (64, 64)).save(images_dir / "done.png", format="PNG")
    (images_dir / "done.json").write_text('{"shapes": []}', encoding="utf-8")

    # No OPENAI_API_KEY and no client: must succeed without raising when pending == []
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    stats = run_label_responses(LabelResponsesConfig(images_dir=images_dir, rules_path=rules_path), show_progress=False)
    assert stats.skipped == 1 and stats.processed == 0

    # Verify detail="original" flows into Responses API and provenance flags
    Image.new("RGB", (64, 64)).save(images_dir / "new.png", format="PNG")
    fake_client = FakeOpenAIClient([{"discard_frame": False, "discard_reason": "", "boxes": []}])
    run_label_responses(
        LabelResponsesConfig(images_dir=images_dir, rules_path=rules_path, detail="original", concurrency=1),
        client=fake_client,
        show_progress=False,
    )
    img_part = fake_client.responses.calls[0]["input"][0]["content"][1]
    assert img_part["detail"] == "original"
    saved = json.loads((images_dir / "new.json").read_text(encoding="utf-8"))
    assert saved["flags"]["detail"] == "original" and saved["flags"]["auto_labeled"] is True


def test_evaluate_against_labeled_dir_metrics(tmp_path: Path) -> None:
    pred_dir = tmp_path / "pred"
    gt_dir = tmp_path / "gt"
    pred_dir.mkdir()
    gt_dir.mkdir()

    def write_ann(d: Path, stem: str, shapes: list[dict[str, Any]], checked: Any = False) -> None:
        (d / f"{stem}.json").write_text(
            json.dumps({"imagePath": f"{stem}.png", "checked": checked, "shapes": shapes}),
            encoding="utf-8",
        )

    # Exact match + shifted box (IoU between 0.5 and 0.75) + 1 FP
    write_ann(
        gt_dir,
        "f1",
        [
            {"label": "player", "points": [[0, 0], [100, 100]]},
            {"label": "player", "points": [[200, 200], [300, 300]]},
        ],
    )
    write_ann(
        pred_dir,
        "f1",
        [
            {"label": "player", "points": [[0, 0], [100, 100]]},  # IoU = 1.0
            {"label": "player", "points": [[220, 200], [320, 300]]},  # IoU = 8000 / 12000 = 0.667
            {"label": "player", "points": [[400, 400], [450, 450]]},  # FP
        ],
    )
    # Discard match
    write_ann(gt_dir, "f2", [], checked="failed")
    write_ann(pred_dir, "f2", [], checked="failed")

    res = evaluate_against_labeled_dir(pred_dir, gt_dir)
    assert res["matched_files"] == 2
    assert res["discard_confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}
    m50, m75 = res["bbox_metrics"]
    assert m50["tp"] == 2 and m50["fp"] == 1 and m50["fn"] == 0
    assert m75["tp"] == 1 and m75["fp"] == 2 and m75["fn"] == 1
