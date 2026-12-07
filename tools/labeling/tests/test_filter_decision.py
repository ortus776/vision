"""Tests for Stage 4: OpenAI Decisions API Filter."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from tools.labeling.common import write_jsonl_atomic
from tools.labeling.stages.filter_decision import (
    DecisionRecord,
    FilterDecisionConfig,
    assign_routes,
    build_decision_questions,
    evaluate_against_labeled_dir,
    parse_decision_answers,
    run_filter_decision,
)


class FakeDecisionsAPI:
    def __init__(self, prob_map: dict[str, tuple[float, float]]) -> None:
        self.prob_map = prob_map
        self.calls: list[dict[str, Any]] = []

    async def create(self, *, model: str, input: Any, questions: Any) -> Any:
        self.calls.append({"model": model, "input": input, "questions": questions})
        # Extract image size/name? Use call order mapped via registered order or inspect data URI.
        idx = len(self.calls) - 1
        names = list(self.prob_map.keys())
        key = names[idx % len(names)]
        p_player, p_unusable = self.prob_map[key]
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
                input_tokens_details=SimpleNamespace(cached_tokens=60),
            ),
        )


class FakeOpenAIClient:
    def __init__(self, prob_map: dict[str, tuple[float, float]]) -> None:
        self.decisions = FakeDecisionsAPI(prob_map)


def test_parse_decision_answers_and_refusal() -> None:
    answers = [
        SimpleNamespace(type="predicate", name="has_player", probability=0.82),
        SimpleNamespace(type="refusal", name="is_unusable"),
    ]
    p_player, p_unusable, ref_p, ref_u = parse_decision_answers(answers)
    assert p_player == 0.82
    assert p_unusable is None
    assert ref_p is False
    assert ref_u is True


def test_assign_routes_keeps_ten_percent_hardest_clean_empties() -> None:
    records = [
        # 2 positives
        DecisionRecord("pos_1.png", "pos_1.png", has_player_prob=0.90, is_unusable_prob=0.05),
        DecisionRecord("pos_2.png", "pos_2.png", has_player_prob=0.35, is_unusable_prob=0.10),
        # 1 unusable (even with high has_player, unusable wins!)
        DecisionRecord("menu.png", "menu.png", has_player_prob=0.80, is_unusable_prob=0.75),
        # 10 clean empty frames with varying probabilities below 0.30
        *[
            DecisionRecord(
                f"empty_{i:02d}.png",
                f"empty_{i:02d}.png",
                has_player_prob=0.02 * i,
                is_unusable_prob=0.05,
            )
            for i in range(10)
        ],
    ]

    assign_routes(
        records,
        min_player_prob=0.30,
        max_unusable_prob=0.50,
        keep_empty_ratio=0.10,
        keep_empty_mode="of_empty",
        keep_empty_strategy="hardest",
    )

    by_name = {r.filename: r.route for r in records}
    assert by_name["pos_1.png"] == "positive"
    assert by_name["pos_2.png"] == "positive"
    assert by_name["menu.png"] == "discard_unusable"
    # 10% of 10 clean empty frames = 1 frame, specifically empty_09.png (highest p_player=0.18)
    assert by_name["empty_09.png"] == "hard_negative"
    for i in range(9):
        assert by_name[f"empty_{i:02d}.png"] == "discard_low_prob"


def test_run_filter_decision_moves_files_and_supports_offline_reapply(tmp_path: Path) -> None:
    crops_dir = tmp_path / "crops"
    keep_dir = tmp_path / "filtered" / "keep"
    discard_dir = tmp_path / "filtered" / "discard_low_prob"
    unusable_dir = tmp_path / "filtered" / "discard_unusable"
    preview_path = tmp_path / "filtered" / "preview.png"
    html_report_path = tmp_path / "filtered" / "inspect.html"
    crops_dir.mkdir()

    # Deterministic alphabetical filenames so FakeDecisionsAPI maps 1:1 with concurrency=1
    prob_map = {
        "01_player.png": (0.92, 0.02),
        "02_menu.png": (0.10, 0.95),
        "03_empty_easy.png": (0.01, 0.05),
        "04_empty_hard.png": (0.24, 0.04),
    }
    for name in prob_map:
        Image.new("RGB", (64, 64), color=(50, 100, 150)).save(crops_dir / name, format="PNG")

    fake_client = FakeOpenAIClient(prob_map)
    cfg = FilterDecisionConfig(
        input_dir=crops_dir,
        keep_dir=keep_dir,
        discard_dir=discard_dir,
        unusable_dir=unusable_dir,
        min_player_prob=0.30,
        max_unusable_prob=0.50,
        keep_empty_ratio=0.50,  # Keep 1 of 2 clean empties (04_empty_hard.png)
        action="move",
        concurrency=1,
        preview_path=preview_path,
        html_report_path=html_report_path,
    )
    report = run_filter_decision(cfg, client=fake_client, show_progress=False)

    assert len(fake_client.decisions.calls) == 4
    # Verify both predicates were requested
    q_names = [q["name"] for q in fake_client.decisions.calls[0]["questions"]]
    assert q_names == ["has_player", "is_unusable"]

    assert report.kept_positive == 1
    assert report.kept_hard_negative == 1
    assert report.discarded_low_prob == 1
    assert report.discarded_unusable == 1
    assert report.input_tokens == 400
    assert report.cached_tokens == 240

    # Files moved cleanly
    assert (keep_dir / "01_player.png").is_file()
    assert (keep_dir / "04_empty_hard.png").is_file()
    assert (discard_dir / "03_empty_easy.png").is_file()
    assert (unusable_dir / "02_menu.png").is_file()
    assert list(crops_dir.glob("*.png")) == []
    assert preview_path.is_file()
    assert html_report_path.is_file()
    assert "01_player.png" in html_report_path.read_text(encoding="utf-8")

    # Offline threshold reapply from decisions.jsonl makes 0 API calls
    reapply_client = FakeOpenAIClient({})
    reapply_cfg = FilterDecisionConfig(
        input_dir=keep_dir,
        keep_dir=tmp_path / "reapply_keep",
        discard_dir=tmp_path / "reapply_discard",
        unusable_dir=tmp_path / "reapply_unusable",
        from_decisions=Path(report.decisions_log),
        min_player_prob=0.20,
        keep_empty_ratio=0.0,
        action="dry_run",
    )
    reapply_report = run_filter_decision(reapply_cfg, client=reapply_client, show_progress=False)
    assert len(reapply_client.decisions.calls) == 0
    assert reapply_report.cached_hits == 2
    assert reapply_report.kept_positive == 2


def test_evaluate_against_labeled_dir(tmp_path: Path) -> None:
    labeled_dir = tmp_path / "labeled"
    labeled_dir.mkdir()

    samples = [
        ("p1.png", {"checked": False, "shapes": [{"label": "player"}]}, 0.85, 0.05),
        ("p2.png", {"checked": False, "shapes": [{"label": "player"}]}, 0.25, 0.05),
        ("e1.png", {"checked": False, "shapes": []}, 0.10, 0.05),
        ("u1.png", {"checked": "failed", "shapes": []}, 0.05, 0.90),
    ]
    decision_rows = []
    for name, doc, p_player, p_unusable in samples:
        Image.new("RGB", (64, 64)).save(labeled_dir / name, format="PNG")
        (labeled_dir / f"{Path(name).stem}.json").write_text(json.dumps(doc), encoding="utf-8")
        decision_rows.append(
            {
                "filename": name,
                "has_player_prob": p_player,
                "is_unusable_prob": p_unusable,
            }
        )

    log_path = tmp_path / "decisions.jsonl"
    write_jsonl_atomic(log_path, decision_rows)

    eval_res = evaluate_against_labeled_dir(labeled_dir, log_path, thresholds=[0.2, 0.5])
    assert eval_res["matched_samples"] == 4
    assert eval_res["unusable_confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 3}

    thr_02 = eval_res["threshold_sweep"][0]
    assert thr_02["tp"] == 2 and thr_02["fn"] == 0 and thr_02["recall"] == 1.0
    thr_05 = eval_res["threshold_sweep"][1]
    assert thr_05["tp"] == 1 and thr_05["fn"] == 1 and thr_05["sample_missed_players"] == ["p2.png"]


def test_build_decision_questions_structure() -> None:
    qs = build_decision_questions()
    assert len(qs) == 2
    assert qs[0]["type"] == "predicate" and qs[0]["name"] == "has_player"
    assert qs[1]["type"] == "predicate" and qs[1]["name"] == "is_unusable"
