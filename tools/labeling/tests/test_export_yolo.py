"""Tests for Stage 6: QA-gate, label normalization, and leakage-free YOLO export."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tools.labeling.stages.export_yolo import (
    ExportYoloConfig,
    infer_group_key,
    parse_label_map,
    run_export_yolo,
)


def _write_sample(
    directory: Path,
    stem: str,
    *,
    shapes: list[dict[str, object]],
    checked: object = True,
    size: tuple[int, int] = (640, 640),
) -> None:
    Image.new("RGB", size, color=(30, 40, 50)).save(directory / f"{stem}.png", format="PNG")
    doc = {
        "version": "2.5.4",
        "shapes": shapes,
        "imagePath": f"{stem}.png",
        "imageWidth": size[0],
        "imageHeight": size[1],
        "checked": checked,
    }
    (directory / f"{stem}.json").write_text(json.dumps(doc), encoding="utf-8")


def test_infer_group_key_groups_related_frames() -> None:
    assert infer_group_key("session_1790953084040_abcdef12_frame_00000001") == "session_1790953084040_abcdef12"
    assert infer_group_key("session_1790953084040_abcdef12_frame_00000099") == "session_1790953084040_abcdef12"
    assert infer_group_key("2022-03-29-12-05-27_mp4-112_jpg.rf.aaa111") == "2022-03-29-12-05-27_mp4"
    assert infer_group_key("2022-03-29-12-05-27_mp4-266_jpg.rf.bbb222") == "2022-03-29-12-05-27_mp4"
    assert infer_group_key("578080_20220802193320_1_png.rf.111") == "578080_2022080219"
    assert infer_group_key("578080_20220802193322_1_png.rf.222") == "578080_2022080219"
    assert infer_group_key("005data-406-_png.rf.0db235be") == "data"
    assert infer_group_key("006data-405-_png.rf.7bf98fda") == "data"
    assert infer_group_key("pubg_1678315005342056100_png.rf.abc") == infer_group_key("pubg_1678315010000000000_png.rf.def")


def test_export_yolo_checked_gate_remapping_and_unknown_label_rejection(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "yolo"
    src.mkdir()

    # Valid checked frame with 'person' alias + empty valid checked frame
    _write_sample(
        src,
        "clipA_mp4-1",
        shapes=[{"label": "person", "points": [[160.0, 320.0], [480.0, 640.0]]}],
        checked=True,
    )
    _write_sample(src, "clipB_mp4-1", shapes=[], checked=True)
    # Must be skipped by default require_checked=True
    _write_sample(src, "clipC_mp4-1", shapes=[{"label": "player", "points": [[10, 10], [50, 50]]}], checked=False)
    # Must always be skipped (failed)
    _write_sample(src, "clipD_mp4-1", shapes=[], checked="failed")
    # Unknown label must be rejected as invalid_annotation
    _write_sample(src, "clipE_mp4-1", shapes=[{"label": "car", "points": [[10, 10], [50, 50]]}], checked=True)

    cfg = ExportYoloConfig(
        input_dirs=[src],
        output_dir=out,
        classes=["player"],
        label_map=parse_label_map(["person=player"]),
        require_checked=True,
        val_ratio=0.5,
    )
    report = run_export_yolo(cfg)

    assert report.exported_total == 2
    assert report.skipped_unchecked == 1
    assert report.skipped_failed == 1
    assert report.invalid_annotations == 1
    assert report.remapped_labels == {"person->player": 1}
    assert report.unknown_labels == {"car": 1}
    assert report.label_counts == {"player": 1}

    # Verify normalized YOLO coordinates for clipA_mp4-1: [160..480, 320..640] on 640x640 -> 0.5 0.75 0.5 0.5
    lbl_files = list((out / "labels").rglob("clipA_mp4-1.txt"))
    assert len(lbl_files) == 1
    assert lbl_files[0].read_text(encoding="utf-8").strip() == "0 0.500000 0.750000 0.500000 0.500000"

    empty_files = list((out / "labels").rglob("clipB_mp4-1.txt"))
    assert len(empty_files) == 1
    assert empty_files[0].read_text(encoding="utf-8") == ""

    yaml_text = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text and "0: player" in yaml_text


def test_export_yolo_group_split_has_zero_leakage_and_dedupes_dirs(tmp_path: Path) -> None:
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    out = tmp_path / "yolo"
    dir1.mkdir()
    dir2.mkdir()

    # 4 video groups x 3 frames each -> no group may straddle train and val
    for g in range(4):
        for f in range(3):
            _write_sample(
                dir1,
                f"video{g}_mp4-{f}",
                shapes=[{"label": "player", "points": [[100, 100], [200, 200]]}],
                checked=False,
            )
    # Duplicate stem in dir2 must be skipped
    _write_sample(dir2, "video0_mp4-0", shapes=[], checked=False)

    cfg = ExportYoloConfig(
        input_dirs=[dir1, dir2],
        output_dir=out,
        require_checked=False,
        val_ratio=0.25,
        seed=7,
    )
    report = run_export_yolo(cfg)
    assert report.skipped_duplicate_stem == 1
    assert report.exported_total == 12
    assert report.splits["train"]["images"] > 0 and report.splits["val"]["images"] > 0

    train_groups = {infer_group_key(p.stem) for p in (out / "images" / "train").glob("*.png")}
    val_groups = {infer_group_key(p.stem) for p in (out / "images" / "val").glob("*.png")}
    assert train_groups.isdisjoint(val_groups)
