#!/usr/bin/env python3
"""Stage 6: QA-gate, normalize classes, and export X-AnyLabeling JSON -> YOLO dataset with group split."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import re
import shutil
from typing import Any

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    config_from_args,
    list_images,
    normalize_classes,
    normalize_shape_box,
    read_image_size,
    write_json_atomic,
    write_text_atomic,
)

_ROBOFLOW_SUFFIX_RE = re.compile(r"_(?:png|jpg|jpeg|webp|bmp)\.rf\.[0-9a-f]+$", re.IGNORECASE)
_COLLECTOR_RE = re.compile(r"^(session_[^_]+(?:_[0-9a-f]+)?)_frame_\d+$", re.IGNORECASE)
_VIDEO_MP4_RE = re.compile(r"^(.+?_mp4)-\d+$", re.IGNORECASE)
_STEAM_TS_RE = re.compile(r"^(\d+_\d{10})\d{4}(?:_\d+)?$")
_EPOCH_NS_RE = re.compile(r"^([a-zA-Z0-9_-]+?)_(\d{16,19})$")
_SEQ_PREFIX_RE = re.compile(r"^(?:\d+)?([a-zA-Z][a-zA-Z0-9_]*)[-_]\d+-?$")


@dataclass
class ExportYoloConfig:
    input_dirs: list[Path]
    output_dir: Path
    classes: list[str] = field(default_factory=lambda: ["player"])
    label_map: dict[str, str] = field(default_factory=dict)
    require_checked: bool = True
    val_ratio: float = 0.15
    test_ratio: float = 0.0
    min_box_px: float = 2.0
    seed: int = 42
    report_path: Path | None = None


@dataclass
class ExportSample:
    img_path: Path
    stem: str
    group: str
    yolo_lines: list[str]


@dataclass
class ExportYoloReport:
    input_dirs: list[str]
    output_dir: str
    classes: list[str]
    require_checked: bool
    total_images: int = 0
    skipped_missing_json: int = 0
    skipped_failed: int = 0
    skipped_unchecked: int = 0
    skipped_duplicate_stem: int = 0
    skipped_tiny_boxes: int = 0
    invalid_annotations: int = 0
    exported_total: int = 0
    splits: dict[str, dict[str, Any]] = field(default_factory=dict)
    label_counts: dict[str, int] = field(default_factory=dict)
    remapped_labels: dict[str, int] = field(default_factory=dict)
    unknown_labels: dict[str, int] = field(default_factory=dict)
    error_details: list[dict[str, str]] = field(default_factory=list)


def infer_group_key(stem: str) -> str:
    """Infer recording/video/session group key from a frame stem to avoid train/val leakage."""
    base = _ROBOFLOW_SUFFIX_RE.sub("", stem)
    for pattern in (_COLLECTOR_RE, _VIDEO_MP4_RE, _STEAM_TS_RE):
        if m := pattern.match(base):
            return m.group(1).lower()
    if m := _EPOCH_NS_RE.match(base):
        bucket = int(m.group(2)) // (10**9 * 600)
        return f"{m.group(1).lower()}_{bucket}"
    if m := _SEQ_PREFIX_RE.match(base):
        return m.group(1).lower()
    return base.lower()


def parse_label_map(entries: list[str]) -> dict[str, str]:
    """Parse ['src=dst', ...] mappings into a dict."""
    mapping: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Invalid --label-map entry {entry!r}; expected 'source=target'")
        src, dst = (part.strip() for part in entry.split("=", 1))
        if not src or not dst:
            raise ValueError(f"Invalid --label-map entry {entry!r}; empty source or target")
        mapping[src] = dst
    return mapping


def convert_shapes_to_yolo(
    shapes: list[dict[str, Any]],
    width: int,
    height: int,
    *,
    class_to_id: dict[str, int],
    label_map: dict[str, str],
    min_box_px: float = 2.0,
) -> tuple[list[str], Counter[str], Counter[str], Counter[str], int]:
    """Convert X-AnyLabeling rectangle shapes to normalized YOLO lines."""
    lines: list[str] = []
    label_counts: Counter[str] = Counter()
    remapped: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    skipped_tiny = 0

    w_f, h_f = float(width), float(height)
    for sh in shapes:
        parsed = normalize_shape_box(sh)
        if parsed is None:
            continue
        raw_lbl, (rx1, ry1, rx2, ry2) = parsed
        lbl = label_map.get(raw_lbl, raw_lbl)
        if lbl != raw_lbl:
            remapped[f"{raw_lbl}->{lbl}"] += 1
        if lbl not in class_to_id:
            unknown[lbl or "<empty>"] += 1
            continue

        x1, x2 = max(0.0, min(w_f, rx1)), max(0.0, min(w_f, rx2))
        y1, y2 = max(0.0, min(h_f, ry1)), max(0.0, min(h_f, ry2))
        bw, bh = x2 - x1, y2 - y1
        if bw < min_box_px or bh < min_box_px:
            skipped_tiny += 1
            continue

        lines.append(
            f"{class_to_id[lbl]} {(x1 + x2) * 0.5 / w_f:.6f} {(y1 + y2) * 0.5 / h_f:.6f} "
            f"{bw / w_f:.6f} {bh / h_f:.6f}"
        )
        label_counts[lbl] += 1

    return lines, label_counts, remapped, unknown, skipped_tiny


def assign_group_splits(
    samples: list[ExportSample],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> dict[str, list[ExportSample]]:
    """Split samples into train/val(/test) keeping every group strictly in a single split."""
    if not (0.0 <= val_ratio < 1.0) or not (0.0 <= test_ratio < 1.0) or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(f"Invalid split ratios: val={val_ratio}, test={test_ratio}")

    grouped: dict[str, list[ExportSample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.group].append(sample)

    group_keys = sorted(grouped)
    random.Random(seed).shuffle(group_keys)

    target_test = int(round(len(samples) * test_ratio))
    target_val = int(round(len(samples) * val_ratio))
    splits: dict[str, list[ExportSample]] = {"train": [], "val": []}
    if test_ratio > 0.0:
        splits["test"] = []
    if not group_keys:
        return splits

    # Reserve the first shuffled group for train so train is never empty.
    splits["train"].extend(grouped[group_keys[0]])
    for key in group_keys[1:]:
        items = grouped[key]
        if test_ratio > 0.0 and len(splits["test"]) < target_test:
            splits["test"].extend(items)
        elif val_ratio > 0.0 and len(splits["val"]) < target_val:
            splits["val"].extend(items)
        else:
            splits["train"].extend(items)

    # Guarantee at least one val group when val_ratio > 0 and >= 2 groups exist.
    if val_ratio > 0.0 and not splits["val"] and len(group_keys) >= 2:
        moved = grouped[group_keys[-1]]
        moved_stems = {s.stem for s in moved}
        splits["train"] = [s for s in splits["train"] if s.stem not in moved_stems]
        splits["val"].extend(moved)

    return splits


def _write_data_yaml(output_dir: Path, classes: list[str], has_test: bool) -> Path:
    lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        *(["test: images/test"] if has_test else []),
        "names:",
        *(f"  {idx}: {name}" for idx, name in enumerate(classes)),
    ]
    yaml_path = output_dir / "data.yaml"
    write_text_atomic(yaml_path, "\n".join(lines) + "\n")
    return yaml_path


def run_export_yolo(cfg: ExportYoloConfig) -> ExportYoloReport:
    """Validate annotations, perform leakage-free group split, and export YOLO dataset."""
    if not cfg.input_dirs:
        raise ValueError("At least one input directory is required.")
    for d in cfg.input_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Input directory not found: {d}")
    classes = normalize_classes(cfg.classes)
    class_to_id = {name: idx for idx, name in enumerate(classes)}

    report = ExportYoloReport(
        input_dirs=[str(d.resolve()) for d in cfg.input_dirs],
        output_dir=str(cfg.output_dir.resolve()),
        classes=classes,
        require_checked=cfg.require_checked,
    )

    seen_stems: set[str] = set()
    samples: list[ExportSample] = []
    total_labels: Counter[str] = Counter()
    total_remapped: Counter[str] = Counter()
    total_unknown: Counter[str] = Counter()

    for input_dir in cfg.input_dirs:
        for img_path in list_images(input_dir):
            report.total_images += 1
            stem_key = img_path.stem.lower()
            if stem_key in seen_stems:
                report.skipped_duplicate_stem += 1
                continue

            json_path = img_path.with_suffix(".json")
            if not json_path.is_file():
                report.skipped_missing_json += 1
                continue

            try:
                doc = json.loads(json_path.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or not isinstance(doc.get("shapes"), list):
                    raise ValueError("missing shapes list")
                checked = doc.get("checked")
                seen_stems.add(stem_key)
                if checked == "failed":
                    report.skipped_failed += 1
                    continue
                if cfg.require_checked and checked is not True:
                    report.skipped_unchecked += 1
                    continue

                width, height = int(doc.get("imageWidth") or 0), int(doc.get("imageHeight") or 0)
                if width <= 0 or height <= 0:
                    width, height = read_image_size(img_path)

                yolo_lines, l_cnt, r_cnt, u_cnt, tiny = convert_shapes_to_yolo(
                    doc["shapes"],
                    width,
                    height,
                    class_to_id=class_to_id,
                    label_map=cfg.label_map,
                    min_box_px=cfg.min_box_px,
                )
                total_labels.update(l_cnt)
                total_remapped.update(r_cnt)
                total_unknown.update(u_cnt)
                report.skipped_tiny_boxes += tiny
                if u_cnt:
                    report.invalid_annotations += 1
                    report.error_details.append({"file": json_path.name, "error": f"unknown_labels: {dict(u_cnt)}"})
                    continue

                samples.append(ExportSample(img_path, img_path.stem, infer_group_key(img_path.stem), yolo_lines))
            except Exception as exc:
                report.invalid_annotations += 1
                report.error_details.append({"file": json_path.name, "error": str(exc)})

    splits = assign_group_splits(samples, val_ratio=cfg.val_ratio, test_ratio=cfg.test_ratio, seed=cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, items in splits.items():
        img_out = cfg.output_dir / "images" / split_name
        lbl_out = cfg.output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        positives = boxes = 0
        groups: set[str] = set()
        for sample in items:
            shutil.copy2(sample.img_path, img_out / sample.img_path.name)
            write_text_atomic(lbl_out / f"{sample.stem}.txt", ("\n".join(sample.yolo_lines) + "\n") if sample.yolo_lines else "")
            if sample.yolo_lines:
                positives += 1
                boxes += len(sample.yolo_lines)
            groups.add(sample.group)

        empty = len(items) - positives
        report.splits[split_name] = {
            "images": len(items),
            "positives": positives,
            "empty": empty,
            "empty_ratio": round(empty / len(items), 4) if items else 0.0,
            "boxes": boxes,
            "groups": len(groups),
        }

    report.exported_total = len(samples)
    report.label_counts = dict(total_labels)
    report.remapped_labels = dict(total_remapped)
    report.unknown_labels = dict(total_unknown)

    _write_data_yaml(cfg.output_dir, classes, has_test="test" in splits)
    write_json_atomic(cfg.report_path or (cfg.output_dir / "export_report.json"), asdict(report))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 6: QA-gate, normalize labels, and export X-AnyLabeling JSON -> YOLO with group split."
    )
    p.add_argument("--input-dirs", nargs="+", type=Path, default=[DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "keep"])
    p.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT / "pipeline" / "04_yolo_dataset")
    p.add_argument("--classes", nargs="+", default=["player"])
    p.add_argument("--label-map", nargs="*", default=[])
    p.add_argument("--allow-unchecked", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.0)
    p.add_argument("--min-box-px", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report", dest="report_path", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = config_from_args(
        ExportYoloConfig,
        args,
        label_map=parse_label_map(args.label_map),
        require_checked=not args.allow_unchecked,
    )
    report = run_export_yolo(cfg)
    split_summary = ", ".join(
        f"{name}={info['images']} (empty={info['empty_ratio']*100:.1f}%, groups={info['groups']})"
        for name, info in report.splits.items()
    )
    print(
        f"\n[Stage 6: Export YOLO] exported={report.exported_total} | {split_summary} | "
        f"skipped_failed={report.skipped_failed} | skipped_unchecked={report.skipped_unchecked} | "
        f"invalid={report.invalid_annotations}"
    )
    return 0 if report.invalid_annotations == 0 and report.exported_total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
