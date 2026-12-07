#!/usr/bin/env python3
"""Stage 5: Auto-label crops via OpenAI Responses API -> X-AnyLabeling JSON."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Literal

import openai
from openai import AsyncOpenAI
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, create_model
from tqdm import tqdm

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RULES_PATH,
    encode_image_data_uri,
    list_images,
    load_env,
    open_rgb_image,
    write_json_atomic,
)

ReasoningEffort = Literal["low", "medium", "high"]
ImageDetail = Literal["low", "high", "auto", "original"]


@dataclass
class LabelResponsesConfig:
    images_dir: Path
    rules_path: Path = DEFAULT_RULES_PATH
    output_dir: Path | None = None
    model: str = "gpt-6.1-terra"
    reasoning: ReasoningEffort = "medium"
    detail: ImageDetail = "high"
    classes: list[str] = field(default_factory=lambda: ["player"])
    min_box_px: float = 2.0
    dedup_iou: float = 0.85
    concurrency: int = 5
    limit: int = 0
    overwrite: bool = False
    dry_run_batch: bool = False
    batch_output: Path | None = None
    timeout: float = 180.0
    max_retries: int = 4
    report_path: Path | None = None
    preview_path: Path | None = None
    preview_count: int = 6
    seed: int = 42


@dataclass
class LabelStats:
    images_dir: str = ""
    output_dir: str = ""
    model: str = ""
    reasoning: str = ""
    total: int = 0
    skipped: int = 0
    processed: int = 0
    failed: int = 0
    errors: int = 0
    boxes: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    error_details: list[dict[str, str]] = field(default_factory=list)


def normalize_classes(raw_classes: list[str]) -> list[str]:
    """Flatten comma/space-separated class names while preserving order."""
    classes = list(
        dict.fromkeys(c.strip() for item in raw_classes for c in item.split(",") if c.strip())
    )
    if not classes:
        raise ValueError("At least one class label must be specified.")
    return classes


def build_schema(classes: list[str]) -> type[BaseModel]:
    """Build strict Pydantic schema for OpenAI Structured Outputs."""
    label_type: Any = Literal.__getitem__(tuple(classes))
    cfg = ConfigDict(extra="forbid")

    box_model = create_model(
        "BoundingBox",
        __config__=cfg,
        label=(label_type, Field(description=f"Класс объекта: {', '.join(classes)}")),
        x_min=(int, Field(description="Левая граница (0..1000)")),
        y_min=(int, Field(description="Верхняя граница (0..1000)")),
        x_max=(int, Field(description="Правая граница (0..1000)")),
        y_max=(int, Field(description="Нижняя граница (0..1000)")),
    )
    return create_model(
        "FrameAnnotation",
        __config__=cfg,
        discard_frame=(bool, Field(description="true, если кадр подлежит удалению по правилам")),
        discard_reason=(
            str,
            Field(description="Краткая причина удаления; '' если discard_frame == false"),
        ),
        boxes=(
            list[box_model],  # type: ignore[valid-type]
            Field(description="Список боксов (0..1000); [] если discard_frame == true"),
        ),
    )


_NON_LABELING_SECTION_RE = re.compile(
    r"(?ms)^##\s+[^\n]*(?:горячие\s+клавиши|hotkeys|x-anylabeling)[^\n]*\n.*?(?=^##\s+|\Z)"
)


def strip_non_labeling_sections(rules_text: str) -> str:
    """Drop UI-only markdown sections (e.g., X-AnyLabeling hotkeys) before sending rules to the API."""
    cleaned = _NON_LABELING_SECTION_RE.sub("", rules_text).strip()
    return re.sub(r"(?:\n\s*---\s*)+\Z", "", cleaned).strip()


def build_instructions(rules_text: str, classes: list[str]) -> str:
    """Static system prompt with rules prefix for OpenAI Prompt Caching."""
    labels = ", ".join(f'"{c}"' for c in classes)
    rules_body = strip_non_labeling_sections(rules_text)
    return (
        f"{rules_body}\n\n---\n"
        f"Размечай кадры строго по правилам выше. Допустимые классы (`label`): {labels}.\n"
        "Координаты `x_min`, `y_min`, `x_max`, `y_max` — целые числа в нормализованной шкале 0..1000 "
        "(левый верхний угол = 0, правый нижний = 1000).\n"
        "Если кадр подлежит удалению (меню, сильный motion blur, нечитаемое пятно 4–5 px, "
        "неоднозначный труп/объект и т.п.), верни `discard_frame: true`, краткую `discard_reason` и `boxes: []`.\n"
        'Если кадр валидный — `discard_frame: false`, `discard_reason: ""` и найденные боксы в `boxes`.'
    )


def build_user_input(
    width: int,
    height: int,
    data_uri: str,
    *,
    detail: ImageDetail = "high",
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        f"Размер изображения: {width}x{height} px (width={width}, height={height}). "
                        "Верни разметку в нормализованных координатах 0..1000."
                    ),
                },
                {"type": "input_image", "image_url": data_uri, "detail": detail},
            ],
        }
    ]


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def to_x_anylabeling_json(
    ann: BaseModel,
    image_name: str,
    width: int,
    height: int,
    *,
    min_box_px: float = 2.0,
    dedup_iou: float = 0.85,
    provenance: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Convert normalized (0..1000) model response into X-AnyLabeling JSON."""
    discard = bool(ann.discard_frame)  # type: ignore[attr-defined]
    reason = str(ann.discard_reason or "").strip()  # type: ignore[attr-defined]
    shapes: list[dict[str, Any]] = []
    kept_boxes: list[tuple[str, tuple[float, float, float, float]]] = []

    if not discard:
        for b in ann.boxes:  # type: ignore[attr-defined]
            rx1 = max(0.0, min(float(width), round(b.x_min / 1000.0 * width, 2)))
            ry1 = max(0.0, min(float(height), round(b.y_min / 1000.0 * height, 2)))
            rx2 = max(0.0, min(float(width), round(b.x_max / 1000.0 * width, 2)))
            ry2 = max(0.0, min(float(height), round(b.y_max / 1000.0 * height, 2)))
            x1, x2 = (rx1, rx2) if rx1 <= rx2 else (rx2, rx1)
            y1, y2 = (ry1, ry2) if ry1 <= ry2 else (ry2, ry1)
            if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
                continue
            label = str(b.label)
            cand = (x1, y1, x2, y2)
            if dedup_iou > 0.0 and any(
                lbl == label and _box_iou(cand, prev) >= dedup_iou for lbl, prev in kept_boxes
            ):
                continue
            kept_boxes.append((label, cand))
            shapes.append(
                {
                    "label": label,
                    "score": None,
                    "points": [[x1, y1], [x2, y2]],
                    "group_id": None,
                    "description": "",
                    "difficult": False,
                    "shape_type": "rectangle",
                    "flags": {},
                    "attributes": {},
                }
            )

    doc = {
        "version": "2.5.4",
        "flags": dict(provenance) if provenance else {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
        "checked": "failed" if discard else False,
        "description": (reason or "Discarded per rules") if discard else "",
    }
    return doc, len(shapes)


def is_retryable(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
            TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


async def request_with_retries(
    client: Any,
    *,
    model: str,
    instructions: str,
    user_input: list[dict[str, Any]],
    reasoning: str,
    schema: type[BaseModel],
    name: str,
    max_retries: int = 4,
) -> tuple[BaseModel, Any]:
    for attempt in range(max_retries + 1):
        try:
            resp = await client.responses.parse(
                model=model,
                instructions=instructions,
                input=user_input,
                reasoning={"effort": reasoning},
                text_format=schema,
            )
            parsed = resp.output_parsed
            if parsed is None:
                if resp.output_text:
                    parsed = schema.model_validate_json(resp.output_text)
                else:
                    raise RuntimeError(f"Empty model response (status={resp.status})")
            return parsed, resp.usage
        except Exception as exc:
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            try:
                retry_after = float(headers.get("retry-after", 0) or 0)
            except ValueError:
                retry_after = 0.0
            delay = max(min(2.0 * (2**attempt), 60.0) + random.uniform(0.0, 1.0), retry_after)
            tqdm.write(
                f"[WARN] {name}: {type(exc).__name__} — retry {attempt + 1}/{max_retries} in {delay:.1f}s"
            )
            await asyncio.sleep(delay)
    raise RuntimeError("Unreachable")


def render_bbox_preview(
    pairs: list[tuple[Path, Path]],
    preview_path: Path,
    *,
    count: int = 6,
    seed: int = 42,
) -> None:
    """Render annotated bounding boxes onto a PNG contact sheet for visual QA."""
    if not pairs:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    chosen = rng.sample(pairs, min(count, len(pairs)))
    cols = min(3, len(chosen))
    rows = (len(chosen) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 5.5 * rows))
    if rows == 1 and cols == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes.flat)

    for ax, (img_path, json_path) in zip(axes_list, chosen):
        img = open_rgb_image(img_path)
        doc = json.loads(json_path.read_text(encoding="utf-8"))
        ax.imshow(img)
        shapes = doc.get("shapes", [])
        for shape in shapes:
            pts = shape.get("points", [])
            if len(pts) != 2:
                continue
            (px1, py1), (px2, py2) = pts
            x1, x2 = min(px1, px2), max(px1, px2)
            y1, y2 = min(py1, py2), max(py1, py2)
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1,
                max(0, y1 - 4),
                str(shape.get("label", "")),
                color="lime",
                fontsize=8,
                backgroundcolor="black",
            )
        status = "FAILED" if doc.get("checked") == "failed" else f"boxes={len(shapes)}"
        ax.set_title(f"{img_path.name}\n{status}", fontsize=9)
        ax.axis("off")

    for ax in axes_list[len(chosen) :]:
        ax.axis("off")

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(preview_path, dpi=120)
    plt.close(fig)


def write_batch_jsonl(
    images: list[Path],
    cfg: LabelResponsesConfig,
    instructions: str,
    schema: type[BaseModel],
    stats: LabelStats,
    *,
    show_progress: bool = True,
) -> Path:
    """Export Responses API batch requests JSONL for OpenAI Batch API."""
    from openai.lib._pydantic import to_strict_json_schema

    strict_schema = to_strict_json_schema(schema)
    out_path = cfg.batch_output or (cfg.images_dir / "batch_requests.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        out_path.open("w", encoding="utf-8") as fh,
        tqdm(total=len(images), desc="Stage 5: Batch JSONL", unit="img", disable=not show_progress) as pbar,
    ):
        for path in images:
            try:
                width, height, data_uri = encode_image_data_uri(path)
                req = {
                    "custom_id": path.name,
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": cfg.model,
                        "instructions": instructions,
                        "input": build_user_input(width, height, data_uri, detail=cfg.detail),
                        "reasoning": {"effort": cfg.reasoning},
                        "text": {
                            "format": {
                                "type": "json_schema",
                                "name": "FrameAnnotation",
                                "strict": True,
                                "schema": strict_schema,
                            }
                        },
                    },
                }
                fh.write(json.dumps(req, ensure_ascii=False) + "\n")
                stats.processed += 1
            except Exception as exc:
                stats.errors += 1
                stats.error_details.append({"file": path.name, "error": str(exc)})
                tqdm.write(f"[ERROR] {path.name}: {exc}")
            pbar.update(1)

    return out_path


async def _process_image(
    path: Path,
    out_dir: Path,
    client: Any,
    cfg: LabelResponsesConfig,
    instructions: str,
    schema: type[BaseModel],
    stats: LabelStats,
    pbar: tqdm,
    labeled_pairs: list[tuple[Path, Path]],
) -> None:
    try:
        width, height, data_uri = await asyncio.to_thread(encode_image_data_uri, path)
        ann, usage = await request_with_retries(
            client,
            model=cfg.model,
            instructions=instructions,
            user_input=build_user_input(width, height, data_uri, detail=cfg.detail),
            reasoning=cfg.reasoning,
            schema=schema,
            name=path.name,
            max_retries=cfg.max_retries,
        )

        if usage:
            stats.input_tokens += getattr(usage, "input_tokens", 0) or 0
            stats.output_tokens += getattr(usage, "output_tokens", 0) or 0
            stats.total_tokens += getattr(usage, "total_tokens", 0) or 0
            details = getattr(usage, "input_tokens_details", None)
            stats.cached_tokens += getattr(details, "cached_tokens", 0) or 0

        provenance = {
            "auto_labeled": True,
            "model": cfg.model,
            "reasoning": cfg.reasoning,
            "detail": cfg.detail,
        }
        doc, box_count = to_x_anylabeling_json(
            ann,
            path.name,
            width,
            height,
            min_box_px=cfg.min_box_px,
            dedup_iou=cfg.dedup_iou,
            provenance=provenance,
        )
        out_path = out_dir / f"{path.stem}.json"
        await asyncio.to_thread(write_json_atomic, out_path, doc)
        labeled_pairs.append((path, out_path))

        stats.boxes += box_count
        if doc["checked"] == "failed":
            stats.failed += 1
        else:
            stats.processed += 1
    except Exception as exc:
        stats.errors += 1
        stats.error_details.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
        tqdm.write(f"[ERROR] {path.name}: {type(exc).__name__}: {exc}")

    pbar.update(1)
    pbar.set_postfix(ok=stats.processed, skip=stats.skipped, failed=stats.failed, err=stats.errors)


async def run_label_responses_async(
    cfg: LabelResponsesConfig,
    *,
    client: Any | None = None,
    api_key: str | None = None,
    show_progress: bool = True,
) -> LabelStats:
    """Execute Stage 5 asynchronously with an optional injected OpenAI client."""
    if not cfg.images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {cfg.images_dir}")
    if not cfg.rules_path.is_file():
        raise FileNotFoundError(f"Rules file not found: {cfg.rules_path}")

    out_dir = cfg.output_dir or cfg.images_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = normalize_classes(cfg.classes)
    schema = build_schema(classes)
    instructions = build_instructions(cfg.rules_path.read_text(encoding="utf-8"), classes)

    all_images = list_images(cfg.images_dir)
    pending = [p for p in all_images if cfg.overwrite or not (out_dir / f"{p.stem}.json").exists()]
    stats = LabelStats(
        images_dir=str(cfg.images_dir.resolve()),
        output_dir=str(out_dir.resolve()),
        model=cfg.model,
        reasoning=cfg.reasoning,
        total=len(all_images),
        skipped=len(all_images) - len(pending),
    )
    if cfg.limit > 0:
        pending = pending[: cfg.limit]

    if cfg.dry_run_batch:
        write_batch_jsonl(pending, cfg, instructions, schema, stats, show_progress=show_progress)
        report_path = cfg.report_path or (out_dir / "label_responses_report.json")
        write_json_atomic(report_path, asdict(stats))
        return stats

    labeled_pairs: list[tuple[Path, Path]] = []
    if pending:
        owns_client = client is None
        if owns_client:
            load_env()
            resolved_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
            if not resolved_key:
                raise RuntimeError("OPENAI_API_KEY is not set (environment variable or .env).")
            client = AsyncOpenAI(api_key=resolved_key, timeout=cfg.timeout, max_retries=0)

        try:
            with tqdm(
                total=len(pending),
                desc="Stage 5: Auto-labeling (Responses API)",
                unit="img",
                disable=not show_progress,
            ) as pbar:
                pbar.set_postfix(ok=0, skip=stats.skipped, failed=0, err=0)
                rest = pending
                # Warm up Prompt Cache with the first frame before parallelizing
                if cfg.concurrency > 1 and len(pending) > 1:
                    await _process_image(
                        pending[0], out_dir, client, cfg, instructions, schema, stats, pbar, labeled_pairs
                    )
                    rest = pending[1:]

                sem = asyncio.Semaphore(max(1, cfg.concurrency))

                async def worker(p: Path) -> None:
                    async with sem:
                        await _process_image(
                            p, out_dir, client, cfg, instructions, schema, stats, pbar, labeled_pairs
                        )

                await asyncio.gather(*(worker(p) for p in rest))
        finally:
            if owns_client and hasattr(client, "close"):
                await client.close()

    report_path = cfg.report_path or (out_dir / "label_responses_report.json")
    write_json_atomic(report_path, asdict(stats))

    if cfg.preview_path and labeled_pairs:
        render_bbox_preview(labeled_pairs, cfg.preview_path, count=cfg.preview_count, seed=cfg.seed)

    return stats


def run_label_responses(
    cfg: LabelResponsesConfig,
    *,
    client: Any | None = None,
    api_key: str | None = None,
    show_progress: bool = True,
) -> LabelStats:
    """Synchronous wrapper for Stage 5."""
    return asyncio.run(
        run_label_responses_async(cfg, client=client, api_key=api_key, show_progress=show_progress)
    )


def _load_annotation_boxes(
    path: Path,
    *,
    label_aliases: dict[str, str] | None = None,
) -> tuple[bool, list[tuple[str, tuple[float, float, float, float]]]] | None:
    """Parse X-AnyLabeling JSON -> (is_failed, [(label, (x1, y1, x2, y2))]), or None if not an annotation."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("shapes"), list) or "imagePath" not in doc:
        return None
    is_failed = doc.get("checked") == "failed"
    boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    if not is_failed:
        for sh in doc["shapes"]:
            pts = sh.get("points", [])
            if len(pts) != 2:
                continue
            (px1, py1), (px2, py2) = pts
            raw_lbl = str(sh.get("label", ""))
            lbl = label_aliases.get(raw_lbl, raw_lbl) if label_aliases else raw_lbl
            boxes.append((lbl, (min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2))))
    return is_failed, boxes


def evaluate_against_labeled_dir(
    pred_dir: Path,
    gt_dir: Path,
    *,
    iou_thresholds: tuple[float, ...] = (0.50, 0.75),
    label_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate Stage 5 X-AnyLabeling JSON predictions against ground-truth JSONs by stem."""
    gt_by_stem: dict[str, tuple[bool, list[tuple[str, tuple[float, float, float, float]]]]] = {}
    for p in sorted(gt_dir.glob("*.json"), key=lambda x: x.name.lower()):
        parsed = _load_annotation_boxes(p, label_aliases=label_aliases)
        if parsed is not None:
            gt_by_stem[p.stem] = parsed

    paired: list[tuple[str, bool, list[Any], bool, list[Any]]] = []
    for p in sorted(pred_dir.glob("*.json"), key=lambda x: x.name.lower()):
        if p.stem not in gt_by_stem:
            continue
        parsed = _load_annotation_boxes(p, label_aliases=label_aliases)
        if parsed is None:
            continue
        gt_failed, gt_boxes = gt_by_stem[p.stem]
        pred_failed, pred_boxes = parsed
        paired.append((p.stem, gt_failed, gt_boxes, pred_failed, pred_boxes))

    d_tp = sum(1 for _, gf, _, pf, _ in paired if gf and pf)
    d_fp = sum(1 for _, gf, _, pf, _ in paired if (not gf) and pf)
    d_fn = sum(1 for _, gf, _, pf, _ in paired if gf and (not pf))
    d_tn = sum(1 for _, gf, _, pf, _ in paired if (not gf) and (not pf))

    iou_metrics: list[dict[str, Any]] = []
    for thr in iou_thresholds:
        tp = fp = fn = 0
        matched_ious: list[float] = []
        for _, gt_failed, gt_boxes, _, pred_boxes in paired:
            if gt_failed:
                continue
            cand_pairs: list[tuple[float, int, int]] = []
            for gi, (glbl, gbox) in enumerate(gt_boxes):
                for pi, (plbl, pbox) in enumerate(pred_boxes):
                    if glbl == plbl:
                        iou = _box_iou(gbox, pbox)
                        if iou >= thr:
                            cand_pairs.append((iou, gi, pi))
            cand_pairs.sort(reverse=True)
            used_gt: set[int] = set()
            used_pred: set[int] = set()
            for iou, gi, pi in cand_pairs:
                if gi not in used_gt and pi not in used_pred:
                    used_gt.add(gi)
                    used_pred.add(pi)
                    matched_ious.append(iou)
            tp += len(used_gt)
            fp += len(pred_boxes) - len(used_pred)
            fn += len(gt_boxes) - len(used_gt)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        mean_iou = (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0
        iou_metrics.append(
            {
                "iou_threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mean_matched_iou": round(mean_iou, 4),
            }
        )

    return {
        "pred_dir": str(pred_dir.resolve()),
        "gt_dir": str(gt_dir.resolve()),
        "matched_files": len(paired),
        "discard_confusion": {"tp": d_tp, "fp": d_fp, "fn": d_fn, "tn": d_tn},
        "bbox_metrics": iou_metrics,
    }


def print_summary(stats: LabelStats) -> None:
    cache_pct = (stats.cached_tokens / stats.input_tokens * 100.0) if stats.input_tokens else 0.0
    print("\n=== Stage 5: Responses API Summary ===")
    print(f"Total images:          {stats.total}")
    print(f"Skipped (.json):       {stats.skipped}")
    print(f"Processed (valid):     {stats.processed}")
    print(f"Marked as failed:      {stats.failed}")
    print(f"Errors:                {stats.errors}")
    print(f"Total boxes:           {stats.boxes}")
    print(
        f"Tokens: input={stats.input_tokens:,} (cached={stats.cached_tokens:,}, {cache_pct:.1f}%), "
        f"output={stats.output_tokens:,}, total={stats.total_tokens:,}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5: Auto-label crops via OpenAI Responses API -> X-AnyLabeling JSON.")
    p.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "keep",
        help="Directory with filtered crops.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for .json annotations (default: alongside images in --images-dir).",
    )
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH, help="Labeling rules markdown file.")
    p.add_argument("--model", default="gpt-6.1-terra", help="OpenAI Responses API model.")
    p.add_argument("--reasoning", choices=("low", "medium", "high"), default="medium")
    p.add_argument("--detail", choices=("low", "high", "auto", "original"), default="high")
    p.add_argument("--classes", nargs="+", default=["player"], help="Target classes (default: player).")
    p.add_argument("--min-box-px", type=float, default=2.0, help="Drop boxes narrower/shorter than this (px).")
    p.add_argument("--dedup-iou", type=float, default=0.85, help="Class-aware NMS IoU to drop duplicate boxes (0 = off).")
    p.add_argument("--concurrency", type=int, default=5, help="Max parallel API requests.")
    p.add_argument("--limit", type=int, default=0, help="Limit images processed (0 = all).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing .json files.")
    p.add_argument("--dry-run-batch", action="store_true", help="Export .jsonl for OpenAI Batch API.")
    p.add_argument("--batch-output", type=Path, default=None, help="Output path for batch .jsonl.")
    p.add_argument("--report", type=Path, default=None, help="Path for JSON summary report.")
    p.add_argument("--preview", type=Path, default=None, help="Optional bbox preview PNG.")
    p.add_argument("--preview-count", type=int, default=6)
    p.add_argument("--eval-labeled-dir", type=Path, default=None, help="Evaluate generated JSONs against GT directory.")
    p.add_argument("--eval-output", type=Path, default=None, help="Optional JSON output for --eval-labeled-dir.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    cfg = LabelResponsesConfig(
        images_dir=args.images_dir,
        rules_path=args.rules,
        output_dir=args.output_dir,
        model=args.model,
        reasoning=args.reasoning,
        detail=args.detail,
        classes=args.classes,
        min_box_px=args.min_box_px,
        dedup_iou=args.dedup_iou,
        concurrency=args.concurrency,
        limit=args.limit,
        overwrite=args.overwrite,
        dry_run_batch=args.dry_run_batch,
        batch_output=args.batch_output,
        report_path=args.report,
        preview_path=args.preview,
        preview_count=args.preview_count,
    )
    try:
        stats = run_label_responses(cfg)
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted by user (Ctrl+C).")
        return 130
    print_summary(stats)
    if args.eval_labeled_dir is not None:
        eval_res = evaluate_against_labeled_dir(Path(stats.output_dir), args.eval_labeled_dir)
        if args.eval_output:
            write_json_atomic(args.eval_output, eval_res)
        print(f"\n=== Stage 5 Evaluation ({eval_res['matched_files']} matched files) ===")
        for row in eval_res["bbox_metrics"]:
            print(
                f"IoU>={row['iou_threshold']:.2f} | P={row['precision']:.3f} R={row['recall']:.3f} "
                f"F1={row['f1']:.3f} mean_IoU={row['mean_matched_iou']:.3f} "
                f"(TP={row['tp']} FP={row['fp']} FN={row['fn']})"
            )
    return 0 if stats.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
