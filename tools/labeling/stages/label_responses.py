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
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, create_model
from tqdm import tqdm

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RULES_PATH,
    ImageDetail,
    binary_prf,
    collect_labeled_stems,
    config_from_args,
    encode_image_data_uri,
    list_images,
    load_env,
    normalize_classes,
    normalize_shape_box,
    open_rgb_image,
    preview_figure,
    read_image_size,
    read_jsonl,
    write_json_atomic,
)
from tools.labeling.openai_utils import (
    accumulate_usage,
    call_with_retries,
    managed_openai_client,
    run_concurrent_with_warmup,
)

ReasoningEffort = Literal["low", "medium", "high"]

_NON_LABELING_SECTION_RE = re.compile(
    r"(?ms)^##\s+[^\n]*(?:горячие\s+клавиши|hotkeys|x-anylabeling)[^\n]*\n.*?(?=^##\s+|\Z)"
)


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
    skip_labeled_dir: Path | None = None
    dry_run_batch: bool = False
    batch_output: Path | None = None
    batch_max_mb: float = 150.0
    import_batch_results: list[Path] = field(default_factory=list)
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
    batch_files: list[str] = field(default_factory=list)
    error_details: list[dict[str, str]] = field(default_factory=list)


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
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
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


def _record_saved_annotation(
    img_path: Path,
    out_path: Path,
    doc: dict[str, Any],
    box_count: int,
    stats: LabelStats,
    labeled_pairs: list[tuple[Path, Path]],
) -> None:
    labeled_pairs.append((img_path, out_path))
    stats.boxes += box_count
    if doc["checked"] == "failed":
        stats.failed += 1
    else:
        stats.processed += 1


def _finalize_run(
    stats: LabelStats,
    out_dir: Path,
    cfg: LabelResponsesConfig,
    labeled_pairs: Sequence[tuple[Path, Path]] = (),
) -> None:
    write_json_atomic(cfg.report_path or (out_dir / "label_responses_report.json"), asdict(stats))
    if cfg.preview_path and labeled_pairs:
        render_bbox_preview(list(labeled_pairs), cfg.preview_path, count=cfg.preview_count, seed=cfg.seed)


async def _request_annotation(
    client: Any,
    *,
    cfg: LabelResponsesConfig,
    instructions: str,
    user_input: list[dict[str, Any]],
    schema: type[BaseModel],
    name: str,
) -> tuple[BaseModel, Any]:
    async def _call() -> tuple[BaseModel, Any]:
        resp = await client.responses.parse(
            model=cfg.model,
            instructions=instructions,
            input=user_input,
            reasoning={"effort": cfg.reasoning},
            text_format=schema,
        )
        parsed = resp.output_parsed
        if parsed is None:
            if resp.output_text:
                parsed = schema.model_validate_json(resp.output_text)
            else:
                raise RuntimeError(f"Empty model response (status={resp.status})")
        return parsed, resp.usage

    return await call_with_retries(_call, name=name, max_retries=cfg.max_retries)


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
    import matplotlib.patches as patches

    chosen = random.Random(seed).sample(pairs, min(count, len(pairs)))
    cols = min(3, len(chosen))
    rows = (len(chosen) + cols - 1) // cols

    with preview_figure(rows, cols, (5.5 * cols, 5.5 * rows), preview_path) as grid:
        axes_list = [ax for row in grid for ax in row]
        for ax, (img_path, json_path) in zip(axes_list, chosen):
            doc = json.loads(json_path.read_text(encoding="utf-8"))
            ax.imshow(open_rgb_image(img_path))
            shapes = doc.get("shapes", [])
            for shape in shapes:
                parsed = normalize_shape_box(shape)
                if parsed is None:
                    continue
                label, (x1, y1, x2, y2) = parsed
                ax.add_patch(
                    patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="lime", facecolor="none")
                )
                ax.text(x1, max(0, y1 - 4), label, color="lime", fontsize=8, backgroundcolor="black")
            status = "FAILED" if doc.get("checked") == "failed" else f"boxes={len(shapes)}"
            ax.set_title(f"{img_path.name}\n{status}", fontsize=9)
            ax.axis("off")
        for ax in axes_list[len(chosen) :]:
            ax.axis("off")


def _extract_response_text(body: dict[str, Any]) -> str:
    """Extract structured JSON text from a raw /v1/responses HTTP response body."""
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return body["output_text"]
    texts: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "refusal":
                raise RuntimeError(f"Model refusal: {part.get('refusal', '')}")
            if ptype in ("output_text", "text") and isinstance(part.get("text"), str):
                texts.append(part["text"])
    if texts:
        return "".join(texts)
    raise RuntimeError(f"Empty model response (status={body.get('status')})")


def write_batch_jsonl(
    images: list[Path],
    cfg: LabelResponsesConfig,
    instructions: str,
    schema: type[BaseModel],
    stats: LabelStats,
    *,
    show_progress: bool = True,
) -> list[Path]:
    """Atomically export sharded Responses API batch JSONL files (< batch_max_mb each)."""
    if cfg.batch_max_mb <= 0:
        raise ValueError(f"batch_max_mb must be positive, got {cfg.batch_max_mb}")
    from openai.lib._pydantic import to_strict_json_schema

    strict_schema = to_strict_json_schema(schema)
    out_path = cfg.batch_output or (cfg.images_dir / "batch_requests.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = int(cfg.batch_max_mb * 1024 * 1024)

    tmp_shards: list[Path] = []
    fh: Any = None
    shard_bytes = 0

    def _open_new_shard() -> None:
        nonlocal fh, shard_bytes
        if fh is not None:
            fh.close()
        idx = len(tmp_shards) + 1
        tmp = out_path.with_name(f".{out_path.stem}_part{idx:03d}{out_path.suffix}.tmp")
        tmp_shards.append(tmp)
        fh = tmp.open("wb")
        shard_bytes = 0

    try:
        _open_new_shard()
        with tqdm(total=len(images), desc="Stage 5: Batch JSONL", unit="img", disable=not show_progress) as pbar:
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
                    encoded = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
                    if shard_bytes > 0 and shard_bytes + len(encoded) > max_bytes:
                        _open_new_shard()
                    fh.write(encoded)
                    shard_bytes += len(encoded)
                    stats.processed += 1
                except Exception as exc:
                    stats.errors += 1
                    stats.error_details.append({"file": path.name, "error": str(exc)})
                    tqdm.write(f"[ERROR] {path.name}: {exc}")
                pbar.update(1)
        if fh is not None:
            fh.close()
            fh = None

        final_paths: list[Path] = []
        if len(tmp_shards) == 1:
            os.replace(tmp_shards[0], out_path)
            final_paths.append(out_path)
        else:
            for idx, tmp in enumerate(tmp_shards, 1):
                dst = out_path.with_name(f"{out_path.stem}_part{idx:03d}{out_path.suffix}")
                os.replace(tmp, dst)
                final_paths.append(dst)
        stats.batch_files = [str(p.resolve()) for p in final_paths]
        return final_paths
    except Exception:
        if fh is not None:
            fh.close()
        for tmp in tmp_shards:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        raise


def import_batch_results(
    batch_files: list[Path],
    cfg: LabelResponsesConfig,
    *,
    show_progress: bool = True,
) -> LabelStats:
    """Import OpenAI Batch API output JSONL shard(s) into X-AnyLabeling .json annotations."""
    if not cfg.images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {cfg.images_dir}")
    for bf in batch_files:
        if not bf.is_file():
            raise FileNotFoundError(f"Batch results file not found: {bf}")

    out_dir = cfg.output_dir or cfg.images_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = build_schema(normalize_classes(cfg.classes))

    all_images = list_images(cfg.images_dir)
    by_name = {p.name: p for p in all_images}
    by_stem = {p.stem.lower(): p for p in all_images}
    rows = [row for bf in batch_files for row in read_jsonl(bf)]

    stats = LabelStats(
        images_dir=str(cfg.images_dir.resolve()),
        output_dir=str(out_dir.resolve()),
        model=cfg.model,
        reasoning=cfg.reasoning,
        total=len(rows),
        batch_files=[str(bf.resolve()) for bf in batch_files],
    )
    labeled_pairs: list[tuple[Path, Path]] = []

    for row in tqdm(rows, desc="Stage 5: Import batch JSONL", unit="row", disable=not show_progress):
        custom_id = str(row.get("custom_id") or "")
        try:
            img_path = by_name.get(custom_id) or by_stem.get(Path(custom_id).stem.lower())
            if img_path is None:
                raise FileNotFoundError(f"Image not found in {cfg.images_dir}: {custom_id}")

            out_path = out_dir / f"{img_path.stem}.json"
            if not cfg.overwrite and out_path.exists():
                stats.skipped += 1
                continue

            if row.get("error"):
                raise RuntimeError(f"Batch request error: {row['error']}")
            resp = row.get("response") or {}
            if resp.get("status_code") != 200:
                raise RuntimeError(f"HTTP {resp.get('status_code')}: {resp.get('body')}")
            body = resp.get("body") or {}
            if body.get("error"):
                raise RuntimeError(f"API error: {body['error']}")
            if body.get("status") not in (None, "completed"):
                raise RuntimeError(f"Incomplete response (status={body.get('status')})")

            ann = schema.model_validate_json(_extract_response_text(body))
            accumulate_usage(stats, body.get("usage"))
            width, height = read_image_size(img_path)
            provenance = {
                "auto_labeled": True,
                "batch": True,
                "model": str(body.get("model") or cfg.model),
                "reasoning": cfg.reasoning,
                "detail": cfg.detail,
            }
            doc, box_count = to_x_anylabeling_json(
                ann, img_path.name, width, height, min_box_px=cfg.min_box_px, dedup_iou=cfg.dedup_iou, provenance=provenance
            )
            write_json_atomic(out_path, doc)
            _record_saved_annotation(img_path, out_path, doc, box_count, stats, labeled_pairs)
        except Exception as exc:
            stats.errors += 1
            stats.error_details.append({"file": custom_id or "<unknown>", "error": f"{type(exc).__name__}: {exc}"})

    _finalize_run(stats, out_dir, cfg, labeled_pairs)
    return stats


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
    skip_stems = collect_labeled_stems(cfg.skip_labeled_dir)
    pending = [
        p
        for p in all_images
        if p.stem.lower() not in skip_stems and (cfg.overwrite or not (out_dir / f"{p.stem}.json").exists())
    ]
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
        _finalize_run(stats, out_dir, cfg)
        return stats

    labeled_pairs: list[tuple[Path, Path]] = []
    if pending:
        provenance = {
            "auto_labeled": True,
            "model": cfg.model,
            "reasoning": cfg.reasoning,
            "detail": cfg.detail,
        }
        async with managed_openai_client(client, api_key=api_key, timeout=cfg.timeout) as api_client:

            async def _process_one(path: Path, pbar: tqdm) -> None:
                try:
                    width, height, data_uri = await asyncio.to_thread(encode_image_data_uri, path)
                    ann, usage = await _request_annotation(
                        api_client,
                        cfg=cfg,
                        instructions=instructions,
                        user_input=build_user_input(width, height, data_uri, detail=cfg.detail),
                        schema=schema,
                        name=path.name,
                    )
                    accumulate_usage(stats, usage)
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
                    _record_saved_annotation(path, out_path, doc, box_count, stats, labeled_pairs)
                except Exception as exc:
                    stats.errors += 1
                    stats.error_details.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
                    tqdm.write(f"[ERROR] {path.name}: {type(exc).__name__}: {exc}")
                pbar.update(1)
                pbar.set_postfix(ok=stats.processed, skip=stats.skipped, failed=stats.failed, err=stats.errors)

            await run_concurrent_with_warmup(
                pending,
                _process_one,
                concurrency=cfg.concurrency,
                desc="Stage 5: Auto-labeling (Responses API)",
                show_progress=show_progress,
                initial_postfix={"ok": 0, "skip": stats.skipped, "failed": 0, "err": 0},
            )

    _finalize_run(stats, out_dir, cfg, labeled_pairs)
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
            parsed = normalize_shape_box(sh)
            if parsed is None:
                continue
            raw_lbl, coords = parsed
            lbl = label_aliases.get(raw_lbl, raw_lbl) if label_aliases else raw_lbl
            boxes.append((lbl, coords))
    return is_failed, boxes


def evaluate_against_labeled_dir(
    pred_dir: Path,
    gt_dir: Path,
    *,
    iou_thresholds: tuple[float, ...] = (0.50, 0.75),
    label_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate Stage 5 X-AnyLabeling JSON predictions against ground-truth JSONs by stem."""
    gt_by_stem = {
        p.stem: parsed
        for p in sorted(gt_dir.glob("*.json"), key=lambda x: x.name.lower())
        if (parsed := _load_annotation_boxes(p, label_aliases=label_aliases)) is not None
    }

    paired: list[tuple[str, bool, list[Any], bool, list[Any]]] = []
    for p in sorted(pred_dir.glob("*.json"), key=lambda x: x.name.lower()):
        if p.stem in gt_by_stem and (parsed := _load_annotation_boxes(p, label_aliases=label_aliases)) is not None:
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
            cand_pairs = sorted(
                (
                    (iou, gi, pi)
                    for gi, (glbl, gbox) in enumerate(gt_boxes)
                    for pi, (plbl, pbox) in enumerate(pred_boxes)
                    if glbl == plbl and (iou := _box_iou(gbox, pbox)) >= thr
                ),
                reverse=True,
            )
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
        prec, rec, f1 = binary_prf(tp, fp, fn)
        mean_iou = (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0
        iou_metrics.append(
            {
                "iou_threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "f1": f1,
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
    p.add_argument("--images-dir", type=Path, default=DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "keep")
    p.add_argument("--output-dir", type=Path, default=None, help="Output dir for .json (default: alongside images).")
    p.add_argument("--rules", dest="rules_path", type=Path, default=DEFAULT_RULES_PATH, help="Labeling rules markdown.")
    p.add_argument("--model", default="gpt-6.1-terra", help="OpenAI Responses API model.")
    p.add_argument("--reasoning", choices=("low", "medium", "high"), default="medium")
    p.add_argument("--detail", choices=("low", "high", "auto", "original"), default="high")
    p.add_argument("--classes", nargs="+", default=["player"], help="Target classes (default: player).")
    p.add_argument("--min-box-px", type=float, default=2.0, help="Drop boxes narrower/shorter than this (px).")
    p.add_argument("--dedup-iou", type=float, default=0.85, help="Class-aware NMS IoU to drop duplicate boxes (0 = off).")
    p.add_argument("--concurrency", type=int, default=5, help="Max parallel API requests.")
    p.add_argument("--limit", type=int, default=0, help="Limit images processed (0 = all).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing .json files.")
    p.add_argument("--skip-labeled-dir", type=Path, default=None, help="Skip stems already annotated in this dir.")
    p.add_argument("--dry-run-batch", action="store_true", help="Export .jsonl for OpenAI Batch API.")
    p.add_argument("--batch-output", type=Path, default=None, help="Output path for batch .jsonl.")
    p.add_argument("--batch-max-mb", type=float, default=150.0, help="Max size per batch JSONL shard in MiB (default: 150).")
    p.add_argument(
        "--import-batch-results",
        nargs="+",
        type=Path,
        default=[],
        help="Import one or more OpenAI Batch API output .jsonl files into X-AnyLabeling .json.",
    )
    p.add_argument("--report", dest="report_path", type=Path, default=None, help="Path for JSON summary report.")
    p.add_argument("--preview", dest="preview_path", type=Path, default=None, help="Optional bbox preview PNG.")
    p.add_argument("--preview-count", type=int, default=6)
    p.add_argument("--eval-labeled-dir", type=Path, default=None, help="Evaluate generated JSONs against GT directory.")
    p.add_argument("--eval-output", type=Path, default=None, help="Optional JSON output for --eval-labeled-dir.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    cfg = config_from_args(LabelResponsesConfig, args)
    try:
        stats = import_batch_results(cfg.import_batch_results, cfg) if cfg.import_batch_results else run_label_responses(cfg)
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
