#!/usr/bin/env python3
"""Stage 4: Filter crops using OpenAI Decisions API (gpt-6-luna) with two predicates.

Predicates evaluated in a single Decisions API call per crop:
  1. `has_player`  — probability that at least one living player (excluding self) is visible.
  2. `is_unusable` — probability that the frame is junk (menu/inventory/map/loading/heavy blur).

Routing:
  - `is_unusable >= max_unusable_prob`               -> moved to `unusable_dir`
  - `has_player >= min_player_prob`                  -> kept (`positive`)
  - otherwise (clean empty gameplay frame)           -> ~10% kept as `hard_negative` (configurable),
                                                        remaining moved to `discard_dir`
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import html
import json
import os
from pathlib import Path
import random
from typing import Any, Literal

import openai
from openai import AsyncOpenAI
from tqdm import tqdm

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    append_jsonl_record,
    encode_image_data_uri,
    list_images,
    load_env,
    open_rgb_image,
    read_jsonl,
    sha256_file,
    sha256_json,
    transfer_file_with_annotations,
    write_json_atomic,
    write_jsonl_atomic,
)

ImageDetail = Literal["low", "high", "auto", "original"]
FilterAction = Literal["move", "copy", "dry_run"]
KeepEmptyMode = Literal["of_empty", "of_kept"]
KeepEmptyStrategy = Literal["hardest", "random"]

DEFAULT_SYSTEM_CONTEXT = (
    "You are evaluating a cropped frame from the video game PUBG (Battlegrounds) "
    "to decide whether to send it to an object-detection bounding-box labeler for living players."
)

DEFAULT_HAS_PLAYER_INSTRUCTIONS = (
    "At least one living human player character (enemy or teammate, including knocked/crawling, "
    "partially behind cover, on a parachute, or visibly seated/leaning in a vehicle) is visibly "
    "present in this PUBG gameplay crop. Exclude the viewer's own TPP character body, own FPP "
    "hands/weapon, dead corpses/loot crates, and completely unreadable 4-5 px blobs."
)

DEFAULT_IS_UNUSABLE_INSTRUCTIONS = (
    "This frame is unusable for gameplay player detection because it shows a game menu, inventory, "
    "world map, loading screen, lobby, large UI popup blocking the center, corrupted/black frame, "
    "or severe camera motion blur that makes the scene unreadable."
)


@dataclass
class FilterDecisionConfig:
    input_dir: Path
    keep_dir: Path | None = None
    discard_dir: Path = field(
        default_factory=lambda: DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "discard_low_prob"
    )
    unusable_dir: Path = field(
        default_factory=lambda: DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "discard_unusable"
    )
    model: str = "gpt-6-luna"
    detail: ImageDetail = "high"
    min_player_prob: float = 0.30
    max_unusable_prob: float = 0.50
    keep_empty_ratio: float = 0.10
    keep_empty_mode: KeepEmptyMode = "of_kept"
    keep_empty_strategy: KeepEmptyStrategy = "hardest"
    action: FilterAction = "move"
    include_annotations: bool = True
    concurrency: int = 10
    limit: int = 0
    overwrite_cache: bool = False
    from_decisions: Path | None = None
    decisions_log: Path | None = None
    report_path: Path | None = None
    preview_path: Path | None = None
    preview_per_route: int = 4
    html_report_path: Path | None = None
    timeout: float = 90.0
    max_retries: int = 4
    seed: int = 42
    system_context: str = DEFAULT_SYSTEM_CONTEXT
    has_player_instructions: str = DEFAULT_HAS_PLAYER_INSTRUCTIONS
    is_unusable_instructions: str = DEFAULT_IS_UNUSABLE_INSTRUCTIONS


@dataclass
class DecisionRecord:
    filename: str
    source_path: str
    has_player_prob: float | None = None
    is_unusable_prob: float | None = None
    has_player_refusal: bool = False
    is_unusable_refusal: bool = False
    route: str = "pending"
    destination_path: str = ""
    error: str = ""
    config_hash: str = ""
    file_sha256: str = ""


def decision_config_hash(cfg: FilterDecisionConfig) -> str:
    """Deterministic fingerprint of API parameters that affect decision probabilities."""
    return sha256_json(
        {
            "model": cfg.model,
            "detail": cfg.detail,
            "system_context": cfg.system_context,
            "has_player_instructions": cfg.has_player_instructions,
            "is_unusable_instructions": cfg.is_unusable_instructions,
        }
    )


def _is_valid_cached_row(
    row: dict[str, Any],
    *,
    cfg_hash: str | None = None,
    file_hash: str | None = None,
) -> bool:
    if row.get("error") or row.get("has_player_prob") is None or row.get("is_unusable_refusal", False):
        return False
    if cfg_hash is not None and row.get("config_hash") != cfg_hash:
        return False
    if file_hash is not None and row.get("file_sha256") != file_hash:
        return False
    return True


def _load_decisions_by_name(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load latest record per filename from a JSONL log, preferring valid rows over later errors."""
    if path is None or not path.is_file():
        return {}
    by_name: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        fname = row.get("filename")
        if not fname:
            continue
        prev = by_name.get(fname)
        if prev is not None and _is_valid_cached_row(prev) and not _is_valid_cached_row(row):
            continue
        by_name[fname] = row
    return by_name


def _resolve_from_decisions_images(
    rows: dict[str, dict[str, Any]],
    search_dirs: list[Path],
) -> list[Path]:
    """Locate already-scored images across recorded paths and routed directories."""
    resolved: list[Path] = []
    for fname in sorted(rows, key=str.lower):
        row = rows[fname]
        candidates = [
            *(Path(p) for p in (row.get("destination_path"), row.get("source_path")) if p),
            *(d / fname for d in search_dirs),
        ]
        for cand in candidates:
            if cand.is_file():
                resolved.append(cand)
                break
    return resolved


@dataclass
class FilterDecisionReport:
    input_dir: str
    keep_dir: str
    discard_dir: str
    unusable_dir: str
    model: str
    min_player_prob: float
    max_unusable_prob: float
    keep_empty_ratio: float
    keep_empty_mode: str
    keep_empty_strategy: str
    action: str
    total_found: int = 0
    cached_hits: int = 0
    api_calls: int = 0
    errors: int = 0
    kept_positive: int = 0
    kept_hard_negative: int = 0
    discarded_low_prob: int = 0
    discarded_unusable: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    decisions_log: str = ""
    error_details: list[dict[str, str]] = field(default_factory=list)


def build_decision_input(
    width: int,
    height: int,
    data_uri: str,
    *,
    system_context: str = DEFAULT_SYSTEM_CONTEXT,
    detail: ImageDetail = "high",
) -> list[dict[str, Any]]:
    """Build Decisions API multimodal input payload."""
    return [
        {
            "role": "developer",
            "content": [{"type": "input_text", "text": system_context}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": f"Evaluate this PUBG crop ({width}x{height} px).",
                },
                {
                    "type": "input_image",
                    "image_url": data_uri,
                    "detail": detail,
                },
            ],
        },
    ]


def build_decision_questions(
    *,
    has_player_instructions: str = DEFAULT_HAS_PLAYER_INSTRUCTIONS,
    is_unusable_instructions: str = DEFAULT_IS_UNUSABLE_INSTRUCTIONS,
) -> list[dict[str, Any]]:
    """Build the two predicate questions evaluated in one Decisions API request."""
    return [
        {
            "name": "has_player",
            "type": "predicate",
            "instructions": has_player_instructions,
        },
        {
            "name": "is_unusable",
            "type": "predicate",
            "instructions": is_unusable_instructions,
        },
    ]


def parse_decision_answers(answers: list[Any]) -> tuple[float | None, float | None, bool, bool]:
    """Extract (has_player_prob, is_unusable_prob, has_player_refusal, is_unusable_refusal)."""
    p_player: float | None = None
    p_unusable: float | None = None
    ref_player = False
    ref_unusable = False

    for idx, ans in enumerate(answers):
        name = getattr(ans, "name", None)
        ans_type = getattr(ans, "type", None)
        prob = getattr(ans, "probability", None)
        if isinstance(ans, dict):
            name = ans.get("name")
            ans_type = ans.get("type")
            prob = ans.get("probability")

        # Fallback by positional order if name was omitted
        if not name:
            name = "has_player" if idx == 0 else ("is_unusable" if idx == 1 else "")

        if name == "has_player":
            if ans_type == "refusal":
                ref_player = True
            elif prob is not None:
                p_player = float(prob)
        elif name == "is_unusable":
            if ans_type == "refusal":
                ref_unusable = True
            elif prob is not None:
                p_unusable = float(prob)

    return p_player, p_unusable, ref_player, ref_unusable


def assign_routes(
    records: list[DecisionRecord],
    *,
    min_player_prob: float = 0.30,
    max_unusable_prob: float = 0.50,
    keep_empty_ratio: float = 0.10,
    keep_empty_mode: KeepEmptyMode = "of_kept",
    keep_empty_strategy: KeepEmptyStrategy = "hardest",
    seed: int = 42,
) -> list[DecisionRecord]:
    """Classify scored records into positive, hard_negative, discard_low_prob, discard_unusable."""
    if not (0.0 <= min_player_prob <= 1.0):
        raise ValueError(f"min_player_prob must be in [0, 1], got {min_player_prob}")
    if not (0.0 <= max_unusable_prob <= 1.0):
        raise ValueError(f"max_unusable_prob must be in [0, 1], got {max_unusable_prob}")
    if not (0.0 <= keep_empty_ratio <= 1.0):
        raise ValueError(f"keep_empty_ratio must be in [0, 1], got {keep_empty_ratio}")

    positives: list[DecisionRecord] = []
    clean_empty: list[DecisionRecord] = []

    for rec in records:
        if rec.error or rec.has_player_prob is None or rec.is_unusable_refusal:
            rec.route = "error"
            continue
        p_unusable = rec.is_unusable_prob if rec.is_unusable_prob is not None else 0.0
        if p_unusable >= max_unusable_prob:
            rec.route = "discard_unusable"
        elif rec.has_player_prob >= min_player_prob:
            rec.route = "positive"
            positives.append(rec)
        else:
            clean_empty.append(rec)

    if clean_empty and keep_empty_ratio > 0.0:
        if keep_empty_mode == "of_empty":
            n_keep_empty = int(round(len(clean_empty) * keep_empty_ratio))
            if n_keep_empty == 0 and keep_empty_ratio > 0 and len(clean_empty) >= int(round(1 / keep_empty_ratio)):
                n_keep_empty = 1
        elif keep_empty_mode == "of_kept":
            if keep_empty_ratio >= 1.0:
                n_keep_empty = len(clean_empty)
            else:
                n_keep_empty = int(round(len(positives) * keep_empty_ratio / (1.0 - keep_empty_ratio)))
        else:
            raise ValueError(f"Unsupported keep_empty_mode: {keep_empty_mode!r}")

        n_keep_empty = max(0, min(len(clean_empty), n_keep_empty))

        if keep_empty_strategy == "hardest":
            ordered = sorted(
                clean_empty,
                key=lambda r: (-(r.has_player_prob or 0.0), r.is_unusable_prob or 0.0, r.filename.lower()),
            )
        elif keep_empty_strategy == "random":
            ordered = list(clean_empty)
            random.Random(seed).shuffle(ordered)
        else:
            raise ValueError(f"Unsupported keep_empty_strategy: {keep_empty_strategy!r}")

        kept_names = {r.filename for r in ordered[:n_keep_empty]}
        for rec in clean_empty:
            rec.route = "hard_negative" if rec.filename in kept_names else "discard_low_prob"
    else:
        for rec in clean_empty:
            rec.route = "discard_low_prob"

    return records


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


async def request_decision_with_retries(
    client: Any,
    *,
    model: str,
    decision_input: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    name: str,
    max_retries: int = 4,
) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return await client.decisions.create(
                model=model,
                input=decision_input,
                questions=questions,
            )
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


def _existing_image_path(rec: DecisionRecord) -> Path | None:
    for raw in (rec.destination_path, rec.source_path):
        if raw and Path(raw).is_file():
            return Path(raw)
    return None


def _save_preview(records: list[DecisionRecord], preview_path: Path, *, per_route: int = 4, seed: int = 42) -> None:
    routes = ["positive", "hard_negative", "discard_low_prob", "discard_unusable"]
    rng = random.Random(seed)
    grouped: list[tuple[str, list[DecisionRecord]]] = []

    for rname in routes:
        candidates = [r for r in records if r.route == rname]
        existing = [r for r in candidates if _existing_image_path(r) is not None]
        if existing:
            chosen = rng.sample(existing, min(per_route, len(existing)))
            grouped.append((rname, chosen))

    if not grouped:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = len(grouped)
    n_cols = max(len(items) for _, items in grouped)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes_grid = [[axes]]
    elif n_rows == 1:
        axes_grid = [list(axes)]
    elif n_cols == 1:
        axes_grid = [[ax] for ax in axes]
    else:
        axes_grid = [list(row) for row in axes]

    color_map = {
        "positive": "green",
        "hard_negative": "blue",
        "discard_low_prob": "darkorange",
        "discard_unusable": "crimson",
    }

    for row_idx, (rname, items) in enumerate(grouped):
        for col_idx in range(n_cols):
            ax = axes_grid[row_idx][col_idx]
            if col_idx >= len(items):
                ax.axis("off")
                continue
            rec = items[col_idx]
            img_path = _existing_image_path(rec)
            if img_path is None:
                ax.axis("off")
                continue
            ax.imshow(open_rgb_image(img_path))
            pp = f"{rec.has_player_prob:.2f}" if rec.has_player_prob is not None else "n/a"
            pu = f"{rec.is_unusable_prob:.2f}" if rec.is_unusable_prob is not None else "n/a"
            ax.set_title(
                f"{rname}\n{rec.filename[:28]}\np_player={pp} | p_unusable={pu}",
                fontsize=8,
                color=color_map.get(rname, "black"),
            )
            ax.axis("off")

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(preview_path, dpi=120)
    plt.close(fig)


def render_html_report(
    records: list[DecisionRecord],
    html_path: Path,
    *,
    report: FilterDecisionReport | None = None,
) -> Path:
    """Generate a standalone interactive HTML gallery for inspecting kept/discarded frames."""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = html_path.parent.resolve()

    cards: list[str] = []
    counts: dict[str, int] = {
        "all": 0,
        "positive": 0,
        "hard_negative": 0,
        "discard_low_prob": 0,
        "discard_unusable": 0,
        "mismatch": 0,
    }

    sorted_recs = sorted(
        records,
        key=lambda r: (
            {"positive": 0, "hard_negative": 1, "discard_low_prob": 2, "discard_unusable": 3}.get(r.route, 4),
            -(r.has_player_prob if r.has_player_prob is not None else -1.0),
            r.filename.lower(),
        ),
    )

    for rec in sorted_recs:
        img_path = Path(rec.destination_path) if rec.destination_path and Path(rec.destination_path).is_file() else Path(rec.source_path)
        if not img_path.is_file():
            continue
        resolved_img = img_path.resolve()
        try:
            img_src = Path(os.path.relpath(resolved_img, base_dir)).as_posix()
        except ValueError:
            img_src = resolved_img.as_uri()

        # Optional sibling X-AnyLabeling JSON overlay
        svg_rects: list[str] = []
        gt_badge = ""
        mismatch = False
        json_cand = resolved_img.with_suffix(".json")
        if not json_cand.is_file():
            src_json = Path(rec.source_path).with_suffix(".json")
            if src_json.is_file():
                json_cand = src_json
        if json_cand.is_file():
            try:
                doc = json.loads(json_cand.read_text(encoding="utf-8"))
                img_w = float(doc.get("imageWidth") or 640)
                img_h = float(doc.get("imageHeight") or 640)
                shapes = doc.get("shapes", [])
                gt_failed = doc.get("checked") == "failed"
                gt_has_player = (not gt_failed) and len(shapes) > 0
                pred_pos = rec.route == "positive"
                pred_kept = rec.route in ("positive", "hard_negative")
                mismatch = pred_kept if gt_failed else (gt_has_player != pred_pos)
                if gt_failed:
                    desc = html.escape(str(doc.get("description") or "failed")[:60])
                    gt_badge = f'<span class="badge gt-fail" title="{desc}">GT: failed</span>'
                elif shapes:
                    gt_badge = f'<span class="badge gt-pos">GT: {len(shapes)} box</span>'
                else:
                    gt_badge = '<span class="badge gt-empty">GT: empty</span>'

                for sh in shapes:
                    pts = sh.get("points", [])
                    if len(pts) == 2:
                        (x1, y1), (x2, y2) = pts
                        left = min(x1, x2) / img_w * 100.0
                        top = min(y1, y2) / img_h * 100.0
                        width = abs(x2 - x1) / img_w * 100.0
                        height = abs(y2 - y1) / img_h * 100.0
                        svg_rects.append(
                            f'<rect x="{left:.2f}%" y="{top:.2f}%" width="{width:.2f}%" height="{height:.2f}%" '
                            f'fill="none" stroke="#00ff66" stroke-width="2" />'
                        )
            except Exception:
                pass

        counts["all"] += 1
        if rec.route in counts:
            counts[rec.route] += 1
        if mismatch:
            counts["mismatch"] += 1

        pp = f"{rec.has_player_prob:.3f}" if rec.has_player_prob is not None else "n/a"
        pu = f"{rec.is_unusable_prob:.3f}" if rec.is_unusable_prob is not None else "n/a"
        overlay = (
            f'<svg class="boxes" viewBox="0 0 100 100" preserveAspectRatio="none">{"".join(svg_rects)}</svg>'
            if svg_rects
            else ""
        )
        mismatch_badge = '<span class="badge mismatch">MISMATCH</span>' if mismatch else ""
        cards.append(
            f'<div class="card route-{html.escape(rec.route)}" data-route="{html.escape(rec.route)}" '
            f'data-mismatch="{"1" if mismatch else "0"}" data-p="{rec.has_player_prob or 0.0:.4f}">'
            f'<div class="img-wrap"><img src="{html.escape(img_src)}" loading="lazy" alt="{html.escape(rec.filename)}">{overlay}</div>'
            f'<div class="meta">'
            f'<div class="fname" title="{html.escape(rec.filename)}">{html.escape(rec.filename)}</div>'
            f'<div class="probs">p_player: <b>{pp}</b> | p_unusable: <b>{pu}</b></div>'
            f'<div class="badges"><span class="badge r-{html.escape(rec.route)}">{html.escape(rec.route)}</span>'
            f'{gt_badge}{mismatch_badge}</div>'
            f"</div></div>"
        )

    subtitle = ""
    if report is not None:
        subtitle = (
            f"model={html.escape(report.model)} | min_player_prob={report.min_player_prob} | "
            f"max_unusable_prob={report.max_unusable_prob} | keep_empty_ratio={report.keep_empty_ratio}"
        )

    doc_html = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Decisions API Inspection ({counts["all"]} frames)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 16px; background: #111418; color: #e6edf3; }}
  h1 {{ margin: 0 0 4px 0; font-size: 20px; }}
  .sub {{ color: #9aa4b2; font-size: 13px; margin-bottom: 14px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; align-items: center; }}
  button {{ background: #1f2630; color: #e6edf3; border: 1px solid #354052; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  button.active {{ background: #2f6fed; border-color: #2f6fed; }}
  label {{ font-size: 13px; color: #c7d0db; margin-left: 8px; cursor: pointer; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }}
  .card {{ background: #181d24; border: 1px solid #2b3340; border-radius: 8px; overflow: hidden; }}
  .card.route-positive {{ border-top: 3px solid #2ea043; }}
  .card.route-hard_negative {{ border-top: 3px solid #388bfd; }}
  .card.route-discard_low_prob {{ border-top: 3px solid #d29922; }}
  .card.route-discard_unusable {{ border-top: 3px solid #f85149; }}
  .img-wrap {{ position: relative; width: 100%; background: #000; }}
  .img-wrap img {{ width: 100%; height: auto; display: block; }}
  .img-wrap svg.boxes {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  body.hide-boxes svg.boxes {{ display: none; }}
  .meta {{ padding: 8px 10px; font-size: 12px; }}
  .fname {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c7d0db; margin-bottom: 4px; }}
  .probs {{ margin-bottom: 6px; color: #e6edf3; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .badge {{ padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .r-positive {{ background: #1f4d2e; color: #7ee787; }}
  .r-hard_negative {{ background: #1a375c; color: #79c0ff; }}
  .r-discard_low_prob {{ background: #4d3812; color: #f2cc60; }}
  .r-discard_unusable {{ background: #5a1e22; color: #ffa198; }}
  .gt-pos {{ background: #263342; color: #a5d6ff; }}
  .gt-empty {{ background: #2b2f36; color: #9aa4b2; }}
  .gt-fail {{ background: #42263c; color: #f2a2e8; }}
  .mismatch {{ background: #9e2a2b; color: #fff; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
  <h1>Decisions API — визуальная проверка ({counts["all"]} кадров)</h1>
  <div class="sub">{subtitle}</div>
  <div class="controls">
    <button class="active" data-filter="all">Все ({counts["all"]})</button>
    <button data-filter="positive">Сохранены: positive ({counts["positive"]})</button>
    <button data-filter="hard_negative">Сохранены: hard_negative ({counts["hard_negative"]})</button>
    <button data-filter="discard_low_prob">Отброшены: low_prob ({counts["discard_low_prob"]})</button>
    <button data-filter="discard_unusable">Отброшены: unusable ({counts["discard_unusable"]})</button>
    <button data-filter="mismatch">Расхождения с GT ({counts["mismatch"]})</button>
    <label><input type="checkbox" id="toggleBoxes" checked> Показать GT-боксы</label>
  </div>
  <div class="grid" id="grid">
    {"".join(cards)}
  </div>
<script>
  const buttons = document.querySelectorAll('.controls button');
  const cards = document.querySelectorAll('.card');
  buttons.forEach(btn => btn.addEventListener('click', () => {{
    buttons.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    cards.forEach(c => {{
      const show = f === 'all' || (f === 'mismatch' ? c.dataset.mismatch === '1' : c.dataset.route === f);
      c.classList.toggle('hidden', !show);
    }});
  }}));
  document.getElementById('toggleBoxes').addEventListener('change', (e) => {{
    document.body.classList.toggle('hide-boxes', !e.target.checked);
  }});
</script>
</body>
</html>
"""
    html_path.write_text(doc_html, encoding="utf-8")
    return html_path


async def run_filter_decision_async(
    cfg: FilterDecisionConfig,
    *,
    client: Any | None = None,
    api_key: str | None = None,
    show_progress: bool = True,
) -> FilterDecisionReport:
    """Execute Stage 4 asynchronously (score via Decisions API, assign routes, move/copy files)."""
    if cfg.from_decisions is not None and not cfg.from_decisions.is_file():
        raise FileNotFoundError(f"Decisions cache file not found: {cfg.from_decisions}")
    if cfg.from_decisions is None and not cfg.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {cfg.input_dir}")

    keep_dir = cfg.keep_dir or cfg.input_dir
    decisions_log_path = cfg.decisions_log or (cfg.discard_dir.parent / "decisions.jsonl")

    existing_log_rows = _load_decisions_by_name(decisions_log_path)
    if cfg.from_decisions is not None:
        cache_rows = _load_decisions_by_name(cfg.from_decisions)
    elif cfg.overwrite_cache:
        cache_rows = {}
    else:
        cache_rows = existing_log_rows

    all_images = list_images(cfg.input_dir) if cfg.input_dir.is_dir() else []
    if not all_images and cfg.from_decisions is not None:
        # After an earlier `--action move`, input_dir is empty; locate routed files via cache paths.
        all_images = _resolve_from_decisions_images(
            cache_rows, [keep_dir, cfg.discard_dir, cfg.unusable_dir]
        )
    if cfg.limit > 0:
        all_images = all_images[: cfg.limit]

    report = FilterDecisionReport(
        input_dir=str(cfg.input_dir.resolve()),
        keep_dir=str(keep_dir.resolve()),
        discard_dir=str(cfg.discard_dir.resolve()),
        unusable_dir=str(cfg.unusable_dir.resolve()),
        model=cfg.model,
        min_player_prob=cfg.min_player_prob,
        max_unusable_prob=cfg.max_unusable_prob,
        keep_empty_ratio=cfg.keep_empty_ratio,
        keep_empty_mode=cfg.keep_empty_mode,
        keep_empty_strategy=cfg.keep_empty_strategy,
        action=cfg.action,
        total_found=len(all_images),
        decisions_log=str(decisions_log_path.resolve()),
    )

    cfg_hash = decision_config_hash(cfg)
    records: list[DecisionRecord] = []
    pending_paths: list[tuple[int, Path]] = []

    for idx, img_path in enumerate(all_images):
        cached = cache_rows.get(img_path.name)
        if cfg.from_decisions is not None:
            file_hash = str(cached.get("file_sha256", "")) if cached else ""
            is_hit = cached is not None and _is_valid_cached_row(cached)
            row_cfg_hash = str(cached.get("config_hash", "")) if cached else cfg_hash
        else:
            file_hash = await asyncio.to_thread(sha256_file, img_path)
            is_hit = cached is not None and _is_valid_cached_row(
                cached, cfg_hash=cfg_hash, file_hash=file_hash
            )
            row_cfg_hash = cfg_hash

        if is_hit and cached is not None:
            report.cached_hits += 1
            records.append(
                DecisionRecord(
                    filename=img_path.name,
                    source_path=str(img_path),
                    has_player_prob=float(cached["has_player_prob"]),
                    is_unusable_prob=(
                        float(cached["is_unusable_prob"])
                        if cached.get("is_unusable_prob") is not None
                        else 0.0
                    ),
                    has_player_refusal=bool(cached.get("has_player_refusal", False)),
                    is_unusable_refusal=bool(cached.get("is_unusable_refusal", False)),
                    config_hash=row_cfg_hash,
                    file_sha256=file_hash,
                )
            )
        else:
            rec = DecisionRecord(
                filename=img_path.name,
                source_path=str(img_path),
                config_hash=cfg_hash,
                file_sha256=file_hash,
            )
            records.append(rec)
            pending_paths.append((idx, img_path))

    if pending_paths and cfg.from_decisions is not None:
        # Offline reapply mode: do not call API for missing records
        for idx, _ in pending_paths:
            records[idx].error = "missing_from_decisions_cache"
            report.errors += 1
        pending_paths = []

    if pending_paths:
        owns_client = client is None
        if owns_client:
            load_env()
            resolved_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
            if not resolved_key:
                raise RuntimeError("OPENAI_API_KEY is not set (environment variable or .env).")
            client = AsyncOpenAI(api_key=resolved_key, timeout=cfg.timeout, max_retries=0)

        questions = build_decision_questions(
            has_player_instructions=cfg.has_player_instructions,
            is_unusable_instructions=cfg.is_unusable_instructions,
        )
        sem = asyncio.Semaphore(max(1, cfg.concurrency))
        checkpoint_lock = asyncio.Lock()

        async def _score_one(rec_idx: int, img_path: Path, pbar: tqdm) -> None:
            async with sem:
                rec = records[rec_idx]
                try:
                    w, h, data_uri = await asyncio.to_thread(encode_image_data_uri, img_path)
                    decision_input = build_decision_input(
                        w,
                        h,
                        data_uri,
                        system_context=cfg.system_context,
                        detail=cfg.detail,
                    )
                    resp = await request_decision_with_retries(
                        client,
                        model=cfg.model,
                        decision_input=decision_input,
                        questions=questions,
                        name=img_path.name,
                        max_retries=cfg.max_retries,
                    )
                    p_player, p_unusable, ref_p, ref_u = parse_decision_answers(resp.answers)
                    rec.has_player_prob = p_player
                    rec.is_unusable_prob = p_unusable
                    rec.has_player_refusal = ref_p
                    rec.is_unusable_refusal = ref_u
                    if p_player is None:
                        rec.error = "has_player_refusal_or_missing"
                        report.errors += 1
                        report.error_details.append({"file": img_path.name, "error": rec.error})
                    elif ref_u or p_unusable is None:
                        rec.error = "is_unusable_refusal_or_missing"
                        report.errors += 1
                        report.error_details.append({"file": img_path.name, "error": rec.error})
                    else:
                        report.api_calls += 1
                        async with checkpoint_lock:
                            await asyncio.to_thread(append_jsonl_record, decisions_log_path, asdict(rec))

                    usage = getattr(resp, "usage", None)
                    if usage:
                        report.input_tokens += getattr(usage, "input_tokens", 0) or 0
                        report.output_tokens += getattr(usage, "output_tokens", 0) or 0
                        report.total_tokens += getattr(usage, "total_tokens", 0) or 0
                        details = getattr(usage, "input_tokens_details", None)
                        report.cached_tokens += getattr(details, "cached_tokens", 0) or 0
                except Exception as exc:
                    rec.error = f"{type(exc).__name__}: {exc}"
                    report.errors += 1
                    report.error_details.append({"file": img_path.name, "error": rec.error})
                    tqdm.write(f"[ERROR] {img_path.name}: {rec.error}")
                pbar.update(1)

        try:
            with tqdm(
                total=len(pending_paths),
                desc="Stage 4: Decisions API filter",
                unit="img",
                disable=not show_progress,
            ) as pbar:
                # Warm up cache on first frame before fanning out
                rest = pending_paths
                if cfg.concurrency > 1 and len(pending_paths) > 1:
                    await _score_one(pending_paths[0][0], pending_paths[0][1], pbar)
                    rest = pending_paths[1:]
                await asyncio.gather(*(_score_one(idx, p, pbar) for idx, p in rest))
        finally:
            if owns_client and hasattr(client, "close"):
                await client.close()

    assign_routes(
        records,
        min_player_prob=cfg.min_player_prob,
        max_unusable_prob=cfg.max_unusable_prob,
        keep_empty_ratio=cfg.keep_empty_ratio,
        keep_empty_mode=cfg.keep_empty_mode,
        keep_empty_strategy=cfg.keep_empty_strategy,
        seed=cfg.seed,
    )

    for rec in records:
        src = Path(rec.source_path)
        if rec.route == "positive":
            report.kept_positive += 1
            target_dir = keep_dir
        elif rec.route == "hard_negative":
            report.kept_hard_negative += 1
            target_dir = keep_dir
        elif rec.route == "discard_low_prob":
            report.discarded_low_prob += 1
            target_dir = cfg.discard_dir
        elif rec.route == "discard_unusable":
            report.discarded_unusable += 1
            target_dir = cfg.unusable_dir
        else:
            rec.destination_path = str(src)
            continue

        if cfg.action == "dry_run":
            rec.destination_path = str(src)
        else:
            dst_img, _ = transfer_file_with_annotations(
                src,
                target_dir,
                action=cfg.action,
                include_annotations=cfg.include_annotations,
            )
            rec.destination_path = str(dst_img)

    merged_rows = dict(existing_log_rows)
    for rec in records:
        merged_rows[rec.filename] = asdict(rec)
    write_jsonl_atomic(
        decisions_log_path,
        (merged_rows[fname] for fname in sorted(merged_rows, key=str.lower)),
    )
    report_path = cfg.report_path or (decisions_log_path.parent / "filter_decision_report.json")
    write_json_atomic(report_path, asdict(report))

    if cfg.preview_path:
        _save_preview(records, cfg.preview_path, per_route=cfg.preview_per_route, seed=cfg.seed)

    if cfg.html_report_path:
        render_html_report(records, cfg.html_report_path, report=report)

    return report


def run_filter_decision(
    cfg: FilterDecisionConfig,
    *,
    client: Any | None = None,
    api_key: str | None = None,
    show_progress: bool = True,
) -> FilterDecisionReport:
    """Synchronous wrapper for Stage 4."""
    return asyncio.run(
        run_filter_decision_async(cfg, client=client, api_key=api_key, show_progress=show_progress)
    )


def evaluate_against_labeled_dir(
    labeled_dir: Path,
    decisions_log: Path,
    *,
    thresholds: list[float] | None = None,
    max_unusable_prob: float = 0.50,
    unusable_thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate Decisions API predictions against existing X-AnyLabeling JSON ground truth."""
    thresholds = thresholds or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    unusable_thresholds = unusable_thresholds or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rows = read_jsonl(decisions_log)
    valid_rows = [r for r in rows if _is_valid_cached_row(r)]
    by_name = {r["filename"]: r for r in valid_rows}
    by_stem = {Path(r["filename"]).stem: r for r in valid_rows}

    matched: list[dict[str, Any]] = []
    for img_path in list_images(labeled_dir):
        json_path = img_path.with_suffix(".json")
        pred = by_name.get(img_path.name) or by_stem.get(img_path.stem)
        if not json_path.is_file() or pred is None:
            continue
        doc = json.loads(json_path.read_text(encoding="utf-8"))
        gt_unusable = doc.get("checked") == "failed"
        gt_has_player = (not gt_unusable) and len(doc.get("shapes", [])) > 0
        matched.append(
            {
                "filename": img_path.name,
                "gt_has_player": gt_has_player,
                "gt_unusable": gt_unusable,
                "gt_boxes": len(doc.get("shapes", [])),
                "has_player_prob": float(pred["has_player_prob"]),
                "is_unusable_prob": float(pred.get("is_unusable_prob") or 0.0),
            }
        )

    sweep: list[dict[str, Any]] = []
    for thr in thresholds:
        tp = fp = fn = tn = 0
        missed_players: list[dict[str, Any]] = []
        for item in matched:
            pred_pos = (item["is_unusable_prob"] < max_unusable_prob) and (item["has_player_prob"] >= thr)
            gt_pos = item["gt_has_player"]
            if pred_pos and gt_pos:
                tp += 1
            elif pred_pos and not gt_pos:
                fp += 1
            elif not pred_pos and gt_pos:
                fn += 1
                missed_players.append(item)
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        sweep.append(
            {
                "min_player_prob": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "discard_rate": round((tn + fn) / len(matched), 4) if matched else 0.0,
                "sample_missed_players": [m["filename"] for m in missed_players[:10]],
            }
        )

    def _unusable_stats(thr: float) -> dict[str, Any]:
        u_tp = sum(1 for m in matched if m["gt_unusable"] and m["is_unusable_prob"] >= thr)
        u_fp = sum(1 for m in matched if (not m["gt_unusable"]) and m["is_unusable_prob"] >= thr)
        u_fn = sum(1 for m in matched if m["gt_unusable"] and m["is_unusable_prob"] < thr)
        u_tn = sum(1 for m in matched if (not m["gt_unusable"]) and m["is_unusable_prob"] < thr)
        prec = u_tp / (u_tp + u_fp) if (u_tp + u_fp) else 0.0
        rec = u_tp / (u_tp + u_fn) if (u_tp + u_fn) else 0.0
        return {
            "max_unusable_prob": thr,
            "tp": u_tp,
            "fp": u_fp,
            "fn": u_fn,
            "tn": u_tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }

    u_at_default = _unusable_stats(max_unusable_prob)
    return {
        "labeled_dir": str(labeled_dir.resolve()),
        "decisions_log": str(decisions_log.resolve()),
        "matched_samples": len(matched),
        "max_unusable_prob": max_unusable_prob,
        "unusable_confusion": {k: u_at_default[k] for k in ("tp", "fp", "fn", "tn")},
        "unusable_threshold_sweep": [_unusable_stats(t) for t in unusable_thresholds],
        "unusable_gt_note": (
            "is_unusable targets technical junk only (menu/map/inventory/blur); "
            "X-AnyLabeling checked=='failed' may also include ambiguous distant silhouettes handled in Stage 5."
        ),
        "threshold_sweep": sweep,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 4: Filter crops with OpenAI Decisions API (has_player + is_unusable)."
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "02_crops",
        help="Input directory with crops.",
    )
    p.add_argument(
        "--keep-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "keep",
        help="Destination directory for kept crops (positive + ~10%% clean hard negatives).",
    )
    p.add_argument(
        "--discard-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "discard_low_prob",
        help="Destination directory for discarded low-probability empty crops.",
    )
    p.add_argument(
        "--unusable-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "03_filtered" / "discard_unusable",
        help="Destination directory for unusable crops (menu/map/inventory/blur).",
    )
    p.add_argument("--model", default="gpt-6-luna", help="OpenAI Decisions API model (default: gpt-6-luna).")
    p.add_argument("--detail", choices=("low", "high", "auto", "original"), default="high")
    p.add_argument("--min-player-prob", type=float, default=0.30, help="Min has_player probability to keep.")
    p.add_argument("--max-unusable-prob", type=float, default=0.50, help="Max is_unusable probability before discard.")
    p.add_argument(
        "--keep-empty-ratio",
        type=float,
        default=0.10,
        help="Target empty-frame ratio (default: 0.10 = 10%% of kept frames when mode=of_kept).",
    )
    p.add_argument("--keep-empty-mode", choices=("of_empty", "of_kept"), default="of_kept")
    p.add_argument("--keep-empty-strategy", choices=("hardest", "random"), default="hardest")
    p.add_argument("--action", choices=("move", "copy", "dry_run"), default="move")
    p.add_argument("--concurrency", type=int, default=10, help="Max concurrent Decisions API calls.")
    p.add_argument("--limit", type=int, default=0, help="Limit images processed (0 = all).")
    p.add_argument("--overwrite-cache", action="store_true", help="Ignore existing decisions.jsonl cache.")
    p.add_argument(
        "--from-decisions",
        type=Path,
        default=None,
        help="Re-apply thresholds offline from an existing decisions.jsonl without API calls.",
    )
    p.add_argument("--decisions-log", type=Path, default=None, help="Output path for decisions.jsonl.")
    p.add_argument("--report", type=Path, default=None, help="Output path for JSON report.")
    p.add_argument("--preview", type=Path, default=None, help="Optional contact sheet PNG by route.")
    p.add_argument("--preview-per-route", type=int, default=4)
    p.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional interactive HTML gallery to visually inspect all kept/discarded frames.",
    )
    p.add_argument(
        "--eval-labeled-dir",
        type=Path,
        default=None,
        help="Evaluate saved decisions against X-AnyLabeling JSON ground truth in this directory.",
    )
    p.add_argument("--eval-output", type=Path, default=None, help="Optional JSON output for --eval-labeled-dir.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    cfg = FilterDecisionConfig(
        input_dir=args.input_dir,
        keep_dir=args.keep_dir,
        discard_dir=args.discard_dir,
        unusable_dir=args.unusable_dir,
        model=args.model,
        detail=args.detail,
        min_player_prob=args.min_player_prob,
        max_unusable_prob=args.max_unusable_prob,
        keep_empty_ratio=args.keep_empty_ratio,
        keep_empty_mode=args.keep_empty_mode,
        keep_empty_strategy=args.keep_empty_strategy,
        action=args.action,
        concurrency=args.concurrency,
        limit=args.limit,
        overwrite_cache=args.overwrite_cache,
        from_decisions=args.from_decisions,
        decisions_log=args.decisions_log,
        report_path=args.report,
        preview_path=args.preview,
        preview_per_route=args.preview_per_route,
        html_report_path=args.html_report,
    )
    try:
        report = run_filter_decision(cfg)
    except KeyboardInterrupt:
        log_path = cfg.decisions_log or (cfg.discard_dir.parent / "decisions.jsonl")
        print(f"\n[WARN] Interrupted by user (Ctrl+C). Completed scores are checkpointed in: {log_path}")
        return 130
    print(
        f"\n[Stage 4: Decisions API ({report.model})] found={report.total_found} | "
        f"kept_pos={report.kept_positive} | kept_hard_neg={report.kept_hard_negative} | "
        f"discard_low_prob={report.discarded_low_prob} | discard_unusable={report.discarded_unusable} | "
        f"cached={report.cached_hits} | api={report.api_calls} | errors={report.errors}"
    )

    if args.eval_labeled_dir is not None:
        eval_res = evaluate_against_labeled_dir(
            args.eval_labeled_dir,
            Path(report.decisions_log),
            max_unusable_prob=cfg.max_unusable_prob,
        )
        if args.eval_output:
            write_json_atomic(args.eval_output, eval_res)
        print(f"\n=== Threshold Evaluation ({eval_res['matched_samples']} labeled samples) ===")
        for row in eval_res["threshold_sweep"]:
            print(
                f"thr={row['min_player_prob']:.2f} | P={row['precision']:.3f} R={row['recall']:.3f} "
                f"F1={row['f1']:.3f} | TP={row['tp']} FP={row['fp']} FN={row['fn']} TN={row['tn']} "
                f"| discard={row['discard_rate']*100:.1f}%"
            )

    return 0 if report.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
