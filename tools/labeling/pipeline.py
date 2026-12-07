#!/usr/bin/env python3
"""End-to-end modular data preprocessing and auto-labeling pipeline orchestrator."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RULES_PATH,
    load_env,
    write_json_atomic,
)
from tools.labeling.stages.crop import CropConfig, run_crop
from tools.labeling.stages.deduplicate import (
    DedupAction,
    DeduplicateConfig,
    HashMethod,
    run_deduplicate,
)
from tools.labeling.stages.downscale import DownscaleConfig, run_downscale
from tools.labeling.stages.filter_decision import (
    FilterAction,
    FilterDecisionConfig,
    ImageDetail,
    KeepEmptyMode,
    KeepEmptyStrategy,
    run_filter_decision,
)
from tools.labeling.stages.label_responses import (
    LabelResponsesConfig,
    ReasoningEffort,
    run_label_responses,
)

ALL_STAGES = ("downscale", "crop", "deduplicate", "filter", "label")
StageName = Literal["downscale", "crop", "deduplicate", "filter", "label"]


@dataclass
class PipelineConfig:
    raw_dir: Path = field(default_factory=lambda: DEFAULT_DATA_ROOT / "raw")
    work_dir: Path = field(default_factory=lambda: DEFAULT_DATA_ROOT / "pipeline")
    stages: list[StageName] = field(default_factory=lambda: list(ALL_STAGES))
    skip_dedup: bool = False
    limit: int = 0
    overwrite: bool = False
    generate_previews: bool = False
    seed: int = 42

    # Stage 1: Downscale
    aspect_target: float = 16 / 9
    aspect_tol: float = 0.01
    min_height: int = 721
    target_height: int = 1080
    png_compress_level: int = 4

    # Stage 2: Crop
    crop_width: int = 640
    crop_height: int = 640

    # Stage 3: Deduplicate (optional)
    dedup_hash_method: HashMethod = "phash"
    dedup_hash_size: int = 8
    dedup_max_hamming_dist: int = 4
    dedup_action: DedupAction = "move"
    dedup_include_annotated: bool = False

    # Stage 4: Decisions API Filter
    decision_model: str = "gpt-6-luna"
    decision_detail: ImageDetail = "high"
    min_player_prob: float = 0.30
    max_unusable_prob: float = 0.50
    keep_empty_ratio: float = 0.10
    keep_empty_mode: KeepEmptyMode = "of_kept"
    keep_empty_strategy: KeepEmptyStrategy = "hardest"
    filter_action: FilterAction = "move"
    decision_concurrency: int = 10

    # Stage 5: Responses API Label
    rules_path: Path = DEFAULT_RULES_PATH
    label_model: str = "gpt-6.1-terra"
    label_reasoning: ReasoningEffort = "medium"
    label_detail: ImageDetail = "high"
    classes: list[str] = field(default_factory=lambda: ["player"])
    label_concurrency: int = 5
    dry_run_batch: bool = False


def resolve_stages(stages: list[StageName], *, skip_dedup: bool) -> list[StageName]:
    """Validate and order requested stages."""
    valid = set(ALL_STAGES)
    unknown = [s for s in stages if s not in valid]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid stages: {list(ALL_STAGES)}")
    selected = [s for s in ALL_STAGES if s in stages]
    if skip_dedup and "deduplicate" in selected:
        selected.remove("deduplicate")
    return selected


def run_pipeline(
    cfg: PipelineConfig,
    *,
    decision_client: Any | None = None,
    responses_client: Any | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Execute selected stages of the data labeling pipeline in order."""
    selected = resolve_stages(cfg.stages, skip_dedup=cfg.skip_dedup)

    downscaled_dir = cfg.work_dir / "01_downscaled"
    crops_dir = cfg.work_dir / "02_crops"
    duplicates_dir = cfg.work_dir / "02_duplicates"
    filtered_root = cfg.work_dir / "03_filtered"
    keep_dir = filtered_root / "keep"
    discard_low_prob_dir = filtered_root / "discard_low_prob"
    discard_unusable_dir = filtered_root / "discard_unusable"
    previews_dir = cfg.work_dir / "previews"

    results: dict[str, Any] = {
        "work_dir": str(cfg.work_dir.resolve()),
        "stages_executed": selected,
        "reports": {},
    }

    if "downscale" in selected:
        downscale_cfg = DownscaleConfig(
            input_dir=cfg.raw_dir,
            output_dir=downscaled_dir,
            aspect_target=cfg.aspect_target,
            aspect_tol=cfg.aspect_tol,
            min_height=cfg.min_height,
            target_height=cfg.target_height,
            min_scaled_width=cfg.crop_width,
            min_scaled_height=cfg.crop_height,
            overwrite=cfg.overwrite,
            limit=cfg.limit,
            png_compress_level=cfg.png_compress_level,
            preview_path=(previews_dir / "01_downscale_preview.png") if cfg.generate_previews else None,
            seed=cfg.seed,
        )
        results["reports"]["downscale"] = asdict(run_downscale(downscale_cfg, show_progress=show_progress))

    if "crop" in selected:
        crop_cfg = CropConfig(
            input_dir=downscaled_dir,
            output_dir=crops_dir,
            crop_width=cfg.crop_width,
            crop_height=cfg.crop_height,
            overwrite=cfg.overwrite,
            limit=cfg.limit,
            png_compress_level=cfg.png_compress_level,
            preview_path=(previews_dir / "02_crop_preview.png") if cfg.generate_previews else None,
            seed=cfg.seed,
        )
        results["reports"]["crop"] = asdict(run_crop(crop_cfg, show_progress=show_progress))

    if "deduplicate" in selected:
        dedup_cfg = DeduplicateConfig(
            input_dir=crops_dir,
            duplicates_dir=duplicates_dir,
            hash_method=cfg.dedup_hash_method,
            hash_size=cfg.dedup_hash_size,
            max_hamming_dist=cfg.dedup_max_hamming_dist,
            action=cfg.dedup_action,
            include_annotated=cfg.dedup_include_annotated,
            limit=cfg.limit,
            preview_path=(previews_dir / "03_deduplicate_preview.png") if cfg.generate_previews else None,
            seed=cfg.seed,
        )
        results["reports"]["deduplicate"] = asdict(run_deduplicate(dedup_cfg, show_progress=show_progress))

    if "filter" in selected:
        filter_cfg = FilterDecisionConfig(
            input_dir=crops_dir,
            keep_dir=keep_dir,
            discard_dir=discard_low_prob_dir,
            unusable_dir=discard_unusable_dir,
            model=cfg.decision_model,
            detail=cfg.decision_detail,
            min_player_prob=cfg.min_player_prob,
            max_unusable_prob=cfg.max_unusable_prob,
            keep_empty_ratio=cfg.keep_empty_ratio,
            keep_empty_mode=cfg.keep_empty_mode,
            keep_empty_strategy=cfg.keep_empty_strategy,
            action=cfg.filter_action,
            concurrency=cfg.decision_concurrency,
            limit=cfg.limit,
            overwrite_cache=cfg.overwrite,
            preview_path=(previews_dir / "04_filter_decision_preview.png") if cfg.generate_previews else None,
            seed=cfg.seed,
        )
        results["reports"]["filter"] = asdict(
            run_filter_decision(filter_cfg, client=decision_client, show_progress=show_progress)
        )

    if "label" in selected:
        label_input_dir = keep_dir if keep_dir.is_dir() else crops_dir
        label_cfg = LabelResponsesConfig(
            images_dir=label_input_dir,
            rules_path=cfg.rules_path,
            model=cfg.label_model,
            reasoning=cfg.label_reasoning,
            detail=cfg.label_detail,
            classes=cfg.classes,
            concurrency=cfg.label_concurrency,
            limit=cfg.limit,
            overwrite=cfg.overwrite,
            dry_run_batch=cfg.dry_run_batch,
            preview_path=(previews_dir / "05_label_responses_preview.png") if cfg.generate_previews else None,
            seed=cfg.seed,
        )
        results["reports"]["label"] = asdict(
            run_label_responses(label_cfg, client=responses_client, show_progress=show_progress)
        )

    write_json_atomic(cfg.work_dir / "pipeline_report.json", results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full or partial PUBG data labeling pipeline.")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw", help="Raw images directory.")
    p.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline",
        help="Pipeline output root directory.",
    )
    p.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=list(ALL_STAGES),
        help="Stages to execute (default: all).",
    )
    p.add_argument("--skip-dedup", action="store_true", help="Skip optional deduplication stage.")
    p.add_argument("--limit", type=int, default=0, help="Limit images per stage (useful for quick QA runs).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing stage outputs / caches.")
    p.add_argument("--generate-previews", action="store_true", help="Save visual QA preview PNGs per stage.")

    # Stage 1 & 2 parameters
    p.add_argument("--aspect-target", type=float, default=16 / 9)
    p.add_argument("--aspect-tol", type=float, default=0.01)
    p.add_argument("--min-height", type=int, default=721)
    p.add_argument("--target-height", type=int, default=1080)
    p.add_argument("--crop-size", type=int, default=640, help="Square crop size (default: 640).")
    p.add_argument("--crop-width", type=int, default=None, help="Override crop width.")
    p.add_argument("--crop-height", type=int, default=None, help="Override crop height.")
    p.add_argument("--png-compress-level", type=int, default=4)

    # Stage 3 parameters
    p.add_argument("--dedup-hash-method", choices=("phash", "dhash", "ahash", "whash"), default="phash")
    p.add_argument("--dedup-max-hamming-dist", type=int, default=4)
    p.add_argument("--dedup-action", choices=("move", "delete", "dry_run"), default="move")
    p.add_argument("--dedup-include-annotated", action="store_true")

    # Stage 4 parameters
    p.add_argument("--decision-model", default="gpt-6-luna")
    p.add_argument("--decision-detail", choices=("low", "high", "auto", "original"), default="high")
    p.add_argument("--min-player-prob", type=float, default=0.30)
    p.add_argument("--max-unusable-prob", type=float, default=0.50)
    p.add_argument("--keep-empty-ratio", type=float, default=0.10)
    p.add_argument("--keep-empty-mode", choices=("of_empty", "of_kept"), default="of_kept")
    p.add_argument("--keep-empty-strategy", choices=("hardest", "random"), default="hardest")
    p.add_argument("--filter-action", choices=("move", "copy", "dry_run"), default="move")
    p.add_argument("--decision-concurrency", type=int, default=10)

    # Stage 5 parameters
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    p.add_argument("--label-model", default="gpt-6.1-terra")
    p.add_argument("--label-reasoning", choices=("low", "medium", "high"), default="medium")
    p.add_argument("--label-detail", choices=("low", "high", "auto", "original"), default="high")
    p.add_argument("--classes", nargs="+", default=["player"])
    p.add_argument("--label-concurrency", type=int, default=5)
    p.add_argument("--dry-run-batch", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    crop_w = args.crop_width if args.crop_width is not None else args.crop_size
    crop_h = args.crop_height if args.crop_height is not None else args.crop_size

    cfg = PipelineConfig(
        raw_dir=args.raw_dir,
        work_dir=args.work_dir,
        stages=args.stages,
        skip_dedup=args.skip_dedup,
        limit=args.limit,
        overwrite=args.overwrite,
        generate_previews=args.generate_previews,
        aspect_target=args.aspect_target,
        aspect_tol=args.aspect_tol,
        min_height=args.min_height,
        target_height=args.target_height,
        png_compress_level=args.png_compress_level,
        crop_width=crop_w,
        crop_height=crop_h,
        dedup_hash_method=args.dedup_hash_method,
        dedup_max_hamming_dist=args.dedup_max_hamming_dist,
        dedup_action=args.dedup_action,
        dedup_include_annotated=args.dedup_include_annotated,
        decision_model=args.decision_model,
        decision_detail=args.decision_detail,
        min_player_prob=args.min_player_prob,
        max_unusable_prob=args.max_unusable_prob,
        keep_empty_ratio=args.keep_empty_ratio,
        keep_empty_mode=args.keep_empty_mode,
        keep_empty_strategy=args.keep_empty_strategy,
        filter_action=args.filter_action,
        decision_concurrency=args.decision_concurrency,
        rules_path=args.rules,
        label_model=args.label_model,
        label_reasoning=args.label_reasoning,
        label_detail=args.label_detail,
        classes=args.classes,
        label_concurrency=args.label_concurrency,
        dry_run_batch=args.dry_run_batch,
    )
    results = run_pipeline(cfg)
    print(f"\n[Pipeline] Finished stages: {', '.join(results['stages_executed'])}")
    print(f"[Pipeline] Report saved to: {(cfg.work_dir / 'pipeline_report.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
