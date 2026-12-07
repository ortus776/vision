#!/usr/bin/env python3
"""Stage 3 (optional): Perceptual-hash deduplication of crops (greedy, non-transitive)."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
from typing import Literal

import imagehash
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from tools.labeling.common import (
    DEFAULT_DATA_ROOT,
    config_from_args,
    find_annotations,
    list_images,
    open_rgb_image,
    preview_figure,
    transfer_file_with_annotations,
    write_json_atomic,
)

HashMethod = Literal["phash", "dhash", "ahash", "whash"]
DedupAction = Literal["move", "delete", "dry_run"]
PreviewMode = Literal["borderline", "exact", "random"]

HASH_FUNCS = {
    "phash": imagehash.phash,
    "dhash": imagehash.dhash,
    "ahash": imagehash.average_hash,
    "whash": imagehash.whash,
}


@dataclass
class DeduplicateConfig:
    input_dir: Path
    duplicates_dir: Path
    hash_method: HashMethod = "phash"
    hash_size: int = 8
    max_hamming_dist: int = 4
    action: DedupAction = "move"
    include_annotated: bool = False
    limit: int = 0
    chunk_size: int = 1000
    report_path: Path | None = None
    preview_path: Path | None = None
    preview_mode: PreviewMode = "borderline"
    preview_count: int = 8
    seed: int = 42


@dataclass
class ImageRecord:
    path: Path
    filename: str
    width: int
    height: int
    pixels: int
    size_bytes: int
    has_annotation: bool
    annotations: list[Path]
    hash_bits: np.ndarray


@dataclass
class DuplicatePair:
    keep_path: str
    keep_name: str
    keep_res: str
    keep_annotated: bool
    dup_path: str
    dup_name: str
    dup_res: str
    dup_annotated: bool
    hamming_dist: int
    action_taken: str = "pending"


@dataclass
class DeduplicateReport:
    input_dir: str
    duplicates_dir: str
    hash_method: str
    hash_size: int
    max_hamming_dist: int
    action: str
    total_found: int = 0
    corrupted: int = 0
    duplicates_found: int = 0
    unique_remaining: int = 0
    processed_images: int = 0
    processed_annotations: int = 0
    skipped_annotated_duplicates: int = 0
    hamming_distribution: dict[str, int] = field(default_factory=dict)
    pairs: list[dict[str, object]] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)


def compute_image_records(
    image_paths: list[Path],
    *,
    hash_method: HashMethod = "phash",
    hash_size: int = 8,
    show_progress: bool = True,
) -> tuple[list[ImageRecord], list[dict[str, str]]]:
    """Compute metadata and perceptual hashes for images."""
    if hash_method not in HASH_FUNCS:
        raise ValueError(f"Unsupported hash_method: {hash_method!r}")
    hash_fn = HASH_FUNCS[hash_method]

    records: list[ImageRecord] = []
    errors: list[dict[str, str]] = []
    for path in tqdm(
        image_paths,
        desc=f"Stage 3: Compute {hash_method} (size={hash_size})",
        unit="img",
        disable=not show_progress,
    ):
        try:
            anns = find_annotations(path)
            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw)
                w, h = img.size
                bits = hash_fn(img, hash_size=hash_size).hash.flatten().astype(bool)
            records.append(
                ImageRecord(path, path.name, w, h, w * h, path.stat().st_size, bool(anns), anns, bits)
            )
        except Exception as exc:
            errors.append({"file": path.name, "error": str(exc)})
    return records, errors


def find_duplicate_pairs(
    records: list[ImageRecord],
    *,
    max_hamming_dist: int = 4,
    chunk_size: int = 1000,
) -> list[tuple[ImageRecord, ImageRecord, int]]:
    """Greedy non-transitive deduplication ordered by priority (annotated, pixels, size, name)."""
    if len(records) < 2:
        return []

    sorted_recs = sorted(
        records,
        key=lambda r: (not r.has_annotation, -r.pixels, -r.size_bytes, r.filename.lower()),
    )
    bits = np.vstack([r.hash_bits for r in sorted_recs])
    n, num_bits = bits.shape
    x = bits.astype(np.float32) * 2.0 - 1.0

    neighbors: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dists = np.rint((num_bits - (x[start:end] @ x.T)) * 0.5).astype(np.int32)
        rows, cols = np.where(dists <= max_hamming_dist)
        for r, c in zip(rows, cols):
            i, j = start + int(r), int(c)
            if j > i:
                neighbors[i].append((j, int(dists[r, c])))

    is_dup = np.zeros(n, dtype=bool)
    pairs: list[tuple[ImageRecord, ImageRecord, int]] = []
    for i in range(n):
        if is_dup[i]:
            continue
        for j, dist in neighbors[i]:
            if not is_dup[j]:
                is_dup[j] = True
                pairs.append((sorted_recs[i], sorted_recs[j], dist))
    return pairs


def _save_preview(
    pairs: list[tuple[ImageRecord, ImageRecord, int]],
    preview_path: Path,
    *,
    mode: PreviewMode,
    count: int,
    seed: int,
) -> None:
    if not pairs:
        return
    if mode == "borderline":
        selected = sorted(pairs, key=lambda p: p[2], reverse=True)[:count]
    elif mode == "exact":
        selected = sorted(pairs, key=lambda p: p[2])[:count]
    else:
        selected = random.Random(seed).sample(pairs, min(count, len(pairs)))

    with preview_figure(len(selected), 2, (12, 3.6 * len(selected)), preview_path) as grid:
        for ax_row, (keep_rec, dup_rec, dist) in zip(grid, selected):
            ax_row[0].imshow(open_rgb_image(keep_rec.path))
            ax_row[0].set_title(
                f"KEEP: {keep_rec.filename}\n{keep_rec.width}x{keep_rec.height} | ann={keep_rec.has_annotation}",
                fontsize=9,
                color="green",
            )
            ax_row[0].axis("off")

            ax_row[1].imshow(open_rgb_image(dup_rec.path))
            ax_row[1].set_title(
                f"DUP (dist={dist}): {dup_rec.filename}\n{dup_rec.width}x{dup_rec.height} | ann={dup_rec.has_annotation}",
                fontsize=9,
                color="crimson",
            )
            ax_row[1].axis("off")


def run_deduplicate(cfg: DeduplicateConfig, *, show_progress: bool = True) -> DeduplicateReport:
    """Execute Stage 3 (optional perceptual-hash deduplication)."""
    if not cfg.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {cfg.input_dir}")

    all_images = list_images(cfg.input_dir)
    if cfg.limit > 0:
        all_images = all_images[: cfg.limit]

    records, errors = compute_image_records(
        all_images, hash_method=cfg.hash_method, hash_size=cfg.hash_size, show_progress=show_progress
    )
    raw_pairs = find_duplicate_pairs(records, max_hamming_dist=cfg.max_hamming_dist, chunk_size=cfg.chunk_size)

    if cfg.preview_path and raw_pairs:
        _save_preview(raw_pairs, cfg.preview_path, mode=cfg.preview_mode, count=cfg.preview_count, seed=cfg.seed)

    dist_hist: Counter[str] = Counter()
    pair_entries: list[DuplicatePair] = []
    processed_imgs = processed_anns = skipped_ann = 0

    for keep_rec, dup_rec, dist in raw_pairs:
        dist_hist[str(dist)] += 1
        entry = DuplicatePair(
            keep_path=str(keep_rec.path),
            keep_name=keep_rec.filename,
            keep_res=f"{keep_rec.width}x{keep_rec.height}",
            keep_annotated=keep_rec.has_annotation,
            dup_path=str(dup_rec.path),
            dup_name=dup_rec.filename,
            dup_res=f"{dup_rec.width}x{dup_rec.height}",
            dup_annotated=dup_rec.has_annotation,
            hamming_dist=dist,
        )
        if dup_rec.has_annotation and not cfg.include_annotated:
            skipped_ann += 1
            entry.action_taken = "skipped_annotated"
        elif cfg.action == "dry_run":
            entry.action_taken = "dry_run"
        elif cfg.action == "move":
            if dup_rec.path.exists():
                _, moved_anns = transfer_file_with_annotations(
                    dup_rec.path, cfg.duplicates_dir, action="move", include_annotations=cfg.include_annotated
                )
                processed_imgs += 1
                processed_anns += len(moved_anns)
                entry.action_taken = "moved"
        elif cfg.action == "delete":
            if dup_rec.path.exists():
                dup_rec.path.unlink()
                processed_imgs += 1
            if cfg.include_annotated:
                for ann in dup_rec.annotations:
                    if ann.exists():
                        ann.unlink()
                        processed_anns += 1
            entry.action_taken = "deleted"
        else:
            raise ValueError(f"Unsupported action: {cfg.action!r}")
        pair_entries.append(entry)

    report = DeduplicateReport(
        input_dir=str(cfg.input_dir.resolve()),
        duplicates_dir=str(cfg.duplicates_dir.resolve()),
        hash_method=cfg.hash_method,
        hash_size=cfg.hash_size,
        max_hamming_dist=cfg.max_hamming_dist,
        action=cfg.action,
        total_found=len(all_images),
        corrupted=len(errors),
        duplicates_found=len(raw_pairs),
        unique_remaining=len(records) - processed_imgs,
        processed_images=processed_imgs,
        processed_annotations=processed_anns,
        skipped_annotated_duplicates=skipped_ann,
        hamming_distribution=dict(sorted(dist_hist.items(), key=lambda kv: int(kv[0]))),
        pairs=[asdict(p) for p in pair_entries],
        errors=errors,
    )
    write_json_atomic(cfg.report_path or (cfg.duplicates_dir / "deduplicate_report.json"), asdict(report))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 (optional): Perceptual-hash deduplication.")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_DATA_ROOT / "pipeline" / "02_crops")
    p.add_argument("--duplicates-dir", type=Path, default=DEFAULT_DATA_ROOT / "pipeline" / "02_duplicates")
    p.add_argument("--hash-method", choices=("phash", "dhash", "ahash", "whash"), default="phash")
    p.add_argument("--hash-size", type=int, default=8)
    p.add_argument("--max-hamming-dist", type=int, default=4)
    p.add_argument("--action", choices=("move", "delete", "dry_run"), default="move")
    p.add_argument("--include-annotated", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--report", dest="report_path", type=Path, default=None)
    p.add_argument("--preview", dest="preview_path", type=Path, default=None)
    p.add_argument("--preview-mode", choices=("borderline", "exact", "random"), default="borderline")
    p.add_argument("--preview-count", type=int, default=8)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    report = run_deduplicate(config_from_args(DeduplicateConfig, parse_args(argv)))
    print(
        f"\n[Stage 3: Deduplicate ({report.hash_method}, dist<={report.max_hamming_dist})] "
        f"found={report.total_found} | duplicates={report.duplicates_found} | "
        f"processed={report.processed_images} ({report.action}) | "
        f"skipped_annotated={report.skipped_annotated_duplicates} | unique_remaining={report.unique_remaining}"
    )
    return 0 if report.corrupted == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
