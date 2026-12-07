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
    find_annotations,
    list_images,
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
    hash_hex: str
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

    iterator = tqdm(
        image_paths,
        desc=f"Stage 3: Compute {hash_method} (size={hash_size})",
        unit="img",
        disable=not show_progress,
    )
    for path in iterator:
        try:
            size_bytes = path.stat().st_size
            anns = find_annotations(path)
            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw)
                w, h = img.size
                ih = hash_fn(img, hash_size=hash_size)
            records.append(
                ImageRecord(
                    path=path,
                    filename=path.name,
                    width=w,
                    height=h,
                    pixels=w * h,
                    size_bytes=size_bytes,
                    has_annotation=len(anns) > 0,
                    annotations=anns,
                    hash_hex=str(ih),
                    hash_bits=ih.hash.flatten().astype(bool),
                )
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
        key=lambda r: (
            not r.has_annotation,
            -r.pixels,
            -r.size_bytes,
            r.filename.lower(),
        ),
    )

    bits = np.vstack([r.hash_bits for r in sorted_recs])
    n, num_bits = bits.shape
    x = bits.astype(np.float32) * 2.0 - 1.0

    neighbors: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dot = x[start:end] @ x.T
        dists = np.rint((num_bits - dot) * 0.5).astype(np.int32)
        rows, cols = np.where(dists <= max_hamming_dist)
        for r, c in zip(rows, cols):
            i = start + int(r)
            j = int(c)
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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if mode == "borderline":
        selected = sorted(pairs, key=lambda p: p[2], reverse=True)[:count]
    elif mode == "exact":
        selected = sorted(pairs, key=lambda p: p[2])[:count]
    else:
        rng = random.Random(seed)
        selected = rng.sample(pairs, min(count, len(pairs)))

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3.6 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for ax_row, (keep_rec, dup_rec, dist) in zip(axes, selected):
        with Image.open(keep_rec.path) as im_keep:
            ax_row[0].imshow(ImageOps.exif_transpose(im_keep))
        ax_row[0].set_title(
            f"KEEP: {keep_rec.filename}\n{keep_rec.width}x{keep_rec.height} | ann={keep_rec.has_annotation}",
            fontsize=9,
            color="green",
        )
        ax_row[0].axis("off")

        with Image.open(dup_rec.path) as im_dup:
            ax_row[1].imshow(ImageOps.exif_transpose(im_dup))
        ax_row[1].set_title(
            f"DUP (dist={dist}): {dup_rec.filename}\n{dup_rec.width}x{dup_rec.height} | ann={dup_rec.has_annotation}",
            fontsize=9,
            color="crimson",
        )
        ax_row[1].axis("off")

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(preview_path, dpi=120)
    plt.close(fig)


def run_deduplicate(cfg: DeduplicateConfig, *, show_progress: bool = True) -> DeduplicateReport:
    """Execute Stage 3 (optional perceptual-hash deduplication)."""
    if not cfg.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {cfg.input_dir}")

    all_images = list_images(cfg.input_dir)
    if cfg.limit > 0:
        all_images = all_images[: cfg.limit]

    records, errors = compute_image_records(
        all_images,
        hash_method=cfg.hash_method,
        hash_size=cfg.hash_size,
        show_progress=show_progress,
    )
    raw_pairs = find_duplicate_pairs(
        records,
        max_hamming_dist=cfg.max_hamming_dist,
        chunk_size=cfg.chunk_size,
    )

    if cfg.preview_path and raw_pairs:
        _save_preview(
            raw_pairs,
            cfg.preview_path,
            mode=cfg.preview_mode,
            count=cfg.preview_count,
            seed=cfg.seed,
        )

    dist_hist: Counter[str] = Counter()
    pair_entries: list[DuplicatePair] = []
    processed_imgs = 0
    processed_anns = 0
    skipped_ann = 0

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
            pair_entries.append(entry)
            continue

        if cfg.action == "dry_run":
            entry.action_taken = "dry_run"
        elif cfg.action == "move":
            if dup_rec.path.exists():
                _, moved_anns = transfer_file_with_annotations(
                    dup_rec.path,
                    cfg.duplicates_dir,
                    action="move",
                    include_annotations=cfg.include_annotated,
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

    report_path = cfg.report_path or (cfg.duplicates_dir / "deduplicate_report.json")
    write_json_atomic(report_path, asdict(report))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 (optional): Perceptual-hash deduplication.")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "02_crops",
        help="Directory with cropped images to deduplicate.",
    )
    p.add_argument(
        "--duplicates-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "pipeline" / "02_duplicates",
        help="Destination folder for moved duplicates.",
    )
    p.add_argument("--hash-method", choices=("phash", "dhash", "ahash", "whash"), default="phash")
    p.add_argument("--hash-size", type=int, default=8, help="Hash grid size (default: 8 -> 64 bits).")
    p.add_argument("--max-hamming-dist", type=int, default=4, help="Max Hamming distance for duplicates.")
    p.add_argument("--action", choices=("move", "delete", "dry_run"), default="move")
    p.add_argument(
        "--include-annotated",
        action="store_true",
        help="Also move/delete duplicates that already have annotation files.",
    )
    p.add_argument("--limit", type=int, default=0, help="Limit images scanned (0 = all).")
    p.add_argument("--report", type=Path, default=None, help="Path for JSON report.")
    p.add_argument("--preview", type=Path, default=None, help="Optional duplicate pairs preview PNG.")
    p.add_argument("--preview-mode", choices=("borderline", "exact", "random"), default="borderline")
    p.add_argument("--preview-count", type=int, default=8)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DeduplicateConfig(
        input_dir=args.input_dir,
        duplicates_dir=args.duplicates_dir,
        hash_method=args.hash_method,
        hash_size=args.hash_size,
        max_hamming_dist=args.max_hamming_dist,
        action=args.action,
        include_annotated=args.include_annotated,
        limit=args.limit,
        report_path=args.report,
        preview_path=args.preview,
        preview_count=args.preview_count,
        preview_mode=args.preview_mode,
    )
    report = run_deduplicate(cfg)
    print(
        f"\n[Stage 3: Deduplicate ({report.hash_method}, dist<={report.max_hamming_dist})] "
        f"found={report.total_found} | duplicates={report.duplicates_found} | "
        f"processed={report.processed_images} ({report.action}) | "
        f"skipped_annotated={report.skipped_annotated_duplicates} | unique_remaining={report.unique_remaining}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
