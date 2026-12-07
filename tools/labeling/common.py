"""Shared local utilities for the labeling pipeline (no OpenAI SDK dependency)."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Iterator, Literal, TypeVar

from PIL import Image, ImageOps

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

T = TypeVar("T")
ImageDetail = Literal["low", "high", "auto", "original"]

LABELING_ROOT = Path(__file__).resolve().parent
REPO_ROOT = LABELING_ROOT.parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "labeling"
DEFAULT_RULES_PATH = LABELING_ROOT / "rules" / "labeling_rules.md"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
ANNOTATION_EXTS = {".json", ".txt", ".xml"}
MIME_MAP = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}


def load_env(extra_paths: Iterable[Path] = ()) -> None:
    """Load .env files from tools/labeling/.env, repo root, and any extra paths."""
    if load_dotenv is None:
        return
    seen: set[Path] = set()
    for cand in (*extra_paths, LABELING_ROOT / ".env", REPO_ROOT / ".env", Path.cwd() / ".env"):
        resolved = cand.resolve()
        if resolved not in seen:
            seen.add(resolved)
            if resolved.is_file():
                load_dotenv(dotenv_path=resolved, override=False)


def config_from_args(cfg_cls: type[T], args: Any, **overrides: Any) -> T:
    """Construct a dataclass config from an argparse.Namespace matching fields by name."""
    data = {f.name: getattr(args, f.name) for f in fields(cfg_cls) if hasattr(args, f.name)}  # type: ignore[arg-type]
    data.update(overrides)
    return cfg_cls(**data)


def normalize_classes(raw_classes: list[str]) -> list[str]:
    """Flatten comma/space-separated class names while preserving order."""
    classes = list(dict.fromkeys(c.strip() for item in raw_classes for c in item.split(",") if c.strip()))
    if not classes:
        raise ValueError("At least one class label must be specified.")
    return classes


def list_images(directory: Path, *, recursive: bool = False) -> list[Path]:
    """Return deterministically sorted image files in a directory."""
    if not directory.is_dir():
        return []
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        (p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: str(p.relative_to(directory)).lower(),
    )


def find_annotations(img_path: Path) -> list[Path]:
    """Return existing sibling annotation files matching img_path's stem."""
    return [cand for ext in sorted(ANNOTATION_EXTS) if (cand := img_path.with_suffix(ext)).is_file()]


def collect_labeled_stems(directory: Path | None) -> set[str]:
    """Return lowercase stems of existing .json annotations in directory."""
    if directory is None or not directory.is_dir():
        return set()
    return {p.stem.lower() for p in directory.glob("*.json") if p.is_file()}


def dedupe_image_stems(images: list[Path]) -> tuple[list[Path], list[dict[str, str]]]:
    """Keep the first image per case-insensitive stem and report colliding files."""
    seen: dict[str, Path] = {}
    unique: list[Path] = []
    collisions: list[dict[str, str]] = []
    for path in images:
        key = path.stem.lower()
        if key in seen:
            collisions.append({"file": path.name, "error": f"stem_collision: conflicts with {seen[key].name}"})
        else:
            seen[key] = path
            unique.append(path)
    return unique, collisions


def _exif_size(img: Image.Image) -> tuple[int, int]:
    """Return (width, height) of an open Pillow image accounting for EXIF 90/270 swaps."""
    w, h = img.size
    exif = img.getexif()
    return (h, w) if (exif and exif.get(274) in (5, 6, 7, 8)) else (w, h)


def read_image_size(path: Path) -> tuple[int, int]:
    """Read (width, height) accounting for EXIF 90/270-degree orientation swaps."""
    with Image.open(path) as raw:
        return _exif_size(raw)


def open_rgb_image(path: Path) -> Image.Image:
    """Open an image, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw)
        return img.convert("RGB") if img.mode != "RGB" else img.copy()


@contextmanager
def atomic_write_path(dst: Path) -> Iterator[Path]:
    """Yield a sibling .tmp path and atomically replace dst on clean exit."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        yield tmp
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def save_png(img: Image.Image, dst: Path, *, compress_level: int = 4) -> None:
    """Atomically save an image as lossless PNG."""
    with atomic_write_path(dst) as tmp:
        img.save(tmp, format="PNG", compress_level=compress_level)


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text."""
    with atomic_write_path(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def write_json_atomic(path: Path, data: Any) -> None:
    """Atomically write pretty UTF-8 JSON."""
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """Atomically write UTF-8 JSONL records."""
    with atomic_write_path(path) as tmp:
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    """Append one UTF-8 JSONL record and flush immediately (crash-safe checkpointing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dicts."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def encode_image_data_uri(path: Path) -> tuple[int, int, str]:
    """Read EXIF-aware image dimensions and encode raw file bytes into a base64 data URI."""
    with Image.open(path) as img:
        width, height = _exif_size(img)
        mime = MIME_MAP.get((img.format or "").upper(), f"image/{path.suffix.lstrip('.').lower()}")
        if mime == "image/jpg":
            mime = "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return width, height, f"data:{mime};base64,{b64}"


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any, *, length: int = 16) -> str:
    """Return deterministic truncated SHA-256 digest of a JSON-serializable payload."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def normalize_shape_box(shape: dict[str, Any]) -> tuple[str, tuple[float, float, float, float]] | None:
    """Extract (label, (x1, y1, x2, y2)) from an X-AnyLabeling 2-point rectangle shape."""
    pts = shape.get("points", [])
    if len(pts) != 2:
        return None
    (px1, py1), (px2, py2) = pts
    label = str(shape.get("label", "")).strip()
    return label, (float(min(px1, px2)), float(min(py1, py2)), float(max(px1, px2)), float(max(py1, py2)))


def binary_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Return rounded (precision, recall, f1) for binary counts."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


@contextmanager
def preview_figure(
    rows: int,
    cols: int,
    figsize: tuple[float, float],
    preview_path: Path,
    *,
    dpi: int = 120,
) -> Iterator[list[list[Any]]]:
    """Create a headless matplotlib subplot grid as a 2D list and save/close on exit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1 and cols == 1:
        grid = [[axes]]
    elif rows == 1:
        grid = [list(axes)]
    elif cols == 1:
        grid = [[ax] for ax in axes]
    else:
        grid = [list(row) for row in axes]

    try:
        yield grid
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        fig.savefig(preview_path, dpi=dpi)
    finally:
        plt.close(fig)


def transfer_file_with_annotations(
    img_path: Path,
    dst_dir: Path,
    *,
    action: str = "move",
    include_annotations: bool = True,
) -> tuple[Path, list[Path]]:
    """Move or copy an image (and optional sibling annotations) into dst_dir."""
    if action not in {"move", "copy"}:
        raise ValueError(f"Unsupported action: {action!r}")
    op = shutil.move if action == "move" else shutil.copy2
    dst_dir.mkdir(parents=True, exist_ok=True)

    def _transfer(src: Path) -> Path:
        dst = dst_dir / src.name
        if src.resolve() != dst.resolve():
            op(str(src), str(dst))
        return dst

    dst_img = _transfer(img_path)
    moved_anns = [_transfer(ann) for ann in find_annotations(img_path)] if include_annotations else []
    return dst_img, moved_anns
