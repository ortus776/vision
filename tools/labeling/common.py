"""Shared utilities for the labeling pipeline."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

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
    candidates = [
        *extra_paths,
        LABELING_ROOT / ".env",
        REPO_ROOT / ".env",
        Path.cwd() / ".env",
    ]
    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            load_dotenv(dotenv_path=resolved, override=False)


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
    found: list[Path] = []
    for ext in sorted(ANNOTATION_EXTS):
        cand = img_path.with_suffix(ext)
        if cand.is_file():
            found.append(cand)
    return found


def open_rgb_image(path: Path) -> Image.Image:
    """Open an image, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode != "RGB":
            img = img.convert("RGB")
        else:
            img = img.copy()
    return img


def save_png(img: Image.Image, dst: Path, *, compress_level: int = 4) -> None:
    """Atomically save an image as lossless PNG."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        img.save(tmp, format="PNG", compress_level=compress_level)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def encode_image_data_uri(path: Path) -> tuple[int, int, str]:
    """Read image dimensions and encode raw file bytes into a base64 data URI."""
    with Image.open(path) as img:
        width, height = img.size
        mime = MIME_MAP.get(
            (img.format or "").upper(),
            f"image/{path.suffix.lstrip('.').lower()}",
        )
        if mime == "image/jpg":
            mime = "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return width, height, f"data:{mime};base64,{b64}"


def write_json_atomic(path: Path, data: Any) -> None:
    """Atomically write pretty UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """Atomically write UTF-8 JSONL records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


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


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    """Append one UTF-8 JSONL record and flush immediately (for crash-safe checkpointing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dicts."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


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

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_img = dst_dir / img_path.name
    if img_path.resolve() != dst_img.resolve():
        if action == "move":
            shutil.move(str(img_path), str(dst_img))
        else:
            shutil.copy2(str(img_path), str(dst_img))

    moved_anns: list[Path] = []
    if include_annotations:
        for ann in find_annotations(img_path):
            dst_ann = dst_dir / ann.name
            if ann.resolve() != dst_ann.resolve():
                if action == "move":
                    shutil.move(str(ann), str(dst_ann))
                else:
                    shutil.copy2(str(ann), str(dst_ann))
            moved_anns.append(dst_ann)

    return dst_img, moved_anns
