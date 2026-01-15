from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Callable

from PIL import Image, UnidentifiedImageError

from .utils import sha256_file, parse_exif, parse_datetime, parse_gps, lens_bucket


IMAGE_EXTS = {".jpg", ".jpeg", ".JPG", ".JPEG"}


def list_visit_dirs(root: Path) -> list[Path]:
    visits = []
    for child in root.iterdir():
        if child.is_dir():
            prefix = child.name[:6]
            if prefix.isdigit():
                visits.append(child)
    return sorted(visits)


def parse_visit_date(folder: Path) -> datetime:
    code = folder.name[:6]
    return datetime.strptime(code, "%y%m%d")


def iter_images(folder: Path) -> Iterable[Path]:
    for entry in sorted(folder.iterdir()):
        if entry.is_file() and entry.suffix in IMAGE_EXTS:
            yield entry


def extract_photo_metadata(path: Path) -> dict | None:
    try:
        exif = parse_exif(path)
        with Image.open(path) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError):
        return None
    orientation = exif.get("Orientation")
    model = exif.get("Model")
    focal_35 = exif.get("FocalLengthIn35mmFilm")
    focal_mm = exif.get("FocalLength")
    if isinstance(focal_mm, tuple):
        focal_mm = float(focal_mm[0]) / float(focal_mm[1])
    elif focal_mm is not None:
        focal_mm = float(focal_mm)
    if isinstance(focal_35, tuple):
        focal_35_val = float(focal_35[0]) / float(focal_35[1])
    elif focal_35 is not None:
        focal_35_val = float(focal_35)
    else:
        focal_35_val = None
    captured_at = None
    if "DateTimeOriginal" in exif:
        captured_at = parse_datetime(exif.get("DateTimeOriginal"))
    if not captured_at and "DateTime" in exif:
        captured_at = parse_datetime(exif.get("DateTime"))
    gps_lat, gps_lon = parse_gps(exif)
    bucket = lens_bucket(focal_35_val)
    return {
        "width": width,
        "height": height,
        "orientation": orientation,
        "device_model": model,
        "focal_length_35mm": focal_35_val,
        "focal_length_mm": focal_mm,
        "captured_at": captured_at,
        "gps_lat": gps_lat,
        "gps_lon": gps_lon,
        "gps_acc_m": None,
        "lens_bucket": bucket,
    }


def assign_captured_times(records: list[dict], visit_date: datetime) -> None:
    records.sort(key=lambda r: (r["captured_at"] or visit_date, r["uri"].name))
    fallback_time = visit_date.replace(hour=12, minute=0, second=0)
    for idx, record in enumerate(records):
        if record["captured_at"] is None:
            record["captured_at"] = fallback_time + timedelta(seconds=idx)
        record["sequence_in_visit"] = idx


def build_photo_records(
    visit_id: int,
    project_id: int,
    image_paths: list[Path],
    visit_date: datetime,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[dict], list[Path]]:
    records = []
    skipped = []
    for path in image_paths:
        meta = extract_photo_metadata(path)
        if meta is None:
            skipped.append(path)
            if progress:
                progress(1)
            continue
        records.append(
            {
                "project_id": project_id,
                "visit_id": visit_id,
                "uri": path,
                "sha256": sha256_file(path),
                **meta,
            }
        )
        if progress:
            progress(1)
    assign_captured_times(records, visit_date)
    return records, skipped


def ensure_visit_code(folder: Path) -> str:
    return folder.name[:6]


def visit_source_uri(folder: Path) -> str:
    return str(folder)


def now_ts() -> str:
    return datetime.utcnow().isoformat()
