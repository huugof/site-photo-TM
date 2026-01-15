from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image, ExifTags

EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
GPS_TAGS = ExifTags.GPSTAGS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_exif(path: Path) -> dict:
    with Image.open(path) as img:
        exif = img._getexif() or {}
        return {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}


def parse_datetime(value: str) -> Optional[datetime]:
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def parse_gps(exif: dict) -> tuple[Optional[float], Optional[float]]:
    gps = exif.get("GPSInfo")
    if not gps:
        return None, None
    gps_data = {GPS_TAGS.get(k, k): v for k, v in gps.items()}

    def _to_float(val):
        if isinstance(val, tuple) and len(val) == 2:
            return float(val[0]) / float(val[1])
        return float(val)

    def _conv(value):
        d, m, s = value
        return _to_float(d) + _to_float(m) / 60 + _to_float(s) / 3600

    lat = gps_data.get("GPSLatitude")
    lat_ref = gps_data.get("GPSLatitudeRef")
    lon = gps_data.get("GPSLongitude")
    lon_ref = gps_data.get("GPSLongitudeRef")
    if not (lat and lat_ref and lon and lon_ref):
        return None, None
    lat_val = _conv(lat)
    lon_val = _conv(lon)
    if lat_ref in ("S", "s"):
        lat_val = -lat_val
    if lon_ref in ("W", "w"):
        lon_val = -lon_val
    return lat_val, lon_val


def lens_bucket(focal_length_35mm: Optional[float]) -> str:
    if focal_length_35mm is None:
        return "unknown"
    if 12 <= focal_length_35mm <= 18:
        return "0.5x"
    if 22 <= focal_length_35mm <= 32:
        return "1x"
    if 45 <= focal_length_35mm <= 60:
        return "2x"
    if 70 <= focal_length_35mm <= 90:
        return "3x"
    return "unknown"
