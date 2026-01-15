from __future__ import annotations

from datetime import datetime
from typing import Iterable

from .config import ClusterConfig


def segment_photos(photos: list[dict], cfg: ClusterConfig) -> list[list[dict]]:
    if not photos:
        return []
    clusters = []
    current = [photos[0]]
    for prev, curr in zip(photos, photos[1:]):
        prev_time = datetime.fromisoformat(prev["captured_at"])
        curr_time = datetime.fromisoformat(curr["captured_at"])
        gap = (curr_time - prev_time).total_seconds()
        lens_changed = prev["lens_bucket"] != curr["lens_bucket"]
        if gap > cfg.time_gap_seconds or (lens_changed and gap > cfg.lens_gap_seconds):
            clusters.append(current)
            current = [curr]
        else:
            current.append(curr)
    if current:
        clusters.append(current)
    return clusters
