from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MatchConfig:
    topk: int = 25
    ratio: float = 1.06
    same_bucket_accept: float = 0.30
    same_bucket_strong: float = 0.33
    cross_bucket_accept: float = 0.34
    cross_bucket_strong: float = 0.37
    visit_window: int = 3
    max_days: int = 21
    skip_penalty: float = 0.02
    same_bucket_bonus: float = 0.01


@dataclass
class ClusterConfig:
    time_gap_seconds: int = 25
    lens_gap_seconds: int = 8
    strong_min_photos: int = 3


DEFAULT_MATCH = MatchConfig()
DEFAULT_CLUSTER = ClusterConfig()
