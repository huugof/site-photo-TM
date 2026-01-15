from __future__ import annotations

import json
from pathlib import Path


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def track_length_hist(lengths: list[int]) -> dict:
    hist = {}
    for length in lengths:
        hist[length] = hist.get(length, 0) + 1
    return {"total_tracks": len(lengths), "histogram": hist}


def match_score_hist(scores: list[float]) -> dict:
    bins = {"0.0-0.2": 0, "0.2-0.3": 0, "0.3-0.4": 0, "0.4-0.5": 0, ">=0.5": 0}
    for score in scores:
        if score < 0.2:
            bins["0.0-0.2"] += 1
        elif score < 0.3:
            bins["0.2-0.3"] += 1
        elif score < 0.4:
            bins["0.3-0.4"] += 1
        elif score < 0.5:
            bins["0.4-0.5"] += 1
        else:
            bins[">=0.5"] += 1
    return {"total_matches": len(scores), "histogram": bins}
