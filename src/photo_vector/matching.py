from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import MatchConfig, ClusterConfig
from .vector_store import read_vector


@dataclass
class MicroclusterRow:
    microcluster_id: int
    visit_id: int
    visit_date: datetime
    lens_bucket: str
    photo_count: int
    rep_embedding_id: int


def load_microclusters(conn, project_id: int) -> list[MicroclusterRow]:
    cur = conn.execute(
        """
        SELECT m.microcluster_id, m.visit_id, v.visit_date, m.lens_bucket,
               m.photo_count, m.rep_embedding_id
        FROM microcluster m
        JOIN visit v ON v.visit_id = m.visit_id
        WHERE m.project_id = ? AND m.rep_embedding_id IS NOT NULL
        ORDER BY v.visit_date, m.microcluster_id
        """,
        (project_id,),
    )
    rows = []
    for row in cur.fetchall():
        rows.append(
            MicroclusterRow(
                microcluster_id=row[0],
                visit_id=row[1],
                visit_date=datetime.fromisoformat(row[2]),
                lens_bucket=row[3],
                photo_count=row[4],
                rep_embedding_id=row[5],
            )
        )
    return rows


def load_embeddings(conn, vectors_path: Path, embedding_ids: list[int]) -> dict[int, np.ndarray]:
    if not embedding_ids:
        return {}
    placeholders = ",".join(["?"] * len(embedding_ids))
    cur = conn.execute(
        f"SELECT embedding_id, dims, vector_offset, vector_bytes FROM embedding WHERE embedding_id IN ({placeholders})",
        embedding_ids,
    )
    vectors = {}
    for embedding_id, dims, offset, n_bytes in cur.fetchall():
        vec = read_vector(vectors_path, offset, n_bytes, dims)
        vectors[embedding_id] = vec
    return vectors


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def compute_matches(conn, project_id: int, vectors_path: Path, cfg: MatchConfig, cluster_cfg: ClusterConfig) -> list[dict]:
    microclusters = load_microclusters(conn, project_id)
    emb_ids = [m.rep_embedding_id for m in microclusters]
    vectors = load_embeddings(conn, vectors_path, emb_ids)

    visit_order = sorted({m.visit_id: m.visit_date for m in microclusters}.items(), key=lambda x: x[1])
    visit_ids = [v[0] for v in visit_order]
    visit_dates = {vid: date for vid, date in visit_order}
    visit_index = {vid: idx for idx, vid in enumerate(visit_ids)}

    micro_by_visit = defaultdict(list)
    for m in microclusters:
        micro_by_visit[m.visit_id].append(m)

    topk_map = {}
    for m in microclusters:
        idx = visit_index[m.visit_id]
        candidates = []
        for offset in range(1, cfg.visit_window + 1):
            for step in (-offset, offset):
                cand_idx = idx + step
                if cand_idx < 0 or cand_idx >= len(visit_ids):
                    continue
                cand_visit = visit_ids[cand_idx]
                if abs((visit_dates[cand_visit] - m.visit_date).days) > cfg.max_days:
                    continue
                candidates.extend(micro_by_visit[cand_visit])
        scored = []
        vec_a = vectors.get(m.rep_embedding_id)
        if vec_a is None:
            continue
        for cand in candidates:
            vec_b = vectors.get(cand.rep_embedding_id)
            if vec_b is None:
                continue
            score = float(np.dot(vec_a, vec_b))
            scored.append((cand.microcluster_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        topk_map[m.microcluster_id] = scored[: cfg.topk]

    micro_by_id = {m.microcluster_id: m for m in microclusters}
    matches = []
    for m in microclusters:
        topk = topk_map.get(m.microcluster_id, [])
        ratio = None
        if len(topk) >= 2:
            ratio = topk[0][1] / topk[1][1] if topk[1][1] > 0 else None
        for rank_from, (to_id, cos_val) in enumerate(topk, start=1):
            # Lookup to microcluster
            to_micro = micro_by_id[to_id]
            same_bucket = int(m.lens_bucket == to_micro.lens_bucket)
            visit_delta = abs(visit_index[to_micro.visit_id] - visit_index[m.visit_id])
            to_topk = topk_map.get(to_id, [])
            rank_to = next((idx for idx, (mid, _) in enumerate(to_topk, start=1) if mid == m.microcluster_id), cfg.topk + 1)
            mutual = int(rank_to <= cfg.topk)
            min_cos = cfg.same_bucket_accept if same_bucket else cfg.cross_bucket_accept
            accepted = int(mutual and (ratio is None or ratio >= cfg.ratio) and cos_val >= min_cos)
            matches.append(
                {
                    "from_microcluster_id": m.microcluster_id,
                    "to_microcluster_id": to_id,
                    "from_visit_id": m.visit_id,
                    "to_visit_id": to_micro.visit_id,
                    "lens_bucket_same": same_bucket,
                    "visit_delta": visit_delta,
                    "cosine": cos_val,
                    "rank_from": rank_from,
                    "rank_to": rank_to,
                    "mutual_nn": mutual,
                    "ratio_best_to_second": ratio,
                    "accepted": accepted,
                    "photo_count": m.photo_count,
                }
            )
    return matches


def build_tracks(conn, project_id: int, matches: list[dict], cfg: MatchConfig, cluster_cfg: ClusterConfig) -> None:
    cur = conn.execute("SELECT track_id FROM track WHERE project_id = ? AND is_pinned = 0", (project_id,))
    track_ids = [row[0] for row in cur.fetchall()]
    if track_ids:
        placeholders = ",".join(["?"] * len(track_ids))
        conn.execute(f"DELETE FROM track_node WHERE track_id IN ({placeholders})", track_ids)
        conn.execute(f"DELETE FROM track WHERE track_id IN ({placeholders})", track_ids)

    conn.execute("DELETE FROM microcluster_match WHERE project_id = ?", (project_id,))

    now = datetime.utcnow().isoformat()
    for match in matches:
        conn.execute(
            """
            INSERT INTO microcluster_match (
              project_id, from_microcluster_id, to_microcluster_id, from_visit_id, to_visit_id,
              lens_bucket_same, visit_delta, cosine, rank_from, rank_to, mutual_nn,
              ratio_best_to_second, accepted, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                match["from_microcluster_id"],
                match["to_microcluster_id"],
                match["from_visit_id"],
                match["to_visit_id"],
                match["lens_bucket_same"],
                match["visit_delta"],
                match["cosine"],
                match["rank_from"],
                match["rank_to"],
                match["mutual_nn"],
                match["ratio_best_to_second"],
                match["accepted"],
                now,
            ),
        )

    accepted = [m for m in matches if m["accepted"]]
    if not accepted:
        conn.commit()
        return
    scored = []
    for match in accepted:
        same_bucket = bool(match["lens_bucket_same"])
        score = match["cosine"] + (cfg.same_bucket_bonus if same_bucket else 0) - cfg.skip_penalty * (match["visit_delta"] - 1)
        scored.append(
            {
                "from": match["from_microcluster_id"],
                "to": match["to_microcluster_id"],
                "score": score,
                "cosine": match["cosine"],
                "visit_delta": match["visit_delta"],
                "to_visit_id": match["to_visit_id"],
                "from_visit_id": match["from_visit_id"],
            }
        )

    # Enforce one-to-one matches by keeping only the best incoming per target microcluster.
    best_for_to = {}
    for match in scored:
        prev = best_for_to.get(match["to"])
        if prev is None or match["score"] > prev["score"]:
            best_for_to[match["to"]] = match
    filtered = list(best_for_to.values())

    edges = {}
    incoming = defaultdict(int)
    outgoing = defaultdict(int)
    for match in filtered:
        prev = edges.get(match["from"])
        if prev is None or match["score"] > prev["score"]:
            edges[match["from"]] = {
                "to": match["to"],
                "score": match["score"],
                "cosine": match["cosine"],
                "visit_delta": match["visit_delta"],
            }
    for from_id, edge in edges.items():
        incoming[edge["to"]] += 1
        outgoing[from_id] += 1

    # Build tracks from nodes without incoming edges
    used = set()
    cur = conn.execute(
        """
        SELECT microcluster_id, photo_count
        FROM microcluster
        WHERE project_id = ?
        """,
        (project_id,),
    )
    photo_counts = {row[0]: row[1] for row in cur.fetchall()}

    starters = [m for m in edges.keys() if incoming[m] == 0]
    for start in starters:
        if start in used:
            continue
        if photo_counts.get(start, 0) < cluster_cfg.strong_min_photos:
            continue
        track_cur = conn.execute(
            "INSERT INTO track (project_id, name, seed_microcluster_id, is_pinned, created_at, updated_at) VALUES (?, ?, ?, 0, ?, ?)",
            (project_id, None, start, now, now),
        )
        track_id = track_cur.lastrowid
        current = start
        step = 0
        while current:
            used.add(current)
            if step == 0:
                conn.execute(
                    "INSERT INTO track_node (track_id, visit_id, microcluster_id, match_method, created_at) VALUES (?, (SELECT visit_id FROM microcluster WHERE microcluster_id = ?), ?, 'auto', ?)",
                    (track_id, current, current, now),
                )
            edge = edges.get(current)
            if not edge:
                break
            to_id = edge["to"]
            conn.execute(
                """
                INSERT INTO track_node (track_id, visit_id, microcluster_id, match_score, match_cosine, match_gap_visits, match_method, created_at)
                VALUES (?, (SELECT visit_id FROM microcluster WHERE microcluster_id = ?), ?, ?, ?, ?, 'auto', ?)
                """,
                (track_id, to_id, to_id, edge["score"], edge["cosine"], edge["visit_delta"], now),
            )
            current = to_id
            step += 1
        conn.execute("UPDATE track SET updated_at = ? WHERE track_id = ?", (now, track_id))
    conn.commit()

    # Track extension mode: allow weaker, non-unique edges to extend existing tracks.
    # Build a lookup of all candidate scores per from_microcluster.
    candidates_by_from = defaultdict(list)
    for match in matches:
        same_bucket = bool(match["lens_bucket_same"])
        score = match["cosine"] + (cfg.same_bucket_bonus if same_bucket else 0) - cfg.skip_penalty * (match["visit_delta"] - 1)
        candidates_by_from[match["from_microcluster_id"]].append(
            {
                "to": match["to_microcluster_id"],
                "score": score,
                "cosine": match["cosine"],
                "visit_delta": match["visit_delta"],
            }
        )
    for cand_list in candidates_by_from.values():
        cand_list.sort(key=lambda x: x["score"], reverse=True)

    # Extend tracks that already have at least 2 nodes.
    cur = conn.execute(
        """
        SELECT t.track_id, tn.microcluster_id, tn.visit_id
        FROM track t
        JOIN track_node tn ON tn.track_id = t.track_id
        WHERE t.project_id = ?
        ORDER BY t.track_id, tn.visit_id DESC
        """,
        (project_id,),
    )
    rows = cur.fetchall()
    track_last = {}
    track_counts = defaultdict(int)
    for track_id, micro_id, visit_id in rows:
        if track_id not in track_last:
            track_last[track_id] = micro_id
        track_counts[track_id] += 1

    for track_id, last_micro in track_last.items():
        if track_counts[track_id] < 2:
            continue
        options = candidates_by_from.get(last_micro, [])
        for opt in options:
            if opt["to"] in used:
                continue
            conn.execute(
                """
                INSERT OR IGNORE INTO track_node (track_id, visit_id, microcluster_id, match_score, match_cosine, match_gap_visits, match_method, created_at)
                VALUES (?, (SELECT visit_id FROM microcluster WHERE microcluster_id = ?), ?, ?, ?, ?, 'auto-extend', ?)
                """,
                (track_id, opt["to"], opt["to"], opt["score"], opt["cosine"], opt["visit_delta"], now),
            )
            used.add(opt["to"])
            break
    conn.commit()
