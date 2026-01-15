from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import typer

from .api import create_app
from .config import DEFAULT_CLUSTER, DEFAULT_MATCH, ClusterConfig, MatchConfig
from .db import SCHEMA
from .embeddings import ClipModel, Embedder
from .ingest import build_photo_records, iter_images, list_visit_dirs, parse_visit_date, ensure_visit_code, visit_source_uri, now_ts
from .microcluster import segment_photos
from .reports import write_json, track_length_hist, match_score_hist
from .vector_store import append_vector, read_vector
from .matching import compute_matches, build_tracks

app = typer.Typer(help="Construction photo time machine")


def project_paths(project: str) -> tuple[Path, Path]:
    data_root = Path(__file__).resolve().parents[2] / "data" / project
    return data_root, data_root / "project.sqlite"


def connect(db_path: Path):
    import sqlite3

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def upsert_project(conn, name: str, root: Path) -> int:
    cur = conn.execute("SELECT project_id FROM project WHERE name = ?", (name,))
    row = cur.fetchone()
    now = datetime.utcnow().isoformat()
    if row:
        conn.execute("UPDATE project SET root_uri = ?, updated_at = ? WHERE project_id = ?", (str(root), now, row[0]))
        return row[0]
    cur = conn.execute(
        "INSERT INTO project (name, root_uri, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (name, str(root), now, now),
    )
    return cur.lastrowid


def insert_visit(conn, project_id: int, folder: Path) -> int:
    visit_code = ensure_visit_code(folder)
    visit_date = parse_visit_date(folder).date().isoformat()
    cur = conn.execute(
        "SELECT visit_id FROM visit WHERE project_id = ? AND visit_code = ?",
        (project_id, visit_code),
    )
    row = cur.fetchone()
    now = now_ts()
    if row:
        return row[0]
    cur = conn.execute(
        "INSERT INTO visit (project_id, visit_code, visit_date, source_uri, ingested_at) VALUES (?, ?, ?, ?, ?)",
        (project_id, visit_code, visit_date, visit_source_uri(folder), now),
    )
    return cur.lastrowid


def insert_photos(conn, records: list[dict]) -> None:
    payload = []
    now = now_ts()
    for rec in records:
        payload.append(
            (
                rec["project_id"],
                rec["visit_id"],
                str(rec["uri"]),
                rec["sha256"],
                rec["captured_at"].isoformat(),
                rec["sequence_in_visit"],
                rec["width"],
                rec["height"],
                rec["orientation"],
                rec["device_model"],
                rec["focal_length_35mm"],
                rec["focal_length_mm"],
                rec["lens_bucket"],
                rec["gps_lat"],
                rec["gps_lon"],
                rec["gps_acc_m"],
                now,
            )
        )
    conn.executemany(
        """
        INSERT OR IGNORE INTO photo (
          project_id, visit_id, uri, sha256, captured_at, sequence_in_visit,
          width, height, orientation, device_model, focal_length_35mm, focal_length_mm,
          lens_bucket, gps_lat, gps_lon, gps_acc_m, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        payload,
    )


def ensure_embeddings(conn, project_id: int, vectors_path: Path, model_name: str) -> None:
    cur = conn.execute(
        """
        SELECT p.photo_id, p.uri
        FROM photo p
        LEFT JOIN embedding e ON e.photo_id = p.photo_id AND e.model = ?
        WHERE p.project_id = ? AND e.embedding_id IS NULL
        ORDER BY p.photo_id
        """,
        (model_name, project_id),
    )
    rows = cur.fetchall()
    if not rows:
        return
    embedder = Embedder(ClipModel(model_name=model_name))
    now = now_ts()
    batch_size = 16
    with typer.progressbar(length=len(rows), label="Embedding photos") as bar:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            batch_paths = [Path(row[1]) for row in chunk]
            vectors = embedder.encode_images(batch_paths, batch_size=batch_size)
            for (photo_id, _), vec in zip(chunk, vectors):
                offset, n_bytes = append_vector(vectors_path, vec)
                conn.execute(
                    "INSERT INTO embedding (photo_id, model, dims, vector_offset, vector_bytes, l2_norm, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (photo_id, model_name, int(vec.shape[0]), offset, n_bytes, float(np.linalg.norm(vec)), now),
                )
                bar.update(1)


def rebuild_microclusters(conn, project_id: int, vectors_path: Path, model_name: str, cfg: ClusterConfig) -> None:
    conn.execute("DELETE FROM microcluster_photo WHERE microcluster_id IN (SELECT microcluster_id FROM microcluster WHERE project_id = ?)", (project_id,))
    conn.execute("DELETE FROM microcluster WHERE project_id = ?", (project_id,))

    visit_cur = conn.execute("SELECT visit_id FROM visit WHERE project_id = ? ORDER BY visit_date", (project_id,))
    visits = [row[0] for row in visit_cur.fetchall()]
    for visit_id in visits:
        photo_cur = conn.execute(
            """
            SELECT photo_id, captured_at, lens_bucket
            FROM photo
            WHERE visit_id = ?
            ORDER BY captured_at, sequence_in_visit
            """,
            (visit_id,),
        )
        photos = [
            {
                "photo_id": row[0],
                "captured_at": row[1],
                "lens_bucket": row[2],
            }
            for row in photo_cur.fetchall()
        ]
        clusters = segment_photos(photos, cfg)
        for cluster in clusters:
            start = cluster[0]
            end = cluster[-1]
            lens_bucket = cluster[0]["lens_bucket"]
            now = now_ts()
            cur = conn.execute(
                """
                INSERT INTO microcluster (
                  project_id, visit_id, lens_bucket, start_photo_id, end_photo_id,
                  start_captured_at, end_captured_at, photo_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    visit_id,
                    lens_bucket,
                    start["photo_id"],
                    end["photo_id"],
                    start["captured_at"],
                    end["captured_at"],
                    len(cluster),
                    now,
                ),
            )
            micro_id = cur.lastrowid
            for idx, photo in enumerate(cluster):
                conn.execute(
                    "INSERT INTO microcluster_photo (microcluster_id, photo_id, seq_in_cluster, is_rep) VALUES (?, ?, ?, 0)",
                    (micro_id, photo["photo_id"], idx),
                )

    # Select representative photo per microcluster
    micro_cur = conn.execute(
        """
        SELECT mc.microcluster_id, mp.photo_id, e.embedding_id, e.dims, e.vector_offset, e.vector_bytes
        FROM microcluster mc
        JOIN microcluster_photo mp ON mp.microcluster_id = mc.microcluster_id
        JOIN embedding e ON e.photo_id = mp.photo_id AND e.model = ?
        WHERE mc.project_id = ?
        ORDER BY mc.microcluster_id, mp.seq_in_cluster
        """,
        (model_name, project_id),
    )
    rows = micro_cur.fetchall()
    if not rows:
        return
    current_id = rows[0][0]
    vectors = []
    photos = []
    meta = []
    for row in rows:
        micro_id = row[0]
        if micro_id != current_id:
            _select_rep(conn, vectors_path, current_id, vectors, photos, meta)
            current_id = micro_id
            vectors, photos, meta = [], [], []
        vec = read_vector(vectors_path, row[4], row[5], row[3])
        vectors.append(vec)
        photos.append(row[1])
        meta.append((row[2], row[1]))
    _select_rep(conn, vectors_path, current_id, vectors, photos, meta)


def _select_rep(conn, vectors_path: Path, micro_id: int, vectors: list[np.ndarray], photos: list[int], meta: list[tuple[int, int]]) -> None:
    if not vectors:
        return
    matrix = np.stack(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / norms
    scores = matrix @ matrix.T
    avg_scores = scores.mean(axis=1)
    best_idx = int(np.argmax(avg_scores))
    rep_embedding_id, rep_photo_id = meta[best_idx]
    conn.execute(
        "UPDATE microcluster SET rep_photo_id = ?, rep_embedding_id = ? WHERE microcluster_id = ?",
        (rep_photo_id, rep_embedding_id, micro_id),
    )
    conn.execute(
        "UPDATE microcluster_photo SET is_rep = 1 WHERE microcluster_id = ? AND photo_id = ?",
        (micro_id, rep_photo_id),
    )


@app.command()
def index(
    project: str = typer.Option(..., help="Project name"),
    root: Path = typer.Option(..., help="Root folder containing visit directories"),
    model: str = typer.Option("ViT-B-32", help="OpenCLIP model name"),
    reindex: bool = typer.Option(False, help="Delete existing DB and vectors"),
):
    data_dir, db_path = project_paths(project)
    vectors_path = data_dir / "vectors.bin"
    data_dir.mkdir(parents=True, exist_ok=True)
    if reindex and db_path.exists():
        db_path.unlink()
    if reindex and vectors_path.exists():
        vectors_path.unlink()

    conn = connect(db_path)
    project_id = upsert_project(conn, project, root)

    visit_dirs = list_visit_dirs(root)
    skipped_all: list[Path] = []
    for folder in visit_dirs:
        visit_id = insert_visit(conn, project_id, folder)
        visit_date = parse_visit_date(folder)
        image_paths = list(iter_images(folder))
        with typer.progressbar(length=len(image_paths), label=f"Ingesting {folder.name}") as bar:
            records, skipped = build_photo_records(
                visit_id,
                project_id,
                image_paths,
                visit_date,
                progress=bar.update,
            )
            skipped_all.extend(skipped)
        insert_photos(conn, records)
    conn.commit()

    ensure_embeddings(conn, project_id, vectors_path, model)
    rebuild_microclusters(conn, project_id, vectors_path, model, DEFAULT_CLUSTER)
    conn.commit()
    if skipped_all:
        reports_dir = data_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        skipped_path = reports_dir / "skipped_images.txt"
        skipped_path.write_text("\n".join(str(p) for p in skipped_all) + "\n")
        typer.echo(f"Skipped {len(skipped_all)} unreadable images. See {skipped_path}")
    typer.echo(f"Indexed project '{project}' at {root}")


@app.command()
def cluster(
    project: str = typer.Option(..., help="Project name"),
    model: str = typer.Option("ViT-B-32", help="Model name"),
    topk: int = typer.Option(DEFAULT_MATCH.topk, help="Top-K for mutual NN"),
    ratio: float = typer.Option(DEFAULT_MATCH.ratio, help="Ratio test threshold"),
    same_accept: float = typer.Option(DEFAULT_MATCH.same_bucket_accept, help="Same-lens accept cosine"),
    cross_accept: float = typer.Option(DEFAULT_MATCH.cross_bucket_accept, help="Cross-lens accept cosine"),
    visit_window: int = typer.Option(DEFAULT_MATCH.visit_window, help="Match within next N visits"),
    max_days: int = typer.Option(DEFAULT_MATCH.max_days, help="Match within N days"),
):
    data_dir, db_path = project_paths(project)
    vectors_path = data_dir / "vectors.bin"
    conn = connect(db_path)
    cur = conn.execute("SELECT project_id FROM project WHERE name = ?", (project,))
    row = cur.fetchone()
    if not row:
        raise typer.BadParameter("Project not found. Run index first.")
    project_id = row[0]

    cfg = MatchConfig(
        topk=topk,
        ratio=ratio,
        same_bucket_accept=same_accept,
        cross_bucket_accept=cross_accept,
        visit_window=visit_window,
        max_days=max_days,
    )
    matches = compute_matches(conn, project_id, vectors_path, cfg, DEFAULT_CLUSTER)
    build_tracks(conn, project_id, matches, cfg, DEFAULT_CLUSTER)

    reports_dir = data_dir / "reports"
    scores = [m["cosine"] for m in matches if m["accepted"]]
    write_json(reports_dir / "match_score_hist.json", match_score_hist(scores))

    cur = conn.execute(
        "SELECT tn.track_id, COUNT(*) FROM track_node tn JOIN track t ON t.track_id = tn.track_id WHERE t.project_id = ? GROUP BY tn.track_id",
        (project_id,),
    )
    lengths = [row[1] for row in cur.fetchall()]
    write_json(reports_dir / "track_length_hist.json", track_length_hist(lengths))

    ambig = [m for m in matches if not m["accepted"] and m["ratio_best_to_second"] is not None and m["ratio_best_to_second"] < cfg.ratio]
    write_json(reports_dir / "ambiguous_matches.json", {"total": len(ambig), "samples": ambig[:200]})

    typer.echo(f"Clustered project '{project}'. Reports in {reports_dir}")


@app.command()
def serve(
    project: str = typer.Option(..., help="Project name"),
    port: int = typer.Option(5173, help="Port"),
):
    data_dir, db_path = project_paths(project)
    web_root = Path(__file__).resolve().parents[2] / "web"
    if not db_path.exists():
        raise typer.BadParameter("Project not found. Run index first.")
    app_instance = create_app(db_path, web_root)
    import uvicorn

    uvicorn.run(app_instance, host="0.0.0.0", port=port)


if __name__ == "__main__":
    app()
