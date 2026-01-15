from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .db import SCHEMA


def create_app(db_path: Path, web_root: Path) -> FastAPI:
    import sqlite3

    app = FastAPI()
    app.mount("/static", StaticFiles(directory=web_root), name="static")

    def get_conn():
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        return conn

    @app.get("/")
    def index():
        return HTMLResponse((web_root / "index.html").read_text())

    @app.get("/api/projects")
    def list_projects():
        conn = get_conn()
        cur = conn.execute("SELECT name FROM project ORDER BY name")
        return {"projects": [row[0] for row in cur.fetchall()]}

    @app.get("/api/projects/{project}/tracks")
    def list_tracks(project: str):
        conn = get_conn()
        cur = conn.execute(
            """
            SELECT t.track_id, t.is_pinned,
                   MIN(v.visit_date) AS start_date,
                   MAX(v.visit_date) AS end_date,
                   (SELECT p.uri FROM track_node tn2
                     JOIN microcluster mc2 ON mc2.microcluster_id = tn2.microcluster_id
                     JOIN photo p ON p.photo_id = mc2.rep_photo_id
                     JOIN visit v2 ON v2.visit_id = tn2.visit_id
                     WHERE tn2.track_id = t.track_id
                     ORDER BY v2.visit_date LIMIT 1) AS rep_uri,
                   (SELECT p.photo_id FROM track_node tn2
                     JOIN microcluster mc2 ON mc2.microcluster_id = tn2.microcluster_id
                     JOIN photo p ON p.photo_id = mc2.rep_photo_id
                     JOIN visit v2 ON v2.visit_id = tn2.visit_id
                     WHERE tn2.track_id = t.track_id
                     ORDER BY v2.visit_date LIMIT 1) AS rep_photo_id
            FROM track t
            JOIN track_node tn ON tn.track_id = t.track_id
            JOIN visit v ON v.visit_id = tn.visit_id
            WHERE t.project_id = (SELECT project_id FROM project WHERE name = ?)
            GROUP BY t.track_id
            ORDER BY start_date
            """,
            (project,),
        )
        return {"tracks": [dict(row) for row in cur.fetchall()]}

    @app.get("/api/tracks/{track_id}")
    def track_detail(track_id: int):
        conn = get_conn()
        cur = conn.execute(
            """
            SELECT tn.track_node_id, tn.match_score, tn.match_cosine, tn.match_gap_visits,
                   v.visit_date, mc.microcluster_id, p.photo_id, p.uri
            FROM track_node tn
            JOIN visit v ON v.visit_id = tn.visit_id
            JOIN microcluster mc ON mc.microcluster_id = tn.microcluster_id
            JOIN photo p ON p.photo_id = mc.rep_photo_id
            WHERE tn.track_id = ?
            ORDER BY v.visit_date
            """,
            (track_id,),
        )
        nodes = [dict(row) for row in cur.fetchall()]
        if not nodes:
            raise HTTPException(status_code=404, detail="Track not found")
        for node in nodes:
            photos_cur = conn.execute(
                """
                SELECT p.photo_id, p.uri
                FROM microcluster_photo mp
                JOIN photo p ON p.photo_id = mp.photo_id
                WHERE mp.microcluster_id = ?
                ORDER BY mp.seq_in_cluster
                """,
                (node["microcluster_id"],),
            )
            node["photos"] = [dict(row) for row in photos_cur.fetchall()]
        return {"track_id": track_id, "nodes": nodes}

    @app.get("/api/photos/{photo_id}")
    def photo_detail(photo_id: int):
        conn = get_conn()
        cur = conn.execute(
            """
            SELECT photo_id, uri, captured_at, lens_bucket
            FROM photo
            WHERE photo_id = ?
            """,
            (photo_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Photo not found")
        return dict(row)

    @app.get("/api/photos/{photo_id}/file")
    def photo_file(photo_id: int):
        conn = get_conn()
        cur = conn.execute(
            """
            SELECT p.uri, pr.root_uri
            FROM photo p
            JOIN project pr ON pr.project_id = p.project_id
            WHERE p.photo_id = ?
            """,
            (photo_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Photo not found")
        uri = Path(row[0])
        root_uri = Path(row[1])
        candidates = []
        if uri.is_absolute():
            candidates.append(uri)
        else:
            candidates.append(uri)
        if not root_uri.is_absolute():
            root_uri = (Path.cwd() / root_uri).resolve()
        candidates.append(root_uri / uri)
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise HTTPException(status_code=404, detail="File missing")
        return FileResponse(path)

    @app.post("/api/photos/{photo_id}/pin")
    def pin_track(photo_id: int):
        conn = get_conn()
        cur = conn.execute(
            """
            SELECT mc.microcluster_id, mc.visit_id, p.project_id
            FROM microcluster mc
            JOIN photo p ON p.photo_id = mc.rep_photo_id
            WHERE p.photo_id = ?
            """,
            (photo_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Microcluster not found")
        now = __import__("datetime").datetime.utcnow().isoformat()
        track_cur = conn.execute(
            "INSERT INTO track (project_id, name, seed_microcluster_id, is_pinned, created_at, updated_at) VALUES (?, ?, ?, 1, ?, ?)",
            (row["project_id"], None, row["microcluster_id"], now, now),
        )
        track_id = track_cur.lastrowid
        conn.execute(
            "INSERT INTO track_node (track_id, visit_id, microcluster_id, match_method, created_at) VALUES (?, ?, ?, 'manual', ?)",
            (track_id, row["visit_id"], row["microcluster_id"], now),
        )
        conn.commit()
        return {"track_id": track_id}

    return app
