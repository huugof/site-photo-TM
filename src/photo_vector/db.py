from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS project (
  project_id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  root_uri TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS visit (
  visit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER NOT NULL,
  visit_code TEXT NOT NULL,
  visit_date TEXT NOT NULL,
  source_uri TEXT NOT NULL,
  ingested_at TEXT NOT NULL,
  UNIQUE(project_id, visit_code),
  FOREIGN KEY(project_id) REFERENCES project(project_id)
);
CREATE INDEX IF NOT EXISTS idx_visit_project_date ON visit(project_id, visit_date);

CREATE TABLE IF NOT EXISTS photo (
  photo_id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER NOT NULL,
  visit_id INTEGER NOT NULL,
  uri TEXT NOT NULL UNIQUE,
  sha256 TEXT NOT NULL,
  captured_at TEXT NOT NULL,
  sequence_in_visit INTEGER NOT NULL,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  orientation INTEGER,
  device_model TEXT,
  focal_length_35mm REAL,
  focal_length_mm REAL,
  lens_bucket TEXT NOT NULL,
  gps_lat REAL,
  gps_lon REAL,
  gps_acc_m REAL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(project_id) REFERENCES project(project_id),
  FOREIGN KEY(visit_id) REFERENCES visit(visit_id)
);
CREATE INDEX IF NOT EXISTS idx_photo_visit_time ON photo(visit_id, captured_at);
CREATE INDEX IF NOT EXISTS idx_photo_project_time ON photo(project_id, captured_at);
CREATE INDEX IF NOT EXISTS idx_photo_bucket_time ON photo(project_id, lens_bucket, captured_at);

CREATE TABLE IF NOT EXISTS embedding (
  embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
  photo_id INTEGER NOT NULL,
  model TEXT NOT NULL,
  dims INTEGER NOT NULL,
  vector_offset INTEGER,
  vector_bytes INTEGER,
  l2_norm REAL,
  created_at TEXT NOT NULL,
  UNIQUE(photo_id, model),
  FOREIGN KEY(photo_id) REFERENCES photo(photo_id)
);

CREATE TABLE IF NOT EXISTS microcluster (
  microcluster_id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER NOT NULL,
  visit_id INTEGER NOT NULL,
  lens_bucket TEXT NOT NULL,
  start_photo_id INTEGER NOT NULL,
  end_photo_id INTEGER NOT NULL,
  start_captured_at TEXT NOT NULL,
  end_captured_at TEXT NOT NULL,
  photo_count INTEGER NOT NULL,
  rep_photo_id INTEGER,
  rep_embedding_id INTEGER,
  created_at TEXT NOT NULL,
  FOREIGN KEY(project_id) REFERENCES project(project_id),
  FOREIGN KEY(visit_id) REFERENCES visit(visit_id)
);
CREATE INDEX IF NOT EXISTS idx_microcluster_visit_time ON microcluster(visit_id, start_captured_at);
CREATE INDEX IF NOT EXISTS idx_microcluster_project_visit_bucket ON microcluster(project_id, visit_id, lens_bucket);

CREATE TABLE IF NOT EXISTS microcluster_photo (
  microcluster_id INTEGER NOT NULL,
  photo_id INTEGER NOT NULL,
  seq_in_cluster INTEGER NOT NULL,
  is_rep INTEGER NOT NULL,
  PRIMARY KEY(microcluster_id, photo_id),
  FOREIGN KEY(microcluster_id) REFERENCES microcluster(microcluster_id),
  FOREIGN KEY(photo_id) REFERENCES photo(photo_id)
);

CREATE TABLE IF NOT EXISTS track (
  track_id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER NOT NULL,
  name TEXT,
  seed_microcluster_id INTEGER,
  is_pinned INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  FOREIGN KEY(project_id) REFERENCES project(project_id)
);
CREATE INDEX IF NOT EXISTS idx_track_project_pinned ON track(project_id, is_pinned);

CREATE TABLE IF NOT EXISTS track_node (
  track_node_id INTEGER PRIMARY KEY AUTOINCREMENT,
  track_id INTEGER NOT NULL,
  visit_id INTEGER NOT NULL,
  microcluster_id INTEGER NOT NULL,
  match_score REAL,
  match_cosine REAL,
  match_gap_visits INTEGER,
  match_method TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(track_id, visit_id),
  FOREIGN KEY(track_id) REFERENCES track(track_id),
  FOREIGN KEY(microcluster_id) REFERENCES microcluster(microcluster_id)
);
CREATE INDEX IF NOT EXISTS idx_track_node_microcluster ON track_node(microcluster_id);

CREATE TABLE IF NOT EXISTS microcluster_match (
  match_id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER NOT NULL,
  from_microcluster_id INTEGER NOT NULL,
  to_microcluster_id INTEGER NOT NULL,
  from_visit_id INTEGER NOT NULL,
  to_visit_id INTEGER NOT NULL,
  lens_bucket_same INTEGER NOT NULL,
  visit_delta INTEGER NOT NULL,
  cosine REAL NOT NULL,
  rank_from INTEGER NOT NULL,
  rank_to INTEGER NOT NULL,
  mutual_nn INTEGER NOT NULL,
  ratio_best_to_second REAL,
  accepted INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(project_id) REFERENCES project(project_id)
);
CREATE INDEX IF NOT EXISTS idx_microcluster_match_from ON microcluster_match(from_microcluster_id);
CREATE INDEX IF NOT EXISTS idx_microcluster_match_to ON microcluster_match(to_microcluster_id);
CREATE INDEX IF NOT EXISTS idx_microcluster_match_project_cosine ON microcluster_match(project_id, cosine);
"""
