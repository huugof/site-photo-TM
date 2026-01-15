# Photo Vector Time Machine (MVP)

This is a local-first MVP for building "vantage tracks" across construction site visits. It scans visit folders, clusters photos into microclusters, matches those clusters across nearby visits, and serves a simple desktop UI to scrub over time.

## Requirements

- Python 3.10+
- macOS/Linux recommended

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Folder Input Format

Your project root should contain visit folders, each prefixed with a 6-digit date code:

```
/Your/Project/Root
  260115_visitA/
    IMG_0001.JPG
    IMG_0002.JPG
  260122_visitB/
    IMG_0101.JPG
```

The folder name prefix (`YYMMDD`) is used as the visit date and as fallback for missing EXIF timestamps.

## Commands

### Index
Ingest photos, compute embeddings, and build microclusters:

```bash
photo-vector index --project demo --root "/Your/Project/Root"
```

Optional:
- `--model` (default `ViT-B-32`)
- `--reindex` to delete existing DB and vectors

### Cluster
Match microclusters across nearby visits and build tracks:

```bash
photo-vector cluster --project demo
```

Optional threshold tuning:

```bash
photo-vector cluster --project demo \
  --topk 25 \
  --ratio 1.06 \
  --same-accept 0.30 \
  --cross-accept 0.34 \
  --visit-window 3 \
  --max-days 21
```

### Serve
Start the local web UI:

```bash
photo-vector serve --project demo --port 5173
```

Open: `http://localhost:5173`

## Threshold Tuning

- `--ratio`: Higher values reject ambiguous matches. If you see incorrect links, increase this.
- `--same-accept` / `--cross-accept`: Minimum cosine similarity for acceptance. Increase to reduce false positives.
- `--visit-window` / `--max-days`: Controls how far across visits we attempt matching.

## Debug Reports

Reports are written under `data/<project>/reports/`:

- `match_score_hist.json`: Histogram of accepted match cosine scores.
- `track_length_hist.json`: Distribution of track lengths.
- `ambiguous_matches.json`: Examples that failed the ratio test (potential ambiguities).

Interpretation tips:
- If `track_length_hist.json` shows many 1-length tracks, thresholds may be too strict.
- If `match_score_hist.json` is heavily in low bins (0.2–0.3), consider raising thresholds or improving photo consistency.
- Use `ambiguous_matches.json` to review borderline cases.

## Testing With a Subset

Create a small folder with 2–3 visit directories and 30–50 photos to validate the pipeline quickly:

```bash
mkdir -p /tmp/photo-test
cp -R /Your/Project/Root/260115_* /tmp/photo-test/
cp -R /Your/Project/Root/260122_* /tmp/photo-test/
photo-vector index --project test --root /tmp/photo-test
photo-vector cluster --project test
photo-vector serve --project test
```

## Notes

- Embeddings are computed locally using OpenCLIP on CPU by default.
- Vectors are stored in `data/<project>/vectors.bin` with offsets in SQLite for speed.
- Pinned tracks are supported via the UI ("Pin From This Photo").

## TODO (Next Iterations)

- Add manual track merge/split tools with persistent constraints.
- Add an ambiguity review queue to accept/reject borderline matches.
- Allow track extension using weaker matches once a track is established.
