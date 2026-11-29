"""Frame-by-frame index: SQLite (structured + FTS5 full-text) + vector store (embeddings BLOBs).

Query styles supported
* structured: by time range, zone, object category/label/colour/make/plate, track id
* keyword:    FTS5 BM25 over captions ("hoodie gate")
* semantic:   embedding cosine similarity ("someone lurking near the entrance")
* hybrid:     reciprocal-rank fusion of keyword + semantic

Everything is one file (data/index.db) - no server, trivially portable to the drone dock's
edge computer. Schema is documented in docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .models import SEVERITY_RANK, VEHICLE_CANON, Alert, Event, Frame, Observation

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames(
  frame_id INTEGER PRIMARY KEY, ts TEXT, ts_epoch REAL, mission_id TEXT, zone TEXT,
  x REAL, y REAL, lat REAL, lon REAL, altitude REAL, battery REAL, camera TEXT,
  source TEXT, image_path TEXT, description TEXT, caption TEXT, perceiver TEXT, n_objects INTEGER);
CREATE INDEX IF NOT EXISTS ix_frames_ts ON frames(ts_epoch);
CREATE INDEX IF NOT EXISTS ix_frames_zone ON frames(zone);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(caption, frame_id UNINDEXED, tokenize='porter');

CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, ts_epoch REAL, zone TEXT,
  category TEXT, label TEXT, name TEXT, color TEXT, make TEXT, model TEXT, plate TEXT,
  attributes TEXT, action TEXT, state TEXT, confidence REAL,
  track_id TEXT, visit_no INTEGER, dwell_s REAL, known INTEGER, known_name TEXT);
CREATE INDEX IF NOT EXISTS ix_det_ts ON detections(ts_epoch);
CREATE INDEX IF NOT EXISTS ix_det_label ON detections(category, label);
CREATE INDEX IF NOT EXISTS ix_det_track ON detections(track_id);

CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, ts_epoch REAL, frame_id INTEGER, track_id TEXT,
  event_type TEXT, zone TEXT, category TEXT, name TEXT, message TEXT);
CREATE INDEX IF NOT EXISTS ix_ev_ts ON events(ts_epoch);

CREATE TABLE IF NOT EXISTS alerts(
  alert_id TEXT PRIMARY KEY, rule_id TEXT, severity TEXT, sev_rank INTEGER, ts TEXT, ts_epoch REAL,
  zone TEXT, message TEXT, recommendation TEXT, frame_id INTEGER, track_id TEXT);

CREATE TABLE IF NOT EXISTS tracks(
  track_id TEXT PRIMARY KEY, category TEXT, label TEXT, name TEXT, color TEXT, make TEXT, model TEXT,
  plate TEXT, attributes TEXT, first_seen TEXT, last_seen TEXT, visits INTEGER, sightings INTEGER,
  zones TEXT, known_name TEXT);

CREATE TABLE IF NOT EXISTS embeddings(
  frame_id INTEGER PRIMARY KEY, model TEXT, modality TEXT, dim INTEGER, vec BLOB);

CREATE TABLE IF NOT EXISTS summaries(
  scope TEXT, key TEXT, ts_start TEXT, ts_end TEXT, text TEXT, PRIMARY KEY(scope, key));
"""


def _row_dicts(cur) -> list[dict]:
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


class FrameIndex:
    def __init__(self, path: str | Path = "data/index.db", reset: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if reset and self.path.exists():
            self.path.unlink()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._vec_cache = None

    # ================================================================ writes
    def add_frame(self, frame: Frame, zone: str | None, caption: str, perceiver: str, n_objects: int):
        t = frame.telemetry
        self.db.execute(
            "INSERT OR REPLACE INTO frames VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (frame.frame_id, frame.timestamp.isoformat(), frame.timestamp.timestamp(), t.mission_id, zone,
             t.x_m, t.y_m, t.lat, t.lon, t.altitude_m, t.battery_pct, t.camera, frame.source,
             frame.image_path, frame.description, caption, perceiver, n_objects))
        self.db.execute("INSERT INTO frames_fts(caption, frame_id) VALUES(?,?)", (caption, frame.frame_id))

    def add_observations(self, obs: Iterable[Observation]):
        rows = []
        for o in obs:
            d = o.detection
            rows.append((o.frame_id, o.timestamp.isoformat(), o.timestamp.timestamp(), o.zone, d.category,
                         d.canonical_label(), o.name, d.color, d.make, d.model, d.plate, json.dumps(d.attributes),
                         d.action, d.state, d.confidence, o.track_id, o.visit_no, o.dwell_s, int(o.known), o.known_name))
        self.db.executemany("INSERT INTO detections(frame_id,ts,ts_epoch,zone,category,label,name,color,make,model,"
                            "plate,attributes,action,state,confidence,track_id,visit_no,dwell_s,known,known_name)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def add_events(self, events: Iterable[Event]):
        self.db.executemany(
            "INSERT INTO events(ts,ts_epoch,frame_id,track_id,event_type,zone,category,name,message) VALUES(?,?,?,?,?,?,?,?,?)",
            [(e.timestamp.isoformat(), e.timestamp.timestamp(), e.frame_id, e.track_id, e.event_type, e.zone,
              e.category, e.name, e.message) for e in events])

    def add_alerts(self, alerts: Iterable[Alert]):
        self.db.executemany(
            "INSERT OR REPLACE INTO alerts VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [(a.alert_id, a.rule_id, a.severity, SEVERITY_RANK[a.severity], a.timestamp.isoformat(),
              a.timestamp.timestamp(), a.zone, a.message, a.recommendation, a.frame_id, a.track_id) for a in alerts])

    def save_tracks(self, tracks):
        self.db.executemany(
            "INSERT OR REPLACE INTO tracks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(t.track_id, t.category, t.label, t.name, t.color, t.make, t.model, t.plate,
              json.dumps(sorted(t.clothing) + sorted(t.carrying)), t.first_seen.isoformat(), t.last_seen.isoformat(),
              t.visits, t.sightings, json.dumps(t.zones_seen), t.known_name) for t in tracks])

    def add_embeddings(self, frame_ids: list[int], vecs: np.ndarray, model: str, modality: str):
        self.db.executemany("INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?,?)",
                            [(fid, model, modality, vecs.shape[1], v.astype(np.float32).tobytes())
                             for fid, v in zip(frame_ids, vecs)])
        self._vec_cache = None

    def save_summary(self, scope: str, key: str, start: datetime, end: datetime, text: str):
        self.db.execute("INSERT OR REPLACE INTO summaries VALUES(?,?,?,?,?)",
                        (scope, key, start.isoformat(), end.isoformat(), text))

    def commit(self):
        self.db.commit()

    # ================================================================ time helpers
    def day_bounds(self) -> tuple[datetime, datetime] | None:
        r = self.db.execute("SELECT MIN(ts_epoch), MAX(ts_epoch) FROM frames").fetchone()
        if not r or r[0] is None:
            return None
        return datetime.fromtimestamp(r[0]), datetime.fromtimestamp(r[1])

    def resolve_time(self, t: str | datetime | None, is_end: bool = False) -> Optional[float]:
        """Accept ISO datetimes or 'HH:MM' (interpreted within the indexed patrol day)."""
        if t is None or t == "":
            return None
        if isinstance(t, datetime):
            return t.timestamp()
        t = t.strip()
        if len(t) <= 5 and ":" in t:
            b = self.day_bounds()
            base = b[0] if b else datetime.now()
            h, m = map(int, t.split(":"))
            cand = base.replace(hour=h, minute=m, second=59 if is_end else 0, microsecond=0)
            if cand < base - timedelta(minutes=1):
                cand += timedelta(days=1)
            return cand.timestamp()
        return datetime.fromisoformat(t).timestamp()

    # ================================================================ queries
    def frames_between(self, start=None, end=None, zone: str | None = None, limit: int = 500) -> list[dict]:
        q, args = "SELECT * FROM frames WHERE 1=1", []
        s, e = self.resolve_time(start), self.resolve_time(end, True)
        if s is not None:
            q += " AND ts_epoch >= ?"; args.append(s)
        if e is not None:
            q += " AND ts_epoch <= ?"; args.append(e)
        if zone:
            q += " AND zone = ?"; args.append(zone)
        q += " ORDER BY ts_epoch LIMIT ?"; args.append(limit)
        return _row_dicts(self.db.execute(q, args))

    def find_objects(self, term: str | None = None, category: str | None = None, zone: str | None = None,
                     start=None, end=None, known: bool | None = None, limit: int = 300) -> list[dict]:
        q = ("SELECT d.ts, d.frame_id, d.zone, d.category, d.label, d.name, d.color, d.make, d.model, d.plate, "
             "d.action, d.state, d.track_id, d.visit_no, d.known_name, f.caption FROM detections d "
             "JOIN frames f USING(frame_id) WHERE 1=1")
        args: list = []
        if term:
            t = term.lower().strip().rstrip("s") if term.lower() not in ("bus",) else term.lower()
            if t in ("person", "people", "vehicle", "animal", "hazard", "structure"):
                category = category or ("person" if t == "people" else t)
            elif t in VEHICLE_CANON:
                q += " AND d.label = ?"; args.append(VEHICLE_CANON[t])
            else:
                like = f"%{term.lower()}%"
                q += (" AND (lower(d.name) LIKE ? OR lower(d.label) LIKE ? OR lower(d.color) LIKE ? OR lower(d.make) LIKE ?"
                      " OR lower(d.model) LIKE ? OR lower(d.plate) LIKE ? OR lower(d.attributes) LIKE ? OR lower(d.action) LIKE ?)")
                args += [like] * 8
        if category:
            q += " AND d.category = ?"; args.append(category)
        if zone:
            q += " AND d.zone = ?"; args.append(zone)
        s, e = self.resolve_time(start), self.resolve_time(end, True)
        if s is not None:
            q += " AND d.ts_epoch >= ?"; args.append(s)
        if e is not None:
            q += " AND d.ts_epoch <= ?"; args.append(e)
        if known is not None:
            q += " AND d.known = ?"; args.append(int(known))
        q += " ORDER BY d.ts_epoch LIMIT ?"; args.append(limit)
        return _row_dicts(self.db.execute(q, args))

    def text_search(self, query: str, limit: int = 20) -> list[dict]:
        terms = [w for w in "".join(c if c.isalnum() else " " for c in query).split() if len(w) > 1]
        if not terms:
            return []
        fts_q = " OR ".join(terms)
        cur = self.db.execute(
            "SELECT f.frame_id, f.ts, f.zone, f.caption, bm25(frames_fts) AS score FROM frames_fts "
            "JOIN frames f ON f.frame_id = frames_fts.frame_id WHERE frames_fts MATCH ? ORDER BY score LIMIT ?",
            (fts_q, limit))
        return _row_dicts(cur)

    def _vectors(self):
        if self._vec_cache is None:
            rows = self.db.execute("SELECT frame_id, modality, vec FROM embeddings").fetchall()
            if not rows:
                self._vec_cache = ([], [], np.zeros((0, 1), np.float32))
            else:
                ids = [r[0] for r in rows]
                mods = [r[1] for r in rows]
                mat = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
                self._vec_cache = (ids, mods, mat)
        return self._vec_cache

    def semantic_search(self, query: str, embedder, k: int = 10, start=None, end=None) -> list[dict]:
        ids, mods, mat = self._vectors()
        if not ids:
            return []
        qv = embedder.embed_texts([query])[0]
        if qv.shape[0] != mat.shape[1]:
            return []
        sims = mat @ qv
        s, e = self.resolve_time(start), self.resolve_time(end, True)
        order = np.argsort(-sims)
        out = []
        for i in order:
            fr = self.db.execute("SELECT frame_id, ts, ts_epoch, zone, caption, image_path FROM frames WHERE frame_id=?",
                                 (ids[i],)).fetchone()
            if fr is None or (s and fr[2] < s) or (e and fr[2] > e):
                continue
            out.append({"frame_id": fr[0], "ts": fr[1], "zone": fr[3], "caption": fr[4], "image_path": fr[5],
                        "modality": mods[i], "score": round(float(sims[i]), 4)})
            if len(out) >= k:
                break
        return out

    def hybrid_search(self, query: str, embedder=None, k: int = 10, rrf_k: int = 60) -> list[dict]:
        """Reciprocal Rank Fusion of BM25 keyword hits and embedding hits."""
        lists = [self.text_search(query, 50)]
        if embedder is not None:
            lists.append(self.semantic_search(query, embedder, 50))
        scores: dict[int, float] = {}
        rows: dict[int, dict] = {}
        for lst in lists:
            for rank, r in enumerate(lst):
                scores[r["frame_id"]] = scores.get(r["frame_id"], 0) + 1.0 / (rrf_k + rank + 1)
                rows.setdefault(r["frame_id"], r)
        best = sorted(scores, key=lambda f: -scores[f])[:k]
        return [{**rows[f], "rrf": round(scores[f], 5)} for f in best]

    def alerts(self, min_severity: str = "info", start=None, end=None, limit: int = 200) -> list[dict]:
        q, args = "SELECT * FROM alerts WHERE sev_rank >= ?", [SEVERITY_RANK.get(min_severity, 0)]
        s, e = self.resolve_time(start), self.resolve_time(end, True)
        if s is not None:
            q += " AND ts_epoch >= ?"; args.append(s)
        if e is not None:
            q += " AND ts_epoch <= ?"; args.append(e)
        q += " ORDER BY ts_epoch LIMIT ?"; args.append(limit)
        return _row_dicts(self.db.execute(q, args))

    def events(self, start=None, end=None, zone=None, event_type=None, limit: int = 500) -> list[dict]:
        q, args = "SELECT * FROM events WHERE 1=1", []
        s, e = self.resolve_time(start), self.resolve_time(end, True)
        if s is not None:
            q += " AND ts_epoch >= ?"; args.append(s)
        if e is not None:
            q += " AND ts_epoch <= ?"; args.append(e)
        if zone:
            q += " AND zone = ?"; args.append(zone)
        if event_type:
            q += " AND event_type = ?"; args.append(event_type)
        q += " ORDER BY ts_epoch LIMIT ?"; args.append(limit)
        return _row_dicts(self.db.execute(q, args))

    def tracks(self, term: str | None = None, category: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM tracks WHERE 1=1", []
        if term:
            like = f"%{term.lower()}%"
            q += " AND (lower(name) LIKE ? OR lower(label) LIKE ? OR lower(plate) LIKE ? OR lower(attributes) LIKE ? OR lower(color) LIKE ?)"
            args += [like] * 5
        if category:
            q += " AND category = ?"; args.append(category)
        return _row_dicts(self.db.execute(q + " ORDER BY first_seen", args))

    def track_timeline(self, track_id: str) -> list[dict]:
        return _row_dicts(self.db.execute(
            "SELECT ts, zone, frame_id, visit_no, action, state FROM detections WHERE track_id=? ORDER BY ts_epoch", (track_id,)))

    def summaries(self, scope: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM summaries", []
        if scope:
            q += " WHERE scope = ?"; args.append(scope)
        return _row_dicts(self.db.execute(q + " ORDER BY ts_start", args))

    def frame(self, frame_id: int) -> dict | None:
        r = _row_dicts(self.db.execute("SELECT * FROM frames WHERE frame_id=?", (frame_id,)))
        return r[0] if r else None

    def stats(self) -> dict:
        one = lambda q: self.db.execute(q).fetchone()[0]
        return {"frames": one("SELECT COUNT(*) FROM frames"), "detections": one("SELECT COUNT(*) FROM detections"),
                "tracks": one("SELECT COUNT(*) FROM tracks"), "events": one("SELECT COUNT(*) FROM events"),
                "alerts": one("SELECT COUNT(*) FROM alerts"), "embeddings": one("SELECT COUNT(*) FROM embeddings"),
                "missions": one("SELECT COUNT(DISTINCT mission_id) FROM frames")}
