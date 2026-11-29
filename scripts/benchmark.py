"""Scalability benchmark: N days of 15-minute patrols with background traffic.

    python scripts/benchmark.py --days 4 --embedder hash      (~11k frames)

Writes docs/benchmark_results.json and prints a markdown table for the report.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from drone_agent.embeddings import get_embedder  # noqa: E402
from drone_agent.index import FrameIndex  # noqa: E402
from drone_agent.pipeline import SecurityPipeline  # noqa: E402
from drone_agent.simulator import PatrolSimulator  # noqa: E402
from drone_agent.site import Site  # noqa: E402


def timed(fn, n=20):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 2), round(max(ts), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=4)
    ap.add_argument("--patrol-minutes", type=int, default=15)
    ap.add_argument("--traffic", type=float, default=0.3)
    ap.add_argument("--embedder", default="hash")
    a = ap.parse_args()

    site = Site.load()
    frames = list(PatrolSimulator(site, seed=3, patrol_minutes=a.patrol_minutes, extra_traffic=a.traffic).frames(hours=24 * a.days))
    db = ROOT / "data" / "benchmark.db"
    emb = get_embedder(a.embedder)
    pipe = SecurityPipeline(site, FrameIndex(db, reset=True), embedder=emb)
    lat = []
    t0 = time.perf_counter()
    for f in frames:
        lat.append(pipe.process(f).latency_ms)
    pipe.finish()
    total = time.perf_counter() - t0
    idx = pipe.index
    res = {
        "frames": len(frames), "days": a.days, "embedder": emb.name, "total_s": round(total, 1),
        "throughput_fps": round(len(frames) / total, 1),
        "per_frame_ms_p50": round(statistics.median(lat), 3),
        "per_frame_ms_p99": round(sorted(lat)[int(len(lat) * 0.99)], 3),
        "index": idx.stats(), "db_mb": round(db.stat().st_size / 1e6, 2),
        "query_ms (median, max)": {
            "find_objects('truck')": timed(lambda: idx.find_objects("truck")),
            "find_objects(person, 22:00-02:00)": timed(lambda: idx.find_objects("person", start="22:00", end="02:00")),
            "alerts(high)": timed(lambda: idx.alerts("high")),
            "fts('hoodie gate')": timed(lambda: idx.text_search("hoodie gate")),
            "semantic('someone lurking at the gate')": timed(lambda: idx.semantic_search("someone lurking at the gate", emb), 5),
            "hybrid('smoke near shed')": timed(lambda: idx.hybrid_search("smoke near shed", emb), 5),
        },
        "briefing_chars": len(pipe.memory.briefing(4000)),
        "memory_blocks": len(pipe.memory.blocks),
    }
    out = ROOT / "docs" / "benchmark_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
