"""Scalability: 3 patrol days with random background traffic (~3k frames)."""
import time

from drone_agent.embeddings import HashEmbedder
from drone_agent.index import FrameIndex
from drone_agent.pipeline import SecurityPipeline
from drone_agent.simulator import PatrolSimulator


def test_three_days_with_traffic(site, tmp_path):
    frames = list(PatrolSimulator(site, seed=11, extra_traffic=0.3).frames(hours=72))
    assert len(frames) > 2900
    pipe = SecurityPipeline(site, FrameIndex(tmp_path / "big.db", reset=True), embedder=HashEmbedder())
    t0 = time.perf_counter()
    pipe.run(frames)
    fps = len(frames) / (time.perf_counter() - t0)
    print(f"throughput: {fps:.0f} frames/s, stats={pipe.index.stats()}")
    assert fps > 100                                   # far above a drone's ~1 analysed frame/s

    t0 = time.perf_counter()
    for _ in range(20):
        pipe.index.find_objects("person", start="22:00", end="02:00")
    q_ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"structured query: {q_ms:.1f} ms")
    assert q_ms < 100
    assert len(pipe.memory.briefing(4000)) <= 4000      # context stays bounded as history grows
