"""Command line interface:  python -m drone_agent <command> --help"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()
SEV_STYLE = {"critical": "bold white on red", "high": "bold red", "medium": "yellow", "low": "cyan", "info": "dim"}


def _print_result(res, show_frames: bool):
    f = res.frame
    t = f.telemetry
    if show_frames:
        console.print(f"[dim]#{f.frame_id:05d} {f.timestamp:%H:%M:%S} {t.mission_id} {res.zone:<16} "
                      f"alt {t.altitude_m:>4.1f}m bat {t.battery_pct:>5.1f}%[/dim]  {res.caption[:110]}")
    for e in res.events:
        console.print(f"[green]LOG[/green]   {e.message}")
    for a in res.alerts:
        console.print(f"[{SEV_STYLE[a.severity]}]ALERT {a.severity.upper():8}[/] {a.message}")
        if a.recommendation:
            console.print(f"        [dim]-> {a.recommendation}[/dim]")


def cmd_simulate(a):
    from .simulator import PatrolSimulator, write_jsonl
    from .site import Site
    sim = PatrolSimulator(Site.load(), seed=a.seed, patrol_minutes=a.patrol_minutes, extra_traffic=a.extra_traffic)
    n = write_jsonl(sim.frames(hours=a.hours), a.out)
    console.print(f"[bold]Simulated {n} frames[/bold] -> {a.out}")


def cmd_run(a):
    from .embeddings import get_embedder
    from .index import FrameIndex
    from .pipeline import SecurityPipeline
    from .simulator import read_jsonl
    from .site import Site
    emb = None if a.embedder == "none" else get_embedder(a.embedder)
    idx = FrameIndex(a.db, reset=True)
    pipe = SecurityPipeline(Site.load(), idx, embedder=emb)
    t0 = time.perf_counter()
    n = 0
    for fr in read_jsonl(a.input):
        res = pipe.process(fr)
        _print_result(res, a.show_frames)
        if a.delay:
            time.sleep(a.delay)
        n += 1
    pipe.finish()
    dt = time.perf_counter() - t0
    console.print(f"\n[bold]Processed {n} frames in {dt:.1f}s ({n / dt:.0f} fps)[/bold]  index -> {a.db}")
    console.print(idx.stats())


def cmd_query(a):
    from .embeddings import embedder_for_index
    from .index import FrameIndex
    idx = FrameIndex(a.db)
    if a.alerts:
        rows = idx.alerts(a.min_severity, a.start, a.end)
        tb = Table("time", "severity", "message", "frame")
        for r in rows:
            tb.add_row(r["ts"][11:16], f"[{SEV_STYLE[r['severity']]}]{r['severity']}[/]", r["message"], str(r["frame_id"]))
        console.print(tb)
        return
    if a.semantic or a.text:
        q = a.semantic or a.text
        rows = idx.hybrid_search(q, embedder_for_index(idx), k=a.limit) if a.semantic else idx.text_search(q, a.limit)
        tb = Table("frame", "time", "zone", "caption")
        for r in rows:
            tb.add_row(str(r["frame_id"]), r["ts"][11:16], r["zone"] or "", r["caption"][:100])
        console.print(tb)
        return
    rows = idx.find_objects(a.object, zone=a.zone, start=a.start, end=a.end, limit=a.limit)
    tb = Table("time", "frame", "zone", "object", "track", "visit", "action")
    for r in rows:
        tb.add_row(r["ts"][11:16], str(r["frame_id"]), r["zone"], r["name"], r["track_id"], str(r["visit_no"]), r["action"] or r["state"] or "")
    console.print(tb)
    console.print(f"{len(rows)} detections")


def cmd_ask(a):
    from .agent import SecurityAgent
    from .embeddings import embedder_for_index
    from .index import FrameIndex
    idx = FrameIndex(a.db)
    agent = SecurityAgent(idx, embedder=embedder_for_index(idx), offline=a.offline)
    console.print(f"[dim]agent mode: {agent.mode}[/dim]")
    qs = [" ".join(a.question)] if a.question else None
    while True:
        q = qs.pop(0) if qs else (None if a.question else console.input("[bold cyan]you> [/]"))
        if not q or q.strip().lower() in ("exit", "quit"):
            break
        ans = agent.ask(q)
        if agent.last_trace:
            console.print(f"[dim]tools: {' -> '.join(agent.last_trace)}[/dim]")
        console.print(f"[bold green]agent>[/] {ans}\n")
        if a.question:
            break


def cmd_summary(a):
    from .index import FrameIndex
    from .summary import recommendations, video_summary
    idx = FrameIndex(a.db)
    console.print("[bold]One-sentence summary[/bold]")
    console.print(video_summary(idx, use_llm=not a.offline))
    console.print("\n[bold]Recommendations[/bold]")
    for r in recommendations(idx, use_llm=not a.offline):
        console.print(f" - {r}")


def cmd_rule(a):
    from .index import FrameIndex
    from .rules_nl import backtest, rule_from_text, rule_to_yaml
    from .site import Site
    site = Site.load()
    rule = rule_from_text(" ".join(a.text), site)
    console.print("[bold]Generated rule[/bold]")
    console.print(rule_to_yaml(rule))
    hits = backtest(rule, FrameIndex(a.db), site)
    console.print(f"[bold]Backtest on indexed day: {len(hits)} alert(s)[/bold]")
    for h in hits[:20]:
        console.print(f" {h['time']}  {h['message']}  (frame {h['frame_id']})")


def cmd_video(a):
    from .embeddings import get_embedder
    from .index import FrameIndex
    from .perception import get_perceiver
    from .pipeline import SecurityPipeline
    from .site import Site
    from .video import video_frames
    site = Site.load()
    start = datetime.combine(datetime(2026, 11, 28).date(), datetime.strptime(a.start, "%H:%M").time())
    emb = None if a.embedder == "none" else get_embedder(a.embedder)
    pipe = SecurityPipeline(site, FrameIndex(a.db, reset=not a.append), perceiver=get_perceiver(a.perceiver), embedder=emb)
    last = pipe.index.db.execute("SELECT MAX(frame_id) FROM frames").fetchone()[0]
    first_id = (last + 1) if last else 100_000
    for fr in video_frames(a.video, site, start, a.every, a.max_frames, first_id=first_id,
                           mission_id=f"VID-{Path(a.video).stem}", zones=a.zones.split(",") if a.zones else None):
        res = pipe.process(fr)
        console.print(f"[dim]{fr.timestamp:%H:%M:%S} {res.zone:<14}[/dim] {Path(fr.image_path).name}: {res.caption[:150]}")
        _print_result(res, False)
    pipe.finish()
    p = pipe.perceiver
    if hasattr(p, "calls"):
        console.print(f"[dim]VLM calls: {p.calls}, cache hits: {p.cache_hits}[/dim]")
    console.print(pipe.index.stats())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="drone_agent", description="Drone Security Analyst Agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="generate a simulated patrol day (telemetry + text frames)")
    s.add_argument("--out", default="data/sim_day.jsonl")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--hours", type=float, default=24)
    s.add_argument("--patrol-minutes", type=int, default=30)
    s.add_argument("--extra-traffic", type=float, default=0.0, help="probability of random background objects per zone")
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("run", help="stream frames through the pipeline and build the index")
    s.add_argument("--input", default="data/sim_day.jsonl")
    s.add_argument("--db", default="data/index.db")
    s.add_argument("--embedder", default="auto", choices=["auto", "clip", "hash", "none"])
    s.add_argument("--show-frames", action="store_true")
    s.add_argument("--delay", type=float, default=0.0, help="seconds between frames (demo playback)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("query", help="query the frame index")
    s.add_argument("--db", default="data/index.db")
    s.add_argument("--object", help="truck / person / blue / hoodie / plate ...")
    s.add_argument("--zone")
    s.add_argument("--start", help="HH:MM")
    s.add_argument("--end", help="HH:MM")
    s.add_argument("--text", help="keyword (FTS5) search")
    s.add_argument("--semantic", help="hybrid semantic search")
    s.add_argument("--alerts", action="store_true")
    s.add_argument("--min-severity", default="low")
    s.add_argument("--limit", type=int, default=50)
    s.add_argument("--embedder", default="auto", choices=["auto", "clip", "hash"])
    s.set_defaults(fn=cmd_query)

    s = sub.add_parser("ask", help="ask the security agent (interactive if no question)")
    s.add_argument("question", nargs="*")
    s.add_argument("--db", default="data/index.db")
    s.add_argument("--embedder", default="auto", choices=["auto", "clip", "hash"])
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("summary", help="one-sentence summary + recommendations")
    s.add_argument("--db", default="data/index.db")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_summary)

    s = sub.add_parser("rule", help="create a rule from plain English and backtest it")
    s.add_argument("text", nargs="+")
    s.add_argument("--db", default="data/index.db")
    s.set_defaults(fn=cmd_rule)

    s = sub.add_parser("video", help="analyse a real video / image folder with a VLM")
    s.add_argument("video")
    s.add_argument("--perceiver", default="gemini", choices=["gemini", "local"])
    s.add_argument("--db", default="data/video_index.db")
    s.add_argument("--start", default="12:00", help="clock time of first frame HH:MM")
    s.add_argument("--every", type=float, default=2.0, help="sample every N seconds")
    s.add_argument("--max-frames", type=int, default=30)
    s.add_argument("--zones", help="comma separated zone ids to map the clip onto")
    s.add_argument("--embedder", default="auto", choices=["auto", "clip", "hash", "none"])
    s.add_argument("--append", action="store_true")
    s.set_defaults(fn=cmd_video)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
