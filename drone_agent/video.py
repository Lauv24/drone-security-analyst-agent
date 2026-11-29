"""Real video ingestion: sample frames from an mp4 (or a folder of images) and attach telemetry.

Public drone clips don't come with synchronised telemetry, so we synthesise it: the clip
is mapped onto the patrol route (the drone "flies" the route over the clip's duration)
starting at a configurable clock time. With a real dock the SRT/MAVLink telemetry
stream would be joined by timestamp instead - the rest of the pipeline is identical.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

from .models import Frame, Telemetry
from .site import Site

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_frames(video: str | Path, out_dir: str | Path, every_s: float = 2.0, max_frames: int = 60,
                   max_side: int = 768) -> list[tuple[Path, float]]:
    """Return [(jpg_path, t_seconds)]. Accepts a video file or a directory of images."""
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if video.is_dir():
        imgs = sorted(p for p in video.iterdir() if p.suffix.lower() in IMG_EXT)[:max_frames]
        return [(p, i * every_s) for i, p in enumerate(imgs)]
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * every_s)))
    out = []
    for idx in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)))
        p = out_dir / f"{video.stem}_{idx:06d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append((p, idx / fps))
        if len(out) >= max_frames:
            break
    cap.release()
    return out


def video_frames(video: str | Path, site: Site, start: datetime, every_s: float = 2.0, max_frames: int = 60,
                 first_id: int = 100_000, mission_id: str = "VID-001", zones: list[str] | None = None) -> Iterator[Frame]:
    samples = extract_frames(video, Path("data/video_frames") / Path(video).stem, every_s, max_frames)
    route = zones or site.patrol_route
    per_zone = max(1, len(samples) // len(route))
    for i, (path, t) in enumerate(samples):
        zone = site.zone(route[min(i // per_zone, len(route) - 1)])
        x, y = zone.center
        ts = start + timedelta(seconds=t)
        lat, lon = site.to_latlon(x, y)
        night = ts.hour >= 18 or ts.hour < 6
        tel = Telemetry(timestamp=ts, lat=lat, lon=lon, x_m=x, y_m=y, altitude_m=35.0, battery_pct=max(20, 100 - i * 0.5),
                        mission_id=mission_id, waypoint=zone.id, camera="ir" if night else "rgb")
        yield Frame(frame_id=first_id + i, timestamp=ts, description="", image_path=Path(path).as_posix(), source="video", telemetry=tel)
