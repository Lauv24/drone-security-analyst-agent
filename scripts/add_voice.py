"""Merge a voice recording onto a rendered demo video.

    python scripts/add_voice.py 1 "C:/path/to/voice1.m4a"      -> videos/final/video1_voiceover.mp4

If the voice is longer than the video, the last frame is held; if shorter, the video keeps playing silently.
Light audio clean-up: high-pass (removes hum), loudness normalisation.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
FF = imageio_ffmpeg.get_ffmpeg_exe()


def duration(path: Path) -> float:
    out = subprocess.run([FF, "-i", str(path)], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def main(num: int, voice: str):
    video = ROOT / "videos" / f"video{num}.mp4"
    voice_p = Path(voice)
    out = ROOT / "videos" / "final" / f"video{num}_voiceover.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    dv, da = duration(video), duration(voice_p)
    total = max(dv, da) + 0.5
    cmd = [FF, "-y", "-i", str(video), "-i", str(voice_p),
           "-filter_complex",
           f"[0:v]tpad=stop_mode=clone:stop_duration={max(0, da - dv) + 1:.2f}[v];"
           f"[1:a]highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11,apad[a]",
           "-map", "[v]", "-map", "[a]", "-t", f"{total:.2f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"video {dv:.0f}s + voice {da:.0f}s -> {out} ({total:.0f}s)")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
