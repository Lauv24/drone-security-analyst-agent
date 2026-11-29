"""Turn per-badge voice recordings into clean voiceover tracks for the demo videos.

    python scripts/voice_pipeline.py match      # transcripts.json -> mapping.json (which clip is which badge)
    python scripts/voice_pipeline.py clean      # cut fillers / stutters / long pauses, denoise -> clean/<sid>.wav + durations.json
    python scripts/make_videos.py               # re-render, every segment sized to its voice clip
    python scripts/voice_pipeline.py mux        # place clips at their segment starts -> videos/final/videoN_voiceover.mp4

Only the speaker's own recorded audio is used: parts are removed, nothing is synthesised.
"""
from __future__ import annotations

import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOICE = ROOT / "my_notes" / "voice"
CLEAN = VOICE / "clean"
FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 48000
LEAD, TAIL = 0.5, 0.8          # silence before / after each clip inside its segment
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "hmm", "mm", "ah", "er", "erm", "eh"}


def script_parts() -> dict[str, str]:
    md = (ROOT / "my_notes" / "VOICEOVER_TIMED.md").read_text(encoding="utf-8")
    parts = {}
    for m in re.finditer(r"\*\*\[(\d+\.\d+)\][^\n]*\*\*\n(.*?)(?=\n\*\*\[|\n---|\n## |\Z)", md, re.S):
        parts[m.group(1)] = " ".join(m.group(2).split())
    return parts


def norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def load_audio(path: Path) -> np.ndarray:
    raw = subprocess.run([FF, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def write_wav(path: Path, a: np.ndarray, filters: str | None = None):
    cmd = [FF, "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-"]
    if filters:
        cmd += ["-af", filters]
    cmd += ["-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(path)]
    subprocess.run(cmd, input=a.astype(np.float32).tobytes(), check=True)


# ------------------------------------------------------------------ match
def match(transcripts: Path):
    T = json.loads(transcripts.read_text())
    parts = script_parts()
    score = {}
    for f, d in T.items():
        tw = norm_words(d["text"])
        for sid, txt in parts.items():
            score[(f, sid)] = difflib.SequenceMatcher(None, tw, norm_words(txt), autojunk=False).ratio()
    # greedy one-to-one assignment by best score
    mapping, used_f, used_s = {}, set(), set()
    for (f, sid), sc in sorted(score.items(), key=lambda x: -x[1]):
        if f in used_f or sid in used_s or sc < 0.25:
            continue
        mapping[sid] = {"file": f, "score": round(sc, 2)}
        used_f.add(f); used_s.add(sid)
    for sid in parts:
        m = mapping.get(sid)
        print(f"[{sid}]", f"{m['score']:.2f}  {Path(m['file']).name}" if m else "MISSING")
    extra = [f for f in T if f not in used_f]
    for f in extra:
        print("unused:", Path(f).name, "|", T[f]["text"][:100])
    (CLEAN).mkdir(parents=True, exist_ok=True)
    (CLEAN / "mapping.json").write_text(json.dumps(mapping, indent=1))


# ------------------------------------------------------------------ clean
def keep_spans(words, total):
    """Word list -> list of (start, end) audio spans to keep."""
    ws = [dict(w, n=re.sub(r"[^a-z0-9']", "", w["w"].lower())) for w in words]
    drop = set()
    for i, w in enumerate(ws):
        if w["n"] in FILLERS or not w["n"]:
            drop.add(i)
    # repeated words / short phrases said twice in a row ("the the", "between, uh, between") -> keep the second take
    idx = [i for i in range(len(ws)) if i not in drop]
    for n in (3, 2, 1):
        k = 0
        while k + 2 * n <= len(idx):
            a = [ws[idx[j]]["n"] for j in range(k, k + n)]
            b = [ws[idx[j]]["n"] for j in range(k + n, k + 2 * n)]
            if a == b and not any(idx[j] in drop for j in range(k, k + 2 * n)):
                drop.update(idx[j] for j in range(k, k + n))
                k += n
            else:
                k += 1
    kept = [w for i, w in enumerate(ws) if i not in drop]
    if not kept:
        return [(0, total)], 0
    spans = []
    for w in kept:
        s, e = max(0, w["s"] - 0.06), min(total, w["e"] + 0.08)
        if spans and s - spans[-1][1] < 0.45:           # natural gap: keep it as recorded
            spans[-1] = (spans[-1][0], e)
        else:
            spans.append((s, e))
    return spans, len(drop)


def has_speech(a: np.ndarray, s: float, e: float) -> bool:
    """True if the audio between s and e is clearly not silence (e.g. a word the transcriber missed)."""
    seg = a[int(s * SR):int(e * SR)]
    if len(seg) < SR // 10:
        return False
    hop = SR // 50
    rms = np.sqrt(np.mean(seg[: len(seg) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    loud = np.percentile(np.sqrt(np.mean(a[: len(a) // hop * hop].reshape(-1, hop) ** 2, axis=1)), 90)
    return np.mean(rms > 0.3 * loud) > 0.25


def merge_speech_gaps(a, spans):
    out = [spans[0]]
    for s, e in spans[1:]:
        if has_speech(a, out[-1][1], s):
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def splice(a: np.ndarray, spans, gap=0.35, fade=0.012):
    spans = merge_speech_gaps(a, spans)
    out, f = [], int(fade * SR)
    ramp = np.linspace(0, 1, f, dtype=np.float32)
    for k, (s, e) in enumerate(spans):
        seg = a[int(s * SR):int(e * SR)].copy()
        if len(seg) > 2 * f:
            seg[:f] *= ramp; seg[-f:] *= ramp[::-1]
        if k:
            out.append(np.zeros(int(gap * SR), np.float32))   # long pause -> short natural pause
        out.append(seg)
    return np.concatenate(out) if out else a


def clean():
    T = json.loads((VOICE / "transcripts.json").read_text())
    mapping = json.loads((CLEAN / "mapping.json").read_text())
    durs = {}
    for sid, m in sorted(mapping.items(), key=lambda x: [int(p) for p in x[0].split(".")]):
        a = load_audio(Path(m["file"]))
        spans, ndrop = keep_spans(T[m["file"]]["words"], len(a) / SR)
        cut = splice(a, spans)
        out = CLEAN / f"{sid}.wav"
        # denoise, remove hum/rumble, gentle de-ess and even loudness
        write_wav(out, cut, "highpass=f=80,lowpass=f=12000,afftdn=nr=12:nf=-40,"
                            "acompressor=threshold=-20dB:ratio=3:attack=10:release=150,"
                            "loudnorm=I=-16:TP=-1.5:LRA=7")
        L = len(cut) / SR
        durs[sid] = round(LEAD + L + TAIL, 2)
        print(f"[{sid}] {len(a) / SR:5.1f}s -> {L:5.1f}s  (removed {ndrop} filler/repeat words)")
    (CLEAN / "durations.json").write_text(json.dumps(durs, indent=1))


# ------------------------------------------------------------------ mux
def mux(which):
    starts = json.loads((CLEAN / "starts.json").read_text())
    final = ROOT / "videos" / "final"
    final.mkdir(parents=True, exist_ok=True)
    for num in which:
        video = ROOT / "videos" / f"video{num}.mp4"
        dur = imageio_ffmpeg.count_frames_and_secs(str(video))[1]
        track = np.zeros(int((dur + 1) * SR), np.float32)
        for sid, t0 in starts.items():
            if not sid.startswith(f"{num}.") or not (CLEAN / f"{sid}.wav").exists():
                continue
            a = load_audio(CLEAN / f"{sid}.wav")
            i = int((t0 + LEAD) * SR)
            track[i:i + len(a)] += a[:max(0, len(track) - i)]
        wav = CLEAN / f"track{num}.wav"
        write_wav(wav, track)
        out = final / f"video{num}_voiceover.mp4"
        subprocess.run([FF, "-v", "error", "-y", "-i", str(video), "-i", str(wav), "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)],
                       check=True)
        print(f"{out.name}  {dur / 60:.1f} min")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "match":
        match(VOICE / "transcripts.json")
    elif cmd == "clean":
        clean()
    elif cmd == "mux":
        mux([int(a) for a in sys.argv[2:]] or [1, 2, 3, 4, 5])
