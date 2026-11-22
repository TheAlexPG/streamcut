"""Record a live Twitch stream for a while, together with its chat."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import media, tracks
from .chat_live import capture
from .config import STREAMS_DIR, Settings, StreamDir


def _streamlink(*args: str, capture_output: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "streamlink", *args], capture_output=capture_output)


def live_info(channel: str) -> dict:
    """Title and game of the stream that is live right now; raises if the channel is offline."""
    proc = _streamlink("--json", f"https://www.twitch.tv/{channel}", capture_output=True)
    info = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
    if info.get("error") or "streams" not in info:
        raise RuntimeError(f"канал {channel} зараз не в ефірі ({info.get('error', 'немає потоку')})")
    return info.get("metadata") or {}


def record(settings: Settings, channel: str, minutes: float, title: str | None = None) -> StreamDir:
    channel = channel.lower().removeprefix("https://www.twitch.tv/").strip("/")
    meta = live_info(channel)
    now = dt.datetime.now()
    name = f"{now:%Y-%m-%d} {title or channel} {now:%H%M}"
    stream = StreamDir(settings.vault / STREAMS_DIR / name).ensure()
    raw, final = stream.file("source.ts"), stream.file("source.mp4")
    seconds = int(minutes * 60)

    stream.file("record_started_at.txt").write_text(f"{time.time():.3f}", encoding="utf-8")
    chat = threading.Thread(target=capture, args=(channel, stream.file("chat_live.jsonl"), seconds + 20), daemon=True)
    chat.start()
    length = f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    proc = _streamlink("--twitch-disable-ads", "--hls-duration", length, "-o", str(raw),
                       f"https://www.twitch.tv/{channel}", "best")
    if proc.returncode != 0 or not raw.exists():
        raise RuntimeError("запис не вдався (streamlink завершився з помилкою)")
    chat.join(timeout=30)

    # remux to mp4 so later stages can seek precisely; the .ts is only a capture container
    media.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-c", "copy", "-movflags", "+faststart", str(final)])
    raw.unlink()
    tracks.register(stream, final, {"title": meta.get("title") or title or channel, "date": f"{now:%Y-%m-%d}",
                                    "channel": channel, "game": meta.get("category")})
    return stream
