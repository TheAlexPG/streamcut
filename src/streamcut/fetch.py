"""Bring a finished Twitch broadcast (VOD) into the vault: the video and its chat replay."""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import tracks
from .config import STREAMS_DIR, Settings, StreamDir

GQL = "https://gql.twitch.tv/gql"
# The public id of Twitch's own web player. This is the unofficial route every chat
# downloader uses; Twitch can change it without notice, so a failure here is not fatal.
WEB_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
COMMENTS_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"


def video_id(ref: str) -> str:
    match = re.search(r"(\d{6,})", ref)
    if not match:
        raise ValueError(f"не схоже на запис Twitch: {ref}")
    return match.group(1)


def _comments_page(vod: str, offset: int) -> dict:
    body = json.dumps([{
        "operationName": "VideoCommentsByOffsetOrCursor",
        "variables": {"videoID": vod, "contentOffsetSeconds": offset},
        "extensions": {"persistedQuery": {"version": 1, "sha256Hash": COMMENTS_HASH}},
    }]).encode("utf-8")
    request = urllib.request.Request(GQL, data=body, headers={"Client-Id": WEB_CLIENT_ID,
                                                              "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = json.loads(response.read().decode("utf-8"))
    return (reply[0].get("data") or {}).get("video", {}).get("comments") or {}


def download_chat(vod: str, duration: float) -> list[dict]:
    """The whole chat replay as [{t, user, text, emotes}], t in seconds from the start of the video.
    Pages are requested by time offset (cursor paging is closed to outside clients)."""
    seen: dict[str, dict] = {}
    offset = 0
    while offset <= duration:
        page = _comments_page(vod, offset)
        edges = page.get("edges") or []
        last = offset
        for edge in edges:
            node = edge.get("node") or {}
            fragments = (node.get("message") or {}).get("fragments") or []
            seen[node.get("id") or f"{node.get('contentOffsetSeconds')}-{len(seen)}"] = {
                "t": float(node.get("contentOffsetSeconds") or 0),
                "user": (node.get("commenter") or {}).get("displayName") or "?",
                "text": "".join(f.get("text") or "" for f in fragments),
                "emotes": sum(1 for f in fragments if f.get("emote")),
            }
            last = max(last, int(node.get("contentOffsetSeconds") or 0))
        if not edges or not (page.get("pageInfo") or {}).get("hasNextPage"):
            break
        offset = last if last > offset else offset + 1
    return sorted(seen.values(), key=lambda m: m["t"])


def _ytdlp(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", *args], capture_output=capture)


def vod_info(vod: str) -> dict:
    proc = _ytdlp("--dump-json", "--skip-download", f"https://www.twitch.tv/videos/{vod}", capture=True)
    if proc.returncode != 0:
        raise RuntimeError(f"не вдалося прочитати запис {vod}: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return json.loads(proc.stdout.decode("utf-8", errors="replace"))


def attach_chat(stream: StreamDir, vod: str) -> int | None:
    """Download the chat replay into chat.json. Returns the message count, or None if Twitch refused."""
    duration = stream.read("stream.json")["duration"]
    try:
        messages = download_chat(vod, duration)
    except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        print(f"чат запису не завантажився ({exc}); розбір піде без нього", file=sys.stderr)
        return None
    stream.write("chat.json", messages)
    return len(messages)


def fetch(settings: Settings, ref: str, title: str | None = None) -> StreamDir:
    vod = video_id(ref)
    info = vod_info(vod)
    started = dt.datetime.fromtimestamp(info.get("timestamp") or 0) if info.get("timestamp") else dt.datetime.now()
    channel = (info.get("uploader_id") or info.get("uploader") or "").lower()
    name = f"{started:%Y-%m-%d} {title or channel or 'стрім'} {vod}"
    stream = StreamDir(settings.vault / STREAMS_DIR / name).ensure()
    target = stream.file("source.mp4")
    if not target.exists():
        proc = _ytdlp("--no-progress", "-N", "12", "-f", "best", "-o", str(target), f"https://www.twitch.tv/videos/{vod}")
        if proc.returncode != 0 or not target.exists():
            raise RuntimeError("завантаження запису не вдалося")
    chapters = [c.get("title") for c in info.get("chapters") or [] if c.get("title")]
    tracks.register(stream, target, {
        "title": info.get("title") or name, "date": f"{started:%Y-%m-%d}", "channel": channel,
        "game": chapters[0] if chapters else None, "twitch_vod": vod,
        "games_by_time": [{"start": c.get("start_time"), "end": c.get("end_time"), "game": c.get("title")}
                          for c in info.get("chapters") or []],
    })
    attach_chat(stream, vod)
    return stream
