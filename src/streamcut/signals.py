"""Stage 3: non-speech signals on one time grid: voice loudness and chat activity.

Everything is reduced to fixed bins (10 s) and expressed as "how unusual is this
bin for this stream" (a robust z-score), so that a quiet streamer and a loud one,
a busy chat and a sleepy one are judged against themselves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import media
from .config import StreamDir
from .transcribe import speech_wav

BIN = 10.0
CHAT_LAG = 10.0  # viewers react and type some seconds after the thing happened
MIN_CHAT_MESSAGES = 30  # below this the chat track is too thin to mean anything


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    scale = 1.4826 * mad if mad > 0 else (values.std() or 1.0)
    return (values - median) / scale


def loudness_bins(samples: np.ndarray, duration: float, words: list[dict]) -> np.ndarray:
    """How loud the streamer was in each bin: peak loudness (95th percentile, dB) of the
    moments when words are being said. Bins with under half a second of speech are NaN,
    so game music on its own never counts as the streamer raising his voice."""
    frame = media.SAMPLE_RATE // 20  # 50 ms
    usable = (samples.size // frame) * frame
    rms = np.sqrt(np.mean(np.square(samples[:usable].reshape(-1, frame)), axis=1)) if usable else np.zeros(0)
    db = 20 * np.log10(np.maximum(rms, 1e-7))
    spoken = np.zeros(db.size, dtype=bool)
    for w in words:
        spoken[int(w["start"] * 20): int(w["end"] * 20) + 1] = True
    per_bin = int(BIN * 20)
    count = max(1, int(np.ceil(duration / BIN)))
    out = np.full(count, np.nan)
    for i in range(count):
        chunk = db[i * per_bin:(i + 1) * per_bin][spoken[i * per_bin:(i + 1) * per_bin]]
        if chunk.size >= 10:
            out[i] = np.percentile(chunk, 95)
    return out


def voice_z(loud: np.ndarray) -> np.ndarray:
    """Z-score among the bins that have speech; bins without speech get 0."""
    z = np.zeros(loud.size)
    has = ~np.isnan(loud)
    if has.sum() >= 5 and loud[has].std() > 0:
        z[has] = (loud[has] - loud[has].mean()) / loud[has].std()
    return z


def normalise_live_chat(stream: StreamDir) -> list[dict] | None:
    """Turn a wall-clock chat capture into video-relative seconds (data/chat.json)."""
    live = stream.file("chat_live.jsonl")
    started = stream.file("record_started_at.txt")
    if not live.exists() or not started.exists():
        return None
    start = float(started.read_text().strip())
    messages = []
    for line in live.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages.append({"t": round(record["t"] - start, 2), "user": record["user"],
                         "text": record["text"], "emotes": record.get("emotes", 0)})
    stream.write("chat.json", messages)
    return messages


def chat_bins(messages: list[dict], duration: float) -> tuple[np.ndarray, np.ndarray]:
    count = max(1, int(np.ceil(duration / BIN)))
    msgs, emotes = np.zeros(count), np.zeros(count)
    for m in messages:
        index = int((m["t"] - CHAT_LAG) // BIN)
        if 0 <= index < count:
            msgs[index] += 1
            emotes[index] += m.get("emotes", 0)
    return msgs, emotes


def build(stream: StreamDir) -> dict:
    duration = stream.read("stream.json")["duration"]
    words = [w for s in stream.read("transcript.json")["segments"] for w in s["words"]]
    loud = loudness_bins(media.read_wav(speech_wav(stream)), duration, words)
    loud_z = voice_z(loud)

    messages = stream.read("chat.json") if stream.has("chat.json") else normalise_live_chat(stream)
    chat_usable = bool(messages) and len(messages) >= MIN_CHAT_MESSAGES
    msgs, emotes = chat_bins(messages or [], duration)
    chat_z = robust_z(msgs) if chat_usable else np.zeros_like(msgs)

    bins = [
        {"t": round(i * BIN, 1), "loud_db": None if np.isnan(loud[i]) else round(float(loud[i]), 1), "loud_z": round(float(loud_z[i]), 2),
         "chat": int(msgs[i]), "chat_z": round(float(chat_z[i]), 2), "emotes": int(emotes[i])}
        for i in range(len(loud))
    ]
    peaks = sorted(
        [{"t": b["t"], "kind": "гучність", "z": b["loud_z"]} for b in bins if b["loud_z"] >= 2.0]
        + [{"t": b["t"], "kind": "чат", "z": b["chat_z"]} for b in bins if b["chat_z"] >= 2.0 and b["chat"] >= 3],
        key=lambda p: -p["z"],
    )
    result = {
        "schema_version": 1,
        "bin_seconds": BIN,
        "chat_lag_seconds": CHAT_LAG,
        "chat_messages": len(messages or []),
        "chat_usable": chat_usable,
        "bins": bins,
        "peaks": peaks,
    }
    stream.write("signals.json", result)
    return result
