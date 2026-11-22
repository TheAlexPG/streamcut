"""Stage 1: register a recording and work out what each audio track contains.

A Twitch download has one mixed track. A raw OBS recording usually has several
(full mix, microphone, game, music, voice chat...). Speech recognition wants the
cleanest voice track, loudness wants the microphone, the final clip wants the mix.
This stage measures every track on sampled windows and proposes roles; the
proposal is saved to tracks.json and can be overridden by a person or an agent.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from . import media
from .config import StreamDir

WINDOW_SECONDS = 60.0
MAX_WINDOWS = 15  # a long recording is judged on 15 minutes spread evenly across it
FRAME = 400  # 25 ms at 16 kHz


def register(stream: StreamDir, source: Path, meta: dict) -> dict:
    info = media.probe(source)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    fps = None
    if video and video.get("avg_frame_rate", "0/0") not in ("0/0", ""):
        num, _, den = video["avg_frame_rate"].partition("/")
        fps = round(float(num) / float(den or 1), 3) if float(den or 1) else None
    record = {
        "schema_version": 1,
        **meta,
        "source": stream.portable(source),
        "duration": float(info["format"].get("duration", 0)),
        "video": {"width": video.get("width"), "height": video.get("height"), "fps": fps} if video else None,
        "audio_tracks": sum(1 for s in info["streams"] if s["codec_type"] == "audio"),
    }
    stream.ensure().write("stream.json", record)
    return record


def _db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    return 20 * np.log10(max(rms, 1e-7))


def _envelope(x: np.ndarray) -> np.ndarray:
    usable = (x.size // FRAME) * FRAME
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = x[:usable].reshape(-1, FRAME)
    return np.sqrt(np.mean(np.square(frames), axis=1))


def _speech_mask(x: np.ndarray) -> np.ndarray:
    """Per-frame boolean: is there speech here (Silero VAD shipped with faster-whisper)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    mask = np.zeros(x.size // FRAME, dtype=bool)
    if x.size < media.SAMPLE_RATE:
        return mask
    for span in get_speech_timestamps(x, VadOptions(min_silence_duration_ms=300)):
        mask[span["start"] // FRAME: span["end"] // FRAME + 1] = True
    return mask


def _windows(duration: float) -> list[tuple[float, float]]:
    if duration <= WINDOW_SECONDS * MAX_WINDOWS:
        return [(0.0, duration)]  # short enough to listen to all of it
    step = duration / MAX_WINDOWS
    return [(i * step + (step - WINDOW_SECONDS) / 2, WINDOW_SECONDS) for i in range(MAX_WINDOWS)]


def measure(source: Path, track_count: int, duration: float) -> tuple[list[dict], np.ndarray]:
    """Return per-track metrics and the track-to-track envelope correlation matrix."""
    windows = _windows(duration)
    signals: list[np.ndarray] = []
    with tempfile.TemporaryDirectory() as tmp:
        for index in range(track_count):
            parts = []
            for n, (start, length) in enumerate(windows):
                wav = media.extract_wav(source, index, Path(tmp) / f"t{index}_{n}.wav", start, length)
                parts.append(media.read_wav(wav))
            signals.append(np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32))

    metrics, envelopes = [], []
    for index, x in enumerate(signals):
        env = _envelope(x)
        mask = _speech_mask(x)[: env.size]
        env_db = 20 * np.log10(np.maximum(env, 1e-7))
        speech_db = float(env_db[mask].mean()) if mask.any() else None
        rest_db = float(env_db[~mask].mean()) if (~mask).any() else None
        metrics.append({
            "index": index,
            "level_db": round(_db(x), 1),
            "silent_share": round(float((env_db < -55).mean()) if env.size else 1.0, 3),
            "speech_share": round(float(mask.mean()) if mask.size else 0.0, 3),
            # how much louder speech is than everything between the words:
            # a bare microphone is high (silence between phrases), a mix with game sound is low
            "speech_contrast_db": round(speech_db - rest_db, 1) if speech_db is not None and rest_db is not None else None,
        })
        envelopes.append(env)

    size = min((e.size for e in envelopes), default=0)
    corr = np.eye(track_count)
    for a in range(track_count):
        for b in range(a + 1, track_count):
            ea, eb = envelopes[a][:size], envelopes[b][:size]
            value = float(np.corrcoef(ea, eb)[0, 1]) if size > 2 and ea.std() > 0 and eb.std() > 0 else 0.0
            corr[a, b] = corr[b, a] = value
    # a full mix rises and falls like the sum of all the other tracks
    for index, m in enumerate(metrics):
        rest = [envelopes[j][:size] for j in range(track_count) if j != index]
        m["sum_fit"] = None
        if rest and size > 2:
            total, own = np.sum(rest, axis=0), envelopes[index][:size]
            if total.std() > 0 and own.std() > 0:
                m["sum_fit"] = round(float(np.corrcoef(own, total)[0, 1]), 2)
    return metrics, corr


def propose_roles(metrics: list[dict], corr: np.ndarray) -> tuple[dict, list[str]]:
    """Pick which track is the voice, which is the full mix, which is game sound."""
    notes: list[str] = []
    alive = [m for m in metrics if m["level_db"] > -60 and m["silent_share"] < 0.98]
    for m in metrics:
        if m not in alive:
            notes.append(f"Доріжка {m['index']}: тиша, не використовується.")
    if not alive:
        return {"speech": None, "mix": None, "game": None}, notes + ["Усі доріжки порожні."]
    if len(alive) == 1:
        only = alive[0]["index"]
        notes.append(f"Одна робоча доріжка ({only}): голос змішаний з рештою звуку, окремого мікрофона немає.")
        return {"speech": only, "mix": only, "game": None}, notes

    talkers = [m for m in alive if m["speech_share"] >= 0.03 and m["speech_contrast_db"] is not None]
    if not talkers:
        fallback = max(alive, key=lambda m: m.get("sum_fit") or -1.0)["index"]
        notes.append(f"У перевірених відрізках мови не знайдено на жодній доріжці. Для розпізнавання беру "
                     f"доріжку {fallback} (схожа на загальний мікс). Перевір ролі вручну.")
        return {"speech": fallback, "mix": fallback, "game": None}, notes
    speech = max(talkers, key=lambda m: m["speech_contrast_db"])["index"]

    others = [m for m in alive if m["index"] != speech]
    # the full mix contains the voice and follows the sum of everything else
    mix_candidates = [m for m in others if corr[m["index"], speech] > 0.4 and (m.get("sum_fit") or 0) > 0.6]
    mix = max(mix_candidates, key=lambda m: m["sum_fit"])["index"] if mix_candidates else None
    game_pool = [m for m in alive if m["index"] not in (speech, mix)]
    game = min(game_pool, key=lambda m: m["speech_share"])["index"] if game_pool else None

    notes.append(f"Голос: доріжка {speech} (найчистіша мова — найбільша різниця між словами і паузами).")
    notes.append(f"Загальний мікс: доріжка {mix}." if mix is not None
                 else "Загального міксу не знайдено: для фінального звуку доріжки треба буде зводити.")
    if game is not None:
        notes.append(f"Звук гри: доріжка {game} (найменше мови).")
    return {"speech": speech, "mix": mix, "game": game}, notes


def analyse(stream: StreamDir) -> dict:
    meta = stream.read("stream.json")
    source = stream.source()
    info = media.probe(source)
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    metrics, corr = measure(source, len(audio), meta["duration"])
    for m, s in zip(metrics, audio):
        tags = s.get("tags", {})
        m["title"] = tags.get("title") or tags.get("handler_name")
        m["codec"] = s.get("codec_name")
        m["channels"] = s.get("channels")
    roles, notes = propose_roles(metrics, corr)
    result = {
        "schema_version": 1,
        "tracks": metrics,
        "similarity": [[round(float(v), 2) for v in row] for row in corr],
        "roles": roles,
        "decided_by": "auto",
        "notes": notes,
    }
    stream.write("tracks.json", result)
    return result


def override(stream: StreamDir, assignments: dict[str, int | None]) -> dict:
    result = stream.read("tracks.json")
    valid = {m["index"] for m in result["tracks"]}
    for role, index in assignments.items():
        if role not in result["roles"]:
            raise ValueError(f"unknown role {role!r}; use one of {sorted(result['roles'])}")
        if index is not None and index not in valid:
            raise ValueError(f"no audio track {index}; tracks are {sorted(valid)}")
        result["roles"][role] = index
    result["decided_by"] = "manual"
    stream.write("tracks.json", result)
    return result
