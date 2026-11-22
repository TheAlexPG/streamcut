"""Stage 4: the visual track. Frames are described by the vision model: what is
happening in the game, who and what is on screen, what the facecam shows. This is
what lets a later query find "where Lucia is on screen" even when nobody says her name.

Describing a frame costs about ten seconds, so frames are chosen, not taken blindly:

- a sparse grid over the whole stream (every few minutes) keeps the overall course
  of events and makes search work everywhere;
- dense frames (every few seconds) go where something happened. First the places a
  text-only pass picked from what was said (candidates.json), then the spots where the
  streamer's voice jumped or viewers wrote in chat. A fixed budget, hottest first;
- a frame that looks the same as the one before it (a menu, a pause, a straight
  road) is not sent to the model again: it takes the previous description.
"""
from __future__ import annotations

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import media
from .config import Settings, StreamDir, fmt_time
from .llm import LLM, LLMError, image_part

SPARSE = 180.0  # seconds between grid frames
DENSE = 8.0  # seconds between frames inside a hot window
SECONDS_PER_FRAME = 60.0  # the budget: on average one frame per this many seconds of stream
PER_CANDIDATE = (3, 6)  # frames spread over one place the text pass pointed at
MIN_BUDGET = 40
SAME_FRAME = 4.0  # mean brightness difference (0-255) of 32x18 thumbnails below which two frames are "the same"
LEAD_FRAMES, TAIL_FRAMES = 2, 1  # around a hot spot: two frames before it, one on it, one after
MAX_SPAN = 30.0  # a frame speaks for at most this many seconds on each side of itself
ACTIVITIES = ["геймплей", "катсцена", "меню", "карта", "розмова", "очікування", "інше"]

PROMPT = """Це кадр із запису стріму на Twitch ({when} від початку запису).
{game_line}{known_line}{speech_line}
Опиши ТІЛЬКИ те, що реально видно на кадрі. Не вигадуй імен: називай персонажа на ім'я лише якщо впізнаєш його з упевненістю або він є у списку відомих і збігається з описом; інакше пиши описово ("жінка в червоній куртці").

Поверни один JSON-об'єкт українською:
{{
 "scene": "що відбувається в грі, одне-два речення",
 "activity": одне з {activities},
 "on_screen": ["персонажі, транспорт, зброя, помітні об'єкти, локація — короткі назви"],
 "facecam": "що на вебкамері стрімера (емоція, жест) або null, якщо вебки не видно",
 "ui_text": "важливий текст на екрані (назва місії, субтитри гри, сповіщення) або null"
}}"""


# ---------------------------------------------------------------- which frames

def hot_spots(signals: dict | None, chat: list[dict] | None) -> list[dict]:
    """Ten-second stretches where something happened, hottest first: [{t, score, why}], t = their middle.

    A spot is hot when the streamer's voice jumped or viewers wrote in chat (each message
    points a little back in time: people react, then type). Neighbouring hot stretches
    warm each other, so a burst outranks a lone message.
    """
    if not signals:
        return []
    size, lag = signals["bin_seconds"], signals.get("chat_lag_seconds", 0.0)
    count = len(signals["bins"])
    loud = np.array([max(0.0, b["loud_z"] - 1.0) for b in signals["bins"]])
    talk = np.zeros(count)
    for m in chat or []:  # every message counts, also on a small channel where chat never "spikes"
        index = int((m["t"] - lag) // size)
        if 0 <= index < count:
            talk[index] += 1
    own = loud + talk
    around = np.zeros(count)
    around[1:] += own[:-1]
    around[:-1] += own[1:]
    spots = [{"t": (i + 0.5) * size, "score": float(own[i] + 0.5 * around[i]),
              "why": "голос і чат" if loud[i] and talk[i] else ("голос" if loud[i] else "чат")}
             for i in range(count) if own[i] > 0]
    return sorted(spots, key=lambda x: -x["score"])


def plan(duration: float, signals: dict | None = None, chat: list[dict] | None = None, sparse: float = SPARSE,
         dense: float = DENSE, budget: int | None = None, candidates: list[dict] | None = None) -> list[dict]:
    """The frames to look at: [{t, reason}], in time order."""
    budget = budget or max(MIN_BUDGET, int(duration / SECONDS_PER_FRAME))
    chosen: dict[float, str] = {}
    t = min(sparse, duration) / 2
    while t < duration and len(chosen) < budget:
        chosen[round(t, 1)] = "сітка"
        t += sparse
    for place in sorted(candidates or [], key=lambda c: -c.get("heat", 1)):
        # what the words pointed at, seen from just before it starts to just after it ends
        first, last = max(0.0, place["start"] - dense / 2), min(duration - 0.1, place["end"] + dense / 2)
        count = int(min(PER_CANDIDATE[1], max(PER_CANDIDATE[0], round((last - first) / dense))))
        around = [round(first + (last - first) * k / (count - 1), 1) for k in range(count)]
        fresh = [x for x in around if all(abs(x - y) >= dense / 2 for y in chosen)]
        if len(chosen) + len(fresh) > budget:
            continue
        for x in fresh:
            chosen[x] = "текст"
    for spot in hot_spots(signals, chat):
        # the lead-up, the thing itself, and what came right after
        around = [round(spot["t"] + k * dense, 1) for k in (-LEAD_FRAMES, *range(1 - LEAD_FRAMES, TAIL_FRAMES + 1))]
        fresh = [x for x in around if 0 <= x < duration and all(abs(x - y) >= dense / 2 for y in chosen)]
        if len(chosen) + len(fresh) > budget:
            continue  # a spot is looked at properly or not at all; a cooler one beside known frames may still fit
        for x in fresh:
            chosen[x] = spot["why"]
    return [{"t": t, "reason": chosen[t]} for t in sorted(chosen)]


def spans(times: list[float], duration: float) -> list[tuple[float, float]]:
    """How long each frame stands for: halfway to its neighbours, but never more than MAX_SPAN."""
    out = []
    for i, t in enumerate(times):
        before = (t - times[i - 1]) / 2 if i else t
        after = (times[i + 1] - t) / 2 if i + 1 < len(times) else duration - t
        out.append((round(max(0.0, t - min(before, MAX_SPAN)), 1), round(min(duration, t + min(after, MAX_SPAN)), 1)))
    return out


# ---------------------------------------------------------------- repeats

def signature(image: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(image), "-vf", "scale=32:18,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).astype(np.float32)


def mark_repeats(signatures: list[np.ndarray], limit: float = SAME_FRAME) -> list[int | None]:
    """For each frame: None if it has to be looked at, else the index of the earlier frame it repeats.
    Compared with the last frame that was actually looked at, so a slow drift cannot hide a change."""
    out: list[int | None] = []
    anchor: int | None = None
    for i, sig in enumerate(signatures):
        same = (anchor is not None and sig.size and sig.size == signatures[anchor].size
                and float(np.abs(sig - signatures[anchor]).mean()) < limit)
        out.append(anchor if same else None)
        if not same:
            anchor = i
    return out


# ---------------------------------------------------------------- describing

def _speech_near(segments: list[dict], t: float, radius: float = 10.0) -> str:
    return " ".join(s["text"] for s in segments if s["end"] >= t - radius and s["start"] <= t + radius)[:400]


def describe(stream: StreamDir, settings: Settings, known_entities: list[dict] | None = None,
             sparse: float = SPARSE, dense: float = DENSE, budget: int | None = None) -> dict:
    meta = stream.read("stream.json")
    source = stream.source()
    segments = stream.read("transcript.json")["segments"] if stream.has("transcript.json") else []
    signals = stream.read("signals.json") if stream.has("signals.json") else None
    chat = stream.read("chat.json") if stream.has("chat.json") else None
    candidates = stream.read("candidates.json")["spots"] if stream.has("candidates.json") else None
    frames = plan(meta["duration"], signals, chat, sparse, dense, budget, candidates)
    for frame, span in zip(frames, spans([f["t"] for f in frames], meta["duration"])):
        frame["span"] = list(span)
        frame["file"] = f"frames/f{int(round(frame['t'] * 10)):07d}.jpg"

    # 1. pull the frames out of the video (cheap) and find the ones that repeat the frame before
    def grab(frame: dict) -> np.ndarray:
        image = stream.file(frame["file"])
        if not image.exists():
            media.grab_frame(source, frame["t"], image)
        return signature(image)

    with ThreadPoolExecutor(max_workers=8) as pool:
        signatures = list(pool.map(grab, frames))
    for frame, repeat in zip(frames, mark_repeats(signatures)):
        if repeat is not None:
            frame["same_as"] = frames[repeat]["t"]

    # 2. describe the rest; whatever an earlier, interrupted run already described is kept
    earlier = {f["t"]: f for f in (stream.read("visual.json")["frames"] if stream.has("visual.json") else [])
               if f.get("scene") and not f.get("same_as")}
    llm = LLM(settings)
    info = llm.ensure_loaded(settings.vision_model)
    if not info["vision"]:
        raise LLMError(f"{settings.vision_model} does not accept images")
    game_line = f"Гра: {meta['game']}.\n" if meta.get("game") else ""
    known_line = ""
    if known_entities:
        listed = "; ".join(f"{e['name']} — {e.get('description', '')}".strip(" —") for e in known_entities[:40])
        known_line = f"Відомі сутності з бази стрімера: {listed}\n"
    lock, done = threading.Lock(), [0]

    def save() -> dict:
        result = {"schema_version": 2, "model": settings.vision_model, "sparse": sparse, "dense": dense,
                  "planned": len(frames), "repeats": sum(1 for f in frames if f.get("same_as") is not None),
                  "frames": frames}
        stream.write("visual.json", result)
        return result

    def one(frame: dict) -> None:
        if frame["t"] in earlier:
            frame.update({k: earlier[frame["t"]][k] for k in ("scene", "activity", "on_screen", "facecam", "ui_text")})
            return
        speech = _speech_near(segments, frame["t"])
        prompt = PROMPT.format(
            when=fmt_time(frame["t"]), game_line=game_line, known_line=known_line,
            speech_line=f"Стрімер у цей момент каже (це лише підказка, не опис кадру): «{speech}»\n" if speech else "",
            activities=ACTIVITIES,
        )
        try:
            reply = llm.chat_json(settings.vision_model,
                                  [{"role": "user", "content": [image_part(stream.file(frame["file"])),
                                                                {"type": "text", "text": prompt}]}],
                                  effort="low", max_tokens=2000, temperature=0.2)
            frame.update({
                "scene": str(reply.get("scene") or "").strip(),
                "activity": reply.get("activity") if reply.get("activity") in ACTIVITIES else "інше",
                "on_screen": [str(x).strip() for x in (reply.get("on_screen") or []) if str(x).strip()][:12],
                "facecam": reply.get("facecam") or None,
                "ui_text": reply.get("ui_text") or None,
            })
        except LLMError as exc:
            print(f"кадр {fmt_time(frame['t'])}: не вдалося описати ({exc})", file=sys.stderr)
            frame["error"] = str(exc)[:200]
        with lock:
            done[0] += 1
            if done[0] % 10 == 0:
                save()  # a long stage must survive being interrupted

    fresh = [f for f in frames if f.get("same_as") is None]
    with ThreadPoolExecutor(max_workers=max(1, min(4, info["slots"]))) as pool:
        list(pool.map(one, fresh))

    # 3. a repeated frame takes the description of the frame it repeats
    by_time = {f["t"]: f for f in frames}
    for n, frame in enumerate(frames):
        frame["id"] = f"v{n:04d}"
    for frame in frames:
        original = by_time.get(frame.get("same_as"))
        if original:
            frame.update({k: original.get(k) for k in ("scene", "activity", "on_screen", "facecam", "ui_text")})
    result = save()
    result["described"] = len(fresh) - sum(1 for f in fresh if f["t"] in earlier)
    return result
