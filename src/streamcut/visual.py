"""Stage 4: a light visual track. Every N seconds one frame is described by the
vision model: what is happening in the game, who and what is on screen, what the
facecam shows. This is what lets a later query find "where Lucia is on screen"
even when nobody says her name.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import media
from .config import Settings, StreamDir, fmt_time
from .llm import LLM, LLMError, image_part

STEP = 20.0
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


def sample_times(duration: float, step: float = STEP) -> list[float]:
    times, t = [], step / 2
    while t < duration:
        times.append(round(t, 1))
        t += step
    return times or [round(duration / 2, 1)]


def _speech_near(segments: list[dict], t: float, radius: float = 10.0) -> str:
    return " ".join(s["text"] for s in segments if s["end"] >= t - radius and s["start"] <= t + radius)[:400]


def describe(stream: StreamDir, settings: Settings, known_entities: list[dict] | None = None,
             step: float = STEP) -> dict:
    meta = stream.read("stream.json")
    source = stream.source()
    segments = stream.read("transcript.json")["segments"] if stream.has("transcript.json") else []
    llm = LLM(settings)
    info = llm.ensure_loaded(settings.vision_model)
    if not info["vision"]:
        raise LLMError(f"{settings.vision_model} does not accept images")

    previous = stream.read("visual.json") if stream.has("visual.json") else {"frames": []}
    done = {f["t"]: f for f in previous["frames"] if previous.get("step") == step}

    game_line = f"Гра: {meta['game']}.\n" if meta.get("game") else ""
    known_line = ""
    if known_entities:
        listed = "; ".join(f"{e['name']} — {e.get('description', '')}".strip(" —") for e in known_entities[:40])
        known_line = f"Відомі сутності з бази стрімера: {listed}\n"

    def one(t: float) -> dict:
        if t in done:
            return done[t]
        frame = media.grab_frame(source, t, stream.file("frames") / f"f{int(t):06d}.jpg")
        speech = _speech_near(segments, t)
        prompt = PROMPT.format(
            when=fmt_time(t), game_line=game_line, known_line=known_line,
            speech_line=f"Стрімер у цей момент каже (це лише підказка, не опис кадру): «{speech}»\n" if speech else "",
            activities=ACTIVITIES,
        )
        record = {"t": t, "file": f"frames/{frame.name}"}
        try:
            reply = llm.chat_json(settings.vision_model,
                                  [{"role": "user", "content": [image_part(frame), {"type": "text", "text": prompt}]}],
                                  effort="low", max_tokens=1200, temperature=0.2)
            record.update({
                "scene": str(reply.get("scene") or "").strip(),
                "activity": reply.get("activity") if reply.get("activity") in ACTIVITIES else "інше",
                "on_screen": [str(x).strip() for x in (reply.get("on_screen") or []) if str(x).strip()][:12],
                "facecam": reply.get("facecam") or None,
                "ui_text": reply.get("ui_text") or None,
            })
        except LLMError as exc:
            print(f"кадр {fmt_time(t)}: не вдалося описати ({exc})", file=sys.stderr)
            record["error"] = str(exc)[:200]
        return record

    with ThreadPoolExecutor(max_workers=max(1, min(4, info["slots"]))) as pool:
        frames = list(pool.map(one, sample_times(meta["duration"], step)))
    for n, frame in enumerate(frames):
        frame["id"] = f"v{n:04d}"
    result = {"schema_version": 1, "model": settings.vision_model, "step": step, "frames": frames}
    stream.write("visual.json", result)
    return result
