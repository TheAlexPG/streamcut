"""Stage 5: from tracks to meaning.

All tracks (speech, frames, loudness, chat) are merged into one time-ordered
"stream log". The text model reads it and returns the story (chapters, arc),
the entities, the clip-worthy moments, and video ideas.

The model never writes timecodes. It points at log lines by ID, and the times
are taken from the transcript, so every cut lands on a real word boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from functools import partial
from pathlib import Path

from .config import Settings, StreamDir, fmt_time
from .llm import LLM, LLMError
from .transcribe import INVENTED

LOG_BUDGET_CHARS = int(os.environ.get("STREAMCUT_LOG_BUDGET", "110000"))
PAD_BEFORE, PAD_AFTER = 0.2, 0.4
LEAD, TAIL = 1.5, 2.5  # picture kept before the first phrase / after the last one when a cut came from a frame
STRADDLE = 10.0  # a phrase cut in half by a boundary is taken whole if it sticks out by no more than this
ENTITY_TYPES = ["гра", "персонаж", "місце", "місія", "людина", "тема", "прикол"]
MOMENT_KINDS = ["смішне", "епічне", "фейл", "історія", "цитата", "реакція", "інше"]
ARC_STAGES = ["зав'язка", "розвиток", "поворот", "кульмінація", "розв'язка"]

RULES = """Журнал складається з рядків:
- МОВА — що каже стрімер (має ID виду s0012);
- КАДР — опис кадру з екрана (має ID виду v0003);
- СИГНАЛ — де голос був помітно гучніший за звичайне або чат ожив;
- ЧАТ — повідомлення глядачів.
Мову розпізнано автоматично: окремі слова можуть бути перекручені. Рядки «МОВА (нерозбірливо)» ненадійні: це може бути голос із гри або помилка розпізнавання — не будуй на них висновків і не цитуй їх. Відновлюй зміст з контексту, але не вигадуй подій, яких у журналі немає.
Коли треба вказати місце у стрімі, використовуй ТІЛЬКИ ID рядків, які є в журналі (поля from_id і to_id). Ніколи не пиши час.
Відповідай одним валідним JSON-об'єктом, українською, без пояснень поза JSON."""

PREFIX = """Ти редактор, який працює із записом стріму, щоб потім з нього монтували короткі відео.
{context}
{rules}

ЖУРНАЛ:
{log}

ЗАВДАННЯ:
"""

OUTLINE_PROMPT = """Розбери цей журнал: про що запис, з яких глав складається, хто і що в ньому фігурує.

Поверни JSON:
{{
 "headline": "осмислена назва цього стріму, 3-7 слів, як заголовок: що в ньому головне (без дати і без слова «стрім»)",
 "summary": "3-5 речень: про що цей запис, що в ньому відбулось",
 "game": "назва гри або null",
 "chapters": [{{"title": "коротка назва", "from_id": "...", "to_id": "...", "summary": "1-2 речення"}}],
 "arc": [{{"stage": одне з {stages}, "text": "що саме сталося", "from_id": "...", "to_id": "..."}}],
 "entities": [{{"name": "канонічна назва", "type": одне з {types}, "aliases": ["як ще називають"], "description": "одне речення"}}],
 "streamer_notes": {{"catchphrases": [{{"text": "фраза дослівно", "from_id": "..."}}], "humor": "який у нього гумор, одне речення або null", "habits": ["помічені звички, манера"], "running_jokes": [{{"text": "прикол, що повторюється", "from_id": "..."}}]}}
}}
Вимоги: глави йдуть послідовно і разом покривають увесь журнал; в arc лише ті етапи, що реально є; entities — тільки те, що справді фігурує (персонажі гри, люди, місця, теми розмови), кожна сутність окремим записом (двоє персонажів — два записи); типи: "персонаж" і "місце" — з гри, "місія" — завдання, гонка, режим чи подія в грі, "гра" — інша гра, яку згадали, "людина" — реальна людина, "тема" — про що говорили, "прикол" — жарт, що повторюється; глядачів з чату і самого стрімера до entities не додавай (їх беруть з чату); у streamer_notes лише те, що видно з журналу: catchphrases — тільки фрази стрімера, які він повторює або які звучать як його коронні (не просто будь-яка репліка), не більше п'яти; running_jokes — тільки жарти, що повертаються кілька разів, не більше п'яти; повідомлення глядачів туди не клади; порожні списки — це нормально."""

MOMENTS_PROMPT = """Тепер ти редактор коротких вертикальних відео (TikTok, Shorts). Знайди в журналі моменти, з яких вийде кліп на 15-90 секунд.
Загальний зміст усього запису: {summary}

Хороший момент: чіпляє з перших трьох секунд, має емоційний пік, завершений (є розв'язка або панчлайн) і зрозумілий без перегляду всього стріму. Найцінніше — коли стрімер каже щось смішне, влучне чи емоційне. СИГНАЛ і ЧАТ підказують, де була жива реакція. Межі моменту став так, щоб він починався з початку думки і закінчувався після розв'язки (реакція, сміх, остання репліка мають увійти). Для from_id і to_id бери ID рядків МОВА, якщо поруч хтось говорить; ID рядка КАДР — лише там, де мови немає. Якщо матеріал слабкий, поверни менше моментів — не натягуй.

Поверни JSON:
{{"moments": [{{
 "title": "назва, як для заголовка кліпу",
 "kind": одне з {kinds},
 "from_id": "...", "to_id": "...",
 "why": "чому це цікаво, одне-два речення",
 "hook": "з якої фрази чи дії почати кліп",
 "quote": "найсильніша репліка стрімера дослівно з журналу або null",
 "entities": ["назви сутностей, які тут фігурують"],
 "scores": {{"hook": 0-10, "emotion": 0-10, "payoff": 0-10, "standalone": 0-10}}
}}]}}"""

IDEAS_PROMPT = """Тепер ти продюсер коротких відео для стрімера. Запропонуй ідеї відео, які можна змонтувати саме з цього матеріалу.
Зміст запису: {summary}

Глави:
{chapters}

Знайдені моменти (посилайся на них як M01, M02...):
{moments}

Формати:
- "кліп" — один момент як є;
- "нарізка" — кілька відрізків на одну тему в одному відео (30-90 с);
- "серія" — довша тема, розбита на частини по 30-60 с; кожна частина самодостатня і закінчується так, щоб хотілося наступну.
Ідея має спиратися на реальний матеріал: вкажи моменти (M..) і, якщо треба, додаткові відрізки журналу через from_id/to_id. Не пропонуй серію, якщо матеріалу на неї не вистачає.

Поверни JSON:
{{"ideas": [{{
 "title": "робоча назва відео",
 "format": "кліп" | "нарізка" | "серія",
 "pitch": "про що відео і чому воно зайде, 1-2 речення",
 "hook": "чим відкрити",
 "moments": ["M01"],
 "ranges": [{{"from_id": "...", "to_id": "...", "note": "навіщо цей відрізок"}}],
 "parts": [{{"title": "назва частини", "moments": ["M02"], "ranges": []}}]
}}]}}
Поле parts заповнюй тільки для формату "серія"."""

REDUCE_PROMPT = """Запис стріму розібрано частинами. Нижче зміст кожної частини по порядку. Зведи їх в одне ціле.
{context}
Відповідай одним валідним JSON-об'єктом, українською.

Поверни JSON:
{{"headline": "осмислена назва цього стріму, 3-7 слів, як заголовок: що в ньому головне (без дати і без слова «стрім»)",
 "summary": "3-6 речень про весь запис",
 "arc": [{{"stage": одне з {stages}, "text": "що сталося", "from_chapter": номер глави, "to_chapter": номер глави}}]}}

ЧАСТИНИ:
{parts}"""


# ---------------------------------------------------------------- the log

def build_lines(stream: StreamDir, with_visual: bool = True) -> list[dict]:
    duration = stream.read("stream.json")["duration"]
    lines: list[dict] = []
    for seg in stream.read("transcript.json")["segments"]:
        lines.append({"id": seg["id"], "start": seg["start"], "end": seg["end"], "kind": "speech",
                      "uncertain": bool(seg.get("uncertain")), "text": seg["text"]})
    if with_visual and stream.has("visual.json"):
        visual = stream.read("visual.json")
        half = visual.get("step", 0) / 2  # older files: evenly spaced frames without their own span
        by_time: dict[float, dict] = {}
        for f in visual["frames"]:
            if f.get("error") or not f.get("scene"):
                continue
            if f.get("same_as") is not None:  # nothing changed on screen: the earlier line simply lasts longer
                original = by_time.get(f["same_as"])
                if original and f.get("span"):
                    original["end"] = max(original["end"], f["span"][1])
                continue
            parts = [f["scene"]]
            if f.get("on_screen"):
                parts.append("у кадрі: " + ", ".join(f["on_screen"]))
            if f.get("facecam"):
                parts.append(f"вебка: {f['facecam']}")
            if f.get("ui_text"):
                parts.append(f"текст на екрані: {f['ui_text']}")
            start, end = f["span"] if f.get("span") else (max(0.0, f["t"] - half), min(duration, f["t"] + half))
            by_time[f["t"]] = {"id": f["id"], "start": start, "end": end, "at": f["t"], "kind": "visual",
                               "activity": f.get("activity", "інше"), "text": " | ".join(parts)}
            lines.append(by_time[f["t"]])
    if stream.has("signals.json"):
        signals = stream.read("signals.json")
        for b in signals["bins"]:
            notes = []
            if b["loud_z"] >= 1.8:
                notes.append(f"голос помітно гучніший за звичайне (+{b['loud_z']:.1f}σ)")
            if signals["chat_usable"] and b["chat_z"] >= 1.8 and b["chat"] >= 3:
                notes.append(f"чат ожив: {b['chat']} повідомлень за {int(signals['bin_seconds'])} с (+{b['chat_z']:.1f}σ)")
            if notes:
                lines.append({"id": None, "start": b["t"], "end": b["t"] + signals["bin_seconds"],
                              "kind": "signal", "text": "; ".join(notes)})
    if stream.has("chat.json"):
        for m in stream.read("chat.json"):
            if 0 <= m["t"] <= duration:
                lines.append({"id": None, "start": m["t"], "end": m["t"], "kind": "chat",
                              "text": f"{m['user']}: {m['text'][:200]}"})
    order = {"visual": 0, "signal": 1, "speech": 2, "chat": 3}
    lines.sort(key=lambda l: (l.get("at", l["start"]), order[l["kind"]]))
    return lines


def render(lines: list[dict]) -> str:
    out = []
    for l in lines:
        if l["kind"] == "speech":
            label = "МОВА (нерозбірливо)" if l.get("uncertain") else "МОВА"
            out.append(f"{l['id']} [{fmt_time(l['start'])}-{fmt_time(l['end'])}] {label}: {l['text']}")
        elif l["kind"] == "visual":
            out.append(f"{l['id']} [{fmt_time(l['at'])}] КАДР ({l['activity']}): {l['text']}")
        elif l["kind"] == "signal":
            out.append(f"      [{fmt_time(l['start'])}] СИГНАЛ: {l['text']}")
        else:
            out.append(f"      [{fmt_time(l['start'])}] ЧАТ {l['text']}")
    return "\n".join(out)


def chunk(lines: list[dict], budget: int) -> list[list[dict]]:
    chunks, current, size = [], [], 0
    for line in lines:
        cost = len(line["text"]) + 40
        if current and size + cost > budget:
            chunks.append(current)
            current, size = [], 0
        current.append(line)
        size += cost
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------- IDs -> time

class TimeIndex:
    def __init__(self, lines: list[dict], duration: float):
        self.spans = {l["id"]: (l["start"], l["end"]) for l in lines if l["id"]}
        self.speech = sorted((l["start"], l["end"]) for l in lines if l["kind"] == "speech")
        self.duration = duration

    def resolve(self, from_id, to_id, tighten: bool = False) -> tuple[float, float] | None:
        """IDs -> seconds. With tighten, a boundary that came from a frame line (a 20 s
        window) is pulled to the phrases inside it, and no phrase is cut in half."""
        a = self.spans.get(str(from_id or "").strip().lower())
        b = self.spans.get(str(to_id or from_id or "").strip().lower())
        if a is None or b is None:
            return None
        start, end = min(a[0], b[0]), max(a[1], b[1])
        if tighten:
            inside = [(s, e) for s, e in self.speech if e > start and s < end]
            if inside:
                first, last = inside[0], inside[-1]
                if first[0] < start:
                    start = first[0] if start - first[0] <= STRADDLE else start
                elif first[0] - start > LEAD:
                    start = first[0] - LEAD
                if last[1] > end:
                    end = last[1] if last[1] - end <= STRADDLE else end
                elif end - last[1] > TAIL:
                    end = last[1] + TAIL
        start, end = max(0.0, start - PAD_BEFORE), min(self.duration, end + PAD_AFTER)
        return (round(start, 2), round(end, 2)) if end > start else None


# ---------------------------------------------------------------- entities

def _stem(word: str) -> str:
    word = word.lower()
    return word[: max(4, len(word) - 2)] if len(word) > 4 else word


def _matches(alias: str, text: str) -> bool:
    words = [_stem(w) for w in re.findall(r"[\w'’-]+", text.lower())]
    needed = [_stem(w) for w in re.findall(r"[\w'’-]+", alias.lower())]
    return bool(needed) and all(any(w.startswith(n) for w in words) for n in needed)


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'’]+", text.lower())


def tidy_notes(notes: dict, lines: list[dict], keep: int = 5) -> dict:
    """What the parts of a long stream said about the streamer, made into one short list.

    Each part judges "he keeps saying this" from its own hour or two, so the claim is checked
    against the whole transcript: a catchphrase is at least two words that he really said
    more than once. Habits noted by several parts in different words are kept once.
    """
    spoken = [" " + " ".join(_words(l["text"])) + " " for l in lines if l["kind"] == "speech" and not l.get("uncertain")]
    phrases: dict[str, dict] = {}
    for item in notes.get("catchphrases") or []:
        words = _words(item["text"])
        said = sum(1 for s in spoken if f" {' '.join(words)} " in s)
        if INVENTED.search(item["text"]):  # the recogniser's own stock phrase, not his
            continue
        if len(words) >= 2 and said >= 2 and " ".join(words) not in phrases:
            phrases[" ".join(words)] = {**item, "said": said}
    jokes: dict[str, dict] = {}
    for item in notes.get("running_jokes") or []:
        jokes.setdefault(" ".join(_words(item["text"])), item)
    habits: list[tuple[set[str], str]] = []
    for habit in notes.get("habits") or []:
        stems = {_stem(w) for w in _words(habit) if len(w) > 3}
        if stems and not any(len(stems & seen) * 2 >= min(len(stems), len(seen)) for seen, _ in habits):
            habits.append((stems, habit))
    return {"catchphrases": sorted(phrases.values(), key=lambda p: -p["said"])[:keep],
            "humor": notes.get("humor"), "habits": [h for _, h in habits][:keep + 1],
            "running_jokes": list(jokes.values())[:keep + 3]}


SOURCES = {"speech": "мова", "visual": "кадр", "chat": "чат"}


def looks_like_viewer(name: str, chatters: set[str]) -> bool:
    """True for a chat nick, including one misread from the on-screen chat ("ParaGelli" for "PapaGelu")."""
    from difflib import SequenceMatcher

    low = name.lower()
    return any(low == c.lower() or SequenceMatcher(None, low, c.lower()).ratio() >= 0.7 for c in chatters)


def find_appearances(names: list[str], lines: list[dict], gap: float = 30.0) -> list[dict]:
    """Where an entity is spoken about or seen; neighbouring hits merge into one range."""
    hits = []
    for l in lines:
        if l["kind"] in SOURCES and any(_matches(n, l["text"]) for n in names if n):
            hits.append({"start": l["start"], "end": l["end"],
                         "sources": {SOURCES[l["kind"]]}, "ids": [l["id"]] if l["id"] else []})
    hits.sort(key=lambda h: h["start"])
    merged: list[dict] = []
    for h in hits:
        if merged and h["start"] - merged[-1]["end"] <= gap:
            merged[-1]["end"] = max(merged[-1]["end"], h["end"])
            merged[-1]["sources"] |= h["sources"]
            merged[-1]["ids"] += h["ids"]
        else:
            merged.append(h)
    return [{"start": round(m["start"], 2), "end": round(m["end"], 2),
             "sources": sorted(m["sources"]), "ids": m["ids"]} for m in merged]


def merge_clips(clips: list[dict]) -> list[dict]:
    """Overlapping pieces of one video become one piece (the model often names a moment
    and then a range around the same seconds)."""
    merged: list[dict] = []
    for clip in sorted(clips, key=lambda c: c["start"]):
        if merged and clip["start"] < merged[-1]["end"]:
            last = merged[-1]
            last["end"] = max(last["end"], clip["end"])
            last["moment"] = last["moment"] or clip["moment"]
            last["note"] = last["note"] or clip["note"]
        else:
            merged.append(dict(clip))
    return merged


# ---------------------------------------------------------------- scoring

def signal_summary(signals: dict | None, start: float, end: float) -> dict:
    if not signals:
        return {"loud_z": 0.0, "chat_z": 0.0, "chat": 0}
    size = signals["bin_seconds"]
    inside = [b for b in signals["bins"] if b["t"] + size > start and b["t"] < end]
    return {
        "loud_z": round(max((b["loud_z"] for b in inside), default=0.0), 2),
        "chat_z": round(max((b["chat_z"] for b in inside), default=0.0), 2) if signals["chat_usable"] else 0.0,
        "chat": sum(b["chat"] for b in inside),
    }


def final_score(scores: dict, sig: dict) -> int:
    values = [float(scores.get(k, 0) or 0) for k in ("hook", "emotion", "payoff", "standalone")]
    base = sum(min(10.0, max(0.0, v)) for v in values) / 4 * 10
    bonus = min(10.0, 3 * max(0.0, sig["loud_z"] - 1)) + min(10.0, 3 * max(0.0, sig["chat_z"] - 1))
    return int(round(min(100.0, base * 0.8 + bonus)))


# ---------------------------------------------------------------- scouting: where to look

SCOUT_PROMPT = """У цьому журналі лише мова стрімера і чат: на картинку ще ніхто не дивився. Твоя задача — підказати, куди подивитися.
Познач місця, де, судячи з тексту, відбувається щось варте уваги: емоційна реакція, сміх, лайка від несподіванки, перемога чи провал, суперечка або жарт із чатом, історія, щось дивне чи нове в грі. На ці місця потім подивляться кадри з екрана.
Краще позначити зайве, ніж пропустити. Рівна розмова ні про що і мовчання — не позначай.

Поверни JSON: {{"spots": [{{"from_id": "...", "to_id": "...", "why": "що тут, кілька слів", "heat": 1-5}}]}}
Не більше {limit} місць; кожне — до хвилини; heat 5 — найяскравіше."""
SPOT_MAX_SECONDS = 90.0


def scout(stream: StreamDir, settings: Settings, profile: str | None = None,
          known_entities: list[dict] | None = None, budget: int | None = None) -> dict:
    """Read the words before looking at any picture, and mark the stretches worth looking at.
    Describing frames is the slow part of the whole breakdown; this tells it where to spend."""
    meta = stream.read("stream.json")
    lines = build_lines(stream, with_visual=False)
    index = TimeIndex(lines, meta["duration"])
    context = _context(meta, profile, known_entities)
    llm = LLM(settings)
    llm.ensure_loaded(settings.text_model)
    ask = partial(_ask, llm, settings, cache=stream.file("llm_cache"))
    spots, rejected = [], 0
    for part in chunk(lines, budget or LOG_BUDGET_CHARS):
        minutes = (part[-1]["end"] - part[0]["start"]) / 60
        prompt = PREFIX.format(context=context, rules=RULES, log=render(part)) \
            + SCOUT_PROMPT.format(limit=max(5, int(minutes / 2)))
        for item in ask(prompt, "пошук цікавих місць у тексті").get("spots") or []:
            span = index.resolve(item.get("from_id"), item.get("to_id")) if isinstance(item, dict) else None
            if span is None:
                rejected += 1
                continue
            try:
                heat = min(5, max(1, int(item.get("heat") or 1)))
            except (TypeError, ValueError):
                heat = 1
            spots.append({"start": span[0], "end": round(min(span[1], span[0] + SPOT_MAX_SECONDS), 2),
                          "why": str(item.get("why") or "").strip(), "heat": heat})
    result = {"schema_version": 1, "model": settings.text_model, "rejected": rejected,
              "spots": sorted(spots, key=lambda x: x["start"])}
    stream.write("candidates.json", result)
    _forget(stream.file("llm_cache"))
    return result


# ---------------------------------------------------------------- the passes

def _context(meta: dict, profile: str | None, known: list[dict] | None) -> str:
    parts = [f"Запис: «{meta.get('title', '')}», канал {meta.get('channel') or 'невідомий'}, "
             f"дата {meta.get('date', '')}, тривалість {fmt_time(meta['duration'])}."]
    if meta.get("game"):
        parts.append(f"Гра (зі слів стрімера чи з Twitch): {meta['game']}.")
    if profile:
        parts.append(f"Що відомо про стрімера з його бази:\n{profile[:3000]}")
    if known:
        listed = "; ".join(f"{e['name']} ({e.get('type', '')}) — {e.get('description', '')}" for e in known[:60])
        parts.append(f"Сутності, які вже є в базі (використовуй ці самі назви, якщо мова про них): {listed}")
    return "\n".join(parts)


def _ask(llm: LLM, settings: Settings, prompt: str, what: str, cache: Path | None = None) -> dict:
    """One pass of the text model. With `cache`, an answer already obtained for exactly this
    prompt is reused: a long analysis that failed halfway resumes instead of starting over."""
    saved = cache / f"{hashlib.sha1(prompt.encode('utf-8')).hexdigest()}.json" if cache else None
    if saved and saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    try:
        # little thinking and a lively temperature: on a long log, more thinking turns into retelling
        # the whole log, and a low temperature lets that retelling get stuck repeating one line
        reply = llm.chat_json(settings.text_model, [{"role": "user", "content": prompt}],
                              effort="low", max_tokens=16000, temperature=0.7)
    except LLMError as exc:
        raise LLMError(f"{what}: {exc}") from exc
    if not isinstance(reply, dict):
        raise LLMError(f"{what}: expected a JSON object, got {type(reply).__name__}")
    if saved:
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
    return reply


def _forget(cache: Path) -> None:
    """The stage finished: its saved passes have done their job, the next run starts fresh."""
    for path in cache.glob("*.json") if cache.is_dir() else []:
        path.unlink()
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()


def analyse(stream: StreamDir, settings: Settings, profile: str | None = None,
            known_entities: list[dict] | None = None, budget: int | None = None) -> dict:
    meta = stream.read("stream.json")
    signals = stream.read("signals.json") if stream.has("signals.json") else None
    lines = build_lines(stream)
    index = TimeIndex(lines, meta["duration"])
    context = _context(meta, profile, known_entities)
    llm = LLM(settings)
    llm.ensure_loaded(settings.text_model)
    ask = partial(_ask, llm, settings, cache=stream.file("llm_cache"))
    rejected: list[str] = []
    parts = chunk(lines, budget or LOG_BUDGET_CHARS)

    # -- pass 1: story, chapters, entities (per part, then merged)
    prefixes = [PREFIX.format(context=context, rules=RULES, log=render(part)) for part in parts]
    outlines = [
        ask(prefix + OUTLINE_PROMPT.format(stages=ARC_STAGES, types=ENTITY_TYPES), "розбір сюжету")
        for prefix in prefixes
    ]
    chapters = []
    for outline in outlines:
        for ch in outline.get("chapters") or []:
            span = index.resolve(ch.get("from_id"), ch.get("to_id"))
            if span is None:
                rejected.append(f"глава «{ch.get('title')}»: невідомі ID {ch.get('from_id')}..{ch.get('to_id')}")
                continue
            chapters.append({"n": len(chapters) + 1, "title": str(ch.get("title") or "").strip(),
                             "start": span[0], "end": span[1], "summary": str(ch.get("summary") or "").strip()})

    arc = []
    if len(outlines) == 1:
        headline = str(outlines[0].get("headline") or "").strip()
        summary = str(outlines[0].get("summary") or "").strip()
        for beat in outlines[0].get("arc") or []:
            span = index.resolve(beat.get("from_id"), beat.get("to_id"))
            if span and beat.get("stage") in ARC_STAGES:
                arc.append({"stage": beat["stage"], "text": str(beat.get("text") or "").strip(),
                            "start": span[0], "end": span[1]})
    else:
        listing = "\n".join(
            f"Частина {n + 1}: {o.get('summary', '')}\n" + "\n".join(
                f"  глава {c['n']}: {c['title']} — {c['summary']}" for c in chapters
                if parts[n][0]["start"] <= c["start"] <= parts[n][-1]["end"])
            for n, o in enumerate(outlines))
        merged = ask(REDUCE_PROMPT.format(context=context, stages=ARC_STAGES, parts=listing),
                      "зведення частин")
        headline = str(merged.get("headline") or "").strip()
        summary = str(merged.get("summary") or "").strip()
        by_n = {c["n"]: c for c in chapters}
        for beat in merged.get("arc") or []:
            a, b = by_n.get(beat.get("from_chapter")), by_n.get(beat.get("to_chapter") or beat.get("from_chapter"))
            if a and b and beat.get("stage") in ARC_STAGES:
                arc.append({"stage": beat["stage"], "text": str(beat.get("text") or "").strip(),
                            "start": min(a["start"], b["start"]), "end": max(a["end"], b["end"])})

    chatters = {m["user"] for m in stream.read("chat.json")} if stream.has("chat.json") else set()
    entities: dict[str, dict] = {}
    for known in known_entities or []:
        entities[known["name"].lower()] = {"name": known["name"], "type": known.get("type", "тема"),
                                           "aliases": list(known.get("aliases") or []),
                                           "description": known.get("description", ""), "known": True}
    for outline in outlines:
        for e in outline.get("entities") or []:
            name = str(e.get("name") or "").strip()
            if not name or name.lower() == str(meta.get("channel") or "").lower():
                continue  # the streamer has a profile note, he is not an entity of his own stream
            if e.get("type") == "глядач" or looks_like_viewer(name, chatters):
                continue  # viewers are taken from the chat itself; a nick read off the chat overlay is not a character
            slot = entities.setdefault(name.lower(), {"name": name, "aliases": [], "description": "",
                                                      "type": e.get("type") if e.get("type") in ENTITY_TYPES else "тема"})
            slot["aliases"] = sorted({*slot["aliases"], *[str(a).strip() for a in e.get("aliases") or [] if str(a).strip()]})
            slot["description"] = slot["description"] or str(e.get("description") or "").strip()
    entity_list = []
    for e in entities.values():
        e["appearances"] = find_appearances([e["name"], *e["aliases"]], lines)
        if e["appearances"] or not e.get("known"):
            e.pop("known", None)
            entity_list.append(e)

    notes = {"catchphrases": [], "humor": None, "habits": [], "running_jokes": []}
    for outline in outlines:
        sn = outline.get("streamer_notes") or {}
        for key in ("catchphrases", "running_jokes"):
            for item in sn.get(key) or []:
                span = index.resolve(item.get("from_id"), item.get("from_id")) if isinstance(item, dict) else None
                text = (item.get("text") if isinstance(item, dict) else str(item)) or ""
                if text.strip():
                    notes[key].append({"text": text.strip(), "at": span[0] if span else None})
        notes["habits"] += [str(h).strip() for h in sn.get("habits") or [] if str(h).strip()]
        notes["humor"] = notes["humor"] or (sn.get("humor") or None)
    notes = tidy_notes(notes, lines)

    def entities_in(start: float, end: float, named: list[str]) -> list[str]:
        """A moment is tagged only with entities from this stream's list (so links always
        lead somewhere): those the model named, plus those spoken of or seen in its seconds."""
        out = []
        for e in entity_list:
            names = [e["name"], *e["aliases"]]
            was_named = any(_matches(n, g) or _matches(g, n) for g in named if g.strip() for n in names)
            is_there = any(a["end"] > start and a["start"] < end for a in e["appearances"])
            if was_named or is_there:
                out.append(e["name"])
        return out

    # -- pass 2: moments
    moments = []
    for prefix in prefixes:
        reply = ask(prefix + MOMENTS_PROMPT.format(summary=summary, kinds=MOMENT_KINDS),
                     "пошук моментів")
        for m in reply.get("moments") or []:
            span = index.resolve(m.get("from_id"), m.get("to_id"), tighten=True)
            if span is None:
                rejected.append(f"момент «{m.get('title')}»: невідомі ID {m.get('from_id')}..{m.get('to_id')}")
                continue
            sig = signal_summary(signals, *span)
            scores = {k: m.get("scores", {}).get(k, 0) for k in ("hook", "emotion", "payoff", "standalone")}
            moments.append({
                "title": str(m.get("title") or "").strip(), "kind": m.get("kind") if m.get("kind") in MOMENT_KINDS else "інше",
                "start": span[0], "end": span[1], "duration": round(span[1] - span[0], 1),
                "why": str(m.get("why") or "").strip(), "hook": str(m.get("hook") or "").strip(),
                "quote": m.get("quote") or None,
                "entities": entities_in(span[0], span[1], [str(x) for x in m.get("entities") or []]),
                "scores": scores, "signals": sig, "score": final_score(scores, sig),
            })
    moments.sort(key=lambda m: m["start"])
    for n, m in enumerate(moments, 1):
        m["id"] = f"M{n:02d}"
    by_id = {m["id"]: m for m in moments}

    # -- pass 3: video ideas
    def clips_of(node: dict) -> list[dict]:
        clips = []
        for ref in node.get("moments") or []:
            m = by_id.get(str(ref).strip().upper())
            if m:
                clips.append({"start": m["start"], "end": m["end"], "moment": m["id"], "note": m["title"]})
            else:
                rejected.append(f"ідея: невідомий момент {ref}")
        for r in node.get("ranges") or []:
            span = index.resolve(r.get("from_id"), r.get("to_id"), tighten=True) if isinstance(r, dict) else None
            if span:
                clips.append({"start": span[0], "end": span[1], "moment": None, "note": str(r.get("note") or "").strip()})
        return merge_clips(clips)

    ideas = []
    if moments:
        # with a single part the whole log is still in the model's cache; otherwise work from the digest
        lead = prefixes[0] if len(parts) == 1 else PREFIX.format(
            context=context, rules=RULES, log="(журнал завеликий, працюй зі змістом, главами і моментами нижче)")
        reply = ask(lead + IDEAS_PROMPT.format(
            summary=summary,
            chapters="\n".join(f"{c['n']}. {c['title']} — {c['summary']}" for c in chapters),
            moments="\n".join(f"{m['id']} ({m['kind']}, {m['duration']:.0f} с, оцінка {m['score']}): {m['title']} — {m['why']}"
                              for m in moments)), "ідеї відео")
        for idea in reply.get("ideas") or []:
            fmt = idea.get("format") if idea.get("format") in ("кліп", "нарізка", "серія") else "кліп"
            parts_out = [{"title": str(p.get("title") or "").strip(), "clips": clips_of(p)}
                         for p in (idea.get("parts") or []) if isinstance(p, dict)] if fmt == "серія" else []
            parts_out = [p for p in parts_out if p["clips"]]
            clips = [] if parts_out else clips_of(idea)
            if not clips and not parts_out:
                rejected.append(f"ідея «{idea.get('title')}»: немає матеріалу")
                continue
            total = sum(c["end"] - c["start"] for c in clips) + sum(c["end"] - c["start"] for p in parts_out for c in p["clips"])
            ideas.append({"title": str(idea.get("title") or "").strip(), "format": fmt,
                          "pitch": str(idea.get("pitch") or "").strip(), "hook": str(idea.get("hook") or "").strip(),
                          "clips": clips, "parts": parts_out, "seconds": round(total, 1)})

    for line in rejected:
        print(f"відкинуто: {line}", file=sys.stderr)
    result = {
        "schema_version": 1, "model": settings.text_model, "log_parts": len(parts),
        "headline": headline, "summary": summary, "game": next((o.get("game") for o in outlines if o.get("game")), None) or meta.get("game"),
        "chapters": chapters, "arc": arc, "entities": entity_list, "moments": moments, "ideas": ideas,
        "streamer_notes": notes, "rejected": rejected,
    }
    stream.write("analysis.json", result)
    stream.file("log.txt").write_text(render(lines), encoding="utf-8")
    _forget(stream.file("llm_cache"))
    return result
