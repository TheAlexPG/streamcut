"""Stage 6: the Obsidian side. Notes for people, a categorised graph for the base.

The graph is a tree with a few cross links, never a star:

    Стрімер ─ Стріми ─ <stream> ─ Моменти стріму ─ M01, M02 ...
            │                   ├ Глядачі стріму ─ viewers
            │                   ├ У грі ─ characters, places, missions seen in it
            │                   └ Теми стріму ─ topics, running jokes, people
            ├ Ігри ─ <game> ─ Персонажі / Місця / Місії ─ their notes
            ├ Глядачі каналу ─ viewers
            └ Теми / Приколи / Люди ─ their notes

Every folder has a root note ("розділ") and things link to the root, so a stream
has a handful of edges instead of one per note. Characters, places and missions
belong to a game; viewers, topics and jokes belong to the channel.

Every generated note keeps its machine-written part between two markers
(Obsidian comments, invisible in reading view). Anything outside the markers is
the owner's own text and is never touched.

A stream note has the checkbox property `в_базі`. Ticked: the stream is woven
into the base. Unticked: the same full breakdown, linking to nothing outside
its own folder and referenced by nothing.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import yaml

from .config import IN_BASE_KEY, MOMENTS_DIR, PROFILE_NOTE, STREAMS_DIR, StreamDir, fmt_time

AUTO_START = "%%streamcut:start%%"
AUTO_END = "%%streamcut:end%%"
NOTES_HEADING = "## Нотатки"
GAMES_DIR, VIEWERS_DIR, CLIPS_DIR = "Ігри", "Глядачі", "Кліпи"
VIEWERS_ROOT = "Глядачі каналу"
GAME_FOLDERS = {"персонаж": "Персонажі", "місце": "Місця", "місія": "Місії"}  # belong to a game
GLOBAL_FOLDERS = {"людина": "Люди", "тема": "Теми", "прикол": "Приколи"}  # belong to the channel
HUB = "розділ"
ENTITY_KINDS = {"гра", "глядач", *GAME_FOLDERS, *GLOBAL_FOLDERS}


# ---------------------------------------------------------------- note plumbing

def split_note(text: str) -> tuple[dict, str]:
    match = re.match(r"^---\n(.*?)\n---\n?", text, flags=re.S)
    if not match:
        return {}, text
    return (yaml.safe_load(match.group(1)) or {}), text[match.end():]


def join_note(front: dict, body: str) -> str:
    dumped = yaml.safe_dump(front, allow_unicode=True, sort_keys=False, default_flow_style=False, width=1000).strip()
    return f"---\n{dumped}\n---\n{body.lstrip(chr(10))}"


def replace_auto(body: str, generated: str) -> str:
    block = f"{AUTO_START}\n{generated.strip()}\n{AUTO_END}"
    if AUTO_START in body and AUTO_END in body:
        head, _, rest = body.partition(AUTO_START)
        _, _, tail = rest.partition(AUTO_END)
        return f"{head}{block}{tail}"
    return f"{body.rstrip()}\n\n{block}\n" if body.strip() else f"{block}\n"


def manual_text(body: str) -> str:
    if AUTO_START in body and AUTO_END in body:
        head, _, rest = body.partition(AUTO_START)
        body = head + rest.partition(AUTO_END)[2]
    return body.strip()


def read_note(path: Path) -> tuple[dict, str]:
    return split_note(path.read_text(encoding="utf-8")) if path.exists() else ({}, "")


def safe_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|#^\[\]]', " ", str(name)))
    return cleaned.strip().rstrip(".")[:80].strip() or "без назви"


def link(target: str, label: str | None = None) -> str:
    """A link by full path, so two notes with the same name in different games never mix."""
    return f"[[{target}|{label or target.rsplit('/', 1)[-1]}]]"


def upsert(path: Path, front: dict, title: str, auto: str, intro: str = "", notes: bool = True,
           retitle: bool = False) -> None:
    """Create the note or refresh only its generated part and generated properties."""
    old_front, body = read_note(path)
    if retitle and body.strip():
        body = re.sub(r"\A# .*$", f"# {title}", body, count=1, flags=re.M)
    if not body.strip():
        body = f"# {title}\n\n" + (f"{intro}\n\n" if intro else "") + f"{AUTO_START}\n{AUTO_END}\n" \
               + (f"\n{NOTES_HEADING}\n\n" if notes else "")
    merged = {**front, **{k: v for k, v in old_front.items() if k not in front}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(join_note(merged, replace_auto(body, auto)), encoding="utf-8")


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _span(start: float, end: float) -> str:
    return f"{fmt_time(start)}–{fmt_time(end)}"


# ---------------------------------------------------------------- one stream, as the vault sees it

def is_in_base(stream: StreamDir) -> bool:
    return bool(read_note(stream.note)[0].get(IN_BASE_KEY, False))


def set_in_base(stream: StreamDir, value: bool) -> None:
    front, body = read_note(stream.note)
    front[IN_BASE_KEY] = bool(value)
    stream.note.write_text(join_note(front, body), encoding="utf-8")


def headline(stream: StreamDir) -> str:
    """The stream's meaningful name: set by hand, else written by the model, else the raw title."""
    meta = stream.read("stream.json")
    analysis = stream.read("analysis.json") if stream.has("analysis.json") else {}
    return str(meta.get("headline") or analysis.get("headline") or meta.get("title") or stream.path.name).strip()


def viewers_of(stream: StreamDir) -> list[dict]:
    """Who wrote in chat during the stream. Taken from the chat itself, not from the model."""
    if not stream.has("chat.json"):
        return []
    messages = stream.read("chat.json")
    counts = Counter(m["user"] for m in messages)
    return [{"name": name, "messages": n,
             "samples": [m["text"] for m in messages if m["user"] == name][:3]} for name, n in counts.most_common()]


def entity_target(entity: dict, game: str | None) -> str | None:
    """Where an entity's note lives. Characters, places and missions sit inside their game."""
    name, kind = safe_name(entity["name"]), entity.get("type")
    if kind == "глядач":
        return None  # viewers come from the chat log
    if kind == "гра":
        return f"{GAMES_DIR}/{name}/{name}"
    if kind in GAME_FOLDERS:
        return f"{GAMES_DIR}/{safe_name(game)}/{GAME_FOLDERS[kind]}/{name}" if game else f"{GAME_FOLDERS[kind]}/{name}"
    return f"{GLOBAL_FOLDERS.get(kind, 'Теми')}/{name}"


def stream_view(stream: StreamDir, vault: Path) -> dict:
    meta = stream.read("stream.json")
    analysis = stream.read("analysis.json")
    rel = stream.path.relative_to(vault).as_posix() if stream.path.is_relative_to(vault) else stream.path.name
    date = str(meta.get("date") or "")
    title = headline(stream)
    game = meta.get("game") or analysis.get("game")
    entities = []
    for e in analysis["entities"]:
        target = entity_target(e, game)
        if target is None or (e.get("type") == "гра" and game and safe_name(e["name"]).lower() == safe_name(game).lower()):
            continue
        entities.append({**e, "target": target})
    return {
        "stream": stream, "rel": rel, "date": date, "headline": title, "game": game,
        "note": f"{rel}/{safe_name(f'{date} {title}')}",
        # section notes carry plain names: each already hangs off its own stream in the graph
        "hubs": {"moments": f"{rel}/{MOMENTS_DIR}/Моменти", "clips": f"{rel}/{CLIPS_DIR}/Кліпи",
                 "viewers": f"{rel}/Глядачі", "game": f"{rel}/У грі", "topics": f"{rel}/Теми"},
        "old_hubs": {"moments": f"{rel}/{MOMENTS_DIR}/Моменти стріму {date}", "clips": f"{rel}/{CLIPS_DIR}/Кліпи стріму {date}",
                     "viewers": f"{rel}/Глядачі стріму {date}", "game": f"{rel}/У грі {date}", "topics": f"{rel}/Теми стріму {date}"},
        "entities": entities, "viewers": viewers_of(stream), "analysis": analysis, "meta": meta,
    }


def _moment_file(m: dict) -> str:
    return f"{m['id']} {safe_name(m['title'])}"


def _clips(stream: StreamDir) -> dict[str, list[Path]]:
    """Rendered clips by the moment they show. A clip remembers the seconds it was cut from
    (a .json beside it), so it finds its moment again after a re-analysis renumbers them."""
    import json

    moments = stream.read("analysis.json")["moments"] if stream.has("analysis.json") else []
    found: dict[str, list[Path]] = {}
    for path in sorted((stream.path / CLIPS_DIR).glob("*.mp4")) if (stream.path / CLIPS_DIR).is_dir() else []:
        key = path.name.split(" ", 1)[0].upper()
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            cut = json.loads(sidecar.read_text(encoding="utf-8"))
            overlap = lambda m: min(m["end"], cut["end"]) - max(m["start"], cut["start"])  # noqa: E731
            best = max(moments, key=overlap, default=None)
            key = best["id"] if best and overlap(best) > 0.5 * (cut["end"] - cut["start"]) else "—"
        found.setdefault(key, []).append(path)
    return found


def write_stream_notes(stream: StreamDir, vault: Path) -> None:
    view = stream_view(stream, vault)
    meta, analysis, rel, date, hubs = view["meta"], view["analysis"], view["rel"], view["date"], view["hubs"]
    transcript = stream.read("transcript.json")["segments"]
    tracks = stream.read("tracks.json") if stream.has("tracks.json") else None
    old_note = stream.note
    front, body = read_note(old_note)
    linked = bool(front.get(IN_BASE_KEY, False))
    targets = {e["name"]: e["target"] for e in view["entities"]}
    game_target = f"{GAMES_DIR}/{safe_name(view['game'])}/{safe_name(view['game'])}" if view["game"] else None

    def entity(name: str) -> str:
        return link(targets[name], name) if linked and name in targets else name

    def moment_link(m: dict) -> str:
        return link(f"{rel}/{MOMENTS_DIR}/{_moment_file(m)}", m["title"])

    by_id = {m["id"]: m for m in analysis["moments"]}
    clips = _clips(stream)
    game_entities = [e for e in view["entities"] if e["type"] in GAME_FOLDERS]
    topic_entities = [e for e in view["entities"] if e["type"] not in GAME_FOLDERS]

    # -- the stream note: a summary and links to its sections, not to every note
    sections = []
    if analysis["moments"]:
        sections.append(f"- {link(hubs['moments'], 'Моменти')} — {len(analysis['moments'])}")
    if clips:
        sections.append(f"- {link(hubs['clips'], 'Кліпи')} — {sum(len(v) for v in clips.values())}")
    if view["viewers"]:
        sections.append(f"- {link(hubs['viewers'], 'Глядачі')} — {len(view['viewers'])}")
    if game_entities:
        sections.append(f"- {link(hubs['game'], 'У грі')} — персонажі, місця й місії, що з'явились: {len(game_entities)}")
    if topic_entities:
        sections.append(f"- {link(hubs['topics'], 'Теми')} — {len(topic_entities)}")
    out = [f"> {analysis['summary']}", ""]
    if linked and game_target:
        out += [f"**Гра:** {link(game_target, view['game'])}", ""]
    elif view["game"]:
        out += [f"**Гра:** {view['game']}", ""]
    if not linked:
        out += ["*Цей розбір не прив'язаний до загальної бази. Постав галку `в_базі` у властивостях нотатки "
                "і запусти `streamcut sync`, щоб додати його.*", ""]
    out += ["## Розділи", ""] + sections + [""]
    if analysis["arc"]:
        out += ["## Сюжет", ""] + [f"- **{b['stage']}** ({_span(b['start'], b['end'])}) — {b['text']}"
                                   for b in analysis["arc"]] + [""]
    if analysis["chapters"]:
        out += ["## Глави", "", "| № | Час | Глава | Про що |", "|---|---|---|---|"]
        out += [f"| {c['n']} | {_span(c['start'], c['end'])} | {_cell(c['title'])} | {_cell(c['summary'])} |"
                for c in analysis["chapters"]] + [""]
    if analysis["moments"]:
        out += ["## Найкращі моменти", "", "| Оцінка | Час | Тривалість | Вид | Момент |", "|---|---|---|---|---|"]
        out += [f"| {m['score']} | {_span(m['start'], m['end'])} | {m['duration']:.0f} с | {m['kind']} | {m['id']} {_cell(m['title'])} |"
                for m in sorted(analysis["moments"], key=lambda m: -m["score"])] + [""]
    if analysis["ideas"]:
        out += ["## Ідеї для відео", ""]

        def clip_line(c: dict) -> str:
            label = f"{c['moment']} {by_id[c['moment']]['title']}" if c["moment"] in by_id else (c["note"] or "відрізок")
            return f"{_span(c['start'], c['end'])} — {label}"

        for n, idea in enumerate(analysis["ideas"], 1):
            out += [f"### {n}. {idea['title']}", f"*{idea['format']}, ≈{idea['seconds']:.0f} с матеріалу*", "", idea["pitch"]]
            if idea["hook"]:
                out.append(f"- **Початок:** {idea['hook']}")
            out += [f"- {clip_line(c)}" for c in idea["clips"]]
            for k, part in enumerate(idea["parts"], 1):
                out.append(f"- **Частина {k}: {part['title']}**")
                out += [f"    - {clip_line(c)}" for c in part["clips"]]
            out.append("")
    if tracks:
        out += ["## Звукові доріжки", ""] + [f"- {n}" for n in tracks["notes"]] + [""]
    out += ["## Дані для монтажу", "",
            "Точні таймкоди по словах, сигнали та описи кадрів лежать у теці `data/` поруч "
            "(`transcript.json`, `signals.json`, `visual.json`, `analysis.json`, `log.txt`)."]

    new_front = {"тип": "стрім", "дата": date or None, "канал": meta.get("channel"),
                 "гра": (link(game_target, view["game"]) if linked and game_target else view["game"]),
                 "тривалість": fmt_time(meta["duration"]), "моментів": len(analysis["moments"]), IN_BASE_KEY: linked}
    note = vault / f"{view['note']}.md" if stream.path.is_relative_to(vault) else stream.path / f"{Path(view['note']).name}.md"
    if old_note.exists() and old_note != note:
        old_note.rename(note)  # the stream got a better name; the note keeps its text and its checkbox
    title = f"{date} {view['headline']}".strip()
    front, body = read_note(note)
    if body.strip():
        body = re.sub(r"\A# .*$", f"# {title}", body, count=1, flags=re.M)
    upsert_front = {**new_front, **{k: v for k, v in front.items() if k not in new_front}}
    if not body.strip():
        body = f"# {title}\n\n{AUTO_START}\n{AUTO_END}\n\n{NOTES_HEADING}\n\n"
    note.write_text(join_note(upsert_front, replace_auto(body, "\n".join(out))), encoding="utf-8")

    # -- section: moments
    stream.moments_dir.mkdir(exist_ok=True)
    wanted = set()
    for m in analysis["moments"]:
        path = stream.moments_dir / f"{_moment_file(m)}.md"
        wanted.add(path.name)
        spoken = " ".join(s["text"] for s in transcript if s["end"] > m["start"] and s["start"] < m["end"])
        lines = [f"**{_span(m['start'], m['end'])}** · {m['duration']:.0f} с · {m['kind']} · оцінка **{m['score']}**", "",
                 m["why"], ""]
        if m["hook"]:
            lines.append(f"- **Початок:** {m['hook']}")
        if m["quote"]:
            lines.append(f"- **Цитата:** «{m['quote']}»")
        figures = [x for x in m["entities"] if x in targets]
        if figures:
            lines.append("- **Фігурують:** " + ", ".join(entity(x) for x in figures))
        s = m["scores"]
        lines += [f"- **Оцінки:** початок {s['hook']}, емоція {s['emotion']}, розв'язка {s['payoff']}, "
                  f"самодостатність {s['standalone']}",
                  f"- **Сигнали:** гучність {m['signals']['loud_z']:+.1f}σ, повідомлень у чаті {m['signals']['chat']}"]
        for clip in clips.get(m["id"], []):
            lines += ["", "### Кліп", "", f"![[{rel}/{CLIPS_DIR}/{clip.name}]]"]
        lines += ["", "### Що сказано", "", spoken or "*(мови немає)*"]
        upsert(path, {"тип": "момент", "початок": m["start"], "кінець": m["end"], "оцінка": m["score"], "вид": m["kind"]},
               m["title"], "\n".join(lines), notes=False)
    for old in stream.moments_dir.glob("M[0-9][0-9] *.md"):
        if old.name not in wanted:
            leftover = re.sub(r"^# .*$", "", manual_text(read_note(old)[1]), flags=re.M).strip()
            if not leftover:  # nothing hand-written in it: safe to drop a moment that no longer exists
                old.unlink()
    rows = ["| Оцінка | Час | Вид | Момент |", "|---|---|---|---|"] + [
        f"| {m['score']} | {_span(m['start'], m['end'])} | {m['kind']} | {moment_link(m)} |"
        for m in sorted(analysis["moments"], key=lambda m: -m["score"])]
    def hub_path(key: str) -> Path:
        path = stream.path / f"{hubs[key][len(rel) + 1:]}.md"
        old = stream.path / f"{view['old_hubs'][key][len(rel) + 1:]}.md"
        if old.exists() and not path.exists():
            old.rename(path)  # sections used to carry the stream's date in their names
        return path

    upsert(hub_path("moments"), {"тип": HUB}, "Моменти", "\n".join(rows), notes=False, retitle=True)

    # -- section: clips
    if clips:
        rows = []
        for moment_id, files in clips.items():
            m = by_id.get(moment_id)
            for clip in files:
                rows += [f"### {clip.stem}", (f"З моменту {moment_link(m)}" if m else ""), "", f"![[{rel}/{CLIPS_DIR}/{clip.name}]]", ""]
        upsert(hub_path("clips"), {"тип": HUB}, "Кліпи", "\n".join(rows), notes=False, retitle=True)
    # -- section: viewers of this stream
    if view["viewers"]:
        rows = [f"- {link(f'{VIEWERS_DIR}/{safe_name(v['name'])}', v['name']) if linked else v['name']} — "
                f"{v['messages']} повідомл.: " + "; ".join(f"«{t[:80]}»" for t in v["samples"]) for v in view["viewers"]]
        upsert(hub_path("viewers"), {"тип": HUB}, "Глядачі", "\n".join(rows), notes=False, retitle=True)
    # -- sections: what appeared from the game, and channel-wide topics
    for key, items, name in (("game", game_entities, "У грі"), ("topics", topic_entities, "Теми")):
        path = hub_path(key)
        if not items:
            if path.exists() and not re.sub(r"^# .*$", "", manual_text(read_note(path)[1]), flags=re.M).strip():
                path.unlink()
            continue
        rows = []
        for e in sorted(items, key=lambda e: (e["type"], e["name"])):
            where = ", ".join(_span(a["start"], a["end"]) for a in e["appearances"][:8]) or "лише зі змісту"
            rows.append(f"- {entity(e['name'])} *({e['type']})* — {e['description']} **Де:** {where}")
        upsert(path, {"тип": HUB}, name, "\n".join(rows), notes=False, retitle=True)


# ---------------------------------------------------------------- the shared base

def all_streams(vault: Path) -> list[StreamDir]:
    root = vault / STREAMS_DIR
    if not root.is_dir():
        return []
    return [StreamDir(p) for p in sorted(root.iterdir()) if (p / "data" / "analysis.json").exists()]


def entity_notes(vault: Path) -> list[Path]:
    """Every entity note in the base (games, their characters/places/missions, viewers, topics...)."""
    found = []
    for folder in (GAMES_DIR, VIEWERS_DIR, *GAME_FOLDERS.values(), *GLOBAL_FOLDERS.values()):
        for path in (vault / folder).rglob("*.md") if (vault / folder).is_dir() else []:
            if read_note(path)[0].get("тип") in ENTITY_KINDS:
                found.append(path)
    return found


def _description(path: Path) -> str:
    text = re.sub(r"^#+ .*$", "", manual_text(read_note(path)[1]), flags=re.M).strip()
    return text.split("\n\n")[0][:300]


def known_entities(vault: Path, game: str | None = None) -> list[dict]:
    """What the base already knows about this game and the channel; fed to the models so
    names stay the same from stream to stream. Viewers are left out (the chat names them)."""
    out = []
    inside_game = f"{GAMES_DIR}/{safe_name(game)}/" if game else None
    for path in entity_notes(vault):
        front, _ = read_note(path)
        rel = path.relative_to(vault).as_posix()
        if front.get("тип") == "глядач" or (rel.startswith(f"{GAMES_DIR}/") and not (inside_game and rel.startswith(inside_game))):
            continue
        out.append({"name": path.stem, "type": front.get("тип"), "aliases": list(front.get("aliases") or []),
                    "description": _description(path)})
    return out


def merge_entities(vault: Path, source: str, targets: list[str]) -> dict:
    """Fold a duplicate entity into the right one, in every stream's breakdown.

    One target: "Moses Watkin" into "Moses" — its appearances, moments and names move over,
    and the old name stays as an alias, so later streams and `find` still recognise it.
    Several targets: a pair recorded as one ("Jason & Lucia") is split between its members;
    its other names cannot be told apart automatically and are only reported.
    The duplicate's note is removed unless its owner wrote something in it.
    """
    key = source.strip().lower()
    targets = [t.strip() for t in targets if t.strip()]
    if not targets or key in {t.lower() for t in targets}:
        raise ValueError("треба назвати сутність-дубль і хоча б одну іншу, в яку її влити")
    report = {"streams": [], "removed": [], "kept": [], "loose_aliases": set(), "found": False}

    def is_generated(text: str) -> bool:
        return not re.sub(r"^#+ .*$", "", text, flags=re.M).strip()

    for stream in all_streams(vault):
        analysis = stream.read("analysis.json")
        old = next((e for e in analysis["entities"] if e["name"].lower() == key), None)
        names = list(targets)
        touched = False
        if old:
            report["found"] = True
            analysis["entities"].remove(old)
            for n, name in enumerate(targets):
                into = next((e for e in analysis["entities"] if e["name"].lower() == name.lower()), None)
                if into is None:
                    into = {**old, "name": name, "aliases": [], "appearances": []}
                    analysis["entities"].append(into)
                names[n] = into["name"]
                seen = {(a["start"], a["end"]) for a in into["appearances"]}
                into["appearances"] = sorted(into["appearances"] + [a for a in old["appearances"]
                                                                    if (a["start"], a["end"]) not in seen],
                                             key=lambda a: a["start"])
                if len(targets) == 1:
                    into["aliases"] = sorted({*(into.get("aliases") or []), old["name"], *(old.get("aliases") or [])}
                                             - {into["name"]})
                else:  # the pair's own name is not another name for one of its members
                    into["aliases"] = [a for a in into.get("aliases") or [] if a.lower() != key]
            if len(targets) > 1:
                report["loose_aliases"] |= {a for a in old.get("aliases") or [] if a.lower() != key}
            touched = True
        for moment in analysis["moments"]:
            if any(n.lower() == key for n in moment["entities"]):
                rest = [n for n in moment["entities"] if n.lower() != key]
                moment["entities"] = rest + [n for n in names if n not in rest]
                touched = True
        if touched:
            stream.write("analysis.json", analysis)
            report["streams"].append(stream.path.name)

    for path in entity_notes(vault):
        front, body = read_note(path)
        if path.stem.lower() != safe_name(source).lower() or front.get("тип") == "глядач":
            continue
        report["found"] = True
        if len(targets) == 1:  # names the owner added by hand move over with everything else
            target = path.with_name(f"{safe_name(targets[0])}.md")
            if target.exists():
                target_front, target_body = read_note(target)
                target_front["aliases"] = sorted({*(target_front.get("aliases") or []), path.stem,
                                                  *(front.get("aliases") or [])} - {target.stem})
                target.write_text(join_note(target_front, target_body), encoding="utf-8")
        else:
            report["loose_aliases"] |= set(front.get("aliases") or [])
        paragraphs = [x for x in manual_text(body).split("\n\n") if not is_generated(x)]
        if len(paragraphs) <= 1:  # only the description it was created with
            path.unlink()
            report["removed"].append(path.relative_to(vault).as_posix())
        else:
            report["kept"].append(path.relative_to(vault).as_posix())
    if len(targets) > 1:  # in the members' notes too, the pair's name is nobody's other name
        for path in entity_notes(vault):
            front, body = read_note(path)
            kept = [a for a in front.get("aliases") or [] if str(a).lower() != key]
            if path.stem.lower() in {safe_name(t).lower() for t in targets} and kept != (front.get("aliases") or []):
                path.write_text(join_note({**front, "aliases": kept}, body), encoding="utf-8")
                report["found"] = True
    report["loose_aliases"] = sorted(report["loose_aliases"] - {source.strip()})
    if report["found"]:
        sync(vault)
    return report


def profile_text(vault: Path) -> str | None:
    path = vault / PROFILE_NOTE
    return (manual_text(read_note(path)[1]) or None) if path.exists() else None


def _adopt_legacy(vault: Path, target: Path) -> None:
    """Notes made before entities moved under their games: bring one along instead of duplicating it."""
    if target.exists():
        return
    for old in (vault / target.parent.name / target.name, vault / GAMES_DIR / target.name):
        if old.exists() and old != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            old.rename(target)
            return


def sync(vault: Path) -> dict:
    streams = all_streams(vault)
    linked = [s for s in streams if is_in_base(s)]
    for stream in streams:  # first, so every stream note has its final name before anything links to it
        write_stream_notes(stream, vault)
    views = [stream_view(s, vault) for s in linked]
    written: set[Path] = set()
    created: list[str] = []

    def write(target: str, front: dict, title: str, auto: str, intro: str = "", notes: bool = True,
              retitle: bool = False) -> None:
        path = vault / f"{target}.md"
        _adopt_legacy(vault, path)
        if not path.exists():
            created.append(target)
        upsert(path, front, title, auto, intro, notes, retitle)
        written.add(path)

    # -- entities, grouped by where they live
    registry: dict[str, dict] = {}
    for view in views:
        for e in view["entities"]:
            slot = registry.setdefault(e["target"].lower(), {
                "target": e["target"], "name": safe_name(e["name"]), "type": e["type"], "aliases": set(),
                "description": e["description"], "game": view["game"] if e["type"] in GAME_FOLDERS else None, "refs": []})
            slot["aliases"] |= set(e["aliases"])
            moments = [m for m in view["analysis"]["moments"] if e["name"] in m["entities"]]
            slot["refs"].append({"view": view, "appearances": e["appearances"], "moments": moments})
    games: dict[str, dict] = {}
    for view in views:
        if view["game"]:
            games.setdefault(safe_name(view["game"]), {"streams": [], "members": {}})["streams"].append(view)
    for e in registry.values():
        if e["type"] == "гра":
            games.setdefault(e["name"], {"streams": [], "members": {}})
        elif e["game"]:
            games.setdefault(safe_name(e["game"]), {"streams": [], "members": {}})["members"].setdefault(e["type"], []).append(e)

    for e in registry.values():
        if e["type"] == "гра":
            continue  # written below as a game root
        out = ["## У стрімах", ""]
        for ref in e["refs"]:
            view = ref["view"]
            hub = view["hubs"]["game" if e["type"] in GAME_FOLDERS else "topics"]
            out.append(f"### {link(hub, f'{view['date']} {view['headline']}')}")
            out += [f"- {_span(a['start'], a['end'])} ({' + '.join(a['sources'])})" for a in ref["appearances"]]
            out += [f"- момент: {link(f'{view['rel']}/{MOMENTS_DIR}/{_moment_file(m)}', m['title'])} "
                    f"({_span(m['start'], m['end'])}, оцінка {m['score']})" for m in sorted(ref["moments"], key=lambda m: -m["score"])]
            out.append("")
        old_aliases = read_note(vault / f"{e['target']}.md")[0].get("aliases") or []
        front = {"тип": e["type"], "aliases": sorted({*old_aliases, *e["aliases"]} - {e["name"]})}
        if e["game"]:
            game = safe_name(e["game"])
            front["гра"] = link(f"{GAMES_DIR}/{game}/{game}", game)
        write(e["target"], front, e["name"], "\n".join(out), intro=e["description"])

    # -- games: a root per game, a root per category inside it, and the root of all games
    for game, info in sorted(games.items()):
        categories = []
        for kind, folder in GAME_FOLDERS.items():
            members = sorted(info["members"].get(kind, []), key=lambda e: e["name"])
            if not members:
                continue
            target = f"{GAMES_DIR}/{game}/{folder}/{folder}"
            old = vault / f"{target} — {game}.md"
            if old.exists() and not (vault / f"{target}.md").exists():
                old.rename(vault / f"{target}.md")  # the game's name used to be repeated in the section's name
            write(target, {"тип": HUB}, folder,
                  "\n".join(f"- {link(e['target'], e['name'])} — {e['description']}" for e in members),
                  notes=False, retitle=True)
            categories.append(f"- {link(target, folder)} — {len(members)}")
        mentioned = registry.get(f"{GAMES_DIR}/{game}/{game}".lower())
        out = ["## Стріми", ""] + ([f"- {link(v['note'], f'{v['date']} {v['headline']}')}" for v in info["streams"]]
                                   or ["Поки жодного стріму з цієї гри в базі."])
        if mentioned:
            out += ["", "## Згадується", ""] + [f"- {link(r['view']['hubs']['topics'], f'{r['view']['date']} {r['view']['headline']}')}"
                                                 for r in mentioned["refs"]]
        out += ["", "## Світ гри", ""] + (categories or ["Ще нічого не розібрано."])
        write(f"{GAMES_DIR}/{game}/{game}", {"тип": "гра"}, game, "\n".join(out),
              intro=mentioned["description"] if mentioned else "")
    if games:
        write(f"{GAMES_DIR}/{GAMES_DIR}", {"тип": HUB}, GAMES_DIR,
              "\n".join(f"- {link(f'{GAMES_DIR}/{g}/{g}', g)} — стрімів: {len(i['streams'])}" for g, i in sorted(games.items())),
              notes=False)

    # -- channel-wide categories: topics, running jokes, people
    for kind, folder in GLOBAL_FOLDERS.items():
        members = sorted((e for e in registry.values() if e["type"] == kind or
                          (e["type"] not in GAME_FOLDERS and e["type"] != "гра" and e["target"].startswith(f"{folder}/"))),
                         key=lambda e: e["name"])
        if members:
            write(f"{folder}/{folder}", {"тип": HUB}, folder,
                  "\n".join(f"- {link(e['target'], e['name'])} — {e['description']}" for e in members), notes=False)

    # -- viewers: one note each, linked from the channel root and from each stream's own list
    viewers: dict[str, list[tuple[dict, dict]]] = {}
    for view in views:
        for v in view["viewers"]:
            viewers.setdefault(safe_name(v["name"]), []).append((view, v))
    for name, seen in sorted(viewers.items()):
        out = ["## У стрімах", ""]
        for view, v in seen:
            out.append(f"- {link(view['hubs']['viewers'], f'{view['date']} {view['headline']}')} — {v['messages']} повідомл.: "
                       + "; ".join(f"«{t[:80]}»" for t in v["samples"]))
        write(f"{VIEWERS_DIR}/{name}", {"тип": "глядач", "стрімів": len(seen),
                                        "повідомлень": sum(v["messages"] for _, v in seen)}, name, "\n".join(out))
    if viewers:
        ranked = sorted(viewers.items(), key=lambda kv: -sum(v["messages"] for _, v in kv[1]))
        write(f"{VIEWERS_DIR}/{VIEWERS_ROOT}", {"тип": HUB}, VIEWERS_ROOT,
              "\n".join(f"- {link(f'{VIEWERS_DIR}/{n}', n)} — стрімів: {len(s)}, повідомлень: {sum(v['messages'] for _, v in s)}"
                        for n, s in ranked), notes=False)

    # -- notes that used to be generated but nothing in the base refers to now
    for path in entity_notes(vault):
        if path not in written:
            front, body = read_note(path)
            path.write_text(join_note(front, replace_auto(body, "## У стрімах\n\nПоки не фігурує в жодному стрімі з бази.")),
                            encoding="utf-8")
    for folder in GAME_FOLDERS.values():  # empty leftovers of the old flat layout
        old = vault / folder
        if old.is_dir() and not any(old.iterdir()):
            old.rmdir()

    # -- roots: all streams, and the streamer's profile on top of everything
    if views:
        write(f"{STREAMS_DIR}/{STREAMS_DIR}", {"тип": HUB}, STREAMS_DIR,
              "\n".join(f"- {link(v['note'], f'{v['date']} {v['headline']}')} — {v['game'] or 'гра невідома'}, "
                        f"моментів: {len(v['analysis']['moments'])}" for v in views), notes=False)
    profile = vault / PROFILE_NOTE
    front, body = read_note(profile)
    if not profile.exists():
        front = {"тип": "стрімер"}
        body = ("# Стрімер\n\n## Фішки і приколи\n\nСюди можна дописувати своє: коронні фрази, жарти для своїх, "
                "що він любить і чого не любить. Аналіз наступних стрімів це враховуватиме.\n\n"
                f"{AUTO_START}\n{AUTO_END}\n")
    roots = [(f"{STREAMS_DIR}/{STREAMS_DIR}", STREAMS_DIR, bool(views)), (f"{GAMES_DIR}/{GAMES_DIR}", GAMES_DIR, bool(games)),
             (f"{VIEWERS_DIR}/{VIEWERS_ROOT}", VIEWERS_ROOT, bool(viewers))]
    roots += [(f"{folder}/{folder}", folder, (vault / folder / f"{folder}.md") in written) for folder in GLOBAL_FOLDERS.values()]
    out = ["## База", ""] + ([f"- {link(target, label)}" for target, label, present in roots if present]
                             or ["Ще немає стрімів у базі."]) + ["", "## Спостереження зі стрімів", ""]
    for view in views:
        notes = view["analysis"].get("streamer_notes") or {}
        rows = [f"- фраза: «{c['text']}»" + (f" — {c['said']} разів" if c.get("said") else "")
                + (f" ({fmt_time(c['at'])})" if c.get("at") is not None else "")
                for c in notes.get("catchphrases") or []]
        rows += [f"- прикол: {j['text']}" + (f" ({fmt_time(j['at'])})" if j.get("at") is not None else "")
                 for j in notes.get("running_jokes") or []]
        rows += [f"- манера: {h}" for h in notes.get("habits") or []]
        if notes.get("humor"):
            rows.append(f"- гумор: {notes['humor']}")
        if rows:
            out += [f"**{view['date']} {view['headline']}**"] + rows + [""]
    profile.write_text(join_note(front, replace_auto(body, "\n".join(out))), encoding="utf-8")

    return {"streams": len(streams), "in_base": [s.path.name for s in linked],
            "standalone": [s.path.name for s in streams if s not in linked],
            "entities": len(registry) + len(viewers), "created": created}


# ---------------------------------------------------------------- search for the editing agent

def find(vault: Path, query: str, only: StreamDir | None = None, include_standalone: bool = False) -> list[dict]:
    from .analyze import _matches

    streams = [only] if only else [s for s in all_streams(vault) if include_standalone or is_in_base(s)]
    note_aliases: dict[str, list[str]] = {}
    for path in entity_notes(vault):  # aliases written by hand in an entity's note count too ("Люсія" for "Lucia")
        note_aliases.setdefault(path.stem.lower(), []).extend(str(a) for a in read_note(path)[0].get("aliases") or [])
    hits = []
    for stream in streams:
        analysis = stream.read("analysis.json")
        name = stream.path.name
        for m in analysis["moments"]:
            text = " ".join([m["title"], m["why"], m["quote"] or "", " ".join(m["entities"])])
            if _matches(query, text):
                hits.append({"stream": name, "kind": "момент", "id": m["id"], "start": m["start"], "end": m["end"],
                             "score": m["score"], "text": m["title"]})
        for e in analysis["entities"]:
            names = [e["name"], *e["aliases"], *note_aliases.get(safe_name(e["name"]).lower(), [])]
            if not any(_matches(query, n) or _matches(n, query) for n in names):
                continue
            for a in e["appearances"]:
                inside = [m for m in analysis["moments"] if m["end"] > a["start"] and m["start"] < a["end"]]
                hits.append({"stream": name, "kind": "поява", "id": None, "start": a["start"], "end": a["end"],
                             "score": max((m["score"] for m in inside), default=0),
                             "text": f"{e['name']} ({' + '.join(a['sources'])})"
                                     + (f"; моменти: {', '.join(m['id'] for m in inside)}" if inside else "")})
        for s in stream.read("transcript.json")["segments"]:
            if _matches(query, s["text"]):
                hits.append({"stream": name, "kind": "репліка", "id": s["id"], "start": s["start"], "end": s["end"],
                             "score": 0, "text": s["text"]})
    rank = {"момент": 0, "поява": 1, "репліка": 2}
    return sorted(hits, key=lambda h: (rank[h["kind"]], -h["score"], h["stream"], h["start"]))
