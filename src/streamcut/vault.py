"""Stage 6: the Obsidian side. Notes for people, links for the shared base.

Every generated note keeps its machine-written part between two markers
(Obsidian comments, invisible in reading view). Anything outside the markers
is the owner's own text and is never touched.

A stream note has the checkbox property `в_базі`. Ticked: the stream is woven
into the shared base (entity notes link to it, it links to them). Unticked:
the same full breakdown, standing alone, referenced by nothing.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .config import IN_BASE_KEY, MOMENTS_DIR, PROFILE_NOTE, STREAM_NOTE, STREAMS_DIR, StreamDir, fmt_time

AUTO_START = "%%streamcut:start%%"
AUTO_END = "%%streamcut:end%%"
TYPE_FOLDERS = {"гра": "Ігри", "персонаж": "Персонажі", "людина": "Люди", "глядач": "Глядачі",
                "місце": "Місця", "тема": "Теми", "прикол": "Приколи"}
NOTES_HEADING = "## Нотатки"


# ---------------------------------------------------------------- note plumbing

def split_note(text: str) -> tuple[dict, str]:
    match = re.match(r"^---\n(.*?)\n---\n?", text, flags=re.S)
    if not match:
        return {}, text
    return (yaml.safe_load(match.group(1)) or {}), text[match.end():]


def join_note(front: dict, body: str) -> str:
    dumped = yaml.safe_dump(front, allow_unicode=True, sort_keys=False, default_flow_style=False).strip()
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
    return re.sub(r'[\\/:*?"<>|#^\[\]]', " ", name).strip().rstrip(".")[:80] or "без назви"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _span(start: float, end: float) -> str:
    return f"{fmt_time(start)}–{fmt_time(end)}"


# ---------------------------------------------------------------- one stream

def is_in_base(stream: StreamDir) -> bool:
    return bool(read_note(stream.note)[0].get(IN_BASE_KEY, False))


def set_in_base(stream: StreamDir, value: bool) -> None:
    front, body = read_note(stream.note)
    front[IN_BASE_KEY] = bool(value)
    stream.note.write_text(join_note(front, body), encoding="utf-8")


def _moment_file(m: dict) -> str:
    return f"{m['id']} {safe_name(m['title'])}"


def write_stream_notes(stream: StreamDir, vault: Path) -> None:
    meta = stream.read("stream.json")
    analysis = stream.read("analysis.json")
    transcript = stream.read("transcript.json")["segments"]
    tracks = stream.read("tracks.json") if stream.has("tracks.json") else None
    front, body = read_note(stream.note)
    linked = bool(front.get(IN_BASE_KEY, False))
    rel = stream.path.relative_to(vault).as_posix() if stream.path.is_relative_to(vault) else stream.path.name

    def entity(name: str) -> str:
        return f"[[{safe_name(name)}]]" if linked else name

    def moment_link(m: dict) -> str:
        return f"[[{rel}/{MOMENTS_DIR}/{_moment_file(m)}|{m['title']}]]"

    by_id = {m["id"]: m for m in analysis["moments"]}
    out = [f"> {analysis['summary']}", ""]
    if not linked:
        out += ["*Цей розбір не прив'язаний до загальної бази. Постав галку `в_базі` у властивостях нотатки "
                "і запусти `streamcut sync`, щоб додати його.*", ""]
    if analysis["arc"]:
        out += ["## Сюжет", ""] + [f"- **{b['stage']}** ({_span(b['start'], b['end'])}) — {b['text']}"
                                   for b in analysis["arc"]] + [""]
    if analysis["chapters"]:
        out += ["## Глави", "", "| № | Час | Глава | Про що |", "|---|---|---|---|"]
        out += [f"| {c['n']} | {_span(c['start'], c['end'])} | {_cell(c['title'])} | {_cell(c['summary'])} |"
                for c in analysis["chapters"]] + [""]
    if analysis["moments"]:
        out += ["## Найкращі моменти", "", "| Оцінка | Час | Тривалість | Вид | Момент |", "|---|---|---|---|---|"]
        out += [f"| {m['score']} | {_span(m['start'], m['end'])} | {m['duration']:.0f} с | {m['kind']} | {moment_link(m)} |"
                for m in sorted(analysis["moments"], key=lambda m: -m["score"])] + [""]
    if analysis["ideas"]:
        out += ["## Ідеї для відео", ""]
        for n, idea in enumerate(analysis["ideas"], 1):
            out += [f"### {n}. {idea['title']}", f"*{idea['format']}, ≈{idea['seconds']:.0f} с матеріалу*", "",
                    idea["pitch"]]
            if idea["hook"]:
                out.append(f"- **Початок:** {idea['hook']}")

            def clip_line(c: dict) -> str:
                label = moment_link(by_id[c["moment"]]) if c["moment"] in by_id else (c["note"] or "відрізок")
                return f"{_span(c['start'], c['end'])} — {label}"

            out += [f"- {clip_line(c)}" for c in idea["clips"]]
            for k, part in enumerate(idea["parts"], 1):
                out.append(f"- **Частина {k}: {part['title']}**")
                out += [f"    - {clip_line(c)}" for c in part["clips"]]
            out.append("")
    if analysis["entities"]:
        out += ["## Хто і що фігурує", ""]
        for e in sorted(analysis["entities"], key=lambda e: (e["type"], e["name"])):
            where = ", ".join(_span(a["start"], a["end"]) for a in e["appearances"][:8]) or "лише зі змісту"
            more = f" …ще {len(e['appearances']) - 8}" if len(e["appearances"]) > 8 else ""
            out.append(f"- {entity(e['name'])} *({e['type']})* — {e['description']} **Де:** {where}{more}")
        out.append("")
    if tracks:
        out += ["## Звукові доріжки", ""] + [f"- {n}" for n in tracks["notes"]] + [""]
    out += ["## Дані для монтажу", "",
            "Точні таймкоди по словах, сигнали та описи кадрів лежать у теці `data/` поруч "
            "(`transcript.json`, `signals.json`, `visual.json`, `analysis.json`, `log.txt`)."]

    new_front = {
        "тип": "стрім", "дата": meta.get("date"), "канал": meta.get("channel"),
        "гра": analysis.get("game") or meta.get("game"), "тривалість": fmt_time(meta["duration"]),
        "моментів": len(analysis["moments"]), IN_BASE_KEY: linked,
    }
    front = {**new_front, **{k: v for k, v in front.items() if k not in new_front}}
    if not body.strip():
        body = f"# {meta.get('title') or stream.path.name}\n\n{AUTO_START}\n{AUTO_END}\n\n{NOTES_HEADING}\n\n"
    stream.note.write_text(join_note(front, replace_auto(body, "\n".join(out))), encoding="utf-8")

    # -- one note per moment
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
        if m["entities"]:
            lines.append("- **Фігурують:** " + ", ".join(entity(x) for x in m["entities"]))
        s = m["scores"]
        lines += [f"- **Оцінки:** початок {s['hook']}, емоція {s['emotion']}, розв'язка {s['payoff']}, "
                  f"самодостатність {s['standalone']}",
                  f"- **Сигнали:** гучність {m['signals']['loud_z']:+.1f}σ, повідомлень у чаті {m['signals']['chat']}",
                  "", "### Що сказано", "", spoken or "*(мови немає)*"]
        m_front, m_body = read_note(path)
        m_front = {**m_front, "тип": "момент", "стрім": stream.path.name, "початок": m["start"], "кінець": m["end"],
                   "оцінка": m["score"], "вид": m["kind"]}
        if not m_body.strip():
            m_body = f"# {m['title']}\n\n{AUTO_START}\n{AUTO_END}\n"
        path.write_text(join_note(m_front, replace_auto(m_body, "\n".join(lines))), encoding="utf-8")
    for old in stream.moments_dir.glob("M[0-9][0-9] *.md"):
        if old.name in wanted:
            continue
        _, old_body = read_note(old)
        leftover = re.sub(r"^# .*$", "", manual_text(old_body), flags=re.M).strip()
        if not leftover:  # nothing hand-written in it: safe to drop a moment that no longer exists
            old.unlink()


# ---------------------------------------------------------------- the shared base

def all_streams(vault: Path) -> list[StreamDir]:
    root = vault / STREAMS_DIR
    if not root.is_dir():
        return []
    return [StreamDir(p) for p in sorted(root.iterdir()) if (p / "data" / "analysis.json").exists()]


def entity_notes(vault: Path) -> dict[str, Path]:
    found = {}
    for folder in TYPE_FOLDERS.values():
        for path in (vault / folder).glob("*.md") if (vault / folder).is_dir() else []:
            found[path.stem.lower()] = path
    return found


def known_entities(vault: Path) -> list[dict]:
    """What the base already knows; fed to the models so names stay consistent across streams."""
    folders = {v: k for k, v in TYPE_FOLDERS.items()}
    out = []
    for path in entity_notes(vault).values():
        front, body = read_note(path)
        text = re.sub(r"^#+ .*$", "", manual_text(body), flags=re.M).strip()
        out.append({"name": path.stem, "type": front.get("тип") or folders.get(path.parent.name, "тема"),
                    "aliases": list(front.get("aliases") or []), "description": text.split("\n\n")[0][:300]})
    return out


def profile_text(vault: Path) -> str | None:
    path = vault / PROFILE_NOTE
    if not path.exists():
        return None
    return manual_text(read_note(path)[1]) or None


def sync(vault: Path) -> dict:
    streams = all_streams(vault)
    linked = [s for s in streams if is_in_base(s)]
    registry: dict[str, dict] = {}
    for stream in linked:
        analysis = stream.read("analysis.json")
        rel = stream.path.relative_to(vault).as_posix()
        for e in analysis["entities"]:
            slot = registry.setdefault(safe_name(e["name"]).lower(), {
                "name": safe_name(e["name"]), "type": e["type"], "aliases": set(), "description": e["description"], "refs": []})
            slot["aliases"] |= set(e["aliases"])
            moments = [m for m in analysis["moments"]
                       if any(safe_name(x).lower() == slot["name"].lower() for x in m["entities"])]
            slot["refs"].append({"stream": stream, "rel": rel, "appearances": e["appearances"], "moments": moments})

    existing = entity_notes(vault)
    created = []
    for key, e in registry.items():
        path = existing.get(key) or vault / TYPE_FOLDERS.get(e["type"], "Теми") / f"{e['name']}.md"
        front, body = read_note(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            body = f"# {e['name']}\n\n{e['description']}\n\n{AUTO_START}\n{AUTO_END}\n\n{NOTES_HEADING}\n\n"
            created.append(path.relative_to(vault).as_posix())
        front = {"тип": front.get("тип") or e["type"],
                 "aliases": sorted({*(front.get("aliases") or []), *e["aliases"]} - {e["name"]}),
                 **{k: v for k, v in front.items() if k not in ("тип", "aliases")}}
        out = ["## У стрімах", ""]
        for ref in e["refs"]:
            out.append(f"### [[{ref['rel']}/{STREAM_NOTE[:-3]}|{ref['stream'].path.name}]]")
            for a in ref["appearances"]:
                out.append(f"- {_span(a['start'], a['end'])} ({' + '.join(a['sources'])})")
            for m in sorted(ref["moments"], key=lambda m: -m["score"]):
                out.append(f"- момент: [[{ref['rel']}/{MOMENTS_DIR}/{_moment_file(m)}|{m['title']}]] "
                           f"({_span(m['start'], m['end'])}, оцінка {m['score']})")
            out.append("")
        path.write_text(join_note(front, replace_auto(body, "\n".join(out))), encoding="utf-8")
    for key, path in existing.items():
        if key not in registry:
            front, body = read_note(path)
            path.write_text(join_note(front, replace_auto(
                body, "## У стрімах\n\nПоки не фігурує в жодному стрімі з бази.")), encoding="utf-8")

    # -- the streamer's profile
    profile = vault / PROFILE_NOTE
    front, body = read_note(profile)
    if not profile.exists():
        front = {"тип": "стрімер"}
        body = ("# Стрімер\n\n## Фішки і приколи\n\nСюди можна дописувати своє: коронні фрази, жарти для своїх, "
                "що він любить і чого не любить. Аналіз наступних стрімів це враховуватиме.\n\n"
                f"{AUTO_START}\n{AUTO_END}\n")
    out = ["## Спостереження зі стрімів", ""]
    for stream in linked:
        notes = stream.read("analysis.json").get("streamer_notes") or {}
        rows = []
        rows += [f"- фраза: «{c['text']}»" + (f" ({fmt_time(c['at'])})" if c.get("at") is not None else "")
                 for c in notes.get("catchphrases") or []]
        rows += [f"- прикол: {j['text']}" + (f" ({fmt_time(j['at'])})" if j.get("at") is not None else "")
                 for j in notes.get("running_jokes") or []]
        rows += [f"- манера: {h}" for h in notes.get("habits") or []]
        if notes.get("humor"):
            rows.append(f"- гумор: {notes['humor']}")
        if rows:
            rel = stream.path.relative_to(vault).as_posix()
            out += [f"### [[{rel}/{STREAM_NOTE[:-3]}|{stream.path.name}]]"] + rows + [""]
    if len(out) == 2:
        out.append("Ще немає стрімів у базі.")
    profile.write_text(join_note(front, replace_auto(body, "\n".join(out))), encoding="utf-8")

    for stream in streams:
        write_stream_notes(stream, vault)
    return {"streams": len(streams), "in_base": [s.path.name for s in linked],
            "standalone": [s.path.name for s in streams if s not in linked],
            "entities": len(registry), "created": created}


# ---------------------------------------------------------------- search for the editing agent

def find(vault: Path, query: str, only: StreamDir | None = None, include_standalone: bool = False) -> list[dict]:
    from .analyze import _matches

    streams = [only] if only else [s for s in all_streams(vault) if include_standalone or is_in_base(s)]
    note_aliases = {key: [str(a) for a in read_note(path)[0].get("aliases") or []]
                    for key, path in entity_notes(vault).items()}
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
            # aliases written by hand in the entity's note count too ("Люсія" for "Lucia")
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
