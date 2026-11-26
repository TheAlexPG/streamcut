"""Command line: one command per stage, plus `run` for the whole pipeline."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

from . import analyze, signals, tracks, transcribe, vault, visual
from .config import STREAMS_DIR, Settings, StreamDir, fmt_time
from .llm import LLMError

STAGES = ["tracks", "transcribe", "signals", "scout", "visual", "analyze", "notes"]
OUTPUTS = {"tracks": "tracks.json", "transcribe": "transcript.json", "signals": "signals.json",
           "scout": "candidates.json", "visual": "visual.json", "analyze": "analysis.json"}


def resolve_stream(settings: Settings, ref: str) -> StreamDir:
    direct = Path(ref)
    if (direct / "data" / "stream.json").exists():
        return StreamDir(direct)
    root = settings.vault / STREAMS_DIR
    matches = [p for p in sorted(root.iterdir()) if ref.lower() in p.name.lower()] if root.is_dir() else []
    matches = [p for p in matches if (p / "data" / "stream.json").exists()]
    if len(matches) == 1:
        return StreamDir(matches[0])
    if not matches:
        raise SystemExit(f"Стрім «{ref}» не знайдено в {root}")
    raise SystemExit("Підходить кілька стрімів, уточни:\n" + "\n".join(f"  {p.name}" for p in matches))


def stage(name: str, stream: StreamDir, settings: Settings, args) -> None:
    started = time.time()
    if name == "tracks":
        result = tracks.analyse(stream)
        summary = "; ".join(result["notes"])
    elif name == "transcribe":
        result = transcribe.transcribe(stream, settings, prompt=getattr(args, "prompt", None))
        words = sum(len(s["words"]) for s in result["segments"])
        summary = f"{len(result['segments'])} фраз, {words} слів ({result['device']})"
    elif name == "signals":
        result = signals.build(stream)
        chat = f"{result['chat_messages']} повідомлень" + ("" if result["chat_usable"] else " (замало, не враховую)")
        summary = f"{len(result['peaks'])} сплесків; чат: {chat}"
    elif name == "scout":
        result = analyze.scout(stream, settings, vault.profile_text(settings.vault),
                               vault.known_entities(settings.vault, stream.read("stream.json").get("game")),
                               budget=getattr(args, "budget", None))
        hot = sum(1 for x in result["spots"] if x["heat"] >= 4)
        summary = f"{len(result['spots'])} місць за текстом, з них яскравих {hot}" \
                  + (f"; відкинуто {result['rejected']}" if result["rejected"] else "")
    elif name == "visual":
        result = visual.describe(stream, settings, vault.known_entities(settings.vault, stream.read("stream.json").get("game")),
                                 sparse=getattr(args, "step", None) or visual.SPARSE,
                                 dense=getattr(args, "dense", None) or visual.DENSE, budget=getattr(args, "frames", None))
        failed = sum(1 for f in result["frames"] if f.get("error"))
        hot = sum(1 for f in result["frames"] if f["reason"] != "сітка")
        by_text = sum(1 for f in result["frames"] if f["reason"] == "текст")
        summary = (f"{result['planned']} кадрів: сітка {result['planned'] - hot}, за текстом {by_text}, "
                   f"за чатом і голосом {hot - by_text}; "
                   f"повторів пропущено {result['repeats']}, описано моделлю {result['described']}"
                   + (f", не вдалося {failed}" if failed else ""))
    elif name == "analyze":
        result = analyze.analyse(stream, settings, vault.profile_text(settings.vault),
                                 vault.known_entities(settings.vault, stream.read("stream.json").get("game")),
                                 budget=getattr(args, "budget", None))
        summary = (f"{len(result['chapters'])} глав, {len(result['moments'])} моментів, {len(result['ideas'])} ідей, "
                   f"{len(result['entities'])} сутностей" + (f"; відкинуто {len(result['rejected'])}" if result["rejected"] else ""))
    elif name == "notes":
        vault.write_stream_notes(stream, settings.vault)
        summary = stream.note.name
    else:
        raise SystemExit(f"невідомий етап {name}")
    print(f"[{name}] {summary} — {time.time() - started:.0f} с")


def cmd_new(args, settings: Settings) -> None:
    source = Path(args.source).resolve()
    if not source.exists():
        raise SystemExit(f"Файл не знайдено: {source}")
    date = args.date or dt.date.fromtimestamp(source.stat().st_mtime).isoformat()
    title = args.title or source.stem
    target = StreamDir(Path(args.dir) if args.dir else settings.vault / STREAMS_DIR / vault.safe_name(f"{date} {title}"))
    record = tracks.register(target, source, {"title": title, "date": date, "channel": args.channel, "game": args.game})
    print(f"Створено: {target.path}\n{fmt_time(record['duration'])}, звукових доріжок: {record['audio_tracks']}")


def cmd_record(args, settings: Settings) -> None:
    from . import record

    stream = record.record(settings, args.channel, args.minutes, args.title)
    meta = stream.read("stream.json")
    print(f"Записано: {stream.path}")
    print(f"{fmt_time(meta['duration'])}, «{meta['title']}», гра: {meta.get('game') or 'невідома'}")
    print(f"Далі: streamcut run \"{stream.path.name}\"")


def cmd_fetch(args, settings: Settings) -> None:
    from . import fetch

    stream = fetch.fetch(settings, args.video, args.title)
    meta = stream.read("stream.json")
    chat = len(stream.read("chat.json")) if stream.has("chat.json") else None
    print(f"Завантажено: {stream.path.name}")
    print(f"{fmt_time(meta['duration'])}, «{meta['title']}», гра: {meta.get('game') or 'невідома'}, "
          f"чат: {'немає' if chat is None else f'{chat} повідомлень'}")
    print(f"Далі: streamcut run \"{stream.path.name}\"")


def cmd_clip(args, settings: Settings) -> None:
    from . import clip

    stream = resolve_stream(settings, args.stream)
    verdicts = json.loads(Path(args.captions).read_text(encoding="utf-8")) if args.captions else None
    info = clip.prepare(stream, settings, args.moment, Path.cwd(), title=args.title, fps=args.fps,
                        review=not args.no_review, verdicts=verdicts)
    print(f"Проект кліпу: {info['project']}")
    if args.phrases:
        print(info["phrases"])
    print(f"{info['moment']} «{info['moment_title']}», {info['duration']:.1f} с, слів у субтитрах: {len(info['words'])}")
    review = info["caption_review"] or {}
    if review.get("error"):
        print(f"Вичитку субтитрів пропущено: {review['error']}")
    for text in review.get("hidden", []):
        print(f"  сховано як нерозбірливе: «{text}»")
    for text in review.get("fixed", []):
        print(f"  виправлено: {text}")
    if info["doubtful_words"]:
        print("Сумнівні слова (перевір у clip.json / index.html): " + ", ".join(info["doubtful_words"]))
    if not info["layout"]["cam"]:
        print("Вебку не задано в Стрімер.md (властивість `вебка`), тому кліп без неї: лише гра.")
    if args.no_render:
        return
    started = time.time()
    target = clip.render(stream, info["project"], quality=args.quality)
    print(f"Готово за {time.time() - started:.0f} с: {target}")


def cmd_run(args, settings: Settings) -> None:
    stream = resolve_stream(settings, args.stream)
    first = STAGES.index(args.since) if args.since else 0
    for name in STAGES[first:]:
        if name == "visual" and args.no_visual:
            continue
        output = OUTPUTS.get(name)
        if output and stream.has(output) and not args.force and not args.since:
            print(f"[{name}] вже є, пропускаю (--force щоб переробити)")
            continue
        stage(name, stream, settings, args)
    report = vault.sync(settings.vault)
    print(f"[sync] у базі: {len(report['in_base'])}, окремо: {len(report['standalone'])}")


def cmd_stage(args, settings: Settings) -> None:
    stage(args.command, resolve_stream(settings, args.stream), settings, args)


def cmd_tracks(args, settings: Settings) -> None:
    stream = resolve_stream(settings, args.stream)
    if args.set:
        pairs = {}
        for item in args.set:
            role, _, value = item.partition("=")
            pairs[role] = None if value in ("", "none", "-") else int(value)
        result = tracks.override(stream, pairs)
    elif stream.has("tracks.json") and not args.force:
        result = stream.read("tracks.json")
    else:
        result = tracks.analyse(stream)
    for t in result["tracks"]:
        print(f"  доріжка {t['index']}: {t.get('title') or '—'} | рівень {t['level_db']} дБ | мова {t['speech_share']:.0%} "
              f"| контраст мови {t['speech_contrast_db']} дБ | тиша {t['silent_share']:.0%}")
    print(f"  ролі ({result['decided_by']}): {result['roles']}")
    for note in result["notes"]:
        print(f"  {note}")


def cmd_base(args, settings: Settings) -> None:
    stream = resolve_stream(settings, args.stream)
    if not stream.note.exists():
        raise SystemExit("У цього стріму ще немає нотатки: спочатку `streamcut run`.")
    vault.set_in_base(stream, args.state == "on")
    cmd_sync(args, settings)


def cmd_merge(args, settings: Settings) -> None:
    try:
        report = vault.merge_entities(settings.vault, args.source, args.into)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not report["found"]:
        raise SystemExit(f"Сутність «{args.source}» не знайдено ні в розборах, ні серед нотаток.")
    print(f"«{args.source}» → {', '.join(args.into)}. Розборів змінено: {len(report['streams'])}.")
    for path in report["removed"]:
        print(f"  нотатку прибрано: {path}")
    for path in report["kept"]:
        print(f"  нотатку лишено, бо в ній є твій текст: {path} — перенеси його і видали її сам")
    if report["loose_aliases"]:
        print("  псевдоніми, які нікому не приписано (допиши в `aliases` потрібної нотатки): "
              + ", ".join(report["loose_aliases"]))


def cmd_title(args, settings: Settings) -> None:
    stream = resolve_stream(settings, args.stream)
    meta = stream.read("stream.json")
    if args.text:
        meta["headline"] = args.text.strip()
    else:
        meta.pop("headline", None)  # back to the name the model wrote
    stream.write("stream.json", meta)
    vault.sync(settings.vault)
    print(f"Назва стріму: {vault.headline(stream)}")


def cmd_sync(args, settings: Settings) -> None:
    report = vault.sync(settings.vault)
    print(f"Стрімів: {report['streams']}. У базі: {', '.join(report['in_base']) or 'жодного'}. "
          f"Окремо: {', '.join(report['standalone']) or 'жодного'}.")
    print(f"Сутностей у базі: {report['entities']}" + (f"; нові нотатки: {', '.join(report['created'])}" if report["created"] else ""))


def cmd_find(args, settings: Settings) -> None:
    only = resolve_stream(settings, args.stream) if args.stream else None
    hits = vault.find(settings.vault, args.query, only, include_standalone=args.all)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=1))
        return
    if not hits:
        print("Нічого не знайдено." + ("" if only or args.all else " Шукаю лише у стрімах із бази; --all шукає в усіх."))
    for h in hits[: args.limit]:
        print(f"{h['stream']} | {fmt_time(h['start'])}–{fmt_time(h['end'])} | {h['kind']}"
              + (f" {h['id']}" if h["id"] else "") + f" | оцінка {h['score']} | {h['text']}")


def main(argv: list[str] | None = None) -> None:
    for out in (sys.stdout, sys.stderr):
        out.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="streamcut", description="Розбір стрімів у карту для монтажу")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("new", help="зареєструвати запис як новий стрім")
    p.add_argument("source")
    p.add_argument("--title")
    p.add_argument("--date")
    p.add_argument("--channel")
    p.add_argument("--game")
    p.add_argument("--dir", help="готова тека стріму (інакше створюється у сховищі)")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("record", help="записати прямий ефір Twitch разом із чатом")
    p.add_argument("channel")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--title")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("fetch", help="завантажити завершений запис Twitch разом із чатом")
    p.add_argument("video", help="посилання на запис або його номер")
    p.add_argument("--title")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("run", help="пройти всі етапи розбору")
    p.add_argument("stream")
    p.add_argument("--force", action="store_true")
    p.add_argument("--since", choices=STAGES, help="переробити з цього етапу й далі")
    p.add_argument("--no-visual", action="store_true")
    p.add_argument("--step", type=float, help="крок рідкої сітки кадрів, с (типово 180)")
    p.add_argument("--dense", type=float, help="крок кадрів у гарячих місцях, с (типово 8)")
    p.add_argument("--frames", type=int, help="скільки кадрів дозволено на весь стрім (типово один на 90 с)")
    p.add_argument("--budget", type=int, help="розмір частини журналу для моделі, символів")
    p.add_argument("--prompt", help="підказка для розпізнавання: імена, назви, сленг")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("tracks", help="показати або задати ролі звукових доріжок")
    p.add_argument("stream")
    p.add_argument("--set", nargs="+", metavar="роль=N", help="speech=1 mix=0 game=2")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_tracks)

    for name in STAGES[1:]:
        p = sub.add_parser(name, help=f"лише етап {name}")
        p.add_argument("stream")
        p.add_argument("--step", type=float)
        p.add_argument("--dense", type=float)
        p.add_argument("--frames", type=int)
        p.add_argument("--budget", type=int)
        p.add_argument("--prompt")
        p.set_defaults(func=cmd_stage)

    p = sub.add_parser("clip", help="зібрати вертикальний кліп з моменту (HyperFrames)")
    p.add_argument("stream")
    p.add_argument("moment", help="ID моменту, наприклад M02")
    p.add_argument("--title", help="напис на плашці кліпу")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", default="standard", choices=["draft", "standard", "high"])
    p.add_argument("--no-render", action="store_true", help="лише підготувати проект")
    p.add_argument("--no-review", action="store_true", help="не вичитувати субтитри моделлю")
    p.add_argument("--phrases", action="store_true", help="показати репліки з номерами слів (для ручної вичитки)")
    p.add_argument("--captions", metavar="ФАЙЛ", help="вичитка з файлу замість моделі: "
                   '{"phrases": [{"id": "s0027", "verdict": "ok|fix|part|hide", "text": "…", "keep_from": 0, "keep_to": 3}]}')
    p.set_defaults(func=cmd_clip)

    p = sub.add_parser("base", help="додати стрім у загальну базу або прибрати")
    p.add_argument("stream")
    p.add_argument("state", choices=["on", "off"])
    p.set_defaults(func=cmd_base)

    p = sub.add_parser("title", help="задати назву стріму вручну (без тексту: повернути назву від моделі)")
    p.add_argument("stream")
    p.add_argument("text", nargs="?")
    p.set_defaults(func=cmd_title)

    p = sub.add_parser("merge", help="влити сутність-дубль в іншу (або розділити пару між кількома)")
    p.add_argument("source", help="дубль, який зникне: \"Moses Watkin\"")
    p.add_argument("into", nargs="+", help="куди влити: Moses; для пари — кілька: Jason Lucia")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("sync", help="перебудувати зв'язки бази за галками")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("find", help="знайти відрізки за запитом (персонаж, тема, слово)")
    p.add_argument("query")
    p.add_argument("--stream")
    p.add_argument("--all", action="store_true", help="шукати і в стрімах поза базою")
    p.add_argument("--json", action="store_true")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=cmd_find)

    args = parser.parse_args(argv)
    settings = Settings.load()
    try:
        args.func(args, settings)
    except (LLMError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Помилка: {exc}")


if __name__ == "__main__":
    main()
