"""Layer 2, first step: turn one moment into a vertical clip with HyperFrames.

`prepare` builds a small HyperFrames project for the moment: the exact piece of the
recording, word-by-word captions taken from the transcript, and a 1080x1920
composition (facecam on top, game below, captions under the seam). The project is
plain HTML, so an editing agent can keep changing it; `render` turns it into mp4.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from . import media, vault
from .config import PROFILE_NOTE, Settings, StreamDir
from .llm import LLM, LLMError

HYPERFRAMES = "hyperframes@0.9.80"
CANVAS_W, CANVAS_H = 1080, 1920
CLIPS_DIR = "Кліпи"
LEAD_IN, TAIL_OUT = 0.3, 0.5  # breathing room around the moment, seconds
MAX_WORDS, MAX_CHARS = 3, 18  # one caption group
PAUSE = 0.35  # a silence this long starts a new group
SCREAM = re.compile(r"(.)\1{4,}")  # "АААААААА": a held sound


# ---------------------------------------------------------------- captions

def clean_word(text: str) -> str:
    """A held scream is recognised as dozens of letters; five read just as loud."""
    return SCREAM.sub(lambda m: m.group(1) * 5, text)


def caption_words(segments: list[dict], start: float, end: float) -> list[dict]:
    words = []
    for seg in segments:
        for w in seg["words"]:
            if w["end"] <= start or w["start"] >= end:
                continue
            words.append({
                "seg": seg["id"],
                "text": clean_word(w["w"]),
                "start": round(max(0.0, w["start"] - start), 2),
                "end": round(min(end, w["end"]) - start, 2),
                "doubt": bool(seg.get("uncertain")) or w["p"] < 0.5,
                "scream": bool(SCREAM.search(w["w"])),
            })
    for n, w in enumerate(words):
        w["id"] = f"w{n}"
    return words


def group_words(words: list[dict], duration: float) -> list[dict]:
    """Short groups shown one at a time; a new one after a pause, a sentence end or the size limit."""
    groups: list[list[dict]] = []
    for w in words:
        current = groups[-1] if groups else None
        if current:
            last = current[-1]
            chars = sum(len(x["text"]) for x in current) + len(w["text"]) + len(current)
            full = len(current) >= MAX_WORDS or chars > MAX_CHARS
            ended = (last["text"][-1:] in ".!?…" or last["scream"] or w["scream"]
                     or last.get("seg") != w.get("seg"))
            if not (full or ended or w["start"] - last["end"] >= PAUSE):
                current.append(w)
                continue
        groups.append([w])
    out = []
    for n, g in enumerate(groups):
        # a group leaves the screen the instant the next one enters (each enters a hair before its
        # first word), or for a frame or two both are drawn on top of each other
        following = max(0.1, groups[n + 1][0]["start"] - 0.05) if n + 1 < len(groups) else duration
        out.append({"start": max(0.1, g[0]["start"] - 0.05),
                    "end": round(min(g[-1]["end"] + 0.4, following), 2), "words": g})
    return out


REVIEW_PROMPT = """Це репліки стрімера, автоматично розпізнані для субтитрів короткого кліпу. Розпізнавання йшло поверх звуку гри, тому частина реплік — нісенітниця.
Контекст кліпу: {context}

Для кожної репліки дай вердикт:
- "ok" — осмислена, можна показувати як є (лайку, вигуки, наспівування на кшталт «пу-пу-пу» не чіпай — це ok);
- "fix" — зміст зрозумілий, але є очевидна помилка в слові; дай виправлений text РІВНО з тією самою кількістю слів;
- "part" — частина репліки осмислена, а частина нісенітниця; вкажи keep_from і keep_to — номери першого й останнього слова осмисленої частини (слова пронумеровано);
- "hide" — набір слів без змісту; краще не показувати нічого, ніж це.
Не вигадуй того, чого стрімер не казав. Якщо вагаєшся між fix і hide — обирай hide.

Репліки:
{phrases}

Поверни один JSON-об'єкт: {{"phrases": [{{"id": "s0001", "verdict": "ok|fix|part|hide", "text": "лише для fix", "keep_from": 0, "keep_to": 0}}]}}"""


def numbered(words: list[dict]) -> str:
    """The phrases of a clip as a proofreader sees them: `s0027: [0]слово [1]слово`."""
    phrases: dict[str, list[dict]] = {}
    for w in words:
        phrases.setdefault(w["seg"], []).append(w)
    return "\n".join(f"{seg}: " + " ".join(f"[{n}]{w['text']}" for n, w in enumerate(ws)) for seg, ws in phrases.items())


def review_captions(settings: Settings, words: list[dict], context: str) -> tuple[list[dict], dict]:
    """Let the text model proofread the phrases: gibberish is hidden, obvious slips are fixed."""
    llm = LLM(settings)
    llm.ensure_loaded(settings.text_model)
    reply = llm.chat_json(settings.text_model,
                          [{"role": "user", "content": REVIEW_PROMPT.format(context=context, phrases=numbered(words))}],
                          effort="low", max_tokens=6000, temperature=0.7)  # colder, it dithers over gibberish forever
    return apply_review(words, reply)


def apply_review(words: list[dict], reply: dict) -> tuple[list[dict], dict]:
    """Carry out a proofreader's verdicts ({"phrases": [{id, verdict, text, keep_from, keep_to}]}),
    whoever gave them: the local model, or an editor who watched the clip and wrote them to a file.
    Word timings never change, so a fix must keep the number of words."""
    phrases: dict[str, list[dict]] = {}
    for w in words:
        phrases.setdefault(w["seg"], []).append(w)
    report = {"hidden": [], "fixed": []}
    hidden = set()
    dropped: set[int] = set()
    for item in reply.get("phrases") or []:
        seg, verdict = str(item.get("id") or "").strip(), item.get("verdict")
        if seg not in phrases:
            continue
        original = " ".join(w["text"] for w in phrases[seg])
        if verdict == "hide":
            hidden.add(seg)
            report["hidden"].append(original)
        elif verdict == "part":
            try:
                first, last = int(item.get("keep_from")), int(item.get("keep_to"))
            except (TypeError, ValueError):
                continue
            kept = phrases[seg][max(0, first): last + 1]
            if kept and len(kept) < len(phrases[seg]):
                dropped |= {id(w) for w in phrases[seg]} - {id(w) for w in kept}
                report["hidden"].append(f"{original} (лишилось: {' '.join(w['text'] for w in kept)})")
        elif verdict == "fix":
            fixed = str(item.get("text") or "").split()
            if len(fixed) == len(phrases[seg]) and " ".join(fixed) != original:
                for w, text in zip(phrases[seg], fixed):
                    w["text"] = text
                report["fixed"].append(f"{original} → {' '.join(fixed)}")
    return [w for w in words if w["seg"] not in hidden and id(w) not in dropped], report


# ---------------------------------------------------------------- layout

def read_layout(settings: Settings, frame_w: int, frame_h: int) -> dict:
    """Where the facecam sits in the source frame comes from the streamer's profile
    (`вебка: {x, y, w, h}` in Стрімер.md). Without it the clip is game-only."""
    front, _ = vault.read_note(settings.vault / PROFILE_NOTE)
    cam = front.get("вебка")
    if not (isinstance(cam, dict) and all(k in cam for k in "xywh")):
        game_w = round(frame_h * CANVAS_W / CANVAS_H)
        return {"cam": None, "cam_h": 0,
                "game": {"x": (frame_w - game_w) // 2, "y": 0, "w": game_w, "h": frame_h}}
    cam_h = round(CANVAS_W * cam["h"] / cam["w"])
    game_h = CANVAS_H - cam_h
    game_w = round(frame_h * CANVAS_W / game_h)  # full source height, as wide as the pane allows
    # keep the game window off the facecam overlay where the frame leaves room for that
    centre = frame_w / 2
    left = round(centre - game_w / 2)
    cam_right, cam_left = cam["x"] + cam["w"], cam["x"]
    if cam_right <= centre and left < cam_right and cam_right + game_w <= frame_w:
        left = cam_right
    elif cam_left >= centre and left + game_w > cam_left and cam_left - game_w >= 0:
        left = cam_left - game_w
    return {"cam": {k: cam[k] for k in "xywh"}, "cam_h": cam_h,
            "game": {"x": max(0, min(frame_w - game_w, left)), "y": 0, "w": game_w, "h": frame_h}}


def _video_box(rect: dict, pane_w: int, frame_w: int, frame_h: int) -> str:
    """CSS that makes a full-frame <video> show only `rect`, scaled to the pane's width."""
    k = pane_w / rect["w"]
    return (f"left:{-rect['x'] * k:.1f}px;top:{-rect['y'] * k:.1f}px;"
            f"width:{frame_w * k:.1f}px;height:{frame_h * k:.1f}px")


# ---------------------------------------------------------------- the composition

TEMPLATE = """<!doctype html>
<html lang="uk" data-resolution="portrait">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1080, height=1920" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      :root {{ --accent: #ffe600; --ink: #ffffff; --ground: #0b0b0f; }}
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: 1080px; height: 1920px; overflow: hidden; background: var(--ground); }}
      #root {{ position: relative; width: 1080px; height: 1920px; font-family: "Montserrat", sans-serif; }}
      .pane {{ position: absolute; left: 0; width: 1080px; overflow: hidden; }}
      .zoom {{ position: absolute; inset: 0; transform-origin: 50% 55%; }}
      .pane video {{ position: absolute; max-width: none; object-fit: fill; }}
      #cam-pane {{ top: 0; height: {cam_h}px; z-index: 2; }}
      #game-pane {{ top: {cam_h}px; height: {game_h}px; z-index: 1; }}
      #title {{
        position: absolute; left: 0; width: 1080px; top: {title_top}px; z-index: 4;
        display: flex; justify-content: center;
      }}
      #title span {{
        background: var(--accent); color: #111; font-weight: 900; font-size: 44px; line-height: 1;
        letter-spacing: 0.01em; text-transform: uppercase; padding: 18px 30px 16px; border-radius: 16px;
        max-width: 960px; text-align: center;
      }}
      #captions {{ position: absolute; left: 110px; width: 820px; top: {captions_top}px; height: 260px; z-index: 3; overflow: visible; }}
      .group {{
        position: absolute; left: 0; top: 0; width: 820px; height: 260px;
        display: flex; flex-wrap: wrap; align-content: center; justify-content: center; gap: 0 0.28em;
        font-weight: 900; line-height: 1.08; color: var(--ink); text-transform: uppercase;
        opacity: 0; visibility: hidden;
        -webkit-text-stroke: 14px #000; paint-order: stroke fill; text-shadow: 0 8px 22px rgba(0, 0, 0, 0.55);
      }}
      .group span {{ display: inline-block; }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{duration}" data-fps="{fps}"
         data-width="1080" data-height="1920">
{cam_block}      <div id="game-pane" class="pane" data-layout-allow-overflow><div id="game-zoom" class="zoom">
        <video id="game" class="clip" src="assets/source.mp4" data-start="0" data-duration="{duration}"
               data-track-index="0" playsinline data-has-audio="true" style="{game_css}"></video>
      </div></div>
{title_block}      <div id="captions"></div>
    </div>
    <script>
      const GROUPS = {groups_json};
      const SCREAMS = {screams_json};
      const DURATION = {duration};
      const tl = gsap.timeline({{ paused: true }});
      const host = document.getElementById("captions");
      const fit = window.__hyperframes && window.__hyperframes.fitTextFontSize;

      GROUPS.forEach((group, index) => {{
        const el = document.createElement("div");
        el.className = "group";
        el.id = "cap-" + index;
        const text = group.words.map((w) => w.text).join(" ");
        const longest = group.words.reduce((a, w) => (w.text.length > a.length ? w.text : a), "");
        // size to the widest line: the whole group if it fits on one line, else its longest word
        let size = 92;
        if (fit) {{
          const one = fit(text.toUpperCase(), {{ fontFamily: "Montserrat", fontWeight: 900, maxWidth: 780 }}).fontSize;
          const word = fit(longest.toUpperCase(), {{ fontFamily: "Montserrat", fontWeight: 900, maxWidth: 780 }}).fontSize;
          size = Math.min(104, Math.max(one, Math.min(word, 92)));
        }}
        el.style.fontSize = size + "px";
        const spans = group.words.map((w) => {{
          const span = document.createElement("span");
          span.textContent = w.text;
          el.appendChild(span);
          return span;
        }});
        host.appendChild(el);

        tl.set(el, {{ opacity: 1, visibility: "visible" }}, group.start);
        tl.fromTo(el, {{ scale: 0.9 }}, {{ scale: 1, duration: 0.14, ease: "back.out(2.2)" }}, group.start);
        group.words.forEach((w, i) => {{
          tl.set(spans[i], {{ color: "#ffe600" }}, Math.max(group.start, w.start));
          const next = group.words[i + 1];
          if (next) tl.set(spans[i], {{ color: "#ffffff" }}, next.start);
        }});
        tl.set(el, {{ opacity: 0, visibility: "hidden" }}, group.end);
      }});

      // a held scream: the game punches in and settles back
      SCREAMS.forEach((s) => {{
        tl.fromTo("#game-zoom", {{ scale: 1 }}, {{ scale: 1.14, duration: 0.16, ease: "power3.out" }}, s.start);
        tl.to("#game-zoom", {{ scale: 1, duration: 0.5, ease: "power2.inOut" }}, Math.max(s.start + 0.3, s.end));
      }});

      tl.set({{}}, {{}}, DURATION);
      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = tl;
      tl.seek(0);
    </script>
  </body>
</html>
"""

CAM_BLOCK = """      <div id="cam-pane" class="pane" data-layout-allow-overflow>
        <video id="cam" class="clip" src="assets/source.mp4" data-start="0" data-duration="{duration}"
               data-track-index="1" muted playsinline style="{cam_css}"></video>
      </div>
"""


def build_html(*, duration: float, fps: int, layout: dict, frame_w: int, frame_h: int,
               groups: list[dict], title: str | None) -> str:
    cam_h = layout["cam_h"]
    cam_block = CAM_BLOCK.format(duration=duration, cam_css=_video_box(layout["cam"], CANVAS_W, frame_w, frame_h)) \
        if layout["cam"] else ""
    safe_title = (title or "").replace("&", "&amp;").replace("<", "&lt;")
    title_block = f'      <div id="title"><span>{safe_title}</span></div>\n' if safe_title else ""
    screams = [{"start": w["start"], "end": w["end"]} for g in groups for w in g["words"] if w["scream"]]
    return TEMPLATE.format(
        duration=duration, fps=fps, cam_h=cam_h, game_h=CANVAS_H - cam_h,
        # the title sits on the seam; without a facecam it drops below the platform's top bar
        title_top=max(170, cam_h - 39), captions_top=(cam_h + 70) if cam_h else 330,
        cam_block=cam_block, title_block=title_block,
        game_css=_video_box(layout["game"], CANVAS_W, frame_w, frame_h),
        groups_json=json.dumps([{"start": g["start"], "end": g["end"],
                                 "words": [{"text": w["text"], "start": w["start"]} for w in g["words"]]}
                                for g in groups], ensure_ascii=False),
        screams_json=json.dumps(screams),
    )


# ---------------------------------------------------------------- prepare / render

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "clip"


def project_dir(stream: StreamDir, moment_id: str, root: Path) -> Path:
    # ASCII only: this path is handed to node tools on the command line
    return root / "work" / "clips" / f"{_slug(stream.path.name)}-{moment_id.lower()}"


def prepare(stream: StreamDir, settings: Settings, moment_id: str, root: Path, title: str | None = None,
            fps: int = 30, review: bool = True, verdicts: dict | None = None) -> dict:
    meta = stream.read("stream.json")
    analysis = stream.read("analysis.json")
    moment = next((m for m in analysis["moments"] if m["id"].lower() == moment_id.lower()), None)
    if moment is None:
        raise ValueError(f"момент {moment_id} не знайдено; є: {', '.join(m['id'] for m in analysis['moments'])}")
    start = max(0.0, moment["start"] - LEAD_IN)
    end = min(meta["duration"], moment["end"] + TAIL_OUT)
    duration = round(end - start, 2)

    project = project_dir(stream, moment["id"], root)
    (project / "assets").mkdir(parents=True, exist_ok=True)
    roles = stream.read("tracks.json")["roles"]
    audio_track = roles["mix"] if roles["mix"] is not None else roles["speech"]
    # re-encoded, so the cut is frame-exact, with a keyframe every half second for fast seeking
    media.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(stream.source()), "-t", f"{duration:.3f}",
               "-map", "0:v:0", "-map", f"0:a:{audio_track}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
               "-g", "30", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
               str(project / "assets" / "source.mp4")])

    frame_w, frame_h = meta["video"]["width"], meta["video"]["height"]
    layout = read_layout(settings, frame_w, frame_h)
    words = caption_words(stream.read("transcript.json")["segments"], start, end)
    review_report = None
    listing = numbered(words)
    if verdicts is not None:
        words, review_report = apply_review(words, verdicts)
        review_report["by"] = "editor"
    elif review and words:
        context = f"гра {analysis.get('game') or 'невідома'}; момент «{moment['title']}»: {moment['why']}"
        try:
            words, review_report = review_captions(settings, words, context)
        except LLMError as exc:
            review_report = {"error": str(exc)[:200]}
    groups = group_words(words, duration)
    html = build_html(duration=duration, fps=fps, layout=layout, frame_w=frame_w, frame_h=frame_h,
                      groups=groups, title=title)
    (project / "index.html").write_text(html, encoding="utf-8")
    (project / "hyperframes.json").write_text(json.dumps({
        "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
        "paths": {"blocks": "compositions", "components": "compositions/components", "assets": "assets"},
    }, indent=2), encoding="utf-8")
    info = {
        "stream": stream.path.name, "moment": moment["id"], "title": title, "moment_title": moment["title"],
        "source_start": round(start, 2), "source_end": round(end, 2), "duration": duration, "fps": fps,
        "layout": layout, "words": words, "phrases": listing, "caption_review": review_report,
        "doubtful_words": [w["text"] for w in words if w["doubt"]],
    }
    (project / "clip.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"project": project, **info}


def hyperframes(project: Path, *args: str) -> subprocess.CompletedProcess:
    npx = shutil.which("npx")
    if not npx:
        raise RuntimeError("npx не знайдено: для монтажу потрібен Node.js")
    return subprocess.run([npx, "--yes", HYPERFRAMES, *args], cwd=project, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def render(stream: StreamDir, project: Path, quality: str = "standard") -> Path:
    info = json.loads((project / "clip.json").read_text(encoding="utf-8"))
    out = project / "renders" / "clip.mp4"
    out.parent.mkdir(exist_ok=True)
    proc = hyperframes(project, "render", "--output", "renders/clip.mp4", "--fps", str(info["fps"]),
                       "--quality", quality, "--crf", "21", "--quiet")
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"рендер не вдався:\n{(proc.stdout + proc.stderr)[-1500:]}")
    target_dir = stream.path / CLIPS_DIR
    target_dir.mkdir(exist_ok=True)
    name = vault.safe_name(f"{info['moment']} {info['title'] or info['moment_title']}")
    target = target_dir / f"{name}.mp4"
    shutil.copy2(out, target)
    # which seconds of the stream this is: lets the vault tie the clip to its moment by time
    target.with_suffix(".json").write_text(json.dumps({
        "start": info["source_start"], "end": info["source_end"], "moment": info["moment"],
        "title": info["title"], "project": project.name}, ensure_ascii=False, indent=1), encoding="utf-8")
    return target
