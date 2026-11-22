"""Settings (from .env / environment) and the on-disk layout of one stream."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STREAMS_DIR = "Стріми"
STREAM_NOTE = "Стрім.md"
MOMENTS_DIR = "Моменти"
PROFILE_NOTE = "Стрімер.md"
IN_BASE_KEY = "в_базі"


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    llm_url: str
    llm_key: str
    text_model: str
    vision_model: str
    whisper_model: str
    language: str
    vault: Path

    @classmethod
    def load(cls, root: Path | None = None) -> "Settings":
        root = root or Path.cwd()
        _load_dotenv(root / ".env")
        env = os.environ.get
        return cls(
            llm_url=env("STREAMCUT_LLM_URL", "http://127.0.0.1:8888/v1").rstrip("/"),
            llm_key=env("STREAMCUT_LLM_KEY", ""),
            text_model=env("STREAMCUT_TEXT_MODEL", ""),
            vision_model=env("STREAMCUT_VISION_MODEL", ""),
            whisper_model=env("STREAMCUT_WHISPER_MODEL", "large-v3"),
            language=env("STREAMCUT_LANGUAGE", "uk"),
            vault=(root / env("STREAMCUT_VAULT", "vault")).resolve(),
        )


class StreamDir:
    """One stream = one folder: notes on top, machine data under data/."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.data = self.path / "data"

    def ensure(self) -> "StreamDir":
        self.data.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def note(self) -> Path:
        """The stream's own note. It is named after the stream, so it is recognised by
        its `тип: стрім` property; a stream without a note yet gets the folder's name."""
        for path in sorted(self.path.glob("*.md")):
            if re.search(r"^тип:\s*стрім\s*$", path.read_text(encoding="utf-8")[:600], flags=re.M):
                return path
        return self.path / f"{self.path.name}.md"

    @property
    def moments_dir(self) -> Path:
        return self.path / MOMENTS_DIR

    def file(self, name: str) -> Path:
        return self.data / name

    def portable(self, source: Path) -> str:
        """How to store the recording's location: relative when it lives inside this
        folder (so the whole vault can be moved), absolute when it lives elsewhere."""
        source = Path(source).resolve()
        return source.relative_to(self.path).as_posix() if source.is_relative_to(self.path) else str(source)

    def source(self) -> Path:
        stored = Path(self.read("stream.json")["source"])
        return stored if stored.is_absolute() else self.path / stored

    def has(self, name: str) -> bool:
        return self.file(name).exists()

    def read(self, name: str) -> Any:
        return json.loads(self.file(name).read_text(encoding="utf-8"))

    def write(self, name: str, value: Any) -> Path:
        target = self.file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
        return target


def fmt_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
