"""Thin wrappers around ffmpeg / ffprobe."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def run(args: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"{args[0]} failed ({proc.returncode}):\n{tail}")
    return proc


def probe(source: Path) -> dict:
    out = run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(source),
    ]).stdout
    return json.loads(out)


def extract_wav(source: Path, audio_index: int, target: Path, start: float | None = None,
                duration: float | None = None) -> Path:
    """Write one audio stream as 16 kHz mono wav. audio_index counts audio streams from 0."""
    target.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-y", "-v", "error"]
    if start is not None:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(source)]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    args += ["-map", f"0:a:{audio_index}", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_s16le", str(target)]
    run(args)
    return target


def read_wav(path: Path) -> np.ndarray:
    """Read a 16-bit mono wav produced by extract_wav as float32 in [-1, 1]."""
    import wave

    with wave.open(str(path), "rb") as handle:
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def grab_frame(source: Path, at: float, target: Path, width: int = 960) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{at:.3f}", "-i", str(source),
        "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", str(target),
    ])
    return target
