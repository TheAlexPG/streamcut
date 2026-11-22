"""Stage 2: speech to text with a timestamp on every word (local Whisper on the GPU)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from . import media
from .config import Settings, StreamDir


def _add_cuda_dlls() -> None:
    """On Windows the CUDA libraries come from pip wheels; make their DLLs findable."""
    if sys.platform != "win32":
        return
    for base in sys.path:
        nvidia = Path(base) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def load_model(name: str):
    _add_cuda_dlls()
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(name, device="cuda", compute_type="float16"), "cuda"
    except Exception as exc:  # no usable GPU runtime: still work, just slowly
        print(f"GPU недоступна для розпізнавання ({exc}); перемикаюсь на процесор", file=sys.stderr)
        return WhisperModel(name, device="cpu", compute_type="int8"), "cpu"


def release(model) -> None:
    """Hand the video memory back the moment recognition is done.

    The next stages run a vision-language model on the same card, and in one `run`
    process the Whisper weights (about 3 GB) would otherwise sit there until the very
    end, pushing that model into slow shared memory.
    """
    try:
        model.model.unload_model()
    except (AttributeError, RuntimeError) as exc:  # an older runtime without unloading: not fatal
        print(f"не вдалося вивантажити модель розпізнавання: {exc}", file=sys.stderr)


# phrases Whisper is known to invent over music or silence
INVENTED = re.compile(r"дякую за перегляд|субтитр|підписуйтес|продовження буде|до нових зустрічей"
                      r"|(?:звучить|грає|лунає) музика", re.I)


def judge(text: str, logprob: float, no_speech: float, previous: str | None) -> str:
    """Sort a recognised phrase into: 'ok', 'uncertain' (kept, flagged) or 'drop'.

    Over game sound Whisper invents stock phrases, repeats itself, and "translates"
    foreign in-game dialogue; all of these come with low confidence.
    """
    cleaned = text.strip().lower().strip(".!?… ")
    if not cleaned or INVENTED.search(cleaned):
        return "drop"
    if previous is not None and cleaned == previous.strip().lower().strip(".!?… "):
        return "drop"
    if logprob < -1.0 or (no_speech > 0.6 and logprob < -0.5):
        return "drop"
    return "uncertain" if logprob < -0.7 else "ok"


def split_on_pauses(words: list[dict], max_pause: float = 2.5) -> list[list[dict]]:
    """Whisper glues phrases across long silences; cut them apart so a phrase is one thought."""
    phrases: list[list[dict]] = []
    for word in words:
        if phrases and word["start"] - phrases[-1][-1]["end"] <= max_pause:
            phrases[-1].append(word)
        else:
            phrases.append([word])
    return phrases


def speech_wav(stream: StreamDir) -> Path:
    """The full-length wav of the track chosen as 'speech' (extracted once)."""
    roles = stream.read("tracks.json")["roles"]
    if roles["speech"] is None:
        raise RuntimeError("no speech track chosen; run the tracks stage or set one manually")
    target = stream.file("audio") / f"speech_track{roles['speech']}.wav"
    if not target.exists():
        media.extract_wav(stream.source(), roles["speech"], target)
    return target


def transcribe(stream: StreamDir, settings: Settings, prompt: str | None = None) -> dict:
    wav = speech_wav(stream)
    roles = stream.read("tracks.json")["roles"]
    # a bare microphone is mostly silence, so skipping silence first is safe and prevents inventions;
    # in a mix the voice sits under game sound, and the silence detector throws real speech away
    clean_voice = roles["speech"] != roles["mix"]
    model, device = load_model(settings.whisper_model)
    # samples are passed directly: the wav is already 16 kHz mono, and this avoids
    # faster-whisper's own file decoder, which is out of step with current PyAV
    segments, info = model.transcribe(
        media.read_wav(wav),
        language=settings.language,
        word_timestamps=True,
        vad_filter=clean_voice,
        vad_parameters={"min_silence_duration_ms": 500} if clean_voice else None,
        hallucination_silence_threshold=None if clean_voice else 2.0,
        condition_on_previous_text=False,  # stops one bad phrase from poisoning the next ones
        initial_prompt=prompt,
        beam_size=5,
    )
    out, dropped, previous = [], [], None
    for seg in segments:
        verdict = judge(seg.text, seg.avg_logprob, seg.no_speech_prob, previous)
        previous = seg.text
        if verdict == "drop":
            dropped.append({"start": round(float(seg.start), 2), "text": seg.text.strip(),
                            "logprob": round(float(seg.avg_logprob), 2), "no_speech": round(float(seg.no_speech_prob), 2)})
            continue
        words = [
            {"w": w.word.strip(), "start": round(float(w.start), 2), "end": round(float(w.end), 2),
             "p": round(float(w.probability), 2)}
            for w in (seg.words or []) if w.word.strip()
        ]
        for phrase in split_on_pauses(words):
            out.append({
                "id": f"s{len(out):04d}",
                "start": phrase[0]["start"],
                "end": phrase[-1]["end"],
                "text": " ".join(w["w"] for w in phrase),
                "confidence": round(sum(w["p"] for w in phrase) / len(phrase), 2),
                "uncertain": verdict == "uncertain",
                "words": phrase,
            })
    release(model)
    result = {
        "schema_version": 1,
        "model": settings.whisper_model,
        "device": device,
        "language": info.language,
        "track": roles["speech"],
        "clean_voice": clean_voice,
        "segments": out,
        "dropped": dropped,
    }
    stream.write("transcript.json", result)
    return result
