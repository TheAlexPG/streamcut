"""Client for the local OpenAI-compatible model server (Unsloth Studio / llama.cpp)."""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import Settings

RETRIES = 3
RETRY_WAIT = 10.0  # seconds, multiplied by the attempt number
MAX_TOKENS_CEILING = 48000
BLANK_RETRIES = 2
EFFORTS = ["minimal", "low", "medium", "high"]  # the levels a request may step down through
UNSTICK_TEMPERATURE = 0.7
THINK = re.compile(r"<think>.*?(?:</think>|\Z)", flags=re.S)


LIVE_CHECK = 400  # while a reply is streaming, look for a loop every this many characters
LIVE_REPEATS = {"thought": 5, "answer": 8}  # stricter than afterwards: here a false alarm kills a good reply


def looping(text: str, repeats: int = 3) -> bool:
    """True when the text ends going round in circles: its last line keeps coming back.
    A model stuck like this never reaches an answer, however much room it is given.
    Ordinary long thinking measures 1, rarely 2."""
    text = text.rstrip().removesuffix("</think>").rstrip()
    return len(text) > 600 and text[-3000:].count(text[-60:]) >= repeats


class LLMError(RuntimeError):
    pass


def read_stream(lines) -> tuple[str | None, str, str]:
    """Read a streamed reply: (finish_reason, answer, thinking).

    The text is watched as it arrives. Once it goes round in circles the reading stops —
    hanging up makes the server stop generating — and the finish reason is "loop":
    minutes of a stuck model are not waited out to the end of its token limit.
    """
    answer, thought, finish, unchecked = "", "", None, 0
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        try:
            event = json.loads(line[5:])
        except json.JSONDecodeError:
            continue
        if event.get("error"):
            raise LLMError(f"model server: {str(event['error'])[:300]}")
        choice = (event.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        answer += delta.get("content") or ""
        thought += delta.get("reasoning_content") or ""
        finish = choice.get("finish_reason") or finish
        unchecked += len(delta.get("content") or "") + len(delta.get("reasoning_content") or "")
        if unchecked >= LIVE_CHECK:
            unchecked = 0
            if looping(answer, LIVE_REPEATS["answer"]) if answer else looping(thought, LIVE_REPEATS["thought"]):
                return "loop", answer, thought
    return finish, answer, thought


def image_part(path: Path) -> dict:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def extract_json(text: str) -> Any:
    """Pull the JSON value out of a model reply (tolerates code fences and stray prose)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise LLMError(f"no JSON in model reply: {text[:200]!r}")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"model reply is not valid JSON ({exc}): {text[start:start + 200]!r}") from exc


class LLM:
    def __init__(self, settings: Settings):
        self.url = settings.llm_url
        self.key = settings.llm_key

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: float = 900) -> Any:
        def whole(response) -> Any:
            raw = response.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}
        return self._send(method, path, payload, timeout, whole)

    def _complete(self, payload: dict, timeout: float) -> tuple[str | None, str, str]:
        """One chat completion, streamed: (finish_reason, answer, thinking)."""
        def streamed(response) -> tuple[str | None, str, str]:
            if "event-stream" in (response.headers.get("Content-Type") or ""):
                return read_stream(response)
            reply = json.loads(response.read().decode("utf-8", errors="replace"))  # a server that does not stream
            try:
                choice = reply["choices"][0]
            except (KeyError, IndexError) as exc:
                raise LLMError(f"unexpected reply shape: {str(reply)[:300]}") from exc
            return (choice.get("finish_reason"), choice["message"].get("content") or "",
                    choice["message"].get("reasoning_content") or "")
        return self._send("POST", "/chat/completions", {**payload, "stream": True}, timeout, streamed)

    def _send(self, method: str, path: str, payload: dict | None, timeout: float, read) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.url}{path}", data=body, method=method,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        # the server sits in front of a model process that restarts when its settings change;
        # a 5xx during that window is worth waiting out, a 4xx is our mistake and is not
        for attempt in range(RETRIES + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return read(response)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code < 500 or attempt == RETRIES:
                    raise LLMError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                raise LLMError(f"model server unreachable at {self.url}: {exc.reason}") from exc
            except TimeoutError as exc:
                # no answer within the limit: the GPU is busy with something else (speech
                # recognition, another request). Asking again would only queue behind it.
                raise LLMError(f"{method} {path}: no answer in {timeout:.0f} s, the model server is busy") from exc
            time.sleep(RETRY_WAIT * (attempt + 1))
        raise AssertionError("unreachable")

    def status(self) -> dict:
        return self._request("GET", "/status", timeout=30)

    def ensure_loaded(self, model: str) -> dict:
        """Make `model` the one being served (the server keeps one big model at a time)."""
        status = self.status()
        if model not in (status.get("loaded") or []):
            self._request("POST", "/load", {"model_path": model, "use_saved_settings": True}, timeout=1800)
            status = self.status()
            if model not in (status.get("loaded") or []):
                raise LLMError(f"server did not load {model}")
        return {"context": status.get("context_length"), "vision": status.get("is_vision"),
                "slots": status.get("parallel_slots") or 1}

    def chat(self, model: str, messages: list[dict], *, effort: str = "low", max_tokens: int = 4096,
             temperature: float = 0.3, _blank: int = 0) -> str:
        # the limit is the longest silence allowed, not the whole reply: the wait for the first word
        # of a long prompt, generous because the card is often shared with other work, or a game
        finish, raw, thought = self._complete({
            "model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "reasoning_effort": effort,
        }, timeout=1800.0)
        content = "" if finish == "loop" else THINK.sub("", raw)  # thinking switched off moves into the answer
        if not content.strip():
            cut = finish in ("length", "loop")
            thought += raw
            lower = EFFORTS[EFFORTS.index(effort) - 1] if effort in EFFORTS[1:] else None
            stuck = finish == "loop" or looping(thought)
            if stuck:
                # going round in circles is what a low temperature does to this model: the same
                # request at 0.2 never ends and at 0.7 is answered in half a minute
                temperature = max(temperature, UNSTICK_TEMPERATURE)
            # the thinking used up the whole budget. If it was going round in circles, or there is
            # no more room to give, the way out is to think less; otherwise twice the room helps
            if cut and lower and (stuck or max_tokens * 2 > MAX_TOKENS_CEILING):
                return self.chat(model, messages, effort=lower, max_tokens=max_tokens, temperature=temperature,
                                 _blank=_blank)
            if cut and not stuck and max_tokens * 2 <= MAX_TOKENS_CEILING:
                return self.chat(model, messages, effort=effort, max_tokens=max_tokens * 2, temperature=temperature,
                                 _blank=_blank)
            # it can also think, stop, and say nothing at all (or get stuck at the lowest level);
            # sampling differs each time, so ask again
            if _blank < BLANK_RETRIES:
                return self.chat(model, messages, effort=effort, max_tokens=max_tokens, temperature=temperature,
                                 _blank=_blank + 1)
            raise LLMError(f"empty reply (finish_reason={finish}"
                           f"{', the thinking went in circles' if stuck else ''}) "
                           f"after {_blank + 1} attempts with effort={effort}, max_tokens={max_tokens}")
        return content

    def chat_json(self, model: str, messages: list[dict], **options) -> Any:
        """Ask for JSON; if the reply does not parse, show the model its reply and ask once more."""
        text = self.chat(model, messages, **options)
        try:
            return extract_json(text)
        except LLMError:
            retry = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Це не валідний JSON. Поверни ту саму відповідь одним валідним JSON-об'єктом, без пояснень."},
            ]
            return extract_json(self.chat(model, retry, **options))
