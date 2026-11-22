"""Capture live Twitch chat anonymously (read-only) into a JSONL file.

Used while recording a live stream, so the recording has a chat track.
Each line: {"t": <unix seconds, wall clock>, "user": ..., "text": ..., "emotes": <count>}
"""
from __future__ import annotations

import json
import random
import socket
import ssl
import sys
import time
from pathlib import Path


def _parse_tags(raw: str) -> dict[str, str]:
    tags = {}
    for part in raw.lstrip("@").split(";"):
        key, _, value = part.partition("=")
        tags[key] = value
    return tags


def capture(channel: str, out_path: Path, seconds: float) -> int:
    channel = channel.lower().lstrip("#")
    deadline = time.time() + seconds
    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out:
        while time.time() < deadline:
            try:
                raw_sock = socket.create_connection(("irc.chat.twitch.tv", 6697), timeout=30)
                sock = ssl.create_default_context().wrap_socket(raw_sock, server_hostname="irc.chat.twitch.tv")
                sock.sendall(b"CAP REQ :twitch.tv/tags\r\n")
                sock.sendall(f"NICK justinfan{random.randint(10000, 99999)}\r\n".encode())
                sock.sendall(f"JOIN #{channel}\r\n".encode())
                sock.settimeout(5)
                buffer = b""
                while time.time() < deadline:
                    try:
                        chunk = sock.recv(65536)
                    except (socket.timeout, TimeoutError):
                        continue
                    if not chunk:
                        break
                    buffer += chunk
                    *lines, buffer = buffer.split(b"\r\n")
                    for line_bytes in lines:
                        line = line_bytes.decode("utf-8", errors="replace")
                        if line.startswith("PING"):
                            sock.sendall(b"PONG :tmi.twitch.tv\r\n")
                            continue
                        if " PRIVMSG #" not in line:
                            continue
                        tags = {}
                        rest = line
                        if line.startswith("@"):
                            tag_part, _, rest = line.partition(" ")
                            tags = _parse_tags(tag_part)
                        _, _, text = rest.partition(" PRIVMSG #")
                        _, _, text = text.partition(" :")
                        emotes = tags.get("emotes", "")
                        emote_count = sum(len(e.split(":")[1].split(",")) for e in emotes.split("/") if ":" in e)
                        sent_ms = tags.get("tmi-sent-ts")
                        record = {
                            "t": int(sent_ms) / 1000 if sent_ms and sent_ms.isdigit() else time.time(),
                            "user": tags.get("display-name") or rest.split("!")[0].lstrip(":"),
                            "text": text,
                            "emotes": emote_count,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out.flush()
                        count += 1
                sock.close()
            except OSError as exc:
                print(f"chat connection error: {exc}; retrying", file=sys.stderr)
                time.sleep(3)
    return count


if __name__ == "__main__":
    n = capture(sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]))
    print(f"captured {n} chat messages")
