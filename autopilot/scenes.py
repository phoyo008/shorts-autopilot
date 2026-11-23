"""Split a rendered narration into fixed-length scenes using its subtitles."""

from __future__ import annotations

import re

# Each image stays on screen this long; it is also the CLI clip duration.
SECONDS_PER_SCENE = 4
_SRT_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")


def parse_srt(text: str) -> list[tuple[float, str]]:
    """Return (start_seconds, text) for every subtitle entry."""
    entries: list[tuple[float, str]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().splitlines()
        for position, line in enumerate(lines):
            match = _SRT_TIME.search(line)
            if match:
                hours, minutes, seconds, millis = (int(part) for part in match.groups())
                words = " ".join(lines[position + 1 :]).strip()
                if words:
                    start = hours * 3600 + minutes * 60 + seconds + millis / 1000
                    entries.append((start, words))
                break
    return entries


def scene_narrations(entries: list[tuple[float, str]]) -> list[str]:
    """Group subtitle text into consecutive scenes of SECONDS_PER_SCENE."""
    if not entries:
        return []
    scenes = [""] * (int(entries[-1][0] // SECONDS_PER_SCENE) + 1)
    for start, words in entries:
        index = int(start // SECONDS_PER_SCENE)
        scenes[index] = f"{scenes[index]} {words}".strip()
    return scenes
