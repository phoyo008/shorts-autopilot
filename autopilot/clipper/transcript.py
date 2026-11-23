"""Turn YouTube json3 captions into timed words."""

from __future__ import annotations

import re
from dataclasses import dataclass

MS_PER_SECOND = 1000
# A caption word never stays on screen longer than this, even across a pause.
MAX_WORD_SECONDS = 1.2
# Short lines so the highlight picker can see where a sentence starts: with
# 15-second lines it picked moments that began and ended mid-sentence.
PROMPT_LINE_SECONDS = 5


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


def _event_word_starts(event: dict) -> list[tuple[str, float]]:
    """Return (word, start_ms) pairs for one caption event.

    Auto captions carry one word per segment with its own offset. Manual
    captions carry a whole line in one segment, so its words are spread evenly.
    """
    event_start = float(event.get("tStartMs") or 0)
    event_end = event_start + float(event.get("dDurationMs") or 0)
    segments = [
        (str(seg.get("utf8") or "").split(), event_start + float(seg.get("tOffsetMs") or 0))
        for seg in event.get("segs") or []
    ]
    segments = [(tokens, start) for tokens, start in segments if tokens]
    pairs: list[tuple[str, float]] = []
    for index, (tokens, seg_start) in enumerate(segments):
        seg_end = segments[index + 1][1] if index + 1 < len(segments) else event_end
        step = max(seg_end - seg_start, 0) / len(tokens)
        pairs += [(token, seg_start + step * i) for i, token in enumerate(tokens)]
    return pairs


def parse_json3(data: dict) -> list[Word]:
    pairs: list[tuple[str, float]] = []
    for event in data.get("events") or []:
        pairs += _event_word_starts(event)
    pairs.sort(key=lambda pair: pair[1])

    words: list[Word] = []
    for index, (text, start_ms) in enumerate(pairs):
        start = start_ms / MS_PER_SECOND
        next_start = (
            pairs[index + 1][1] / MS_PER_SECOND if index + 1 < len(pairs) else float("inf")
        )
        end = min(max(next_start, start), start + MAX_WORD_SECONDS)
        words.append(Word(text=text, start=start, end=end))
    return words


_SRT_TIMES = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
)
_SRT_MARKUP = re.compile(r"<[^>]+>|\{[^}]+\}")


def _srt_seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis.ljust(3, "0")[:3]) / 1000


def parse_srt_words(text: str) -> list[Word]:
    """Words of an .srt file, each line's words spread evenly over its time."""
    words: list[Word] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = block.strip().splitlines()
        for position, line in enumerate(lines):
            match = _SRT_TIMES.search(line)
            if not match:
                continue
            parts = match.groups()
            start, end = _srt_seconds(*parts[:4]), _srt_seconds(*parts[4:])
            tokens = _SRT_MARKUP.sub("", " ".join(lines[position + 1 :])).split()
            step = max(end - start, 0.0) / len(tokens) if tokens else 0.0
            words += [
                Word(token, start + step * i, start + min(step * (i + 1), step * i + MAX_WORD_SECONDS))
                for i, token in enumerate(tokens)
            ]
            break
    return sorted(words, key=lambda word: word.start)


def transcript_lines(words: list[Word]) -> list[str]:
    """Group words into "[seconds] text" lines for the highlight prompt."""
    buckets: dict[int, list[str]] = {}
    for word in words:
        bucket = int(word.start // PROMPT_LINE_SECONDS) * PROMPT_LINE_SECONDS
        buckets.setdefault(bucket, []).append(word.text)
    return [f"[{second}] {' '.join(texts)}" for second, texts in sorted(buckets.items())]


def words_between(words: list[Word], start: float, end: float) -> list[Word]:
    return [word for word in words if start <= word.start < end]
