"""Ask the LLM for the most clip-worthy moments of a transcript."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from autopilot.clipper.transcript import Word, transcript_lines, words_between

MIN_CLIP_SECONDS = 20
MAX_CLIP_SECONDS = 59
# Let the last word finish instead of cutting on its final syllable.
END_PADDING_SECONDS = 0.3
MIN_CLIP_WORDS = 30
MAX_TITLE_LENGTH = 100
MAX_HASHTAGS = 3
# The picker quotes the first and last words of a moment; they are looked for
# this far either side of the time it gave, to cut exactly on those words.
ANCHOR_SEARCH_SECONDS = 20
MIN_ANCHOR_WORDS = 3
# Lowest "worth watching" score (1-5) a moment needs to be cut.
MIN_INTEREST = 4


class HighlightError(RuntimeError):
    """The LLM did not return usable highlights."""


@dataclass(frozen=True)
class Highlight:
    start: float
    end: float
    title: str
    caption: str
    hashtags: tuple[str, ...]


def build_highlight_prompt(video_title: str, words: list[Word], count: int) -> str:
    transcript = "\n".join(transcript_lines(words))
    return f"""
# Role: Short-form video editor

## Goal
Pick the {count} best moments from this video transcript to publish as
standalone YouTube Shorts. Video title: {video_title}

## Constraints
1. Respond ONLY with a JSON array. No markdown, no commentary.
2. Each item: {{"start": seconds, "end": seconds, "first_words": "...", "last_words": "...", "title": "...", "caption": "...", "hashtags": ["#a", "#b", "#c"]}}
3. Each moment lasts {MIN_CLIP_SECONDS + 10} to {MAX_CLIP_SECONDS - 4} seconds and must make sense with no other context:
   it starts on the first word of a sentence that introduces its subject and ends on the last word
   of the sentence that completes the point. Never start on "and", "so", "but", "because" or a pronoun
   whose meaning depends on what came before.
   "first_words" is the first five words of the moment and "last_words" is its last five words,
   both copied exactly from the transcript. The transcript has no punctuation, so read it for
   sense to find where sentences begin and end.
4. Every moment must teach the viewer ONE specific thing: a surprising fact with its explanation,
   how or why something works, or a concrete number that changes how they see the subject.
   A viewer should be able to repeat what they learned to a friend. Put the most surprising first.
   Skip greetings, housekeeping, sponsor reads, vague opinions, lists of names, and anything that
   refers to earlier parts.
5. Moments must not overlap.
6. "title" is a hook of at most {MAX_TITLE_LENGTH} characters that describes what is actually said.
   "caption" is one or two sentences. Do not invent claims the speaker does not make.
7. Numbers in square brackets in the transcript are seconds from the start of the video.

## Transcript
{transcript}
""".strip()


def highlight_words(words: list[Word], highlight: Highlight) -> list[Word]:
    """The words spoken in a moment.

    The clip runs a little past its last word so the audio is not clipped;
    without removing that padding here, the first word of the next sentence
    would be counted (and captioned) as part of the moment.
    """
    return words_between(words, highlight.start, highlight.end - END_PADDING_SECONDS)


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _find_phrase(words: list[Word], phrase: object, near: float) -> tuple[int, int] | None:
    """Index range of `phrase` in the transcript, closest to the time `near`."""
    wanted = [_normal(part) for part in str(phrase or "").split()]
    wanted = [part for part in wanted if part]
    if len(wanted) < MIN_ANCHOR_WORDS:
        return None
    spoken = [_normal(word.text) for word in words]
    matches = [
        index
        for index in range(len(words) - len(wanted) + 1)
        if abs(words[index].start - near) <= ANCHOR_SEARCH_SECONDS
        and spoken[index : index + len(wanted)] == wanted
    ]
    if not matches:
        return None
    first = min(matches, key=lambda index: abs(words[index].start - near))
    return first, first + len(wanted) - 1


def _anchor_to_quotes(
    item: dict, start: float, end: float, words: list[Word]
) -> tuple[float, float]:
    """Move the rough times onto the exact words the picker quoted, where found."""
    opening = _find_phrase(words, item.get("first_words"), start)
    closing = _find_phrase(words, item.get("last_words"), end)
    if opening is not None:
        start = words[opening[0]].start
    if closing is not None:
        # Just past the last quoted word, so words_between includes it.
        end = words[closing[1]].start + 0.01
    return start, end


def build_standalone_prompt(words: list[Word]) -> str:
    """Second opinion on a picked moment, judged with nothing but its own words."""
    spoken = " ".join(word.text for word in words)
    return f"""
You are checking a clip cut out of a longer video. A viewer will hear ONLY the
words below, with no title, no earlier context and nothing after them.

Reply ONLY with JSON:
{{"standalone": true or false,
  "teaches": "the one thing a viewer learns, in one sentence; empty if nothing specific",
  "interest": 1-5,
  "reason": "one short sentence"}}

"interest": 5 = a surprising fact or explanation most people do not know and would repeat
to a friend; 4 = clearly teaches something specific; 3 = mildly informative; 2 = vague talk,
opinion or scene-setting; 1 = filler.

"standalone" is true only if all of these hold:
1. It opens at the start of a thought, not mid-sentence or with "and", "so", "but", "that's why".
2. A viewer can tell who or what it is about without having seen the rest.
3. It reaches a point or conclusion instead of stopping part-way.
4. It is one topic, not the end of one and the start of another.

Words spoken in the clip:
{spoken}
""".strip()


def parse_standalone(response: str) -> tuple[bool, str]:
    """(passes, reason). An unreadable reply is a HighlightError."""
    match = re.search(r"\{.*\}", response or "", re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
        passes = data["standalone"]
    except (json.JSONDecodeError, KeyError, TypeError):
        passes = None
    if not isinstance(passes, bool):
        raise HighlightError("standalone check did not return the expected JSON")
    reason = str(data.get("reason") or "").strip()
    interest = data.get("interest", MIN_INTEREST)
    if not passes:
        return False, reason
    if not isinstance(interest, int) or isinstance(interest, bool):
        raise HighlightError("standalone check did not return an interest score")
    if interest < MIN_INTEREST or ("teaches" in data and not str(data["teaches"] or "").strip()):
        return False, f"not interesting enough ({interest}/5): {reason}"
    return True, str(data.get("teaches") or reason).strip()


def _snap_to_words(start: float, end: float, words: list[Word]) -> tuple[float, float] | None:
    """Align a rough time range to word boundaries; None if it is unusable."""
    end = min(end, start + MAX_CLIP_SECONDS)
    selected = words_between(words, start, end)
    if len(selected) < MIN_CLIP_WORDS:
        return None
    snapped_start = selected[0].start
    snapped_end = min(selected[-1].end + END_PADDING_SECONDS, snapped_start + MAX_CLIP_SECONDS)
    if snapped_end - snapped_start < MIN_CLIP_SECONDS:
        return None
    return snapped_start, snapped_end


def _to_highlight(item: object, words: list[Word]) -> Highlight | None:
    if not isinstance(item, dict):
        return None
    try:
        start, end = float(item["start"]), float(item["end"])
    except (KeyError, TypeError, ValueError):
        return None
    title = str(item.get("title") or "").strip()[:MAX_TITLE_LENGTH]
    start, end = _anchor_to_quotes(item, start, end, words)
    snapped = _snap_to_words(start, end, words) if title and end > start >= 0 else None
    if snapped is None:
        return None
    raw_tags = item.get("hashtags") if isinstance(item.get("hashtags"), list) else []
    hashtags = tuple(
        tag for tag in raw_tags if isinstance(tag, str) and re.fullmatch(r"#\w+", tag)
    )[:MAX_HASHTAGS]
    return Highlight(
        start=snapped[0],
        end=snapped[1],
        title=title,
        caption=str(item.get("caption") or "").strip(),
        hashtags=hashtags,
    )


def parse_highlights(response: str, words: list[Word], count: int) -> list[Highlight]:
    if isinstance(response, str) and response.startswith("Error: "):
        raise HighlightError(response)
    match = re.search(r"\[.*\]", response or "", re.DOTALL)
    if not match:
        raise HighlightError("highlight response does not contain a JSON array")
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise HighlightError(f"highlight response is not valid JSON: {exc.msg}") from None

    accepted: list[Highlight] = []
    for item in items:
        highlight = _to_highlight(item, words)
        if highlight is None:
            continue
        overlaps = any(
            highlight.start < other.end and other.start < highlight.end for other in accepted
        )
        if not overlaps:
            accepted.append(highlight)
    if not accepted:
        raise HighlightError("no usable highlights in the response")
    return accepted[:count]
