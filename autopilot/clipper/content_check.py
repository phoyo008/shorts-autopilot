"""Decide whether a clip's pictures belong with what is being said.

A good clip either shows the person who is talking or shows footage of the
thing they are talking about. A bad one plays a voice over title cards and
unrelated filler. The curator scores every shot without a speaker against the
words spoken during it, the same way it scores images in generated videos.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from autopilot import curator
from autopilot.clipper.framing import (
    Ask,
    ContentRejected,
    FramingError,
    ShotFraming,
    grab_frame,
)
from autopilot.clipper.transcript import Word, words_between

logger = logging.getLogger("autopilot")

# A clip is rejected when more than this share of its running time shows
# pictures that have nothing to do with the words.
MAX_MISMATCH_SHARE = 0.3
CHECK_FRAME_WIDTH = 540
CHECK_AT = 0.5

AfterTracking = Callable[[list[ShotFraming], Ask, Path], None]


def shot_narration(words: list[Word], clip_start: float, framing: ShotFraming) -> str:
    """Words spoken while this shot is on screen."""
    shot = framing.shot
    spoken = words_between(words, clip_start + shot.start, clip_start + shot.end)
    return " ".join(word.text for word in spoken)


def mismatch_share(mismatched: list[bool], framings: list[ShotFraming]) -> float:
    """Share of the running time taken by shots marked as mismatched."""
    total = sum(framing.shot.end - framing.shot.start for framing in framings)
    if total <= 0:
        return 0.0
    bad = sum(
        framing.shot.end - framing.shot.start
        for framing, is_bad in zip(framings, mismatched, strict=True)
        if is_bad
    )
    return bad / total


def _shot_mismatches(
    section: Path,
    index: int,
    framings: list[ShotFraming],
    narrations: list[str],
    topic: str,
    ask: Ask,
    work_dir: Path,
) -> bool:
    framing, narration = framings[index], narrations[index]
    if framing.track:
        return False  # the speaker is on screen
    if len(narration.split()) < curator.MIN_NARRATION_WORDS:
        return False  # too few words to judge the picture against
    frame = grab_frame(
        section,
        framing.shot.at(CHECK_AT),
        f"scale={CHECK_FRAME_WIDTH}:-2",
        work_dir / f"content{index}.jpg",
    )
    before = narrations[index - 1] if index else ""
    after = narrations[index + 1] if index + 1 < len(narrations) else ""
    prompt = curator.build_check_prompt(topic, narration, before, after)
    try:
        check = curator.parse_check(ask(prompt, frame), index, narration)
    except curator.CuratorError as exc:
        raise FramingError(str(exc)) from None
    logger.info(
        "content check %.1f-%.1fs: %d/5 %s",
        framing.shot.start, framing.shot.end, check.score, check.reason,
    )
    return check.failed


def matching_visuals_check(words: list[Word], clip_start: float, topic: str, section: Path) -> AfterTracking:
    """Build the check `plan_crop` runs once it knows which shots show a face."""

    def check(framings: list[ShotFraming], ask: Ask, work_dir: Path) -> None:
        narrations = [shot_narration(words, clip_start, framing) for framing in framings]
        mismatched = [
            _shot_mismatches(section, index, framings, narrations, topic, ask, work_dir)
            for index in range(len(framings))
        ]
        share = mismatch_share(mismatched, framings)
        logger.info("content check: pictures do not fit the words for %.0f%% of the clip", share * 100)
        if share > MAX_MISMATCH_SHARE:
            raise ContentRejected(
                f"the pictures do not fit what is said for {share:.0%} of the clip "
                f"(limit {MAX_MISMATCH_SHARE:.0%})"
            )

    return check
