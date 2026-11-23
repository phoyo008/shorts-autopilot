"""Orchestrate: find a source video -> pick highlights -> cut clips."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from autopilot import curator
from autopilot.clipper import nasa_source, youtube_source
from autopilot.clipper.content_check import AfterTracking, matching_visuals_check
from autopilot.clipper.framing import ContentRejected, CropPlan, FramingError, plan_crop
from autopilot.clipper.highlights import (
    Highlight,
    HighlightError,
    build_highlight_prompt,
    build_standalone_prompt,
    highlight_words,
    parse_highlights,
    parse_standalone,
)
from autopilot.clipper.render_clip import ClipRenderError, render_clip
from autopilot.clipper.transcript import Word, parse_json3
from autopilot.clipper.youtube_source import DownloadFailed, SourceError, VideoInfo
from autopilot.history import History
from autopilot.metadata import YOUTUBE_DESCRIPTION_MAX, build_youtube_metadata
from autopilot.pipeline import write_metadata_file
from autopilot.settings import REPO_ROOT

logger = logging.getLogger("autopilot")

CLIPS_DIR = REPO_ROOT / "storage" / "clips"
TOPIC_PREFIX = "clip"
SEARCH_CANDIDATES = 10
MIN_SOURCE_SECONDS = 5 * 60
MAX_SOURCE_SECONDS = 3 * 60 * 60
# Fewer words than this means the captions are missing or the video is music.
MIN_TRANSCRIPT_WORDS = 300
# Moments asked for per clip wanted, so rejected ones have replacements.
HIGHLIGHT_CANDIDATES_PER_CLIP = 3
# Rejected clips cost a download and a curator pass each: give up after this many.
MAX_REJECTED_CLIPS = 6

Generate = Callable[[str], str]


class ClipperError(RuntimeError):
    """No clips could be produced."""


@dataclass(frozen=True)
class ClipRequest:
    count: int
    query: str = ""
    url: str = ""
    own_video: bool = False
    trusted_channels: tuple[str, ...] = ()
    # Vision model that frames each shot; empty = plain centre crop.
    curator_model: str = ""


@dataclass(frozen=True)
class CutResult:
    output: Path
    # The framing could not be checked, so a person may be cut out of frame.
    needs_review: bool = False


def clip_topic(video_id: str, start: float) -> str:
    return f"{TOPIC_PREFIX}:{video_id}:{int(start)}"


def used_video_ids(history: History) -> set[str]:
    parts = (topic.split(":") for topic in history.recent_topics(limit=5000))
    return {p[1] for p in parts if len(p) == 3 and p[0] == TOPIC_PREFIX}


def build_clip_metadata(highlight: Highlight, info: VideoInfo, own_video: bool) -> dict:
    social = {
        "title": highlight.title,
        "caption": highlight.caption,
        "hashtags": list(highlight.hashtags),
    }
    metadata = build_youtube_metadata(social, info.title)
    if own_video:
        return metadata
    licence = (
        "NASA footage, public domain"
        if youtube_source.is_public_domain(info)
        else f"Licensed under Creative Commons Attribution: {youtube_source.CC_LICENSE_URL}"
    )
    credit = f'Clip from "{info.title}" by {info.channel}\n{info.url}\n{licence}'
    caption, _, hashtags = metadata["description"].rpartition("\n\n")
    description = "\n\n".join(part for part in (caption, credit, hashtags) if part)
    return {**metadata, "description": description[:YOUTUBE_DESCRIPTION_MAX]}


def check_source(info: VideoInfo, request: ClipRequest) -> str | None:
    """Return why this video cannot be used, or None if it can."""
    reusable = youtube_source.is_creative_commons(info) or youtube_source.is_public_domain(info)
    if not request.own_video and not reusable:
        return "not published under a Creative Commons licence"
    trusted = {name.lower() for name in request.trusted_channels}
    if not request.url and trusted and info.channel.lower() not in trusted:
        return f"channel {info.channel!r} is not in trusted_channels"
    if not request.url and not MIN_SOURCE_SECONDS <= info.duration <= MAX_SOURCE_SECONDS:
        return f"duration {info.duration:.0f}s is outside the accepted range"
    return None


def _candidate_urls(request: ClipRequest, history: History) -> list[str]:
    if request.url:
        return [request.url]
    used = used_video_ids(history)
    urls = youtube_source.search_cc_video_urls(request.query, SEARCH_CANDIDATES)
    return [url for url in urls if url.rsplit("=", 1)[-1] not in used]


def _load_source(url: str, request: ClipRequest) -> tuple[VideoInfo, list[Word]]:
    from_nasa = nasa_source.is_nasa(url)
    info = nasa_source.fetch_video_info(url) if from_nasa else youtube_source.fetch_video_info(url)
    problem = check_source(info, request)
    if problem:
        raise SourceError(problem)
    if from_nasa:
        words = nasa_source.fetch_words(url)
    else:
        words = parse_json3(youtube_source.fetch_captions(info.url))
    if len(words) < MIN_TRANSCRIPT_WORDS:
        raise SourceError("captions are too short to pick highlights from")
    return info, words


def _plan_framing(
    section: Path, curator_model: str, content_check: AfterTracking | None = None
) -> tuple[CropPlan | None, bool]:
    """Return the crop plan and whether the clip must be held for review."""
    if not curator_model:
        logger.warning("curator is off: centre crop, framing not checked")
        return None, False
    if not curator.is_available(curator_model):
        logger.error("curator model %s is not running in Ollama: framing not checked", curator_model)
        return None, True
    try:
        return plan_crop(section, curator_model, content_check), False
    except FramingError as exc:
        logger.error("framing check failed (%s): centre crop, held for review", exc)
        return None, True


def _cut_one(
    info: VideoInfo, words: list[Word], highlight: Highlight, curator_model: str = ""
) -> CutResult:
    clip_dir = CLIPS_DIR / info.id / str(int(highlight.start))
    source = nasa_source if nasa_source.is_nasa(info.url) else youtube_source
    try:
        section = source.download_section(
            info.url, highlight.start, highlight.end, clip_dir / "section.mp4"
        )
    except SourceError as exc:
        # The video was fine a moment ago (its details and captions loaded),
        # so a failed download means downloading itself is broken: stop here
        # instead of failing the same way on every other moment and video.
        raise DownloadFailed(f"could not download the clip at {highlight.start:.0f}s: {exc}") from None
    try:
        clip_words = highlight_words(words, highlight)
        content_check = matching_visuals_check(words, highlight.start, info.title, section)
        plan, needs_review = _plan_framing(section, curator_model, content_check)
        output = render_clip(section, clip_words, highlight.start, clip_dir / "final.mp4", plan)
    finally:
        section.unlink(missing_ok=True)
    return CutResult(output, needs_review)


def _is_standalone(highlight: Highlight, words: list[Word], generate: Generate) -> bool:
    """Ask the script writer whether the moment makes sense with no context."""
    clip_words = highlight_words(words, highlight)
    try:
        passes, reason = parse_standalone(generate(build_standalone_prompt(clip_words)))
    except HighlightError as exc:
        logger.warning("content check at %ds unreadable (%s): treated as failed", highlight.start, exc)
        return False
    logger.info(
        "content check at %ds: %s (%s)",
        highlight.start,
        "worth cutting" if passes else "rejected",
        reason,
    )
    return passes


@dataclass
class _Budget:
    """Rejections left across the whole run; mutable on purpose, it is a counter."""

    rejections_left: int = MAX_REJECTED_CLIPS

    def spend(self) -> None:
        self.rejections_left -= 1
        if self.rejections_left <= 0:
            raise ClipperError(
                f"content check rejected {MAX_REJECTED_CLIPS} clips in a row "
                "(see the reasons above): try a different search or --url"
            )


def _clip_video(
    info: VideoInfo,
    words: list[Word],
    request: ClipRequest,
    history: History,
    generate: Generate,
    budget: _Budget,
) -> list[str]:
    candidates = request.count * HIGHLIGHT_CANDIDATES_PER_CLIP
    prompt = build_highlight_prompt(info.title, words, candidates)
    highlights = parse_highlights(generate(prompt), words, candidates)
    rendered: list[str] = []
    rejected = 0
    for highlight in highlights:
        if len(rendered) >= request.count:
            break
        try:
            if not _is_standalone(highlight, words, generate):
                raise ContentRejected("not a self-contained, interesting moment")
            cut = _cut_one(info, words, highlight, request.curator_model)
        except ContentRejected as exc:
            logger.warning("clip at %ds rejected: %s", highlight.start, exc)
            rejected += 1
            budget.spend()
            continue
        except (SourceError, ClipRenderError) as exc:
            logger.error("clip at %ds failed: %s", highlight.start, exc)
            continue
        output = str(cut.output)
        metadata = build_clip_metadata(highlight, info, request.own_video)
        write_metadata_file(output, info.title, highlight.caption, metadata)
        history.add_rendered(
            clip_topic(info.id, highlight.start), output, metadata, cut.needs_review
        )
        logger.info("clip rendered: %s (%s)", output, metadata["title"])
        if cut.needs_review:
            logger.warning("held for review: run `python -m autopilot approve <id>` after watching it")
        rendered.append(output)
    if rendered:
        return rendered
    if rejected:
        # Nothing in this video passed the content check: another one might.
        raise SourceError(f"content check rejected every moment tried ({rejected})")
    # Highlights were fine but nothing could be cut: downloading or ffmpeg
    # is broken, and the next video would fail the same way.
    raise ClipperError(f"could not cut any clip from {info.url}")


def make_clips(request: ClipRequest, history: History, generate: Generate) -> list[str]:
    """Cut up to `request.count` clips from the first usable source video.

    Raises DownloadFailed as soon as downloading stops working; that ends the
    run instead of moving on to the next moment or video.
    """
    budget = _Budget()
    for url in _candidate_urls(request, history):
        try:
            info, words = _load_source(url, request)
            logger.info("clipping %r by %s (%s)", info.title, info.channel, info.url)
            rendered = _clip_video(info, words, request, history, generate, budget)
        except (SourceError, HighlightError) as exc:
            logger.warning("skipping %s: %s", url, exc)
            continue
        return rendered
    raise ClipperError("no usable source video produced a clip")
