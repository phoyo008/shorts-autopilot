"""Turn the repo's social metadata into a YouTube upload payload."""

from __future__ import annotations

import re

YOUTUBE_TITLE_MAX = 100
YOUTUBE_DESCRIPTION_MAX = 5000
SHORTS_HASHTAG = "#Shorts"
# YouTube rejects titles and descriptions containing angle brackets.
_FORBIDDEN_CHARS = re.compile(r"[<>]")


def _clean(text: str, max_length: int) -> str:
    cleaned = _FORBIDDEN_CHARS.sub("", text or "").strip()
    return cleaned[:max_length].rstrip()


def build_youtube_metadata(social: dict, topic: str, credits: tuple[str, ...] = ()) -> dict:
    """Map {"title", "caption", "hashtags"} to title/description/tags.

    Falls back to the topic when the LLM gave no title. `credits` lists the
    sources of real images shown in the video.
    """
    hashtags = [tag for tag in social.get("hashtags", []) if isinstance(tag, str)]
    if SHORTS_HASHTAG.lower() not in {tag.lower() for tag in hashtags}:
        hashtags = [*hashtags, SHORTS_HASHTAG]

    title = _clean(social.get("title", ""), YOUTUBE_TITLE_MAX) or _clean(
        topic, YOUTUBE_TITLE_MAX
    )
    caption = _clean(social.get("caption", ""), YOUTUBE_DESCRIPTION_MAX)
    sources = "\n".join(["Images (public domain):", *credits]) if credits else ""
    parts = [part for part in (caption, sources, " ".join(hashtags)) if part]
    description = _clean("\n\n".join(parts), YOUTUBE_DESCRIPTION_MAX)
    tags = [tag.lstrip("#") for tag in hashtags if tag.lstrip("#")]
    return {"title": title, "description": description, "tags": tags}
