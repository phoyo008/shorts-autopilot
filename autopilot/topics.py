"""Pick fresh video topics for the channel niche."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

MAX_TOPIC_LENGTH = 150
# Enough history to steer the model away from repeats without bloating the prompt.
MAX_AVOID_TOPICS_IN_PROMPT = 60
# Ask for spares so duplicates can be dropped and the count still met.
SPARE_TOPICS = 3


class TopicError(RuntimeError):
    """The LLM did not return usable topics."""


def normalize_topic(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", topic.lower()).strip()


def build_topic_prompt(niche: str, count: int, avoid: list[str]) -> str:
    avoid_block = "\n".join(f"- {topic}" for topic in avoid[:MAX_AVOID_TOPICS_IN_PROMPT])
    return f"""
# Role: YouTube Shorts topic researcher

## Goal
Propose {count} topics for 45-second YouTube Shorts on a channel about: {niche}

## Constraints
1. Respond ONLY with a JSON array of {count} strings. No markdown, no commentary.
2. Each topic is one specific, concrete claim or question that a single short
   video can answer, not a broad theme.
3. Only well-established, verifiable facts. No recent news, rumours, medical
   advice, or anything you are not confident is true.
4. Each topic must be visually illustratable with generic stock footage.
5. Do not repeat or closely paraphrase anything in the already-covered list.

## Already covered
{avoid_block or "- (nothing yet)"}
""".strip()


def parse_topics(response: str) -> list[str]:
    match = re.search(r"\[.*\]", response or "", re.DOTALL)
    if not match:
        raise TopicError("topic response does not contain a JSON array")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise TopicError(f"topic response is not valid JSON: {exc.msg}") from None
    topics = [
        item.strip()[:MAX_TOPIC_LENGTH]
        for item in data
        if isinstance(item, str) and item.strip()
    ]
    if not topics:
        raise TopicError("topic response contains no topics")
    return topics


def pick_topics(
    niche: str,
    count: int,
    avoid: list[str],
    generate: Callable[[str], str],
) -> list[str]:
    """Return up to `count` topics not already covered.

    `generate` takes a prompt and returns the LLM's text response.
    """
    response = generate(build_topic_prompt(niche, count + SPARE_TOPICS, avoid))
    if isinstance(response, str) and response.startswith("Error: "):
        raise TopicError(response)

    seen = {normalize_topic(topic) for topic in avoid}
    fresh: list[str] = []
    for topic in parse_topics(response):
        key = normalize_topic(topic)
        if key and key not in seen:
            seen.add(key)
            fresh.append(topic)
    if not fresh:
        raise TopicError("every proposed topic was already covered")
    return fresh[:count]
