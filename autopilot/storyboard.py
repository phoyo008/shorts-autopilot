"""Write one image prompt per scene of an already-timed narration.

The repo's default is five loose keywords shown in random order and looped,
so pictures repeat and rarely match what is being said. The storyboard is
built from the real narration timing: scene N's prompt illustrates exactly
the words spoken while image N is on screen.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from autopilot.scenes import SECONDS_PER_SCENE

logger = logging.getLogger("autopilot")

MIN_SCENES = 3
MAX_PROMPT_LENGTH = 220
# The CLI splits --video-terms on commas, so a prompt must not contain any.
_TERM_SEPARATORS = re.compile(r"\s*[,，]\s*")


class StoryboardError(RuntimeError):
    """The LLM did not return a usable storyboard."""


@dataclass(frozen=True)
class Scene:
    """What to show during one stretch of narration.

    `real_query` is set when a real public-domain image should be looked up
    first; `prompt` is always present as the AI-generated fallback.
    """

    prompt: str
    real_query: str = ""


def sanitize_prompt(prompt: str) -> str:
    cleaned = _TERM_SEPARATORS.sub(" ", prompt or "")
    return re.sub(r"\s+", " ", cleaned).strip()[:MAX_PROMPT_LENGTH]


def build_storyboard_prompt(topic: str, scenes: list[str]) -> str:
    listing = "\n".join(
        f'{index}. ({index * SECONDS_PER_SCENE}s) "{narration}"'
        for index, narration in enumerate(scenes)
    )
    return f"""
# Role: Storyboard artist for a narrated short video

## Goal
The narration below is read aloud over still images. It is already split into
{len(scenes)} scenes of {SECONDS_PER_SCENE} seconds; the quoted words are exactly what is heard
while that scene's image is on screen. Scene breaks can fall mid-sentence.
Write one image description per scene.

## Constraints
1. Respond ONLY with a JSON array of exactly {len(scenes)} objects, in scene order.
   No markdown, no commentary. Each object: {{"image": "...", "real": "..."}}
2. "image" is one vivid sentence of 10 to 25 words naming the concrete subject,
   setting and visual style, to be drawn by an AI image generator. A viewer
   hearing that scene's words must find it an obvious illustration of them,
   not a generic topic picture. Always fill it in, even when "real" is set.
3. "real" is a short search query for a real image, or "". Prefer real images:
   set it for EVERY scene where a real public-domain artwork (made before 1930)
   fits the words. That covers a work the words name, a self-portrait when the
   words are about the artist personally, a portrait the artist made of the
   person mentioned, and a work the artist made in the place or period being
   described (for "he moved to Arles", a painting he made in Arles).
   Name the artist and the exact work, for example
   "Van Gogh The Starry Night 1889 painting". Use "" only when no real artwork
   fits the words, and for anything modern.
   Each work may appear in ONE scene only. When the words of a scene name a
   work, that scene must be the one that shows it: do not spend that work on
   an earlier or later scene, and never draw an imitation of it in "image".
4. Every image must be visibly different from the others.
5. Vertical composition. No text, captions, logos or watermarks in the image.
6. Stay historically and factually faithful to the narration.
7. In "image", never depict injury, blood, self-harm, weapons, death or nudity,
   and do not ask for a copy of a specific existing artwork: the image
   generator refuses those. Show such moments indirectly: an empty room, a
   letter, a landscape, the tools or subject of the work.

## Topic
{topic}

## Scenes
{listing}
""".strip()


def _to_scene(item: object) -> Scene | None:
    if isinstance(item, str):
        item = {"image": item}
    if not isinstance(item, dict):
        return None
    prompt = sanitize_prompt(str(item.get("image") or ""))
    if not prompt:
        return None
    return Scene(prompt=prompt, real_query=sanitize_prompt(str(item.get("real") or "")))


def parse_storyboard(response: str, count: int) -> list[Scene]:
    if isinstance(response, str) and response.startswith("Error: "):
        raise StoryboardError(response)
    match = re.search(r"\[.*\]", response or "", re.DOTALL)
    if not match:
        raise StoryboardError("storyboard response does not contain a JSON array")
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise StoryboardError(f"storyboard response is not valid JSON: {exc.msg}") from None
    scenes = [_to_scene(item) for item in items[:count]]
    if len(scenes) < count or not all(scenes):
        raise StoryboardError(f"storyboard must have {count} usable scenes")
    return [scene for scene in scenes if scene]


def make_storyboard(topic: str, scenes: list[str], generate: Callable[[str], str]) -> list[Scene]:
    if len(scenes) < MIN_SCENES:
        raise StoryboardError(f"narration has only {len(scenes)} scenes")
    board = parse_storyboard(generate(build_storyboard_prompt(topic, scenes)), len(scenes))
    for index, scene in enumerate(board):
        source = f"REAL {scene.real_query!r} else " if scene.real_query else ""
        logger.info("storyboard scene %d [%s] -> %s%s", index, scenes[index], source, scene.prompt)
    return board
