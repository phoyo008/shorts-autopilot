"""Render a video scene by scene from real and AI images, curator in the loop.

Each scene uses a real public-domain image when its storyboard asks for one
and one can be found, and an AI-generated image otherwise. Every scene has
its own image file, so when the curator rejects scenes only
those images are regenerated from its suggestions, and the video is re-cut.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from autopilot import curator
from autopilot.real_images import RealImage
from autopilot.render import (
    RenderError,
    RenderResult,
    build_script_prompt,
    render_narration,
    render_video,
)
from autopilot.scenes import parse_srt, scene_narrations
from autopilot.settings import STATE_DIR, Settings
from autopilot.storyboard import Scene, StoryboardError, make_storyboard

logger = logging.getLogger("autopilot")

IMAGES_DIR = STATE_DIR / "images"
# Rounds of "curator rejects -> regenerate those scenes -> re-cut" before the
# video is held for a human instead.
MAX_REVISIONS = 3
# Replacement images allowed per video across all rounds, so a video the
# curator dislikes wholesale cannot drain the image quota.
MAX_REPLACEMENT_IMAGES = 12
# Times one scene is regenerated from the curator's suggestion before the
# disagreement is handed to a human.
MAX_ATTEMPTS_PER_SCENE = 2
# An empty result is often transient, so each scene gets a second try.
IMAGE_ATTEMPTS = 2

Generate = Callable[[str], str]
WriteScript = Callable[[str, str], str]
MakeImage = Callable[[str, Path], str | None]
FindReal = Callable[[str, Path], RealImage | None]


def _review(
    video_path: str, topic: str, settings: Settings, only: set[int] | None = None
) -> list[curator.SceneCheck] | None:
    """Return the curator's checks, or None when the curator cannot run."""
    if not settings.curator_enabled:
        return None
    if not curator.is_available(settings.curator_model):
        logger.warning(
            "curator skipped: Ollama is not running or %s is not installed",
            settings.curator_model,
        )
        return None
    try:
        return curator.review_video(video_path, topic, settings.curator_model, only)
    except curator.CuratorError as exc:
        logger.warning("curator skipped: %s", exc)
        return None


def _one_scene_image(
    scene: Scene,
    make_image: MakeImage,
    find_real: FindReal | None,
    save_dir: Path,
    credits: dict[str, str],
) -> str | None:
    """A real image when the scene asks for one and it exists, else an AI one."""
    if scene.real_query and find_real:
        real = find_real(scene.real_query, save_dir)
        # A work already shown in an earlier scene is not shown again.
        if real and real.path not in credits:
            credits[real.path] = real.credit
            return real.path
    for _ in range(IMAGE_ATTEMPTS):
        image = make_image(scene.prompt, save_dir)
        if image:
            return image
    return None


def _scene_images(
    board: list[Scene],
    make_image: MakeImage,
    find_real: FindReal | None,
    save_dir: Path,
    credits: dict[str, str],
) -> list[str]:
    """One image per scene, in order.

    A scene whose image cannot be produced borrows its neighbour's picture so
    that every later image still lines up with its own narration.
    """
    images = [
        _one_scene_image(scene, make_image, find_real, save_dir, credits) for scene in board
    ]
    if not any(images):
        raise RenderError("no scene image could be produced")

    filled: list[str] = []
    for index, image in enumerate(images):
        fallback = filled[-1] if filled else next(i for i in images[index:] if i)
        filled.append(image or fallback)
    return filled


def _with_credits(result: RenderResult, images: list[str], credits: dict[str, str]) -> RenderResult:
    """Attach the sources of the real images that are still in the final cut."""
    used = tuple(dict.fromkeys(credits[path] for path in images if path in credits))
    return replace(result, credits=used)


def _apply_feedback(
    images: list[str],
    failed: list[curator.SceneCheck],
    make_image: MakeImage,
    save_dir: Path,
    budget: int,
) -> tuple[list[str], int]:
    """Regenerate rejected scenes from the curator's suggestions.

    Returns the new image list and how many generations were spent. A scene
    keeps its current image when the curator gave no suggestion, the
    replacement was declined, or the budget ran out.
    """
    revised = list(images)
    spent = 0
    for check in failed:
        if spent >= budget:
            break
        if check.index >= len(revised) or not check.better_prompt:
            continue
        logger.info("curator -> scene %d: %s", check.index, check.better_prompt)
        spent += 1
        replacement = make_image(check.better_prompt, save_dir)
        if replacement:
            revised[check.index] = replacement
    return revised, spent


def render_directed(
    topic: str,
    settings: Settings,
    *,
    write_script: WriteScript,
    generate: Generate,
    make_image: MakeImage,
    find_real: FindReal | None = None,
) -> RenderResult:
    """Script -> voiced timing -> storyboard -> images -> video -> curator rounds."""
    script = write_script(topic, build_script_prompt(settings.script_words))
    if not script or script.startswith("Error: "):
        raise RenderError(f"script generation failed: {script or 'empty response'}")
    scenes = scene_narrations(parse_srt(render_narration(topic, settings, script)))
    try:
        board = make_storyboard(topic, scenes, generate)
    except StoryboardError as exc:
        raise RenderError(f"storyboard failed: {exc}") from None

    save_dir = IMAGES_DIR / uuid.uuid4().hex
    credits: dict[str, str] = {}
    images = _scene_images(board, make_image, find_real, save_dir, credits)

    result = render_video(topic, settings, script, materials=images)
    budget = MAX_REPLACEMENT_IMAGES
    recheck: set[int] | None = None  # None = review every scene
    attempts: dict[int, int] = {}
    for revision in range(MAX_REVISIONS + 1):
        checks = _review(result.video_path, topic, settings, recheck)
        # Scenes past the last image are a loop of earlier ones; ignore them.
        failed = [c for c in checks or [] if c.failed and c.index < len(images)]
        if not failed:
            return _with_credits(result, images, credits)
        # A scene the curator rejects again after its own suggestion was used
        # will not be settled by another try: stop there and ask a human.
        stuck = [c for c in failed if attempts.get(c.index, 0) >= MAX_ATTEMPTS_PER_SCENE]
        if revision == MAX_REVISIONS or stuck:
            logger.warning("curator: %d scene(s) still rejected, holding video", len(failed))
            for check in failed:
                logger.warning("  scene %d [%s]: %s", check.index, check.narration, check.reason)
            return _with_credits(replace(result, needs_review=True), images, credits)
        logger.info("curator: round %d, %d scene(s) rejected", revision + 1, len(failed))
        revised, spent = _apply_feedback(images, failed, make_image, save_dir, budget)
        budget -= spent
        if revised == images:
            logger.warning("curator: no rejected scene could be replaced, holding video")
            return _with_credits(replace(result, needs_review=True), images, credits)
        for check in failed:
            attempts[check.index] = attempts.get(check.index, 0) + 1
        recheck = {check.index for check in failed}
        images = revised
        result = render_video(topic, settings, script, materials=images)
    return _with_credits(result, images, credits)
