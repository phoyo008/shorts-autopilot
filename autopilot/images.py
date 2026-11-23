"""Generate one image per storyboard scene through the ChatGPT subscription."""

from __future__ import annotations

import logging
from pathlib import Path

from autopilot.render import RenderError
from autopilot.scenes import SECONDS_PER_SCENE

logger = logging.getLogger("autopilot")

# The model answered but produced no picture, which is how a declined prompt
# shows up. Any other error (login, network, quota) should stop the run.
DECLINED_ERROR_KEY = "codex.image.invalid_result"


def make_image(prompt: str, save_dir: Path) -> str | None:
    """Return the path of a new image, or None if the prompt was declined."""
    from app.services import material  # deferred: importing it loads config.toml

    save_dir.mkdir(parents=True, exist_ok=True)
    try:
        items = material.generate_images_codex(
            search_term=prompt, minimum_duration=SECONDS_PER_SCENE, save_dir=str(save_dir)
        )
    except material.CodexImageMaterialError as exc:
        if exc.key == DECLINED_ERROR_KEY:
            logger.warning("no image returned for: %s", prompt)
            return None
        raise RenderError(f"image generation failed: {exc}") from None
    return str(items[0].url) if items else None
