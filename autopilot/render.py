"""Render one video by running MoneyPrinterTurbo's own CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass

from autopilot.scenes import SECONDS_PER_SCENE
from autopilot.settings import REPO_ROOT, Settings

TASKS_DIR = REPO_ROOT / "storage" / "tasks"
RENDER_TIMEOUT_SECONDS = 30 * 60
ERROR_TAIL_LINES = 15
SUBTITLE_FONT = "BeVietnamPro-Bold.ttf"
SUBTITLE_FONT_SIZE = 70


class RenderError(RuntimeError):
    """The CLI failed or produced no video."""


@dataclass(frozen=True)
class RenderResult:
    task_id: str
    video_path: str
    script: str
    needs_review: bool = False
    # Sources of real (non-generated) images used, for the video description.
    credits: tuple[str, ...] = ()


def build_script_prompt(script_words: int) -> str:
    return (
        f"Write about {script_words} words for a YouTube Short. "
        "Open with a one-sentence hook that creates curiosity. "
        "Use short spoken sentences, state only well-established facts, "
        "and end with a memorable closing line. No greetings, no hashtags."
    )


def build_cli_args(
    topic: str,
    settings: Settings,
    script: str = "",
    materials: list[str] | None = None,
) -> list[str]:
    """Build cli.py arguments.

    With `script` the narration is fixed. With `materials` the video is cut
    from those image or video files, in that order, instead of the configured
    footage source.
    """
    video_source = "local" if materials else settings.video_source
    local_files = materials or list(settings.local_materials)
    args = [
        "--video-subject", topic,
        "--video-language", settings.language,
        "--video-script-prompt", build_script_prompt(settings.script_words),
        "--video-source", video_source,
        "--video-aspect", "9:16",
        "--video-clip-duration", str(SECONDS_PER_SCENE),
        "--voice-name", settings.voice_name,
        "--font-name", SUBTITLE_FONT,
        "--font-size", str(SUBTITLE_FONT_SIZE),
        "--subtitle-position", "center",
        "--subtitle-display-mode", "word_by_word",
        "--subtitle-animation", "pop_spring",
        "--stroke-width", "3",
    ]
    if video_source == "local":
        args += ["--video-materials", ",".join(local_files)]
    if script:
        args += ["--video-script", script]
    if materials:
        args += ["--video-concat-mode", "sequential"]
    return args


def parse_cli_output(stdout: str) -> RenderResult:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise RenderError("CLI printed no result")
    try:
        payload = json.loads(lines[-1])
        result = payload["result"]
        videos = result.get("videos") or []
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        raise RenderError(f"CLI result is not the expected JSON: {lines[-1][:200]}") from None
    if not videos:
        raise RenderError("CLI finished without producing a video")
    return RenderResult(
        task_id=str(payload.get("task_id", "")),
        video_path=str(videos[0]),
        script=str(result.get("script", "")),
    )


def _run_cli(cli_args: list[str]) -> str:
    command = [sys.executable, "cli.py", *cli_args]
    try:
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=RENDER_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RenderError(
            f"render timed out after {RENDER_TIMEOUT_SECONDS // 60} minutes"
        ) from None
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.splitlines()[-ERROR_TAIL_LINES:])
        raise RenderError(f"CLI exited with code {completed.returncode}:\n{tail}")
    return completed.stdout


def render_video(
    topic: str,
    settings: Settings,
    script: str = "",
    materials: list[str] | None = None,
) -> RenderResult:
    return parse_cli_output(_run_cli(build_cli_args(topic, settings, script, materials)))


def render_narration(topic: str, settings: Settings, script: str) -> str:
    """Voice the script without making a video; return the subtitle text.

    The subtitles carry the real timing of every word, which is what the
    storyboard needs to line images up with the narration.
    """
    stdout = _run_cli([*build_cli_args(topic, settings, script), "--stop-at", "subtitle"])
    lines = [line for line in stdout.splitlines() if line.strip()]
    try:
        task_id = str(json.loads(lines[-1])["task_id"])
        return (TASKS_DIR / task_id / "subtitle.srt").read_text(encoding="utf-8")
    except (IndexError, KeyError, TypeError, json.JSONDecodeError, OSError):
        raise RenderError("narration pass produced no subtitles") from None
