"""Local AI curator: check that each image matches what the narration says.

A vision model running in Ollama looks at one frame per scene together with
the words spoken during it, scores the match, and suggests a better image
when the two do not fit.
"""

from __future__ import annotations

import base64
import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

from autopilot.scenes import SECONDS_PER_SCENE, parse_srt, scene_narrations
from autopilot.storyboard import sanitize_prompt

logger = logging.getLogger("autopilot")

OLLAMA_URL = "http://127.0.0.1:11434"
REQUEST_TIMEOUT_SECONDS = 180
FRAME_WIDTH = 540
UNCAPTIONED_NAME = "combined-1.mp4"
SCENE_SAMPLE_OFFSET_SECONDS = 1.0
MIN_SCORE = 1
MAX_SCORE = 5
# Scores at or below this mean the picture does not fit the narration.
FAIL_SCORE = 2
# Scenes with fewer spoken words than this are too thin to judge.
MIN_NARRATION_WORDS = 3


class CuratorError(RuntimeError):
    """The curator could not review the video."""


@dataclass(frozen=True)
class SceneCheck:
    index: int
    narration: str
    score: int
    reason: str
    better_prompt: str

    @property
    def failed(self) -> bool:
        return self.score <= FAIL_SCORE


# Keep the model in memory between scenes and feedback rounds, but not for
# long: it holds tens of GB of GPU memory. Every command also unloads it when
# it finishes (see `unload`); this is only the safety net for a crash.
KEEP_ALIVE = "5m"
UNLOAD_TIMEOUT_SECONDS = 15


def build_check_prompt(topic: str, narration: str, before: str = "", after: str = "") -> str:
    """The full instructions travel with every picture.

    Measured with `curator-bench` on 41 labelled scenes: this single message
    scored 93% on qwen2.5vl:32b. Moving the rules into a system prompt scored
    88%, and adding worked examples 85% (both let more mismatches through).
    """
    return f"""You are checking one picture from a narrated short video about: {topic}

While this picture is on screen the narrator says: "{narration}"
(Just before: "{before}". Just after: "{after}".)

Work in three steps and reply with JSON only:
{{"image_shows": "what is literally visible, one sentence",
 "words_are_about": "what the quoted words are about, one sentence",
 "score": 1-5,
 "reason": "one short sentence comparing the two",
 "better_image": "one sentence describing a picture that would fit these words"}}

Scoring. The picture is an illustration, not proof: it may be symbolic, and
violent or sensitive events are deliberately shown indirectly (an empty room,
an object, a landscape). Do not mark it down for failing to prove a fact.
5 = shows the specific thing these words are about.
4 = clearly fits these words.
3 = right subject for these words, but generic.
2 = shows a different event, place or object than these words are about, even
    if it belongs elsewhere in the same story.
1 = unrelated subject, contradicts the words, or is visually broken (garbled
    text, deformed figures).
Decide between 3 and 2 by comparing image_shows with words_are_about: if the
picture's main subject is not what these particular words describe, score 2."""


def parse_check(content: str, index: int, narration: str) -> SceneCheck:
    try:
        data = json.loads(content)
        score = int(data["score"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        raise CuratorError(f"scene {index}: model reply is not the expected JSON") from None
    return SceneCheck(
        index=index,
        narration=narration,
        score=min(max(score, MIN_SCORE), MAX_SCORE),
        reason=str(data.get("reason") or "").strip(),
        better_prompt=sanitize_prompt(str(data.get("better_image") or "")),
    )


def is_available(model: str) -> bool:
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        names = {item.get("name", "") for item in response.json().get("models", [])}
    except (requests.RequestException, ValueError):
        return False
    return model in names or f"{model}:latest" in names


def unload(model: str) -> bool:
    """Ask Ollama to free the model's memory now. True if it was told to."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=UNLOAD_TIMEOUT_SECONDS,
        )
        return response.ok
    except requests.RequestException:
        # Ollama is not running, so nothing is loaded.
        return False


def extract_frame(video_path: str, at_seconds: float, destination: Path) -> Path:
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{at_seconds:.2f}", "-i", video_path,
        "-frames:v", "1", "-vf", f"scale={FRAME_WIDTH}:-2",
        str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not destination.is_file():
        raise CuratorError(f"could not extract a frame at {at_seconds:.1f}s")
    return destination


def ask_vision_model(model: str, prompt: str, image_path: Path) -> str:
    image = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "keep_alive": KEEP_ALIVE,
        "messages": [{"role": "user", "content": prompt, "images": [image]}],
    }
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat", json=payload, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return str(response.json()["message"]["content"])
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise CuratorError(f"Ollama request failed: {exc}") from None


def review_video(
    video_path: str, topic: str, model: str, only: set[int] | None = None
) -> list[SceneCheck]:
    """Score scenes of a rendered video against their narration.

    `only` limits the review to those scene numbers, which is all a feedback
    round needs: scenes that already passed have not changed.
    """
    task_dir = Path(video_path).parent
    srt_path = task_dir / "subtitle.srt"
    # Judge the caption-free cut when there is one: burned-in caption words
    # get mistaken for garbled text in the image.
    uncaptioned = task_dir / UNCAPTIONED_NAME
    frames_from = str(uncaptioned) if uncaptioned.is_file() else video_path
    try:
        narrations = scene_narrations(parse_srt(srt_path.read_text(encoding="utf-8")))
    except OSError as exc:
        raise CuratorError(f"could not read {srt_path}: {exc}") from None

    checks: list[SceneCheck] = []
    with tempfile.TemporaryDirectory() as work_dir:
        for index, narration in enumerate(narrations):
            if len(narration.split()) < MIN_NARRATION_WORDS:
                continue
            if only is not None and index not in only:
                continue
            # Early in the scene: the last scene can be shorter than a full one.
            sample_at = index * SECONDS_PER_SCENE + SCENE_SAMPLE_OFFSET_SECONDS
            frame = extract_frame(frames_from, sample_at, Path(work_dir) / f"scene{index}.jpg")
            before = narrations[index - 1] if index else ""
            after = narrations[index + 1] if index + 1 < len(narrations) else ""
            prompt = build_check_prompt(topic, narration, before, after)
            reply = ask_vision_model(model, prompt, frame)
            check = parse_check(reply, index, narration)
            logger.info("curator scene %d: %d/5 %s", index, check.score, check.reason)
            checks.append(check)
    return checks
