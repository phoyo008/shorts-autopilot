"""Orchestrate topic -> render -> metadata -> upload.

Every external step is passed in as a callable so the flow can be tested
without an LLM, ffmpeg, or YouTube.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from autopilot.history import History, VideoRecord
from autopilot.metadata import build_youtube_metadata
from autopilot.render import RenderError, RenderResult
from autopilot.settings import Settings
from autopilot.youtube import YouTubeAuthError

logger = logging.getLogger("autopilot")

METADATA_FILENAME = "youtube_metadata.json"

PickTopics = Callable[[str, int, list[str]], list[str]]
Render = Callable[[str, Settings], RenderResult]
Describe = Callable[[str, str], dict]
Upload = Callable[[str, dict, Settings], str]


@dataclass(frozen=True)
class RunSummary:
    rendered: tuple[str, ...]
    failed: tuple[str, ...]


def make_videos(
    settings: Settings,
    history: History,
    count: int,
    *,
    pick_topics: PickTopics,
    render: Render,
    describe: Describe,
) -> RunSummary:
    """Render `count` new videos and record them as awaiting upload."""
    topics = pick_topics(settings.niche, count, history.recent_topics())
    rendered: list[str] = []
    failed: list[str] = []
    for topic in topics:
        logger.info("rendering: %s", topic)
        try:
            result = render(topic, settings)
        except RenderError as exc:
            logger.error("render failed for %r: %s", topic, exc)
            failed.append(topic)
            continue
        metadata = build_youtube_metadata(
            describe(topic, result.script), topic, result.credits
        )
        write_metadata_file(result.video_path, topic, result.script, metadata)
        history.add_rendered(topic, result.video_path, metadata, result.needs_review)
        if result.needs_review:
            logger.warning("held for review (not uploaded): %s", result.video_path)
        logger.info("rendered: %s", result.video_path)
        rendered.append(result.video_path)
    return RunSummary(rendered=tuple(rendered), failed=tuple(failed))


def write_metadata_file(video_path: str, topic: str, script: str, metadata: dict) -> None:
    """Keep the title/description next to the video for manual review or upload."""
    target = Path(video_path).parent / METADATA_FILENAME
    payload = {"topic": topic, "script": script, **metadata}
    try:
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("could not write %s: %s", target, exc)


def upload_pending(
    settings: Settings,
    history: History,
    *,
    upload: Upload,
    only_id: int | None = None,
    after_upload: Callable[[str], object] | None = None,
) -> list[str]:
    """Upload rendered-but-not-uploaded videos; return the new YouTube ids.

    With `only_id`, upload just that record and leave the rest pending.
    `after_upload` is called with the local path of each video once YouTube
    has it (used to delete the local files).

    An auth failure aborts the batch (every later upload would fail the same
    way); any other failure is logged and the video stays pending for next run.
    """
    uploaded: list[str] = []
    for record in history.pending_uploads():
        if only_id is not None and record.id != only_id:
            continue
        youtube_id = _upload_one(record, settings, upload)
        if youtube_id:
            history.mark_uploaded(record.id, youtube_id)
            uploaded.append(youtube_id)
            if after_upload is not None:
                after_upload(record.video_path)
    return uploaded


def _upload_one(record: VideoRecord, settings: Settings, upload: Upload) -> str | None:
    try:
        youtube_id = upload(record.video_path, record.metadata, settings)
    except YouTubeAuthError:
        raise
    except Exception as exc:  # noqa: BLE001 - network, quota, or a deleted file: retry next run
        logger.error("upload failed for %s: %s", record.video_path, exc)
        return None
    logger.info("uploaded %s -> https://youtube.com/shorts/%s", record.video_path, youtube_id)
    return youtube_id
