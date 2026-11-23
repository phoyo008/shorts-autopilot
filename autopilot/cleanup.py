"""Free disk space once a video is safely on YouTube."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from autopilot.settings import REPO_ROOT

logger = logging.getLogger("autopilot")

# Only folders the pipeline created itself are ever deleted: one level below
# storage/tasks (generated videos) or two below storage/clips (video/moment).
TASKS_DIR = REPO_ROOT / "storage" / "tasks"
CLIPS_DIR = REPO_ROOT / "storage" / "clips"


def work_dir_of(video_path: str, tasks_dir: Path = TASKS_DIR, clips_dir: Path = CLIPS_DIR) -> Path | None:
    """The folder holding a video and its working files, if it is ours to delete."""
    folder = Path(video_path).resolve().parent
    if folder.parent == tasks_dir.resolve():
        return folder
    if folder.parent.parent == clips_dir.resolve():
        return folder
    return None


def remove_work_dir(
    video_path: str, tasks_dir: Path = TASKS_DIR, clips_dir: Path = CLIPS_DIR
) -> bool:
    """Delete an uploaded video's folder. Returns True if something was removed."""
    folder = work_dir_of(video_path, tasks_dir, clips_dir)
    if folder is None:
        logger.warning("not deleting %s: it is outside the pipeline's storage", video_path)
        return False
    if not folder.is_dir():
        return False
    try:
        shutil.rmtree(folder)
        if folder.parent.parent == clips_dir.resolve() and not any(folder.parent.iterdir()):
            folder.parent.rmdir()
    except OSError as exc:
        logger.error("could not delete %s: %s", folder, exc)
        return False
    logger.info("deleted local files: %s", folder)
    return True
