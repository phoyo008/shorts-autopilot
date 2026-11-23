"""Find, inspect and partially download YouTube videos through yt-dlp."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

# YouTube search filter: duration over 20 minutes + Creative Commons licence.
CC_LONG_VIDEO_FILTER = "EgQYAjAB"
CC_LICENSE_MARKER = "creative commons"
PUBLIC_DOMAIN_MARKER = "public domain"
CC_LICENSE_URL = "https://creativecommons.org/licenses/by/3.0/"
METADATA_TIMEOUT_SECONDS = 120
DOWNLOAD_TIMEOUT_SECONDS = 15 * 60
CAPTION_LANGUAGE = "en"
MAX_SOURCE_HEIGHT = 1080


class SourceError(RuntimeError):
    """yt-dlp failed or returned something unusable."""


class DownloadFailed(RuntimeError):
    """Downloading is not working, so the whole run should stop.

    Deliberately not a SourceError: that one means "this video is unusable,
    try the next". When the site is blocking us or the network is down, every
    further attempt fails the same way and only makes a block last longer.
    """


# What yt-dlp prints when the site is refusing us rather than this one video.
BLOCKED_MARKERS = (
    "sign in to confirm",
    "http error 429",
    "too many requests",
    "http error 403",
    "unable to download webpage",
    "temporary failure in name resolution",
    "nodename nor servname",
)


def is_blocked_message(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in BLOCKED_MARKERS)


@dataclass(frozen=True)
class VideoInfo:
    id: str
    url: str
    title: str
    channel: str
    duration: float
    license: str


def is_creative_commons(info: VideoInfo) -> bool:
    return CC_LICENSE_MARKER in info.license.lower()


def is_public_domain(info: VideoInfo) -> bool:
    return PUBLIC_DOMAIN_MARKER in info.license.lower()


def parse_video_info(data: dict) -> VideoInfo:
    video_id = str(data.get("id") or "")
    if not video_id:
        raise SourceError("video metadata has no id")
    return VideoInfo(
        id=video_id,
        url=str(data.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}"),
        title=str(data.get("title") or ""),
        channel=str(data.get("channel") or data.get("uploader") or ""),
        duration=float(data.get("duration") or 0),
        license=str(data.get("license") or ""),
    )


def _run_yt_dlp(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    try:
        completed = subprocess.run(
            # Run the venv's own yt-dlp: YouTube breaks old releases often, and
            # this one is upgraded with `uv pip install -U yt-dlp`.
            [sys.executable, "-m", "yt_dlp", "--no-warnings", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise DownloadFailed(f"yt-dlp timed out after {timeout}s") from None
    if completed.returncode != 0:
        tail = completed.stderr.strip().splitlines()[-1:] or ["unknown error"]
        if is_blocked_message(completed.stderr):
            raise DownloadFailed(f"YouTube is refusing downloads right now: {tail[0]}")
        raise SourceError(f"yt-dlp failed: {tail[0]}")
    return completed


def _yt_dlp_json(args: list[str]) -> dict:
    completed = _run_yt_dlp(["-J", *args], METADATA_TIMEOUT_SECONDS)
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        raise SourceError("yt-dlp returned invalid JSON") from None


def search_cc_video_urls(query: str, limit: int) -> list[str]:
    """Search YouTube for long videos published under a Creative Commons licence."""
    search_url = (
        "https://www.youtube.com/results"
        f"?search_query={quote_plus(query)}&sp={CC_LONG_VIDEO_FILTER}"
    )
    data = _yt_dlp_json(["--flat-playlist", "--playlist-end", str(limit), search_url])
    return [
        f"https://www.youtube.com/watch?v={entry['id']}"
        for entry in data.get("entries") or []
        if entry.get("id")
    ]


def fetch_video_info(url: str) -> VideoInfo:
    return parse_video_info(_yt_dlp_json(["--no-playlist", url]))


def fetch_captions(url: str) -> dict:
    """Return the video's English captions in YouTube's json3 format."""
    with tempfile.TemporaryDirectory() as work_dir:
        _run_yt_dlp(
            [
                "--no-playlist", "--skip-download",
                "--write-subs", "--write-auto-subs",
                "--sub-langs", CAPTION_LANGUAGE, "--sub-format", "json3",
                "-o", str(Path(work_dir) / "captions"),
                url,
            ],
            METADATA_TIMEOUT_SECONDS,
        )
        files = sorted(Path(work_dir).glob("*.json3"))
        if not files:
            raise SourceError("video has no English captions")
        try:
            return json.loads(files[0].read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise SourceError("captions file is not valid JSON") from None


def download_section(url: str, start: float, end: float, destination: Path) -> Path:
    """Download only the [start, end] part of the video as an mp4."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run_yt_dlp(
        [
            "--no-playlist",
            "-f", f"bv*[height<={MAX_SOURCE_HEIGHT}]+ba/b[height<={MAX_SOURCE_HEIGHT}]",
            "--download-sections", f"*{start:.2f}-{end:.2f}",
            "--force-keyframes-at-cuts",
            "--merge-output-format", "mp4",
            "--force-overwrites",
            "-o", str(destination),
            url,
        ],
        DOWNLOAD_TIMEOUT_SECONDS,
    )
    if not destination.is_file():
        raise SourceError(f"yt-dlp did not produce {destination.name}")
    return destination
