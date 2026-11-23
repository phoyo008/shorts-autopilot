"""Clip from NASA's public video library (images.nasa.gov).

NASA footage is generally not copyrighted, comes with caption files, and is
downloaded straight from NASA, so it does not depend on YouTube.
Use a video as `nasa:<nasa_id>` or by its images.nasa.gov/details/ address.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote

import requests

from autopilot.clipper.transcript import Word, parse_srt_words
from autopilot.clipper.youtube_source import DownloadFailed, SourceError, VideoInfo

PREFIX = "nasa:"
DETAILS_URL = "https://images.nasa.gov/details/"
API_URL = "https://images-api.nasa.gov"
PUBLIC_DOMAIN_LICENSE = "Public domain (NASA)"
CHANNEL = "NASA"
REQUEST_TIMEOUT_SECONDS = 60
DOWNLOAD_TIMEOUT_SECONDS = 15 * 60
MAX_SOURCE_HEIGHT = 1080
# Smallest rendition that is still sharp enough for a 1080-wide vertical crop.
RENDITIONS = ("~large.mp4", "~orig.mp4", "~medium.mp4")
USER_AGENT = "shorts-clipper/1.0"


def is_nasa(url: str) -> bool:
    return url.startswith(PREFIX) or DETAILS_URL in url


def nasa_id_of(url: str) -> str:
    if url.startswith(PREFIX):
        return url[len(PREFIX):].strip()
    return unquote(url.split(DETAILS_URL, 1)[1]).strip("/ ")


def safe_id(nasa_id: str) -> str:
    """NASA ids contain spaces and punctuation; folder names and topics must not."""
    return "nasa-" + re.sub(r"[^A-Za-z0-9_]+", "-", nasa_id).strip("-")


def pick_assets(hrefs: list[str]) -> tuple[str, str]:
    """(video address, captions address) from an asset list."""
    captions = next((href for href in hrefs if href.lower().endswith(".srt")), "")
    video = next(
        (href for ending in RENDITIONS for href in hrefs if href.endswith(ending)), ""
    )
    if not video:
        raise SourceError("NASA item has no mp4 file")
    if not captions:
        raise SourceError("NASA item has no captions file")
    return _https(video), _https(captions)


def _https(href: str) -> str:
    scheme, _, rest = href.partition("://")
    return "https://" + quote(rest) if scheme in ("http", "https") else href


def _get(url: str, **params: str) -> requests.Response:
    try:
        response = requests.get(
            url, params=params or None, timeout=REQUEST_TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
        )
    except requests.RequestException as exc:
        # No answer at all: the network or NASA's site is down.
        raise DownloadFailed(f"could not reach NASA: {exc}") from None
    if response.status_code in (403, 429) or response.status_code >= 500:
        raise DownloadFailed(f"NASA is refusing requests right now (HTTP {response.status_code})")
    if response.status_code != 200:
        raise SourceError(f"NASA request failed (HTTP {response.status_code})")
    return response


def _assets(nasa_id: str) -> tuple[str, str]:
    try:
        items = _get(f"{API_URL}/asset/{quote(nasa_id)}").json()["collection"]["items"]
        hrefs = [str(item["href"]) for item in items]
    except (ValueError, KeyError, TypeError):
        raise SourceError("NASA asset list is not in the expected format") from None
    return pick_assets(hrefs)


def _duration(video_url: str) -> float:
    try:
        completed = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", video_url],
            capture_output=True, text=True, timeout=REQUEST_TIMEOUT_SECONDS, check=False,
        )
        return float(completed.stdout.strip())
    except (subprocess.TimeoutExpired, OSError, ValueError):
        raise SourceError("could not read the length of the NASA video") from None


def fetch_video_info(url: str) -> VideoInfo:
    nasa_id = nasa_id_of(url)
    try:
        items = _get(f"{API_URL}/search", nasa_id=nasa_id).json()["collection"]["items"]
        title = str(items[0]["data"][0]["title"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise SourceError(f"NASA has no video with id {nasa_id!r}") from None
    video_url, _ = _assets(nasa_id)
    return VideoInfo(
        id=safe_id(nasa_id),
        url=DETAILS_URL + quote(nasa_id),
        title=title,
        channel=CHANNEL,
        duration=_duration(video_url),
        license=PUBLIC_DOMAIN_LICENSE,
    )


def fetch_words(url: str) -> list[Word]:
    _, captions_url = _assets(nasa_id_of(url))
    response = _get(captions_url)
    response.encoding = response.encoding or "utf-8"
    return parse_srt_words(response.content.decode("utf-8", errors="replace"))


def download_section(url: str, start: float, end: float, destination: Path) -> Path:
    """Fetch only the [start, end] part of the video, cut exactly, as an mp4."""
    video_url, _ = _assets(nasa_id_of(url))
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.2f}", "-i", video_url, "-t", f"{end - start:.2f}",
        "-vf", f"scale=-2:'min({MAX_SOURCE_HEIGHT},ih)'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "160k", str(destination),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True,
            timeout=DOWNLOAD_TIMEOUT_SECONDS, check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise SourceError(f"could not download the NASA video: {exc}") from None
    if completed.returncode != 0 or not destination.is_file():
        raise SourceError(f"ffmpeg could not fetch the NASA video: {completed.stderr[-300:]}")
    return destination
