"""Load and validate autopilot.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = REPO_ROOT / "autopilot.toml"
STATE_DIR = REPO_ROOT / "storage" / "autopilot"

PRIVACY_STATUSES = ("private", "unlisted", "public")
VIDEO_SOURCES = ("pexels", "pixabay", "codex_image", "local")
# Sources that generate one picture per prompt, so a storyboard can drive them.
IMAGE_SOURCES = ("codex_image",)
MAX_VIDEOS_PER_RUN = 10
MIN_SCRIPT_WORDS = 40
# Shorts allow up to 3 minutes; ~400 words of narration stays under that.
MAX_SCRIPT_WORDS = 400


class SettingsError(ValueError):
    """autopilot.toml is missing or holds an invalid value."""


@dataclass(frozen=True)
class Settings:
    niche: str
    language: str = "en-US"
    videos_per_run: int = 1
    script_words: int = 110
    voice_name: str = "en-US-BrianNeural-Male"
    video_source: str = "pexels"
    local_materials: tuple[str, ...] = ()
    upload_enabled: bool = True
    privacy_status: str = "private"
    category_id: str = "27"
    made_for_kids: bool = False
    delete_after_upload: bool = False
    clip_query: str = ""
    clips_per_video: int = 3
    trusted_channels: tuple[str, ...] = ()
    use_real_images: bool = True
    curator_enabled: bool = False
    curator_model: str = "qwen2.5vl:7b"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SettingsError(message)


def parse_settings(data: dict) -> Settings:
    channel = data.get("channel", {})
    video = data.get("video", {})
    upload = data.get("upload", {})
    clipper = data.get("clipper", {})
    curator = data.get("curator", {})

    niche = str(channel.get("niche", "")).strip()
    _require(bool(niche), "[channel] niche must not be empty")

    defaults = Settings(niche=niche)
    settings = Settings(
        niche=niche,
        language=str(channel.get("language", defaults.language)),
        videos_per_run=video.get("videos_per_run", defaults.videos_per_run),
        script_words=video.get("script_words", defaults.script_words),
        voice_name=str(video.get("voice_name", defaults.voice_name)),
        video_source=str(video.get("video_source", defaults.video_source)),
        local_materials=tuple(video.get("local_materials", ())),
        upload_enabled=bool(upload.get("enabled", defaults.upload_enabled)),
        privacy_status=str(upload.get("privacy_status", defaults.privacy_status)),
        category_id=str(upload.get("category_id", defaults.category_id)),
        made_for_kids=bool(upload.get("made_for_kids", defaults.made_for_kids)),
        delete_after_upload=bool(
            upload.get("delete_after_upload", defaults.delete_after_upload)
        ),
        clip_query=str(clipper.get("search_query", "")).strip(),
        clips_per_video=clipper.get("clips_per_video", defaults.clips_per_video),
        trusted_channels=tuple(str(name) for name in clipper.get("trusted_channels", ())),
        use_real_images=bool(video.get("use_real_images", defaults.use_real_images)),
        curator_enabled=bool(curator.get("enabled", defaults.curator_enabled)),
        curator_model=str(curator.get("model", defaults.curator_model)),
    )

    _require(
        isinstance(settings.videos_per_run, int)
        and 1 <= settings.videos_per_run <= MAX_VIDEOS_PER_RUN,
        f"[video] videos_per_run must be between 1 and {MAX_VIDEOS_PER_RUN}",
    )
    _require(
        isinstance(settings.script_words, int)
        and MIN_SCRIPT_WORDS <= settings.script_words <= MAX_SCRIPT_WORDS,
        f"[video] script_words must be between {MIN_SCRIPT_WORDS} and {MAX_SCRIPT_WORDS}",
    )
    _require(
        isinstance(settings.clips_per_video, int)
        and 1 <= settings.clips_per_video <= MAX_VIDEOS_PER_RUN,
        f"[clipper] clips_per_video must be between 1 and {MAX_VIDEOS_PER_RUN}",
    )
    _require(
        settings.video_source in VIDEO_SOURCES,
        f"[video] video_source must be one of {', '.join(VIDEO_SOURCES)}",
    )
    _require(
        settings.video_source != "local" or bool(settings.local_materials),
        '[video] local_materials must list files when video_source = "local"',
    )
    _require(
        settings.privacy_status in PRIVACY_STATUSES,
        f"[upload] privacy_status must be one of {', '.join(PRIVACY_STATUSES)}",
    )
    return settings


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> Settings:
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        raise SettingsError(f"settings file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError(f"invalid TOML in {path}: {exc}") from None
    return parse_settings(data)
