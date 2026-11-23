"""Check that everything the pipeline needs is in place."""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

from autopilot import chatgpt_login
from autopilot.settings import REPO_ROOT, Settings
from autopilot.youtube import CLIENT_SECRET_PATH, TOKEN_PATH

CONFIG_PATH = REPO_ROOT / "config.toml"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    hint: str
    required_for: str


def _load_app_config(config_path: Path) -> dict:
    try:
        with open(config_path, "rb") as handle:
            return tomllib.load(handle).get("app", {})
    except (FileNotFoundError, tomllib.TOMLDecodeError):
        return {}


def run_checks(settings: Settings, config_path: Path = CONFIG_PATH) -> list[Check]:
    app_config = _load_app_config(config_path)
    checks = [
        Check(
            "config.toml",
            bool(app_config),
            "copy config.example.toml to config.toml",
            "render",
        ),
        Check("ffmpeg", shutil.which("ffmpeg") is not None, "brew install ffmpeg", "render"),
    ]
    if app_config.get("llm_provider") == "claude_code":
        checks.append(
            Check(
                "claude CLI (script writer)",
                shutil.which("claude") is not None,
                "install Claude Code and log in",
                "render",
            )
        )
    if settings.video_source in ("pexels", "pixabay"):
        key_name = f"{settings.video_source}_api_keys"
        checks.append(
            Check(
                f"{settings.video_source} API key",
                bool(app_config.get(key_name)),
                f'set {key_name} = ["your-key"] in config.toml',
                "render",
            )
        )
    if settings.video_source == "codex_image":
        checks += [
            Check(
                "ChatGPT image model",
                bool(app_config.get("codex_image_model_name")),
                'set codex_image_model_name = "<model>" in config.toml',
                "render",
            ),
            Check(
                "ChatGPT login (images)",
                chatgpt_login.is_logged_in(),
                "run: python -m autopilot chatgpt-login",
                "render",
            ),
        ]
    if settings.upload_enabled:
        checks += [
            Check(
                "YouTube OAuth client",
                CLIENT_SECRET_PATH.is_file(),
                f"save your Desktop OAuth client JSON as {CLIENT_SECRET_PATH}",
                "upload",
            ),
            Check(
                "YouTube login",
                TOKEN_PATH.is_file(),
                "run: python -m autopilot auth",
                "upload",
            ),
        ]
    return checks


def format_checks(checks: list[Check]) -> str:
    lines = []
    for check in checks:
        mark = "ok  " if check.ok else "MISSING"
        suffix = "" if check.ok else f"  ->  {check.hint}"
        lines.append(f"[{mark}] {check.name} ({check.required_for}){suffix}")
    return "\n".join(lines)


def missing(checks: list[Check], required_for: str) -> list[Check]:
    return [c for c in checks if not c.ok and c.required_for == required_for]
