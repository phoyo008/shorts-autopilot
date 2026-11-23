"""YouTube Data API v3: one-time OAuth login and resumable video upload."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from autopilot.settings import STATE_DIR, Settings

logger = logging.getLogger("autopilot")

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CLIENT_SECRET_PATH = STATE_DIR / "client_secret.json"
TOKEN_PATH = STATE_DIR / "youtube_token.json"
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
UPLOAD_RETRIES = 5
TOKEN_FILE_MODE = 0o600


class YouTubeAuthError(RuntimeError):
    """No usable YouTube credentials; run `python -m autopilot auth`."""


def _save_token(credentials, token_path: Path) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, TOKEN_FILE_MODE)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(credentials.to_json())


def authorize(
    client_secret_path: Path = CLIENT_SECRET_PATH, token_path: Path = TOKEN_PATH
) -> None:
    """Open the browser consent screen once and store the refresh token."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not client_secret_path.is_file():
        raise YouTubeAuthError(
            f"OAuth client file not found: {client_secret_path}. Create a Desktop "
            "OAuth client in Google Cloud Console and save its JSON there."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), SCOPES)
    credentials = flow.run_local_server(port=0)
    _save_token(credentials, token_path)


def load_credentials(token_path: Path = TOKEN_PATH):
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if not token_path.is_file():
        raise YouTubeAuthError("not logged in to YouTube; run `python -m autopilot auth`")
    credentials = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if credentials.valid:
        return credentials
    if not credentials.refresh_token:
        raise YouTubeAuthError("YouTube login expired; run `python -m autopilot auth`")
    try:
        credentials.refresh(Request())
    except RefreshError as exc:
        raise YouTubeAuthError(
            f"YouTube login was revoked or expired ({exc}); run `python -m autopilot auth`"
        ) from None
    _save_token(credentials, token_path)
    return credentials


def build_upload_body(metadata: dict, settings: Settings) -> dict:
    return {
        "snippet": {
            "title": metadata["title"],
            "description": metadata["description"],
            "tags": metadata.get("tags", []),
            "categoryId": settings.category_id,
        },
        "status": {
            "privacyStatus": settings.privacy_status,
            "selfDeclaredMadeForKids": settings.made_for_kids,
        },
    }


def upload_video(video_path: str, metadata: dict, settings: Settings) -> str:
    """Upload one file and return its YouTube video id."""
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"video file not found: {video_path}")
    service = build("youtube", "v3", credentials=load_credentials(), cache_discovery=False)
    media = MediaFileUpload(
        video_path, mimetype="video/mp4", chunksize=UPLOAD_CHUNK_BYTES, resumable=True
    )
    request = service.videos().insert(
        part="snippet,status", body=build_upload_body(metadata, settings), media_body=media
    )
    response = None
    while response is None:
        _, response = request.next_chunk(num_retries=UPLOAD_RETRIES)
    # YouTube can override the requested visibility (unaudited API projects
    # are forced to private), so report what it actually applied.
    applied = (response.get("status") or {}).get("privacyStatus", "unknown")
    logger.info("YouTube set visibility to %s (requested %s)", applied, settings.privacy_status)
    return response["id"]
