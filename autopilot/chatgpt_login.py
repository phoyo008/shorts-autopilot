"""One-time ChatGPT subscription login for the "codex_image" footage source.

Wraps the repo's device-code flow so it can run from a terminal instead of
the WebUI: print a code, wait while the user enters it at OpenAI, save the
credentials under storage/auth.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("autopilot")


class ChatGPTLoginError(RuntimeError):
    """The device-code login failed or expired."""


def is_logged_in() -> bool:
    from app.services import codex_oauth

    try:
        return bool(codex_oauth.account_status())
    except codex_oauth.CodexError:
        return False


def login() -> None:
    from app.services import codex_oauth

    try:
        flow = codex_oauth.request_device_code()
        logger.info(
            "open %s and enter this code: %s", codex_oauth.VERIFY_URL, flow["user_code"]
        )
        while not codex_oauth.poll_login(flow):
            time.sleep(flow["interval"])
    except codex_oauth.CodexError as exc:
        raise ChatGPTLoginError(f"ChatGPT login failed: {exc.key}") from None
