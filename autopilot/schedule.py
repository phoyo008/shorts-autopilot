"""Install or remove a macOS launchd job that runs the pipeline daily."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from autopilot.settings import REPO_ROOT, STATE_DIR

JOB_LABEL = "com.moneyprinter.autopilot"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{JOB_LABEL}.plist"
LOG_PATH = STATE_DIR / "autopilot.log"
SYSTEM_PATH_DIRS = ("/usr/bin", "/bin", "/usr/sbin", "/sbin")
# launchd starts jobs with a bare PATH, so the tools the pipeline shells out
# to must be added explicitly.
REQUIRED_TOOLS = ("ffmpeg", "claude")


def _tool_path_dirs() -> list[str]:
    found = (shutil.which(tool) for tool in REQUIRED_TOOLS)
    return [str(Path(path).parent) for path in found if path]


def build_plist(hour: int, minute: int) -> dict:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("hour must be 0-23 and minute 0-59")
    path_dirs = list(dict.fromkeys([*_tool_path_dirs(), *SYSTEM_PATH_DIRS]))
    return {
        "Label": JOB_LABEL,
        "ProgramArguments": [sys.executable, "-m", "autopilot", "run"],
        "WorkingDirectory": str(REPO_ROOT),
        "StartCalendarInterval": {"Hour": hour, "Minute": minute},
        "StandardOutPath": str(LOG_PATH),
        "StandardErrorPath": str(LOG_PATH),
        "EnvironmentVariables": {"PATH": ":".join(path_dirs)},
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=False)


def install(hour: int, minute: int) -> Path:
    plist = build_plist(hour, minute)
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    domain = f"gui/{os.getuid()}"
    _launchctl("bootout", domain, str(PLIST_PATH))  # replace any earlier install
    with open(PLIST_PATH, "wb") as handle:
        plistlib.dump(plist, handle)
    result = _launchctl("bootstrap", domain, str(PLIST_PATH))
    if result.returncode != 0:
        raise RuntimeError(f"launchctl bootstrap failed: {result.stderr.strip()}")
    return PLIST_PATH


def remove() -> bool:
    if not PLIST_PATH.exists():
        return False
    _launchctl("bootout", f"gui/{os.getuid()}", str(PLIST_PATH))
    PLIST_PATH.unlink()
    return True
