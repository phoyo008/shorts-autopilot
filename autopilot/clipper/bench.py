"""Run the clipper over a fixed set of public-domain NASA videos.

Nothing is uploaded and the real history is not touched: clips land in
storage/clip_bench/ with a contact sheet each, and a summary shows how many
moments every quality gate let through and how long each video took.
"""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from autopilot.clipper import run as clipper_run
from autopilot.clipper.run import ClipperError, ClipRequest, Generate
from autopilot.clipper.youtube_source import DownloadFailed, SourceError
from autopilot.history import History
from autopilot.settings import REPO_ROOT

logger = logging.getLogger("autopilot")

BENCH_DIR = REPO_ROOT / "storage" / "clip_bench"
SHEET_COLUMNS = 12
SHEET_FRAME_WIDTH = 180
# Different formats on purpose: studio talk show, narrated explainer,
# documentary with interviews, and an old 4:3 film.
SOURCES = (
    "nasa:GSFC_20191120_M13480_NSL11",  # Science Live: Black Hole 101
    "nasa:GSFC_20190522_M13212_NSL",  # Science Live: Storms Across the Solar System
    "nasa:NASAExplorers-S4E2",  # NASA Explorers: The Scientists
    "nasa:301_BlackHoles",  # ScienceCasts: Shedding Light on Black Holes
    "nasa:317_VisionChangesInSpace",  # ScienceCasts: Vision Changes in Space
    "nasa:Mars - The Search Begins Documentary",  # 1970s documentary
)
_GATES = {
    "not a self-contained": "text check",
    "pictures do not fit": "picture check",
}


@dataclass
class SourceResult:
    source: str
    seconds: float = 0.0
    clips: list[str] = field(default_factory=list)
    rejected: dict[str, int] = field(default_factory=dict)
    error: str = ""


class _RejectionCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "rejected:" not in message:
            return
        gate = next((name for marker, name in _GATES.items() if marker in message), "other")
        self.counts[gate] = self.counts.get(gate, 0) + 1


def contact_sheet(video: Path) -> Path:
    sheet = video.with_name("sheet.jpg")
    duration = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    step = max(float(duration or 0) / SHEET_COLUMNS, 0.5)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
         "-vf", f"fps=1/{step:.2f},scale={SHEET_FRAME_WIDTH}:-2,tile={SHEET_COLUMNS}x1",
         "-frames:v", "1", str(sheet)],
        capture_output=True, check=False,
    )
    return sheet


def run_bench(
    generate: Generate, curator_model: str, clips_per_source: int = 1,
    sources: tuple[str, ...] = SOURCES,
) -> list[SourceResult]:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    history_path = BENCH_DIR / "history.sqlite3"
    history_path.unlink(missing_ok=True)
    history = History(history_path)
    real_clips_dir, clipper_run.CLIPS_DIR = clipper_run.CLIPS_DIR, BENCH_DIR
    results: list[SourceResult] = []
    try:
        for source in sources:
            result = SourceResult(source)
            counter = _RejectionCounter()
            logger.addHandler(counter)
            started = time.monotonic()
            try:
                request = ClipRequest(count=clips_per_source, url=source, curator_model=curator_model)
                result.clips = clipper_run.make_clips(request, history, generate)
            except (ClipperError, SourceError) as exc:
                result.error = str(exc)
            except DownloadFailed as exc:
                result.error = f"STOPPED: {exc}"
            finally:
                logger.removeHandler(counter)
            result.seconds = time.monotonic() - started
            if result.error.startswith("STOPPED"):
                results.append(result)
                logger.error("benchmark stopped: downloading is not working (%s)", result.error)
                break
            result.rejected = counter.counts
            for clip in result.clips:
                contact_sheet(Path(clip))
            results.append(result)
    finally:
        clipper_run.CLIPS_DIR = real_clips_dir
    return results


def format_results(results: list[SourceResult]) -> str:
    lines = [f"{'source':<44} {'clips':>5} {'text rej':>8} {'pic rej':>7} {'seconds':>8}  note"]
    for result in results:
        lines.append(
            f"{result.source[:44]:<44} {len(result.clips):>5} "
            f"{result.rejected.get('text check', 0):>8} "
            f"{result.rejected.get('picture check', 0):>7} {result.seconds:>8.0f}  {result.error[:60]}"
        )
    total = sum(len(result.clips) for result in results)
    lines.append(f"{total} clip(s) from {len(results)} source(s); sheets and clips in {BENCH_DIR}")
    return "\n".join(lines)
