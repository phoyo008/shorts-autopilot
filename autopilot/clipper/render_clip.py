"""Crop a downloaded section to 9:16 and burn in word-by-word captions."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from autopilot.clipper.framing import CropPlan, ShotFraming, VideoSize, crop_x
from autopilot.clipper.transcript import Word
from autopilot.settings import REPO_ROOT

FONTS_DIR = REPO_ROOT / "resource" / "fonts"
CAPTION_FONT = "Be Vietnam Pro"
CAPTION_FONT_SIZE = 84
CAPTION_OUTLINE = 5
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
RENDER_TIMEOUT_SECONDS = 10 * 60
FIT_BLUR_RADIUS = 24
FIT_BLUR_PASSES = 2
MIN_GLIDE_SECONDS = 0.01
# A cut detected at 28.4667s is written as 28.467; without this margin the
# first frame of the new shot would still get the previous shot's crop.
CUT_MARGIN_SECONDS = 0.008
ERROR_TAIL_LINES = 8
_ASS_UNSAFE = re.compile(r"[{}\\\r\n]")

_ASS_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUTPUT_WIDTH}
PlayResY: {OUTPUT_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Word,{CAPTION_FONT},{CAPTION_FONT_SIZE},&H00FFFFFF,&H00000000,&H00000000,-1,1,{CAPTION_OUTLINE},0,5,60,60,0

[Events]
Format: Layer, Start, End, Style, Text
"""


class ClipRenderError(RuntimeError):
    """ffmpeg failed to produce the clip."""


def _ass_time(seconds: float) -> str:
    centiseconds = max(round(seconds * 100), 0)
    hours, rest = divmod(centiseconds, 360000)
    minutes, rest = divmod(rest, 6000)
    return f"{hours}:{minutes:02d}:{rest // 100:02d}.{rest % 100:02d}"


def build_ass(words: list[Word], clip_start: float) -> str:
    """One caption per word, timed relative to the start of the clip."""
    lines = []
    for word in words:
        text = _ASS_UNSAFE.sub("", word.text).strip()
        if not text:
            continue
        start = _ass_time(word.start - clip_start)
        end = _ass_time(word.end - clip_start)
        lines.append(f"Dialogue: 0,{start},{end},Word,{text}")
    return _ASS_HEADER + "\n".join(lines) + "\n"


def _filter_path(path: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _captions(ass_path: Path) -> str:
    return f"subtitles='{_filter_path(ass_path)}':fontsdir='{_filter_path(FONTS_DIR)}'"


def _shot_x_expression(framing: ShotFraming, size: VideoSize) -> str:
    """Left edge of the crop during one shot, gliding between track points."""
    points = [(at, crop_x(center, size)) for at, center in framing.track]
    # Points closer than the expression's time precision would divide by zero.
    points = [
        point for index, point in enumerate(points)
        if index == 0 or point[0] - points[index - 1][0] >= MIN_GLIDE_SECONDS
    ]
    if not points:
        return str(crop_x(None, size))
    expression = str(points[-1][1])
    for (start, a), (end, b) in reversed(list(zip(points, points[1:], strict=False))):
        glide = f"lerp({a},{b},clip((t-{start:.3f})/{end - start:.3f},0,1))"
        expression = glide if end == points[-1][0] else f"if(lt(t,{end:.3f}),{glide},{expression})"
    return expression


def _crop_x_expression(plan: CropPlan) -> str:
    """ffmpeg expression giving the crop's left edge at time `t`, shot by shot."""
    shots = [(framing.shot.end, _shot_x_expression(framing, plan.size)) for framing in plan.shots]
    expression = shots[-1][1]
    for end, offset in reversed(shots[:-1]):
        expression = f"if(lt(t,{end - CUT_MARGIN_SECONDS:.3f}),{offset},{expression})"
    return expression


def _fit_windows(plan: CropPlan) -> str:
    """ffmpeg expression that is non-zero during shots shown whole."""
    return "+".join(
        f"gte(t,{framing.shot.start - CUT_MARGIN_SECONDS:.3f})"
        f"*lt(t,{framing.shot.end - CUT_MARGIN_SECONDS:.3f})"
        for framing in plan.shots
        if framing.fit
    )


def build_video_filter(ass_path: Path, plan: CropPlan | None = None) -> str:
    """Vertical crop plus captions. Without a plan the crop is dead centre."""
    output = f"{OUTPUT_WIDTH}:{OUTPUT_HEIGHT}"
    if plan is None or not plan.size.needs_crop:
        return (
            "crop='min(iw,ih*9/16)':ih,"
            f"scale={output}:force_original_aspect_ratio=decrease,"
            f"pad={output}:(ow-iw)/2:(oh-ih)/2,"
            f"{_captions(ass_path)}"
        )
    size = plan.size
    cropped = (
        f"crop={size.crop_width}:{size.height}:x='{_crop_x_expression(plan)}':y=0,"
        f"scale={output},setsar=1"
    )
    fit_windows = _fit_windows(plan)
    if not fit_windows:
        return f"{cropped},{_captions(ass_path)}"
    # Shots where no crop keeps the face: whole frame over a blurred copy.
    return (
        f"split=2[tocrop][tofit];[tocrop]{cropped}[cropped];"
        "[tofit]split=2[back][front];"
        f"[back]scale={output}:force_original_aspect_ratio=increase,crop={output},"
        f"boxblur={FIT_BLUR_RADIUS}:{FIT_BLUR_PASSES},setsar=1[blurred];"
        f"[front]scale={OUTPUT_WIDTH}:-2,setsar=1[whole];"
        "[blurred][whole]overlay=0:(H-h)/2[fitted];"
        f"[cropped][fitted]overlay=enable='{fit_windows}',"
        f"{_captions(ass_path)}"
    )


def render_clip(
    section: Path,
    words: list[Word],
    clip_start: float,
    output: Path,
    plan: CropPlan | None = None,
) -> Path:
    ass_path = output.with_suffix(".ass")
    ass_path.write_text(build_ass(words, clip_start), encoding="utf-8")
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(section),
        "-vf", build_video_filter(ass_path, plan),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(output),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=RENDER_TIMEOUT_SECONDS, check=False
        )
    except subprocess.TimeoutExpired:
        raise ClipRenderError("ffmpeg timed out") from None
    if completed.returncode != 0 or not output.is_file():
        tail = "\n".join(completed.stderr.splitlines()[-ERROR_TAIL_LINES:])
        raise ClipRenderError(f"ffmpeg failed:\n{tail}")
    return output
