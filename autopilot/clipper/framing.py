"""Decide where the 9:16 window sits on each shot of a wide source video.

A dead-centre crop slices off anyone who is not standing in the middle of the
picture. The curator's vision model finds the faces in every shot so the crop
can follow them, then looks at the cropped result. A shot that still cuts a
face is shown whole over a blurred background instead of being cropped.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from autopilot import curator
from autopilot.clipper import faces as face_detector

logger = logging.getLogger("autopilot")

ASPECT_WIDTH = 9
ASPECT_HEIGHT = 16
SCENE_CHANGE_THRESHOLD = 0.3
# Shots shorter than this are folded into the one before them.
MIN_SHOT_SECONDS = 1.0
# Soft transitions are not detected as cuts, so a long "shot" may hold several
# scenes. Longer shots are split into equal parts that are each framed.
MAX_SHOT_SECONDS = 10.0
# The vision model reports pixel positions on a frame this size whatever size
# it is sent, so every frame is fitted onto this canvas first.
MODEL_FRAME_WIDTH = 1280
MODEL_FRAME_HEIGHT = 720
CHECK_FRAME_WIDTH = 540
LOCATE_AT = 0.5
# Looked at as well once a face is found, so the crop can follow a speaker
# who leans or walks during the shot.
TRACK_AT = (0.1, 0.9)
VERIFY_AT = (0.3, 0.7)
# Face positions closer together than this share of the width are the same
# position: the crop holds still instead of drifting.
STILL_SHARE = 0.04
# With the fast face detector the crop gets one track point per this many
# seconds, each the average of the samples inside it (smooths out jitter).
TRACK_STEP_SECONDS = 1.0
# A shot counts as showing a person when a face is found in at least this
# share of its samples; fewer is a passer-by or a false detection.
MIN_FACE_SAMPLE_SHARE = 0.25
# A shot is shown whole when a title is sliced by the crop in at least this
# share of its samples.
MIN_CUT_TITLE_SAMPLE_SHARE = 0.25
# Faces further apart than this share of the crop width cannot both be kept.
GROUP_FIT_SHARE = 0.85
PROBE_TIMEOUT_SECONDS = 120
_SCENE_TIME = re.compile(r"pts_time:([0-9.]+)")

LOCATE_PROMPT = (
    "Locate the face of every person in the image. "
    'Output JSON: {"faces": [{"bbox_2d": [x1, y1, x2, y2]}]} in pixel coordinates. '
    'If there are no people output {"faces": []}.'
)

VERIFY_PROMPT = """This is one frame of a vertical video that was cropped from a wider picture. Check the framing.
Reply with JSON only:
{"shows": "what is visible, one short sentence",
 "person": true or false,
 "cut_off": true or false,
 "reason": "one short sentence"}
"person" is true if any part of a person is visible. "cut_off" is true if a person's face or head is sliced by the left or right edge of the picture, or only their shoulder, arm or hands are visible without their face. A face that is fully inside the picture is not cut off, even if shoulders or arms run past the edge.
Also add "text_cut_off": true or false. It is true only if large words that are part of the picture (a title, a heading, a label) are sliced by the left or right edge so they cannot be read. Scenery, objects and small background writing do not count."""

Ask = Callable[[str, Path], str]


class FramingError(RuntimeError):
    """The framing of a clip could not be worked out."""


class ContentRejected(RuntimeError):
    """The clip was looked at and is not worth publishing."""


@dataclass(frozen=True)
class VideoSize:
    width: int
    height: int
    duration: float

    @property
    def crop_width(self) -> int:
        """Width of the 9:16 window, kept even for the encoder."""
        width = self.height * ASPECT_WIDTH // ASPECT_HEIGHT
        return min(width - width % 2, self.width)

    @property
    def needs_crop(self) -> bool:
        return self.crop_width < self.width


@dataclass(frozen=True)
class Shot:
    start: float
    end: float

    def at(self, share: float) -> float:
        return self.start + (self.end - self.start) * share


@dataclass(frozen=True)
class ShotFraming:
    """Where the window sits during one shot.

    `track` holds (time, middle of the window as a share of the source width)
    points; the window glides between them and holds still outside them. An
    empty track means the middle of the picture. `fit` shows the whole frame
    instead of cropping.
    """

    shot: Shot
    track: tuple[tuple[float, float], ...] = ()
    fit: bool = False

    def center_at(self, at_seconds: float) -> float | None:
        if not self.track:
            return None
        if at_seconds <= self.track[0][0]:
            return self.track[0][1]
        for (start, a), (end, b) in zip(self.track, self.track[1:], strict=False):
            if at_seconds <= end:
                return a + (b - a) * (at_seconds - start) / (end - start)
        return self.track[-1][1]


@dataclass(frozen=True)
class CropPlan:
    size: VideoSize
    shots: tuple[ShotFraming, ...]


def crop_x(center: float | None, size: VideoSize) -> int:
    """Left edge of the window in source pixels, kept inside the picture."""
    room = size.width - size.crop_width
    if center is None:
        return room // 2
    return min(max(round(center * size.width - size.crop_width / 2), 0), room)


def build_shots(cuts: list[float], duration: float) -> list[Shot]:
    """Turn scene-change times into shots, folding very short ones together."""
    edges = [0.0]
    for cut in sorted(cuts):
        if cut - edges[-1] >= MIN_SHOT_SECONDS and duration - cut >= MIN_SHOT_SECONDS:
            edges.append(cut)
    edges.append(duration)
    shots: list[Shot] = []
    for start, end in zip(edges, edges[1:], strict=False):
        parts = max(math.ceil((end - start) / MAX_SHOT_SECONDS), 1)
        step = (end - start) / parts
        shots.extend(
            Shot(start + step * part, end if part == parts - 1 else start + step * (part + 1))
            for part in range(parts)
        )
    return shots


def person_share(framings: list[ShotFraming]) -> float:
    """Share of the clip's running time during which a face was found."""
    total = sum(framing.shot.end - framing.shot.start for framing in framings)
    if total <= 0:
        return 0.0
    seen = sum(framing.shot.end - framing.shot.start for framing in framings if framing.track)
    return seen / total


def parse_scene_times(ffmpeg_output: str) -> list[float]:
    return [float(value) for value in _SCENE_TIME.findall(ffmpeg_output)]


def _model_x_to_share(x: float, size: VideoSize) -> float:
    """Undo the fit onto the model canvas: canvas pixel -> share of source width."""
    scale = min(MODEL_FRAME_WIDTH / size.width, MODEL_FRAME_HEIGHT / size.height)
    shown_width = size.width * scale
    offset = (MODEL_FRAME_WIDTH - shown_width) / 2
    return min(max((x - offset) / shown_width, 0.0), 1.0)


def parse_faces(reply: str, size: VideoSize) -> list[tuple[float, float]]:
    """Left and right edge of each face as shares of the source width."""
    try:
        boxes = [face["bbox_2d"] for face in json.loads(reply)["faces"]]
        spans = [(float(box[0]), float(box[2])) for box in boxes]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        raise FramingError("vision model reply is not the expected face list") from None
    faces = [(_model_x_to_share(left, size), _model_x_to_share(right, size)) for left, right in spans]
    return [(left, right) for left, right in faces if right > left]


def choose_center(faces: list[tuple[float, float]], size: VideoSize) -> float | None:
    """Middle of everyone when they fit in the window, else of the biggest face."""
    if not faces:
        return None
    left = min(face[0] for face in faces)
    right = max(face[1] for face in faces)
    if right - left <= GROUP_FIT_SHARE * size.crop_width / size.width:
        return (left + right) / 2
    biggest = max(faces, key=lambda face: face[1] - face[0])
    return (biggest[0] + biggest[1]) / 2


def steady_track(points: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Collapse a track that barely moves into one fixed position."""
    if not points:
        return ()
    centers = [center for _, center in points]
    if max(centers) - min(centers) <= STILL_SHARE:
        return ((points[0][0], sum(centers) / len(centers)),)
    return tuple(sorted(points))


def track_from_samples(
    shot: Shot, samples: list[face_detector.Sample], size: VideoSize
) -> tuple[tuple[float, float], ...]:
    """Turn the detector's samples inside one shot into a smoothed crop track."""
    inside = [sample for sample in samples if shot.start <= sample.at < shot.end]
    centers = [
        (sample.at, center)
        for sample in inside
        if (center := choose_center(list(sample.faces), size)) is not None
    ]
    if not inside or len(centers) < MIN_FACE_SAMPLE_SHARE * len(inside):
        return ()
    steps: dict[int, list[tuple[float, float]]] = {}
    for at, center in centers:
        steps.setdefault(int((at - shot.start) // TRACK_STEP_SECONDS), []).append((at, center))
    points = [
        (sum(at for at, _ in group) / len(group), sum(c for _, c in group) / len(group))
        for _, group in sorted(steps.items())
    ]
    return steady_track(points)


def crop_cuts_a_title(
    framing: ShotFraming, samples: list[face_detector.Sample], size: VideoSize
) -> bool:
    """True when the crop slices large on-screen text during this shot."""
    shot = framing.shot
    inside = [sample for sample in samples if shot.start <= sample.at < shot.end]
    if not inside:
        return False
    cut = 0
    for sample in inside:
        left = crop_x(framing.center_at(sample.at), size) / size.width
        right = left + size.crop_width / size.width
        if any(title[0] < left or title[1] > right for title in sample.titles):
            cut += 1
    return cut >= MIN_CUT_TITLE_SAMPLE_SHARE * len(inside)


def parse_cut_off(reply: str) -> bool:
    return parse_framing_check(reply)[0]


def parse_framing_check(reply: str) -> tuple[bool, bool]:
    """(a face is cut off, on-screen text is cut off)."""
    try:
        data = json.loads(reply)
        cut_off = data["cut_off"]
        text_cut_off = data.get("text_cut_off", False)
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cut_off = text_cut_off = None
    # Only a real true/false counts: the string "false" must not read as true.
    if not isinstance(cut_off, bool):
        raise FramingError("vision model reply is not the expected framing check")
    return cut_off, text_cut_off is True


def _run(command: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS, check=False
        )
    except subprocess.TimeoutExpired:
        raise FramingError(f"{command[0]} timed out") from None
    except OSError as exc:
        raise FramingError(f"could not run {command[0]}: {exc}") from None


def probe_video(section: Path) -> VideoSize:
    completed = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json", str(section),
    ])
    try:
        data = json.loads(completed.stdout)
        stream = data["streams"][0]
        return VideoSize(int(stream["width"]), int(stream["height"]), float(data["format"]["duration"]))
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
        raise FramingError(f"could not read the size of {section.name}") from None


def detect_shots(section: Path, duration: float) -> list[Shot]:
    completed = _run([
        "ffmpeg", "-hide_banner", "-i", str(section),
        "-vf", f"select='gt(scene,{SCENE_CHANGE_THRESHOLD})',showinfo",
        "-an", "-f", "null", "-",
    ])
    if completed.returncode != 0:
        raise FramingError("ffmpeg could not scan the clip for shot changes")
    return build_shots(parse_scene_times(completed.stderr), duration)


def grab_frame(section: Path, at_seconds: float, video_filter: str, destination: Path) -> Path:
    completed = _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{at_seconds:.2f}", "-i", str(section),
        "-frames:v", "1", "-vf", video_filter, str(destination),
    ])
    if completed.returncode != 0 or not destination.is_file():
        raise FramingError(f"could not extract a frame at {at_seconds:.1f}s")
    return destination


def _locate(section: Path, at_seconds: float, size: VideoSize, ask: Ask, work_dir: Path) -> float | None:
    canvas = f"{MODEL_FRAME_WIDTH}:{MODEL_FRAME_HEIGHT}"
    video_filter = f"scale={canvas}:force_original_aspect_ratio=decrease,pad={canvas}:(ow-iw)/2:(oh-ih)/2"
    frame = grab_frame(section, at_seconds, video_filter, work_dir / f"locate{at_seconds:.2f}.jpg")
    return choose_center(parse_faces(ask(LOCATE_PROMPT, frame), size), size)


def _check_crop(
    section: Path, framing: ShotFraming, share: float, size: VideoSize, ask: Ask, work_dir: Path
) -> tuple[bool, bool]:
    """Look at the cropped frame: (a face is cut off, on-screen text is cut off)."""
    at_seconds = framing.shot.at(share)
    left = crop_x(framing.center_at(at_seconds), size)
    video_filter = f"crop={size.crop_width}:{size.height}:{left}:0,scale={CHECK_FRAME_WIDTH}:-2"
    frame = grab_frame(section, at_seconds, video_filter, work_dir / f"check{at_seconds:.2f}.jpg")
    return parse_framing_check(ask(VERIFY_PROMPT, frame))


class _TextCutOff(Exception):
    """A title or heading in the picture is sliced by the crop."""


def _track_shot(
    section: Path, shot: Shot, size: VideoSize, ask: Ask, work_dir: Path
) -> ShotFraming:
    """Find the faces in a shot, at several moments if there are any."""
    middle = _locate(section, shot.at(LOCATE_AT), size, ask, work_dir)
    if middle is None:
        return ShotFraming(shot)
    points = [(shot.at(LOCATE_AT), middle)]
    for share in TRACK_AT:
        center = _locate(section, shot.at(share), size, ask, work_dir)
        if center is not None:
            points.append((shot.at(share), center))
    return ShotFraming(shot, steady_track(sorted(points)))


def _first_cut_face(
    section: Path, framing: ShotFraming, size: VideoSize, ask: Ask, work_dir: Path
) -> float | None:
    """Time of the first checked moment where the crop cuts a face, if any."""
    for share in VERIFY_AT:
        face_cut, text_cut = _check_crop(section, framing, share, size, ask, work_dir)
        if text_cut:
            raise _TextCutOff
        if face_cut:
            return framing.shot.at(share)
    return None


def _review_shot(
    section: Path, framing: ShotFraming, size: VideoSize, ask: Ask, work_dir: Path
) -> ShotFraming:
    """Look at the cropped shot and fix it if a face or a title is cut off."""
    try:
        return _fix_cut_face(section, framing, size, ask, work_dir)
    except _TextCutOff:
        # No crop keeps a title readable: show the whole picture.
        logger.info("framing %.1fs: on-screen text cut off, showing the whole frame", framing.shot.start)
        return replace(framing, fit=True)


def _fix_cut_face(
    section: Path, framing: ShotFraming, size: VideoSize, ask: Ask, work_dir: Path
) -> ShotFraming:
    failed_at = _first_cut_face(section, framing, size, ask, work_dir)
    if failed_at is None:
        return framing
    # Look for the face at the moment the check failed and follow it there.
    center = _locate(section, failed_at, size, ask, work_dir)
    if center is None:
        if not framing.track:
            # Two looks found no face; the check mistook scenery for a person.
            return framing
        logger.info("framing %.1fs: face cut off and not found again, showing the whole frame", failed_at)
        return replace(framing, fit=True)
    kept = [point for point in framing.track if point[0] != failed_at]
    fixed = replace(framing, track=tuple(sorted([*kept, (failed_at, center)])))
    if _first_cut_face(section, fixed, size, ask, work_dir) is None:
        logger.info("framing %.1fs: moved the crop to keep the face in", failed_at)
        return fixed
    logger.info("framing %.1fs: face still cut off, showing the whole frame", failed_at)
    return replace(fixed, fit=True)


def describe(framing: ShotFraming) -> str:
    if framing.fit:
        return "whole frame"
    if not framing.track:
        return "centre"
    if len(framing.track) == 1:
        return f"face at {framing.track[0][1]:.0%} of the width"
    return "following the face " + " -> ".join(f"{center:.0%}" for _, center in framing.track)


def _detector_samples(section: Path) -> list[face_detector.Sample] | None:
    """Faces across the clip from Apple's detector; None to use the vision model."""
    if not face_detector.is_available():
        logger.info("Apple face detector not available: locating faces with the vision model")
        return None
    try:
        samples = face_detector.sample_faces(section)
    except face_detector.FaceDetectorError as exc:
        logger.warning("face detector failed (%s): locating faces with the vision model", exc)
        return None
    logger.info("face detector: looked at %d frames", len(samples))
    return samples


def plan_crop(
    section: Path,
    model: str,
    after_tracking: Callable[[list[ShotFraming], Ask, Path], None] | None = None,
) -> CropPlan:
    """Find a face-following crop for every shot and check it with the curator.

    `after_tracking` runs once every shot has been searched for faces and may
    raise ContentRejected to stop before the clip is framed and rendered.
    """
    size = probe_video(section)
    whole = Shot(0.0, size.duration)
    if not size.needs_crop:
        return CropPlan(size, (ShotFraming(whole),))

    def ask(prompt: str, frame: Path) -> str:
        try:
            return curator.ask_vision_model(model, prompt, frame)
        except (curator.CuratorError, TypeError) as exc:
            # TypeError: Ollama answered with JSON that is not the usual object.
            raise FramingError(str(exc)) from None

    framings: list[ShotFraming] = []
    with tempfile.TemporaryDirectory() as work:
        work_dir = Path(work)
        shots = detect_shots(section, size.duration)
        samples = _detector_samples(section)
        if samples is None:
            tracked_shots = [_track_shot(section, shot, size, ask, work_dir) for shot in shots]
        else:
            tracked_shots = [
                ShotFraming(shot, track_from_samples(shot, samples, size)) for shot in shots
            ]
        logger.info(
            "a person is on screen for %.0f%% of the clip", person_share(tracked_shots) * 100
        )
        if after_tracking is not None:
            after_tracking(tracked_shots, ask, work_dir)
        for tracked in tracked_shots:
            shot = tracked.shot
            if samples is None:
                framing = _review_shot(section, tracked, size, ask, work_dir)
            elif not tracked.track and crop_cuts_a_title(tracked, samples, size):
                # Measured many times a second: no need to ask the vision model.
                framing = replace(tracked, fit=True)
            else:
                framing = tracked
            logger.info("framing %.1f-%.1fs: %s", shot.start, shot.end, describe(framing))
            framings.append(framing)
    return CropPlan(size, tuple(framings))
