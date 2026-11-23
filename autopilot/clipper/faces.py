"""Find faces and titles with Apple's Vision framework (built into macOS).

Detection takes a few milliseconds per frame, so the whole clip is sampled
several times a second and the crop can follow a speaker closely. Large
on-screen text is found the same way, so a title is never sliced by the crop. When the
framework is not available (not a Mac, bindings not installed) the clipper
falls back to asking the curator's vision model where the faces are.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("autopilot")

SAMPLES_PER_SECOND = 2
SAMPLE_WIDTH = 640
MIN_CONFIDENCE = 0.5
# Narrower than this share of the picture is a face in a crowd or on a poster.
MIN_FACE_SHARE = 0.03
EXTRACT_TIMEOUT_SECONDS = 180

# Text at least this tall (share of the picture height) is meant to be read: a
# title, a heading or an on-screen sentence (measured: 0.053 per line on a NASA
# explainer card);
# anything smaller is a caption, a label or background writing.
MIN_TITLE_HEIGHT_SHARE = 0.04
MIN_TITLE_LETTERS = 3

Span = tuple[float, float]  # left and right edge as shares of the width


@dataclass(frozen=True)
class Sample:
    """What the detector saw in one frame of the clip."""

    at: float  # seconds into the clip
    faces: tuple[Span, ...] = ()
    titles: tuple[Span, ...] = ()


class FaceDetectorError(RuntimeError):
    """Faces could not be detected in the clip."""


def is_available() -> bool:
    try:
        import Vision  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def detect_in_image(image_path: Path) -> list[Span]:
    """Left and right edge of every face in one image, as shares of its width."""
    import Vision  # noqa: PLC0415 - optional, macOS only
    from Foundation import NSURL  # noqa: PLC0415

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(str(image_path)), None
    )
    request = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    succeeded, error = handler.performRequests_error_([request], None)
    if not succeeded:
        raise FaceDetectorError(f"Vision could not read {image_path.name}: {error}")
    return keep_real_faces(
        [
            (box.origin.x, box.origin.x + box.size.width, float(face.confidence()))
            for face in (request.results() or [])
            for box in [face.boundingBox()]
        ]
    )


def titles_in_image(image_path: Path) -> list[Span]:
    """Left and right edge of every large piece of on-screen text."""
    import Vision  # noqa: PLC0415 - optional, macOS only
    from Foundation import NSURL  # noqa: PLC0415

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(str(image_path)), None
    )
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
    succeeded, error = handler.performRequests_error_([request], None)
    if not succeeded:
        raise FaceDetectorError(f"Vision could not read {image_path.name}: {error}")
    found = []
    for text in request.results() or []:
        box = text.boundingBox()
        candidates = text.topCandidates_(1)
        string = str(candidates[0].string()) if candidates else ""
        found.append((box.origin.x, box.origin.x + box.size.width, box.size.height, string))
    return keep_titles(found)


def keep_titles(found: list[tuple[float, float, float, str]]) -> list[Span]:
    """Keep text big enough to be a title and real enough to be words."""
    return [
        (max(left, 0.0), min(right, 1.0))
        for left, right, height, string in found
        if height >= MIN_TITLE_HEIGHT_SHARE
        and sum(character.isalpha() for character in string) >= MIN_TITLE_LETTERS
    ]


def keep_real_faces(found: list[tuple[float, float, float]]) -> list[Span]:
    """Drop unsure detections and tiny background faces; clamp to the picture."""
    faces = []
    for left, right, confidence in found:
        left, right = max(left, 0.0), min(right, 1.0)
        if confidence >= MIN_CONFIDENCE and right - left >= MIN_FACE_SHARE:
            faces.append((left, right))
    return faces


def sample_faces(section: Path) -> list[Sample]:
    """Detect faces across the whole clip, a few frames every second."""
    with tempfile.TemporaryDirectory() as work:
        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(section),
            "-vf", f"fps={SAMPLES_PER_SECOND},scale={SAMPLE_WIDTH}:-2",
            "-q:v", "4", str(Path(work) / "%05d.jpg"),
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                timeout=EXTRACT_TIMEOUT_SECONDS, check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise FaceDetectorError(f"could not sample frames: {exc}") from None
        frames = sorted(Path(work).glob("*.jpg"))
        if completed.returncode != 0 or not frames:
            raise FaceDetectorError("ffmpeg produced no frames to look at")
        # ffmpeg's fps filter emits frame n for the moment n / rate.
        return [
            Sample(
                at=index / SAMPLES_PER_SECOND,
                faces=tuple(detect_in_image(frame)),
                titles=tuple(titles_in_image(frame)),
            )
            for index, frame in enumerate(frames)
        ]
