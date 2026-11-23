"""Find real, public-domain images (paintings, historical photos) for a scene.

Sources need no API key: Wikimedia Commons first for its breadth, then the
Art Institute of Chicago. Only works explicitly marked public domain are used.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger("autopilot")

USER_AGENT = "shorts-autopilot/1.0 (local video script)"
REQUEST_TIMEOUT_SECONDS = 30
SEARCH_LIMIT = 8
DOWNLOAD_WIDTH = 1600
MIN_IMAGE_SIDE = 700
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
AIC_API = "https://api.artic.edu/api/v1/artworks/search"
AIC_IMAGE_URL = "https://www.artic.edu/iiif/2/{image_id}/full/{width},/0/default.jpg"
PUBLIC_DOMAIN_LICENSES = ("public domain", "cc0", "pd")

FRAME_WIDTH = 1080
FRAME_HEIGHT = 1920
# The artwork fills at most this share of the frame height; the rest is a
# blurred, darkened copy of itself so nothing is cropped out of a painting.
ARTWORK_MAX_HEIGHT_SHARE = 0.8
BACKGROUND_BLUR_RADIUS = 40
BACKGROUND_BRIGHTNESS = 0.45


@dataclass(frozen=True)
class RealImage:
    path: str
    credit: str


# Among the most relevant results, the biggest original is usually the proper
# museum scan rather than a cropped, recoloured or framed copy.
TOP_RESULTS_TO_RANK = 4


@dataclass(frozen=True)
class _Candidate:
    image_url: str
    title: str
    source_url: str
    pixels: int = 0


def is_public_domain(license_name: str) -> bool:
    name = (license_name or "").strip().lower()
    return any(name == marker or name.startswith(f"{marker} ") for marker in PUBLIC_DOMAIN_LICENSES)


def _get_json(url: str, params: dict) -> dict:
    response = requests.get(
        url, params=params, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def parse_commons(data: dict) -> list[_Candidate]:
    pages = sorted(
        (data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0)
    )
    candidates = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        license_name = ((info.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value")
        large_enough = min(info.get("width") or 0, info.get("height") or 0) >= MIN_IMAGE_SIDE
        image_url = info.get("thumburl") or info.get("url")
        if image_url and large_enough and is_public_domain(license_name or ""):
            title = str(page.get("title", "")).removeprefix("File:").rsplit(".", 1)[0]
            pixels = (info.get("width") or 0) * (info.get("height") or 0)
            candidates.append(
                _Candidate(image_url, title, info.get("descriptionurl", ""), pixels)
            )
    top, rest = candidates[:TOP_RESULTS_TO_RANK], candidates[TOP_RESULTS_TO_RANK:]
    return sorted(top, key=lambda c: c.pixels, reverse=True) + rest


def parse_aic(data: dict) -> list[_Candidate]:
    candidates = []
    for item in data.get("data") or []:
        if item.get("is_public_domain") and item.get("image_id"):
            title = f"{item.get('title', '')} ({item.get('artist_title') or 'unknown artist'})"
            candidates.append(
                _Candidate(
                    AIC_IMAGE_URL.format(image_id=item["image_id"], width=DOWNLOAD_WIDTH),
                    title,
                    f"https://www.artic.edu/artworks/{item.get('id')}",
                )
            )
    return candidates


def _search(query: str) -> list[_Candidate]:
    commons = _get_json(
        COMMONS_API,
        {
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6,
            "gsrlimit": SEARCH_LIMIT, "prop": "imageinfo",
            "iiprop": "url|size|extmetadata", "iiurlwidth": DOWNLOAD_WIDTH,
        },
    )
    candidates = parse_commons(commons)
    if candidates:
        return candidates
    fields = "id,title,artist_title,is_public_domain,image_id"
    return parse_aic(_get_json(AIC_API, {"q": query, "limit": SEARCH_LIMIT, "fields": fields}))


def _download(url: str) -> Image.Image:
    response = requests.get(
        url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS, stream=True
    )
    response.raise_for_status()
    content = response.raw.read(MAX_DOWNLOAD_BYTES + 1, decode_content=True)
    if len(content) > MAX_DOWNLOAD_BYTES:
        raise ValueError("image is larger than the download limit")
    image = Image.open(io.BytesIO(content))
    image.load()
    return image.convert("RGB")


def frame_for_vertical_video(image: Image.Image) -> Image.Image:
    """Place the whole image on a 9:16 canvas over a blurred copy of itself."""
    cover_scale = max(FRAME_WIDTH / image.width, FRAME_HEIGHT / image.height)
    cover = image.resize(
        (round(image.width * cover_scale) + 1, round(image.height * cover_scale) + 1)
    )
    left, top = (cover.width - FRAME_WIDTH) // 2, (cover.height - FRAME_HEIGHT) // 2
    background = cover.crop((left, top, left + FRAME_WIDTH, top + FRAME_HEIGHT))
    background = background.filter(ImageFilter.GaussianBlur(BACKGROUND_BLUR_RADIUS))
    background = ImageEnhance.Brightness(background).enhance(BACKGROUND_BRIGHTNESS)

    fit_scale = min(
        FRAME_WIDTH / image.width, FRAME_HEIGHT * ARTWORK_MAX_HEIGHT_SHARE / image.height
    )
    artwork = image.resize((round(image.width * fit_scale), round(image.height * fit_scale)))
    background.paste(
        artwork, ((FRAME_WIDTH - artwork.width) // 2, (FRAME_HEIGHT - artwork.height) // 2)
    )
    return background


def find_real_image(query: str, save_dir: Path) -> RealImage | None:
    """Return a framed public-domain image for the query, or None."""
    try:
        candidates = _search(query)
    except (requests.RequestException, ValueError) as exc:
        logger.warning("real image search failed for %r: %s", query, exc)
        return None
    for candidate in candidates:
        try:
            framed = frame_for_vertical_video(_download(candidate.image_url))
        except (requests.RequestException, OSError, ValueError) as exc:
            logger.warning("could not use %s: %s", candidate.image_url, exc)
            continue
        save_dir.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(candidate.image_url.encode()).hexdigest()[:16]
        path = save_dir / f"real-{name}.jpg"
        framed.save(path, quality=92)
        logger.info("real image for %r: %s", query, candidate.title)
        return RealImage(str(path), f"{candidate.title} - {candidate.source_url}")
    return None
