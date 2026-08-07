"""Stage 2 refinement driven by a local Gemma VLM served on vLLM.

Replaces the Surya-OCR + Qwen-VL + geocode chain with a single multimodal
call: Gemma reads the 360 panorama (rendered to overlapping perspective
tiles so signage isn't destroyed by equirect squashing), transcribes the
text it can see, and names the most specific GEOCODABLE place it can
actually justify. Nominatim then converts that name to coordinates.

Division of labour (this is the whole design):
  * Stage 1 owns the COUNTRY. Its country head is ~96% accurate; the VLM
    is materially worse at country, so `gemma_refine` is told the country
    and is only allowed to refine *within* it. A candidate that
    reverse-geocodes to a different country is discarded.
  * Gemma is a READER, not a geolocator. It produces a place NAME; the
    geocoder produces the coordinates. That keeps hallucinated latlngs out
    of the pipeline entirely.
  * The gate is VERIFICATION, not self-reported confidence: no geocodable
    entity, no commit. We fall back to Stage 1 silently.

Empirically (see scripts/ab_gemma_stage2.py) feeding the RAW equirect is
useless — vLLM downscales 4096x2048 into a few hundred tokens and every
sign becomes unreadable. Always send perspective tiles.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests
from PIL import Image

from geoai.processing import reverse_geo
from geoai.processing.perspective import equirect_to_perspective_tiles
from geoai.stage2.geocode import GeocodeHit, geocode_first_hit

log = logging.getLogger(__name__)

VLLM_URL = os.environ.get("GEOAI_VLLM_URL", "http://127.0.0.1:7113")
VLLM_MODEL = os.environ.get("GEOAI_VLLM_MODEL", "gemma4-31b")

# 8 overlapping tiles: every point of the panorama lands fully inside at
# least one view, so text straddling a cardinal seam is still readable.
DEFAULT_HEADINGS = (0, 45, 90, 135, 180, 225, 270, 315)
DEFAULT_TILE_SIZE = 896

# Below this self-reported confidence we don't even bother geocoding. This is
# a cheap pre-filter, NOT the safety gate — geocoding + country check is.
MIN_CONFIDENCE = 0.35

# A point-feature hit farther than this from Stage 1 is almost certainly a
# same-name match somewhere else, not a local refinement.
MAX_GEOCODE_DRIFT_KM = 75.0

# When ProtoNet matched a stored prototype this closely, Stage 1 has almost
# certainly already pinned the spot to a few km, so a COARSE (area-centroid)
# VLM answer like "Naha, Okinawa" would make the answer worse, not better.
# Measured: Stage 1 1.7 km -> "Naha" city centroid 18.2 km on an Okinawa pano.
STAGE1_PRECISE_SIM = 0.95

_PROMPT = """These {n} images are perspective views taken from a single 360-degree street view panorama, at headings {headings} degrees. They all show the SAME location.

An image-only geolocation model has already determined the country with high confidence: {country}. Trust that. Your job is to pin down WHERE INSIDE {country} this is.

Steps:
1. Transcribe every piece of readable text you can see: shop and business names, street signs, road markings, direction signs, license plates, utility pole tags, posters. Include the original script.
2. Using that text plus visual context, name the single most specific place you can ACTUALLY JUSTIFY from the evidence, as a string a geocoder could look up. Prefer, in order: a named business or station with its town, then a neighbourhood/ward + city, then a town/city + region. Always end with ", {country}".
3. If the evidence does not justify anything more specific than the country itself, answer "NONE". Do not guess from vibes, and do not name a big city just because it is likely.

Reply with ONLY a JSON object:
{{"text": ["..."], "place": "... or NONE", "alternates": ["..."], "reasoning": "one sentence citing the specific evidence", "confidence": 0.0-1.0}}"""


@dataclass
class GemmaRefinement:
    """Outcome of one refinement attempt."""
    used: bool                       # True => caller should use lat/lng
    lat: Optional[float] = None
    lng: Optional[float] = None
    place: Optional[str] = None
    text: list[str] = field(default_factory=list)
    confidence: float = 0.0
    reasoning: Optional[str] = None
    reason: str = ""                 # why we deferred (when used=False)
    geocode_hit: Optional[GeocodeHit] = None
    km_from_stage1: Optional[float] = None
    seconds: float = 0.0
    vlm_seconds: float = 0.0


def _haversine_km(lat1, lng1, lat2, lng2) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def _b64_jpeg(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _parse_json_reply(raw: str) -> Optional[dict]:
    """Gemma wraps JSON in ``` fences often enough that we strip them."""
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if not m:
            return None
        s = m.group(0)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _alpha2(alpha3: Optional[str]) -> Optional[str]:
    if not alpha3:
        return None
    try:
        import pycountry
        c = pycountry.countries.get(alpha_3=alpha3.upper())
        return c.alpha_2.lower() if c else None
    except Exception:
        return None


def ask_gemma(
    tiles: list[Image.Image],
    country_name: str,
    *,
    headings=DEFAULT_HEADINGS,
    model: str = VLLM_MODEL,
    url: str = VLLM_URL,
    timeout: float = 180.0,
    max_tokens: int = 600,
    temperature: float = 0.0,
) -> tuple[Optional[dict], float]:
    """One multimodal call. Returns (parsed_json_or_None, seconds)."""
    prompt = _PROMPT.format(
        n=len(tiles),
        headings=", ".join(str(h) for h in list(headings)[:len(tiles)]),
        country=country_name,
    )
    content: list[dict] = [{"type": "text", "text": prompt}]
    for t in tiles:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_b64_jpeg(t)}"},
        })
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    try:
        r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=timeout)
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        log.warning(f"gemma call failed: {e!r}")
        return None, time.time() - t0
    return _parse_json_reply(txt), time.time() - t0


def gemma_refine(
    equirect: Image.Image,
    stage1_lat: float,
    stage1_lng: float,
    stage1_country_code: Optional[str],   # alpha-3, from Stage 1 / reverse-geo
    stage1_country_name: Optional[str],
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    headings=DEFAULT_HEADINGS,
    min_confidence: float = MIN_CONFIDENCE,
    max_km_from_stage1: Optional[float] = MAX_GEOCODE_DRIFT_KM,
    require_same_country: bool = True,
    min_importance: float = 0.0,
    stage1_sim: Optional[float] = None,
) -> GemmaRefinement:
    """Try to improve on Stage 1's coordinate. Falls back silently.

    `stage1_sim` is ProtoNet's top cosine similarity for the Stage 1 answer.
    It is the arbiter for the precision question: when it is high, Stage 1
    already matched a stored pano and is precise, so we refuse to overwrite
    it with an AREA-CENTROID hit (a city/ward name). Point features (a shop,
    a station) are accepted either way. Without this gate the refiner
    actively hurts precise predictions.
    """
    t_all = time.time()
    if not stage1_country_name:
        return GemmaRefinement(used=False, reason="no_stage1_country",
                               seconds=time.time() - t_all)

    tiles = equirect_to_perspective_tiles(
        equirect, headings=headings, size=tile_size
    )
    parsed, vlm_s = ask_gemma(tiles, stage1_country_name, headings=headings)
    if parsed is None:
        return GemmaRefinement(used=False, reason="vlm_no_json",
                               seconds=time.time() - t_all, vlm_seconds=vlm_s)

    text = parsed.get("text") or []
    if isinstance(text, str):
        text = [text]
    place = (parsed.get("place") or "").strip()
    try:
        conf = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    reasoning = parsed.get("reasoning")
    base = dict(text=text, place=place or None, confidence=conf,
                reasoning=reasoning, vlm_seconds=vlm_s)

    if not place or place.upper() == "NONE":
        return GemmaRefinement(used=False, reason="vlm_said_none",
                               seconds=time.time() - t_all, **base)
    if conf < min_confidence:
        return GemmaRefinement(used=False,
                               reason=f"low_conf({conf:.2f}<{min_confidence})",
                               seconds=time.time() - t_all, **base)

    alts = parsed.get("alternates") or []
    if isinstance(alts, str):
        alts = [alts]
    queries = [place] + [a for a in alts if isinstance(a, str) and a.strip()]

    hit = geocode_first_hit(queries, country_code=_alpha2(stage1_country_code),
                            min_importance=min_importance)
    if hit is None:
        return GemmaRefinement(used=False, reason="geocode_miss",
                               seconds=time.time() - t_all, **base)

    # --- verification gate: the resolved point must sit in Stage 1's country
    if require_same_country and stage1_country_code:
        got = (reverse_geo.reverse_geocode(hit.lat, hit.lng) or {}).get("country_code")
        if got != stage1_country_code:
            return GemmaRefinement(used=False, geocode_hit=hit,
                                   reason=f"country_mismatch({got}!={stage1_country_code})",
                                   seconds=time.time() - t_all, **base)

    # --- precision gate: never trade a precise Stage 1 pin for a city centroid
    from geoai.stage2.refine import _is_area_centroid
    is_area = _is_area_centroid(hit.place_type or "")
    if is_area and stage1_sim is not None and stage1_sim >= STAGE1_PRECISE_SIM:
        return GemmaRefinement(used=False, geocode_hit=hit,
                               km_from_stage1=_haversine_km(stage1_lat, stage1_lng,
                                                            hit.lat, hit.lng),
                               reason=(f"area_centroid_vs_precise_stage1"
                                       f"(sim={stage1_sim:.3f}, {hit.place_type})"),
                               seconds=time.time() - t_all, **base)

    km = _haversine_km(stage1_lat, stage1_lng, hit.lat, hit.lng)
    # Drift cap applies to point features; an area centroid legitimately sits
    # far from Stage 1 when Stage 1 was badly wrong, which is the case we want.
    cap = max_km_from_stage1 if not is_area else None
    if cap is not None and km > cap:
        return GemmaRefinement(used=False, geocode_hit=hit, km_from_stage1=km,
                               reason=f"too_far({km:.0f}km>{cap})",
                               seconds=time.time() - t_all, **base)

    return GemmaRefinement(used=True, lat=hit.lat, lng=hit.lng,
                           geocode_hit=hit, km_from_stage1=km,
                           reason="committed",
                           seconds=time.time() - t_all, **base)
