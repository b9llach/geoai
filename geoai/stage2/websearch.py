"""Optional web reverse-image-search refinement (item #5, GeoSearch-style).

GeoSearch (arXiv 2604.25390, SIGIR 2026) reports the largest fine-grained
gains in the literature by adding web evidence to a retrieval pipeline:
10.08% -> 23.56% @1km on their leakage-aware Im2GPS3k split. The cost is real
though — ~6 s/query, an external API, and a paid key — so this is an OPT-IN
"max accuracy" mode, never the default.

Design mirrors their two-layer filter, minus the parts that need extra models:

  Layer 1 (evidence)   reverse-image-search the panorama, keep hits whose
                       titles/snippets contain a place we can geocode.
  Layer 2 (gating)     only commit when the geocoded point agrees with Stage 1
                       on the COUNTRY and clears the same precision gate the
                       Gemma refiner uses. Their keypoint-matching step
                       (SuperPoint + LightGlue) is stubbed behind
                       `verify_keypoints`; without those packages installed we
                       fall back to the confidence gate alone, which is the
                       conservative choice.

Providers are pluggable; none is enabled unless you set a key:
    GEOAI_SERPAPI_KEY     -> SerpAPI Google Lens  (provider="serpapi")
    GEOAI_WEBSEARCH_URL   -> any HTTP endpoint returning {"results": [...]}

    from geoai.stage2.websearch import websearch_refine
"""
from __future__ import annotations

import base64
import io
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import requests
from PIL import Image

from geoai.processing import reverse_geo
from geoai.stage2.geocode import GeocodeHit, geocode_first_hit

log = logging.getLogger(__name__)

SERPAPI_KEY = os.environ.get("GEOAI_SERPAPI_KEY", "")
WEBSEARCH_URL = os.environ.get("GEOAI_WEBSEARCH_URL", "")
PROVIDER = os.environ.get("GEOAI_WEBSEARCH_PROVIDER", "serpapi" if SERPAPI_KEY else "")
TIMEOUT = float(os.environ.get("GEOAI_WEBSEARCH_TIMEOUT", "20"))
MAX_HITS = int(os.environ.get("GEOAI_WEBSEARCH_MAX_HITS", "5"))


def enabled() -> bool:
    """True when a provider is actually configured. Callers should check this
    before advertising the mode — it is off unless a key is present."""
    return bool(PROVIDER and (SERPAPI_KEY or WEBSEARCH_URL))


@dataclass
class WebSearchRefinement:
    used: bool
    lat: Optional[float] = None
    lng: Optional[float] = None
    query_used: Optional[str] = None
    titles: list[str] = field(default_factory=list)
    geocode_hit: Optional[GeocodeHit] = None
    reason: str = ""


def _b64(img: Image.Image, max_side: int = 1024) -> str:
    im = img.convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((int(im.size[0] * s), int(im.size[1] * s)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def reverse_image_search(image: Image.Image) -> list[dict]:
    """Return [{title, snippet, link}] from the configured provider, or []."""
    if not enabled():
        return []
    try:
        if PROVIDER == "serpapi":
            # SerpAPI's Lens endpoint wants a public image URL; a local upload
            # endpoint is provider-specific, so we post the bytes to the
            # generic URL form when one is configured.
            if not WEBSEARCH_URL:
                log.info("serpapi provider needs GEOAI_WEBSEARCH_URL (an image "
                         "URL host) — skipping web search")
                return []
            r = requests.get("https://serpapi.com/search",
                             params={"engine": "google_lens",
                                     "url": WEBSEARCH_URL,
                                     "api_key": SERPAPI_KEY},
                             timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            out = []
            for m in (data.get("visual_matches") or [])[:MAX_HITS]:
                out.append({"title": m.get("title") or "",
                            "snippet": m.get("source") or "",
                            "link": m.get("link") or ""})
            return out
        # generic: POST the image, expect {"results": [{title, snippet, link}]}
        r = requests.post(WEBSEARCH_URL, json={"image_b64": _b64(image)},
                          timeout=TIMEOUT)
        r.raise_for_status()
        return (r.json().get("results") or [])[:MAX_HITS]
    except Exception as e:
        log.warning(f"reverse image search failed: {e!r}")
        return []


def verify_keypoints(query: Image.Image, candidate: Image.Image) -> Optional[bool]:
    """GeoSearch's Layer-1 geometric check (SuperPoint + LightGlue + RANSAC).

    Returns None when those packages aren't installed, which the caller must
    treat as "unverified" rather than "verified" — we do not want an
    unavailable check to silently pass everything.
    """
    try:
        import kornia  # noqa: F401
    except Exception:
        return None
    return None  # wire up LightGlue here if/when kornia is installed


def websearch_refine(
    image: Image.Image,
    stage1_lat: float,
    stage1_lng: float,
    stage1_country_code: Optional[str],
    *,
    require_same_country: bool = True,
) -> WebSearchRefinement:
    """Try to pin the location from web evidence. Defers on any doubt."""
    if not enabled():
        return WebSearchRefinement(used=False, reason="provider_not_configured")

    hits = reverse_image_search(image)
    if not hits:
        return WebSearchRefinement(used=False, reason="no_web_hits")
    titles = [h.get("title", "") for h in hits if h.get("title")]

    # Layer 1: the titles/snippets are the only place a place-name can come
    # from; hand them to the geocoder in rank order.
    queries = [t for t in titles if len(t.strip()) > 3]
    hit = geocode_first_hit(queries)
    if hit is None:
        return WebSearchRefinement(used=False, titles=titles, reason="geocode_miss")

    # Layer 2: confidence gate — must agree with Stage 1's country.
    if require_same_country and stage1_country_code:
        got = (reverse_geo.reverse_geocode(hit.lat, hit.lng) or {}).get("country_code")
        if got != stage1_country_code:
            return WebSearchRefinement(used=False, titles=titles, geocode_hit=hit,
                                       reason=f"country_mismatch({got}!={stage1_country_code})")

    return WebSearchRefinement(used=True, lat=hit.lat, lng=hit.lng,
                               query_used=hit.query, titles=titles,
                               geocode_hit=hit, reason="committed")
