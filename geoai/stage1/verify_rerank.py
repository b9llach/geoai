"""Geometric verification reranker over the top-K L9 shortlist.

Our diagnosed failure is SELECTION, not recall: on held-out panos the best
candidate in the 50-item shortlist averages 5.6 km from truth, but it sits at
median rank 8 and the argmax-cosine rule picks it only 14% of the time. A
learned reranker over appearance features was tried and REGRESSED the test
split (25.3 -> 41.3 km) because it learned regime-specific statistics.

This takes the other route, the one standard in visual place recognition and
used by Netryx Astra V2 (MegaLoc -> MASt3R) and GeoSearch (SuperPoint +
LightGlue + RANSAC): instead of asking "which stored embedding is nearest",
ask "which stored PANORAMA does the query geometrically match". That signal
carries no learned geography, so it cannot suffer the train/serve regime
collapse that killed the learned reranker.

Measured on our data before building this (scripts/measure_visual_overlap.py):

    distance to stored pano   verified      | random cross-country pairs: 3%
        0-20 m  (control)          90%      |  <- false-positive floor
       20-50 m                     77%
      50-100 m                     73%
     100-250 m                     60%
     250-500 m                     33%

A 3% false-positive floor is what makes this usable as a rejector. Combined
with how often we hold a nearby pano, verification can fire on ~24% of
queries; on the rest we DEFER to the existing answer and change nothing.

Nothing here uses query-side metadata. The query contributes pixels only; the
pano id is an internal key for fetching a TRAINING image we already own,
exactly as the ProtoNet index is already used.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from geoai.stage1.rerank import CandidateStats

log = logging.getLogger(__name__)

PANO_DIRS = ("/data/geolocation/panos", "/data/geolocation/panos_supplement/images")

# >=15 RANSAC inliers separates real overlap (median 78 at <20 m) from
# unrelated scenes (median 10, 3% above threshold).
MIN_INLIERS = 15
MATCH_WIDTH = 1600          # equirects are downscaled to this before SIFT
TOP_N_VERIFY = 10           # candidates to verify; cost is linear in this


@dataclass
class VerifyResult:
    used: bool
    lat: Optional[float] = None
    lng: Optional[float] = None
    inliers: int = 0
    cell_idx: int = -1
    pano_id: Optional[str] = None
    n_checked: int = 0
    reason: str = ""


def find_pano_image(pano_id: str) -> Optional[str]:
    for d in PANO_DIRS:
        p = Path(d) / f"{pano_id}.jpg"
        if p.exists():
            return str(p)
    return None


def _prep(img_or_path, width: int = MATCH_WIDTH):
    im = (cv2.imread(img_or_path, cv2.IMREAD_GRAYSCALE)
          if isinstance(img_or_path, (str, Path)) else img_or_path)
    if im is None:
        return None
    h, w = im.shape[:2]
    if w > width:
        im = cv2.resize(im, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return im


class Matcher:
    """SIFT + Lowe ratio + RANSAC fundamental matrix.

    SIFT is the weak baseline; LightGlue/MASt3R would strictly dominate it but
    are not installed. The query's descriptors are computed once and reused
    across all candidates, which is most of the saving.
    """

    def __init__(self, nfeatures: int = 4000, ratio: float = 0.75):
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.bf = cv2.BFMatcher()
        self.ratio = ratio

    def describe(self, img_or_path):
        im = _prep(img_or_path)
        if im is None:
            return None
        kp, des = self.sift.detectAndCompute(im, None)
        if des is None or len(kp) < 10:
            return None
        return kp, des

    def inliers(self, qa, ref_img_or_path) -> int:
        if qa is None:
            return 0
        rb = self.describe(ref_img_or_path)
        if rb is None:
            return 0
        (ka, da), (kb, db) = qa, rb
        knn = self.bf.knnMatch(da, db, k=2)
        good = [m for m, n in (p for p in knn if len(p) == 2)
                if m.distance < self.ratio * n.distance]
        if len(good) < 8:
            return 0
        src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findFundamentalMat(src, dst, cv2.FM_RANSAC, 3.0, 0.99)
        return 0 if mask is None else int(mask.sum())


def verify_rerank(
    query_image,                       # path or grayscale array of the query pano
    candidates: Sequence[CandidateStats],
    row_to_pano: dict,                 # prototype row -> pano_id
    latlngs,                           # protonet.latlngs (for the matched row)
    *,
    min_inliers: int = MIN_INLIERS,
    top_n: int = TOP_N_VERIFY,
    matcher: Optional[Matcher] = None,
) -> VerifyResult:
    """Geometrically verify the most similar candidates; defer if none match.

    On success the answer is the MATCHED PANO'S OWN coordinate, not the cell
    centroid or the ProtoNet-refined point: having established the two images
    show the same scene, the query is within metres-to-a-few-hundred-metres of
    that pano, which is far tighter than any cell-level estimate.
    """
    if not candidates:
        return VerifyResult(used=False, reason="no_candidates")
    m = matcher or Matcher()
    qa = m.describe(query_image)
    if qa is None:
        return VerifyResult(used=False, reason="query_no_features")

    ranked = sorted(candidates, key=lambda c: -c.sim_max_pooled)[:top_n]
    best = (0, None, None)
    checked = 0
    for c in ranked:
        if c.best_row < 0:
            continue
        pid = row_to_pano.get(c.best_row)
        if not pid:
            continue
        path = find_pano_image(pid)
        if not path:
            continue
        checked += 1
        n = m.inliers(qa, path)
        if n > best[0]:
            best = (n, c, pid)

    n_in, cand, pid = best
    if cand is None or n_in < min_inliers:
        return VerifyResult(used=False, inliers=n_in, n_checked=checked,
                            reason=f"no_candidate_verified(best={n_in})")
    ll = latlngs[cand.best_row]
    return VerifyResult(used=True, lat=float(ll[0]), lng=float(ll[1]),
                        inliers=n_in, cell_idx=cand.cell_idx, pano_id=pid,
                        n_checked=checked, reason="verified")


def build_row_to_pano(protonet, db_path: str = "/data/geolocation/processed/metadata.db",
                      decimals: int = 5) -> dict:
    """Prototype row -> pano_id, recovered by coordinate.

    `build_protonet_index.py` never stored pano ids (only features + latlngs),
    so we join back on the rounded coordinate. Verified 100% hit rate on a
    3000-row sample. Saving `pano_id` at index-build time would make this a
    plain array lookup — worth doing on the next rebuild.
    """
    import sqlite3
    ll = protonet.latlngs.numpy()
    con = sqlite3.connect(db_path)
    table = {}
    for pid, la, lo in con.execute(
        "SELECT pano_id,lat,lng FROM panos WHERE split='train'"
    ):
        if la is None:
            continue
        table[(round(float(np.float32(la)), decimals),
               round(float(np.float32(lo)), decimals))] = pid
    out = {}
    for r in range(ll.shape[0]):
        pid = table.get((round(float(ll[r, 0]), decimals),
                         round(float(ll[r, 1]), decimals)))
        if pid:
            out[r] = pid
    log.info(f"row->pano map: {len(out):,}/{ll.shape[0]:,} rows resolved")
    return out
