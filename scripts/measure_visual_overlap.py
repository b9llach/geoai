"""Does a query pano share enough visual overlap with the NEAREST INDEXED pano
to be geometrically verifiable? — CPU only.

This decides whether a MASt3R/LightGlue-style geometric verification stage
(the good idea inside Netryx Astra V2, and GeoSearch's Layer-1 filter) can do
anything for us. Verification needs the query and the candidate to actually
see the same physical scene. Our index holds roughly one pano per location and
the measured median distance from a test pano to its nearest TRAIN pano is
805 m — at that separation two street-level panos typically share nothing.

Method: bucket test panos by distance to their nearest train pano, then try to
geometrically match the two equirects (SIFT + ratio test + RANSAC fundamental
matrix) and count inliers. The <20 m bucket doubles as a POSITIVE CONTROL: if
matching fails even there, the matcher is the problem, not the overlap.

    .venv/bin/python scripts/measure_visual_overlap.py --per-bucket 25
"""
from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import typer

app = typer.Typer(add_completion=False)

PANO_DIRS = ("/data/geolocation/panos", "/data/geolocation/panos_supplement/images")
# metres; last bucket is the open-ended tail
BUCKETS = [(0, 20), (20, 50), (50, 100), (100, 250), (250, 500), (500, 1000),
           (1000, 3000)]


def find_img(pid: str):
    for d in PANO_DIRS:
        p = Path(d) / f"{pid}.jpg"
        if p.exists():
            return str(p)
    return None


def hav_m(lat1, lng1, lat2, lng2) -> float:
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def match_inliers(pa: str, pb: str, width: int = 1600, ratio: float = 0.75,
                  min_raw: int = 8):
    """SIFT + Lowe ratio + RANSAC fundamental matrix. Returns (inliers, raw)."""
    ia = cv2.imread(pa, cv2.IMREAD_GRAYSCALE)
    ib = cv2.imread(pb, cv2.IMREAD_GRAYSCALE)
    if ia is None or ib is None:
        return None
    for im_name in ("ia", "ib"):
        pass
    def rs(im):
        h, w = im.shape
        if w > width:
            im = cv2.resize(im, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        return im
    ia, ib = rs(ia), rs(ib)
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(ia, None)
    kb, db = sift.detectAndCompute(ib, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return (0, 0)
    bf = cv2.BFMatcher()
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < min_raw:
        return (0, len(good))
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    F, mask = cv2.findFundamentalMat(src, dst, cv2.FM_RANSAC, 3.0, 0.99)
    if mask is None:
        return (0, len(good))
    return (int(mask.sum()), len(good))


@app.command()
def main(
    per_bucket: int = typer.Option(25, help="pano pairs to test per distance bucket"),
    verified_inliers: int = typer.Option(15, help="inliers to call it a verified match"),
    sample_pool: int = typer.Option(6000, help="test panos to scan for bucket members"),
    out: Path = typer.Option(Path("/data/geolocation/ops/visual_overlap.json")),
    seed: int = typer.Option(9),
) -> None:
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    print("loading train coords ...", flush=True)
    train = con.execute("SELECT pano_id,lat,lng FROM panos WHERE split='train'").fetchall()
    grid: dict[tuple[int, int], list] = {}
    for pid, la, ln in train:
        if la is None:
            continue
        grid.setdefault((int(la * 100), int(ln * 100)), []).append((pid, la, ln))
    print(f"  {len(train):,} train panos in {len(grid):,} grid cells", flush=True)

    test = con.execute("SELECT pano_id,lat,lng FROM panos WHERE split='test'").fetchall()
    random.seed(seed)
    random.shuffle(test)

    # assign test panos to buckets by distance to nearest train pano
    picked: dict[tuple, list] = {b: [] for b in BUCKETS}
    scanned = 0
    for pid, la, ln in test:
        if la is None:
            continue
        if scanned >= sample_pool or all(len(v) >= per_bucket for v in picked.values()):
            break
        scanned += 1
        ky, kx = int(la * 100), int(ln * 100)
        best = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for (tid, tla, tln) in grid.get((ky + dy, kx + dx), ()):
                    d = hav_m(la, ln, tla, tln)
                    if best is None or d < best[0]:
                        best = (d, tid)
        if best is None:
            continue
        d, tid = best
        for b in BUCKETS:
            if b[0] <= d < b[1] and len(picked[b]) < per_bucket:
                qi, ri = find_img(pid), find_img(tid)
                if qi and ri:
                    picked[b].append((pid, tid, d, qi, ri))
                break

    print(f"scanned {scanned} test panos; bucket sizes: "
          f"{ {f'{b[0]}-{b[1]}m': len(v) for b, v in picked.items()} }\n", flush=True)

    results = []
    t0 = time.time()
    print(f"{'bucket':>12} {'n':>4} {'verified':>9} {'med inl':>8} {'med raw':>8}")
    for b in BUCKETS:
        rows = picked[b]
        if not rows:
            print(f"{f'{b[0]}-{b[1]}m':>12} {0:>4}        --       --       --")
            continue
        inl, raw = [], []
        for pid, tid, d, qi, ri in rows:
            r = match_inliers(qi, ri)
            if r is None:
                continue
            i, g = r
            inl.append(i); raw.append(g)
            results.append({"bucket": f"{b[0]}-{b[1]}m", "query": pid, "ref": tid,
                            "dist_m": round(d, 1), "inliers": i, "raw": g})
        if not inl:
            continue
        ver = sum(x >= verified_inliers for x in inl) / len(inl) * 100
        print(f"{f'{b[0]}-{b[1]}m':>12} {len(inl):>4} {ver:>8.0f}% "
              f"{int(np.median(inl)):>8} {int(np.median(raw)):>8}", flush=True)
    # ---- NEGATIVE CONTROL --------------------------------------------------
    # Random unrelated pairs (different countries) share no scene at all, so
    # anything that "verifies" here is a false positive. A verification stage
    # is only useful if this rate is near zero — otherwise it cannot be trusted
    # to reject the 49 wrong candidates in a 50-candidate shortlist.
    print("\nnegative control: random cross-country pairs", flush=True)
    rnd = con.execute(
        "SELECT pano_id,country_code FROM panos WHERE split='train' "
        "AND country_code IS NOT NULL"
    ).fetchmany(200000)
    by_cc: dict[str, list] = {}
    for pid, cc in rnd:
        by_cc.setdefault(cc, []).append(pid)
    ccs = [c for c, v in by_cc.items() if len(v) > 50]
    neg_inl = []
    tries = 0
    while len(neg_inl) < per_bucket * 2 and tries < per_bucket * 20:
        tries += 1
        c1, c2 = random.sample(ccs, 2)
        a, b = random.choice(by_cc[c1]), random.choice(by_cc[c2])
        ia, ib = find_img(a), find_img(b)
        if not (ia and ib):
            continue
        r = match_inliers(ia, ib)
        if r is None:
            continue
        neg_inl.append(r[0])
        results.append({"bucket": "random-cross-country", "query": a, "ref": b,
                        "dist_m": None, "inliers": r[0], "raw": r[1]})
    if neg_inl:
        fp = sum(x >= verified_inliers for x in neg_inl) / len(neg_inl) * 100
        print(f"{'random':>12} {len(neg_inl):>4} {fp:>8.0f}% "
              f"{int(np.median(neg_inl)):>8}   <-- FALSE POSITIVE rate")

    json.dump(results, open(out, "w"), indent=1)
    print(f"\n(verified = >={verified_inliers} RANSAC inliers)   "
          f"{(time.time()-t0)/60:.1f} min -> {out}")


if __name__ == "__main__":
    app()
