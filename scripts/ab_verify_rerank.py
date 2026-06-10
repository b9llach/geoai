"""A/B the geometric verification reranker on the held-out test split.

Both arms see the identical panos and the identical Stage 1 shortlist; the
only difference is whether geometric verification is allowed to override the
argmax-cosine pick. When nothing verifies we DEFER, so the arm can only differ
on queries where a candidate genuinely matched.

Reports the overall effect plus the effect restricted to fired queries, and
the false-fire rate (verified but ended up further from truth).

    .venv/bin/python scripts/ab_verify_rerank.py --n 400
"""
from __future__ import annotations

import json
import math
import random
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
import typer
from PIL import Image

from geoai.config import CROPS_DIR
from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import _TX, _l9_neighbor_map, load_checkpoint
from geoai.stage1.protonet import ProtoNetIndex
from geoai.stage1.rerank import compute_candidate_stats, make_shortlist
from geoai.stage1.verify_rerank import (
    Matcher, build_row_to_pano, find_pano_image, verify_rerank,
)

app = typer.Typer(add_completion=False)


def hav(lat1, lng1, lat2, lng2) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def crops(pid: str):
    v = []
    for h in (0, 90, 180, 270):
        p = CROPS_DIR / pid[:2] / f"{pid}_{h:03d}.jpg"
        if not p.exists():
            return None
        v.append(_TX(Image.open(p).convert("RGB")))
    return torch.stack(v, dim=0)


def rep(name: str, e: list[float]) -> None:
    e = sorted(e)
    n = len(e)
    w = lambda km: sum(x <= km for x in e) / n * 100
    print(f"  {name:14} median {e[n//2]:7.1f} km  mean {sum(e)/n:8.1f} km  "
          f"@1km {w(1):5.1f}%  @25km {w(25):5.1f}%  @200km {w(200):5.1f}%")


@app.command()
def main(
    n: int = typer.Option(400),
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    select_topk: int = typer.Option(500),
    shortlist: int = typer.Option(50),
    top_n_verify: int = typer.Option(10),
    min_inliers: int = typer.Option(15),
    out: Path = typer.Option(Path("/data/geolocation/ops/ab_verify_rerank.json")),
    seed: int = typer.Option(3),
) -> None:
    dev = torch.device("cpu")
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    rows = con.execute("SELECT pano_id,lat,lng,country_code FROM panos WHERE split='test'").fetchall()
    random.seed(seed)
    random.shuffle(rows)

    print("loading model + index (CPU) ...", flush=True)
    cells = CellVocab.from_parquet(path=cells_parquet)
    model = load_checkpoint(ckpt, cells, dev)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    pn._normalised_features()
    nbrs = _l9_neighbor_map(cells)
    counts9 = cells.counts_tensor(9).cpu().numpy()
    print("building row->pano map ...", flush=True)
    row2pano = build_row_to_pano(pn)
    print(f"  {len(row2pano):,} rows resolved", flush=True)
    latlngs = pn.latlngs.numpy()
    matcher = Matcher()
    print("ready\n", flush=True)

    res = []
    t0 = time.time()
    for pid, lat, lng, cc in rows:
        if len(res) >= n:
            break
        pix = crops(pid)
        qimg = find_pano_image(pid)
        if pix is None or qimg is None:
            continue
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            ve = model.encode_views_unconcat(pix.unsqueeze(0))
            feat = torch.stack([model.project_pooled(ve, shift=s)
                                for s in range(ve.shape[1])], 0).mean(0)
            logits = model.heads_forward(feat)
        probs = logits[9].float().softmax(-1)[0]
        kk = min(select_topk, probs.numel())
        top = probs.topk(kk)
        stats = compute_candidate_stats(pn, counts9, feat.squeeze(0).float(),
                                        top.indices.cpu().tolist(),
                                        top.values.cpu().tolist(), nbrs)
        keep = make_shortlist(stats, None, shortlist)
        if not keep:
            continue
        # baseline: deployed argmax-cosine pick
        base = max(keep, key=lambda c: c.sim_max_pooled)
        base_km = hav(lat, lng, base.lat, base.lng)

        v = verify_rerank(qimg, keep, row2pano, latlngs,
                          min_inliers=min_inliers, top_n=top_n_verify,
                          matcher=matcher)
        ver_km = hav(lat, lng, v.lat, v.lng) if v.used else base_km

        res.append({"pano_id": pid, "cc": cc, "base_km": base_km,
                    "ver_km": ver_km, "fired": bool(v.used),
                    "inliers": v.inliers, "n_checked": v.n_checked})
        if len(res) % 50 == 0:
            el = time.time() - t0
            fired = sum(r["fired"] for r in res)
            print(f"  {len(res)}/{n}  fired {fired} ({fired/len(res)*100:.0f}%)  "
                  f"base {np.median([r['base_km'] for r in res]):.1f} km  "
                  f"verified {np.median([r['ver_km'] for r in res]):.1f} km  "
                  f"({el/len(res):.1f}s/pano)", flush=True)
            json.dump(res, open(out, "w"))

    json.dump(res, open(out, "w"))
    b = [r["base_km"] for r in res]
    v_ = [r["ver_km"] for r in res]
    fired = [r for r in res if r["fired"]]
    print(f"\n{'='*80}\nTEST SPLIT — geometric verification reranker (n={len(res)})\n{'='*80}")
    rep("baseline", b)
    rep("+verification", v_)
    print(f"\n  fired on {len(fired)}/{len(res)} ({len(fired)/len(res)*100:.0f}%) queries")
    if fired:
        rep("  fired: before", [r["base_km"] for r in fired])
        rep("  fired: after", [r["ver_km"] for r in fired])
        better = sum(1 for r in fired if r["ver_km"] < r["base_km"] - 0.5)
        worse = sum(1 for r in fired if r["ver_km"] > r["base_km"] + 0.5)
        print(f"  of those: {better} improved, {worse} made worse "
              f"(false-fire rate {worse/len(fired)*100:.0f}%)")
    print(f"\n  {(time.time()-t0)/60:.1f} min -> {out}")


if __name__ == "__main__":
    app()
