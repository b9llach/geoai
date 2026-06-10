"""A/B the learned reranker on the HELD-OUT TEST SPLIT — the deciding number.

The training/val numbers (17.8 -> 8.6 km median) were measured on index
prototypes, i.e. TRAIN-split panos, which is an easier distribution. This runs
both selectors over real test panos through the deployed `predict_one` path,
same protocol as the neighbour-pooling A/B that moved the real median
27.5 -> 25.4 km, so the two results are directly comparable.

Both modes see the identical pano set and identical crops; the ONLY difference
is argmax-cosine vs the trained reranker.

CPU only (vLLM owns the GPUs): ~2 x 2.2 s per pano.

    .venv/bin/python scripts/ab_reranker_testset.py --n 1500
"""
from __future__ import annotations

import json
import math
import os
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
from geoai.stage1.predict import _TX, load_checkpoint, load_country_vocab_for_ckpt, predict_one
from geoai.stage1.protonet import ProtoNetIndex
from geoai.stage1.rerank import load_reranker

app = typer.Typer(add_completion=False)


def hav(lat1, lng1, lat2, lng2) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def crops(pid: str):
    views = []
    for h in (0, 90, 180, 270):
        p = CROPS_DIR / pid[:2] / f"{pid}_{h:03d}.jpg"
        if not p.exists():
            return None
        views.append(_TX(Image.open(p).convert("RGB")))
    return torch.stack(views, dim=0)


def summarize(name: str, errs: list[float]) -> dict:
    e = sorted(errs)
    n = len(e)
    w = lambda km: sum(x <= km for x in e) / n * 100
    row = {"n": n, "median": e[n // 2], "mean": sum(e) / n,
           "w1": w(1), "w25": w(25), "w200": w(200), "w750": w(750)}
    print(f"  {name:12} median {row['median']:7.1f} km  mean {row['mean']:7.1f} km  "
          f"@1km {row['w1']:5.1f}%  @25km {row['w25']:5.1f}%  "
          f"@200km {row['w200']:5.1f}%  @750km {row['w750']:5.1f}%")
    return row


@app.command()
def main(
    n: int = typer.Option(1500),
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    reranker_path: Path = typer.Option(Path("/data/geolocation/ops/reranker_v1.pt")),
    device: str = typer.Option("cpu"),
    select_topk: int = typer.Option(500),
    shortlist: int = typer.Option(50),
    tta: bool = typer.Option(True, "--tta/--no-tta",
        help="Deployed default is on. Training features were built WITHOUT TTA, "
             "so --no-tta is the closer-to-training comparison worth checking."),
    out: Path = typer.Option(Path("/data/geolocation/ops/ab_reranker_test.json")),
    seed: int = typer.Option(3),
) -> None:
    dev = torch.device(device)
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    rows = con.execute(
        "SELECT pano_id, lat, lng, country_code FROM panos WHERE split='test'"
    ).fetchall()
    random.seed(seed)
    random.shuffle(rows)

    print("loading model + index (CPU) ...", flush=True)
    cells = CellVocab.from_parquet(path=cells_parquet)
    model = load_checkpoint(ckpt, cells, dev)
    cvocab = load_country_vocab_for_ckpt(ckpt)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    pn._normalised_features()
    rr = load_reranker(reranker_path)
    blob = torch.load(str(reranker_path), map_location="cpu", weights_only=False)
    mu = np.array(blob["meta"]["mu"], dtype=np.float32)
    sd = np.array(blob["meta"]["sd"], dtype=np.float32)
    print(f"reranker from {reranker_path} (train val median "
          f"{blob['meta'].get('val_median_km')} km)\n", flush=True)

    res = []
    t0 = time.time()
    done = 0
    for pid, lat, lng, cc in rows:
        if done >= n:
            break
        pix = crops(pid)
        if pix is None:
            continue
        common = dict(protonet=pn, protonet_select_topk=select_topk,
                      protonet_neighbor_pool=True, country_vocab=cvocab,
                      hier_l3_topk=0, hier_l6_topk=0, hier_l9_topk=0,
                      use_joint=False, tta=tta)
        a = predict_one(model, cells, pix, dev, **common)
        b = predict_one(model, cells, pix, dev, reranker=rr, reranker_mu=mu,
                        reranker_sd=sd, reranker_shortlist=shortlist, **common)
        res.append({
            "pano_id": pid, "cc": cc,
            "base_km": hav(lat, lng, a["final_lat"], a["final_lng"]),
            "rr_km": hav(lat, lng, b["final_lat"], b["final_lng"]),
        })
        done += 1
        if done % 100 == 0:
            el = time.time() - t0
            bm = np.median([r["base_km"] for r in res])
            rm = np.median([r["rr_km"] for r in res])
            print(f"  {done}/{n}  base {bm:.1f} km  rerank {rm:.1f} km  "
                  f"({el/done:.1f}s/pano, eta {(n-done)*el/done/60:.0f} min)", flush=True)
            json.dump(res, open(out, "w"))

    json.dump(res, open(out, "w"))
    base = [r["base_km"] for r in res]
    rrk = [r["rr_km"] for r in res]
    print(f"\n{'='*78}\nTEST SPLIT (n={len(res)}, tta={tta})\n{'='*78}")
    rb = summarize("unlearned", base)
    rr_ = summarize("reranker", rrk)
    better = sum(1 for r in res if r["rr_km"] < r["base_km"] - 0.5)
    worse = sum(1 for r in res if r["rr_km"] > r["base_km"] + 0.5)
    print(f"\n  improved {better}  worse {worse}  unchanged {len(res)-better-worse}")
    print(f"  median {rb['median']:.1f} -> {rr_['median']:.1f} km "
          f"({(rr_['median']-rb['median'])/rb['median']*100:+.1f}%)   "
          f"@25km {rb['w25']:.1f} -> {rr_['w25']:.1f} pp")
    print(f"  wrote {out}   ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    app()
