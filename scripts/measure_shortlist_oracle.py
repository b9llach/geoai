"""Is the reranker headroom real on HELD-OUT panos? — CPU only.

The reranker trained on index prototypes reached 8.6 km on its own
distribution but REGRESSED the test split (25.3 -> 41.3 km). Before spending a
fresh encode pass on proper training data, we need to know whether the
headroom that motivated the whole thing even exists on held-out panos:

    unlearned  — the deployed argmax-cosine pick
    oracle     — the best candidate anywhere in the shortlist

On train-distribution queries that gap was 17.8 -> 4.9 km. If it collapses on
test panos, no reranker can help and the idea is dead. If it holds, the idea is
sound and only my cheap training-data shortcut was wrong.

    .venv/bin/python scripts/measure_shortlist_oracle.py --n 400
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
    print(f"  {name:12} median {e[n//2]:7.1f} km  mean {sum(e)/n:8.1f} km  "
          f"@1km {w(1):5.1f}%  @25km {w(25):5.1f}%  @200km {w(200):5.1f}%")


@app.command()
def main(
    n: int = typer.Option(400),
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    select_topk: int = typer.Option(500),
    shortlist: int = typer.Option(50),
    out: Path = typer.Option(Path("/data/geolocation/ops/shortlist_oracle_test.json")),
    seed: int = typer.Option(3),
) -> None:
    dev = torch.device("cpu")
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    rows = con.execute("SELECT pano_id, lat, lng FROM panos WHERE split='test'").fetchall()
    random.seed(seed)
    random.shuffle(rows)

    print("loading model + index (CPU) ...", flush=True)
    cells = CellVocab.from_parquet(path=cells_parquet)
    model = load_checkpoint(ckpt, cells, dev)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    pn._normalised_features()
    nbrs = _l9_neighbor_map(cells)
    counts9 = cells.counts_tensor(9).cpu().numpy()
    print("ready\n", flush=True)

    res = []
    t0 = time.time()
    for pid, lat, lng in rows:
        if len(res) >= n:
            break
        pix = crops(pid)
        if pix is None:
            continue
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            feat = model.encode_pooled(pix.unsqueeze(0))
            logits = model.heads_forward(feat)
        probs = logits[9].float().softmax(-1)[0]
        kk = min(select_topk, probs.numel())
        top = probs.topk(kk)
        cand = top.indices.cpu().tolist()
        cprob = top.values.cpu().tolist()
        stats = compute_candidate_stats(pn, counts9, feat.squeeze(0).float(),
                                        cand, cprob, nbrs)
        keep = make_shortlist(stats, cand[0] if cand else None, shortlist)
        if not keep:
            continue
        dists = [hav(lat, lng, c.lat, c.lng) for c in keep]
        # deployed rule: argmax pooled similarity
        pick = max(range(len(keep)), key=lambda i: keep[i].sim_max_pooled)
        res.append({"pano_id": pid, "unlearned_km": dists[pick],
                    "oracle_km": min(dists),
                    "oracle_rank_by_sim": int(np.argsort(
                        [-c.sim_max_pooled for c in keep]).tolist().index(
                        int(np.argmin(dists))))})
        if len(res) % 100 == 0:
            el = time.time() - t0
            print(f"  {len(res)}/{n}  ({el/len(res):.1f}s/pano)", flush=True)
            json.dump(res, open(out, "w"))

    json.dump(res, open(out, "w"))
    print(f"\n{'='*74}\nTEST SPLIT shortlist headroom (n={len(res)})\n{'='*74}")
    rep("unlearned", [r["unlearned_km"] for r in res])
    rep("oracle", [r["oracle_km"] for r in res])
    ranks = [r["oracle_rank_by_sim"] for r in res]
    print(f"\n  best candidate's rank under the similarity ordering: "
          f"median {int(np.median(ranks))}, mean {np.mean(ranks):.1f} of {shortlist}")
    print(f"  it is already rank-0 for {sum(r == 0 for r in ranks)/len(ranks)*100:.1f}% of panos")
    print(f"  total {(time.time()-t0)/60:.1f} min -> {out}")


if __name__ == "__main__":
    app()
