"""Reranker training data from GENUINELY HELD-OUT panos — the correct version.

`build_rerank_dataset.py` took a shortcut: it used ProtoNet index rows as
queries (leave-one-out). That trains in a regime where the query was encoded in
the same pass as the candidate prototypes and its cell nearly always holds a
near-duplicate, so the model learns "trust the sim≈0.99 twin". Measured
consequence: 8.6 km on its own distribution, but 41.3 km on the test split
versus 25.3 km for the plain argmax — an active regression.

This builds the dataset the honest way:
  * queries are VAL-split panos (test stays untouched for evaluation),
  * each is encoded FRESH through the backbone — the index cannot supply this,
    which is exactly why it costs a real forward pass (~2 s/pano on CPU),
  * with TTA on by default, matching what the deployed serve actually feeds
    the selector,
  * no leave-one-out needed: a val pano is not in the index at all.

    .venv/bin/python scripts/build_rerank_dataset_heldout.py --n-queries 5000
"""
from __future__ import annotations

import json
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
from geoai.stage1.rerank import (
    build_feature_matrix, compute_candidate_stats, haversine_km, make_shortlist,
)

app = typer.Typer(add_completion=False)


def crops(pid: str):
    v = []
    for h in (0, 90, 180, 270):
        p = CROPS_DIR / pid[:2] / f"{pid}_{h:03d}.jpg"
        if not p.exists():
            return None
        v.append(_TX(Image.open(p).convert("RGB")))
    return torch.stack(v, dim=0)


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    out: Path = typer.Option(Path("/data/geolocation/ops/rerank_data_heldout.npz")),
    split: str = typer.Option("val", help="val keeps test clean for evaluation"),
    n_queries: int = typer.Option(5000),
    prob_topk: int = typer.Option(500),
    shortlist: int = typer.Option(50),
    tta: bool = typer.Option(True, "--tta/--no-tta",
                             help="match the deployed serve (TTA on)"),
    device: str = typer.Option("cpu"),
    seed: int = typer.Option(7),
) -> None:
    dev = torch.device(device)
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    rows = con.execute(
        "SELECT pano_id, lat, lng FROM panos WHERE split=?", (split,)
    ).fetchall()
    random.seed(seed)
    random.shuffle(rows)
    print(f"{len(rows):,} {split} panos available", flush=True)

    print("loading model + index (CPU) ...", flush=True)
    cells = CellVocab.from_parquet(path=cells_parquet)
    model = load_checkpoint(ckpt, cells, dev)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    pn._normalised_features()
    nbrs = _l9_neighbor_map(cells)
    counts9 = cells.counts_tensor(9).cpu().numpy()
    print("ready\n", flush=True)

    X = np.zeros((n_queries, shortlist, 12), dtype=np.float32)
    D = np.full((n_queries, shortlist), 1e6, dtype=np.float32)
    M = np.zeros((n_queries, shortlist), dtype=bool)
    meta = []
    t0 = time.time()
    qi = 0

    for pid, lat, lng in rows:
        if qi >= n_queries:
            break
        pix = crops(pid)
        if pix is None:
            continue
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            if tta:
                # Same averaging the serve does: encode once, project under 4
                # cyclic heading shifts, mean the pooled features.
                ve = model.encode_views_unconcat(pix.unsqueeze(0).to(dev))
                feats = [model.project_pooled(ve, shift=s) for s in range(ve.shape[1])]
                feat = torch.stack(feats, 0).mean(0)
                logits = model.heads_forward(feat)
            else:
                feat = model.encode_pooled(pix.unsqueeze(0).to(dev))
                logits = model.heads_forward(feat)

        probs = logits[9].float().softmax(-1)[0]
        kk = min(prob_topk, probs.numel())
        top = probs.topk(kk)
        cand = top.indices.cpu().tolist()
        cprob = top.values.cpu().tolist()

        stats = compute_candidate_stats(pn, counts9, feat.squeeze(0).float(),
                                        cand, cprob, nbrs)
        keep = make_shortlist(stats, cand[0] if cand else None, shortlist)
        if not keep:
            continue
        f = build_feature_matrix(keep)
        k = len(keep)
        X[qi, :k] = f
        D[qi, :k] = [haversine_km(lat, lng, c.lat, c.lng) for c in keep]
        M[qi, :k] = True
        sim_pick = int(np.argmax(f[:, 4]))
        meta.append({"pano_id": pid, "k": k,
                     "best_km": float(D[qi, :k].min()),
                     "unlearned_km": float(D[qi, sim_pick])})
        qi += 1

        if qi % 100 == 0:
            el = time.time() - t0
            np.savez_compressed(out, X=X[:qi], D=D[:qi], M=M[:qi])
            json.dump(meta, open(str(out) + ".meta.json", "w"))
            un = np.array([m["unlearned_km"] for m in meta])
            bs = np.array([m["best_km"] for m in meta])
            print(f"  {qi}/{n_queries}  {el/qi:.1f}s/pano  eta {(n_queries-qi)*el/qi/60:.0f} min"
                  f"   unlearned med {np.median(un):.1f} km  oracle med {np.median(bs):.1f} km",
                  flush=True)

    np.savez_compressed(out, X=X[:qi], D=D[:qi], M=M[:qi])
    json.dump(meta, open(str(out) + ".meta.json", "w"))
    un = np.array([m["unlearned_km"] for m in meta])
    bs = np.array([m["best_km"] for m in meta])
    print(f"\nwrote {out}  ({qi} queries, tta={tta})")
    print(f"  unlearned argmax-sim : median {np.median(un):.1f} km  @25km {(un<=25).mean()*100:.1f}%")
    print(f"  oracle (best in list): median {np.median(bs):.1f} km  @25km {(bs<=25).mean()*100:.1f}%")
    print(f"  total {(time.time()-t0)/60:.1f} min")
    print("\nthen:  .venv/bin/python scripts/train_reranker.py --data", out)


if __name__ == "__main__":
    app()
