"""Cache raw encoder features for held-out panos — CPU, one-time.

Everything downstream (metric re-shaping, reranking, calibration studies) needs
GENUINELY HELD-OUT query features. The ProtoNet index only holds train panos,
and using its rows as queries is the leave-one-out trap that produced a
reranker which scored 8.6 km on its own distribution and 41.3 km on the test
split. Encoding val panos once removes that failure mode for good.

Saves the same pooled post-feat_proj vector the index stores, with TTA on to
match the deployed path.

    .venv/bin/python scripts/cache_val_features.py --n 1500 --split val
"""
from __future__ import annotations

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
from geoai.stage1.predict import _TX, load_checkpoint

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
    split: str = typer.Option("val"),
    n: int = typer.Option(1500),
    tta: bool = typer.Option(True, "--tta/--no-tta"),
    out: Path = typer.Option(Path("/data/geolocation/ops/val_features.npz")),
    seed: int = typer.Option(17),
    device: str = typer.Option("cpu", help="cuda:1 when a card is free — ~50x faster"),
) -> None:
    dev = torch.device(device)
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    rows = con.execute(
        "SELECT pano_id,lat,lng,country_code FROM panos WHERE split=?", (split,)
    ).fetchall()
    random.seed(seed)
    random.shuffle(rows)

    cells = CellVocab.from_parquet(path=cells_parquet)
    model = load_checkpoint(ckpt, cells, dev)
    print(f"encoding up to {n} {split} panos (tta={tta}) ...", flush=True)

    feats, lats, lngs, ids, ccs = [], [], [], [], []
    t0 = time.time()
    for pid, la, ln, cc in rows:
        if len(feats) >= n:
            break
        pix = crops(pid)
        if pix is None:
            continue
        pix = pix.to(dev)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            if tta:
                ve = model.encode_views_unconcat(pix.unsqueeze(0))
                f = torch.stack([model.project_pooled(ve, shift=s)
                                 for s in range(ve.shape[1])], 0).mean(0)
            else:
                f = model.encode_pooled(pix.unsqueeze(0))
        feats.append(f.squeeze(0).float().cpu().numpy())
        lats.append(la); lngs.append(ln); ids.append(pid); ccs.append(cc or "")
        k = len(feats)
        if k % 100 == 0:
            el = time.time() - t0
            print(f"  {k}/{n}  {el/k:.2f}s/pano  eta {(n-k)*el/k/60:.0f} min", flush=True)
            np.savez_compressed(out, features=np.stack(feats), lat=np.array(lats),
                                lng=np.array(lngs), pano_id=np.array(ids),
                                country=np.array(ccs))
    np.savez_compressed(out, features=np.stack(feats), lat=np.array(lats),
                        lng=np.array(lngs), pano_id=np.array(ids),
                        country=np.array(ccs))
    print(f"\nwrote {len(feats)} x {feats[0].shape[0]} features -> {out} "
          f"({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    app()
