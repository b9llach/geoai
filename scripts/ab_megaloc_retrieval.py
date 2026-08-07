"""Is MegaLoc a better second stage than our own features?

The deployed pipeline already has a retrieval stage: after Stage 1 narrows to
top-K L9 cells, the ProtoNet selector picks the answer by cosine similarity of
OUR features against cached prototypes. That is visual place recognition done
with an encoder trained to separate countries. On one campus, swapping in
MegaLoc took recall@1 from 13% to 97% on identical inputs.

This asks whether that survives at country scale, where the candidate pool is
large and full of rural roads that look alike. Paired by construction: same
queries, same candidate pool, same crops — only the encoder differs.

Deliberately conservative in two ways:
  * the candidate pool is EVERY indexed pano in the country, not the ~top-K
    cells Stage 1 would hand over. Real deployment searches far less.
  * crops still carry the pre-fix tile-wrap geometry for ~31% of panos. MegaLoc
    was trained on correctly-projected photos and ours was trained on these
    exact distorted crops, so the distortion is biased AGAINST MegaLoc.

    .venv/bin/python scripts/ab_megaloc_retrieval.py --country FRA --n-query 400
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer
from PIL import Image
from torchvision import transforms

from geoai.config import CROP_HEADINGS_DEG, CROPS_DIR, METADATA_DB
from geoai.stage1.cells import CellVocab
from geoai.stage1.dataset import SIGLIP_MEAN, SIGLIP_STD

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
R = 6371.0
MEGA_SIZE = 322          # DINOv2 backbone: side must be divisible by 14
CROP_SIZE = 384


def hav(a1, o1, a2, o2):
    p = math.pi / 180.0
    la1, la2 = a1 * p, a2 * p
    h = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin((o2 - o1) * p / 2) ** 2)
    return 2 * R * np.arcsin(np.minimum(1.0, np.sqrt(h)))


_MEGA_TX = transforms.Compose([
    transforms.Resize((MEGA_SIZE, MEGA_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
_OURS_TX = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=SIGLIP_MEAN, std=SIGLIP_STD),
])


def crop_path(pid: str, h: int) -> Path:
    return CROPS_DIR / pid[:2] / f"{pid}_{h:03d}.jpg"


@torch.no_grad()
def encode_megaloc(model, pids, dev, batch=64, log_every=20000):
    """[N, D] L2-normalised, one descriptor per pano (max-pooled over 4 views)."""
    out, buf, t0 = [], [], time.time()
    done = 0
    for pid in pids:
        views = [_MEGA_TX(Image.open(crop_path(pid, h)).convert("RGB"))
                 for h in CROP_HEADINGS_DEG]
        buf.append(torch.stack(views))
        if len(buf) * 4 >= batch:
            x = torch.cat(buf).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                d = model(x)
            d = F.normalize(d.float(), dim=-1).view(len(buf), 4, -1)
            out.append(d.cpu())
            done += len(buf)
            buf = []
            if done % log_every < 64:
                el = time.time() - t0
                print(f"    {done:,}/{len(pids):,}  {done/el:.0f} pano/s "
                      f"eta {(len(pids)-done)/max(done/el,1)/60:.0f} min", flush=True)
    if buf:
        x = torch.cat(buf).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            d = model(x)
        out.append(F.normalize(d.float(), dim=-1).view(len(buf), 4, -1).cpu())
    return torch.cat(out)          # [N, 4, D]


@torch.no_grad()
def encode_ours(model, pids, dev, batch=16):
    """[N, D] pooled post-feat_proj features — exactly what ProtoNet indexes."""
    out, buf = [], []
    for pid in pids:
        views = [_OURS_TX(Image.open(crop_path(pid, h)).convert("RGB"))
                 for h in CROP_HEADINGS_DEG]
        buf.append(torch.stack(views))
        if len(buf) >= batch:
            x = torch.stack(buf).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                f = model.encode_pooled(x)
            out.append(f.float().cpu()); buf = []
    if buf:
        x = torch.stack(buf).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            f = model.encode_pooled(x)
        out.append(f.float().cpu())
    return torch.cat(out)          # [N, D]


def report(tag, err):
    err = np.asarray(err)
    print(f"  {tag:26} median {np.median(err):9.3f} km   "
          f"<=100m {(err <= 0.1).mean()*100:5.1f}%   "
          f"<=1km {(err <= 1).mean()*100:5.1f}%   "
          f"<=25km {(err <= 25).mean()*100:5.1f}%")
    return {"median_km": float(np.median(err)), "at100m": float((err <= 0.1).mean()),
            "at1km": float((err <= 1).mean()), "at25km": float((err <= 25).mean())}


@app.command()
def main(
    country: str = typer.Option("FRA"),
    n_index: int = typer.Option(0, help="0 = all train panos in the country"),
    n_query: int = typer.Option(400),
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    device: str = typer.Option("cuda:0"),
    out: Path = typer.Option("/data/geolocation/ops/ab_megaloc_retrieval.json"),
    seed: int = typer.Option(11),
) -> None:
    dev = torch.device(device)
    con = sqlite3.connect(METADATA_DB)
    q = ("SELECT pano_id, lat, lng FROM panos p WHERE country_code=? AND split=? "
         "AND (SELECT COUNT(*) FROM crops c WHERE c.pano_id=p.pano_id)=4 "
         "ORDER BY pano_id")
    idx_rows = con.execute(q, (country, "train")).fetchall()
    qry_rows = con.execute(q, (country, "val")).fetchall()
    rng = np.random.default_rng(seed)
    if n_index and n_index < len(idx_rows):
        idx_rows = [idx_rows[i] for i in rng.choice(len(idx_rows), n_index, replace=False)]
    if n_query < len(qry_rows):
        qry_rows = [qry_rows[i] for i in rng.choice(len(qry_rows), n_query, replace=False)]
    ipid = [r[0] for r in idx_rows]; ilat = np.array([r[1] for r in idx_rows])
    ilng = np.array([r[2] for r in idx_rows])
    qpid = [r[0] for r in qry_rows]; qlat = np.array([r[1] for r in qry_rows])
    qlng = np.array([r[2] for r in qry_rows])
    print(f"{country}: index {len(ipid):,} train panos | queries {len(qpid):,} val panos\n")

    # Floor: no method can beat the distance to the nearest indexed pano.
    nearest = np.array([hav(qlat[i], qlng[i], ilat, ilng).min() for i in range(len(qpid))])
    print(f"nearest indexed pano to a query: median {np.median(nearest):.3f} km "
          f"(that is the retrieval ceiling)\n")

    results = {"country": country, "n_index": len(ipid), "n_query": len(qpid),
               "nearest_median_km": float(np.median(nearest))}

    print("encoding with MegaLoc ...", flush=True)
    mega = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().to(dev)
    t0 = time.time()
    I_m = encode_megaloc(mega, ipid, dev)
    Q_m = encode_megaloc(mega, qpid, dev)
    print(f"  done in {(time.time()-t0)/60:.1f} min, dim={I_m.shape[-1]}")
    del mega; torch.cuda.empty_cache()

    print("encoding with OUR backbone ...", flush=True)
    from geoai.stage1.predict import load_checkpoint
    cells = CellVocab.from_parquet(path=cells_parquet)
    ours = load_checkpoint(ckpt, cells, dev).eval()
    t0 = time.time()
    I_o = encode_ours(ours, ipid, dev)
    Q_o = encode_ours(ours, qpid, dev)
    print(f"  done in {(time.time()-t0)/60:.1f} min, dim={I_o.shape[-1]}")
    del ours; torch.cuda.empty_cache()

    # --- retrieval, same pool for both ---------------------------------------
    print(f"\n{'='*84}\nRETRIEVAL over {len(ipid):,} candidates "
          f"(conservative: real Stage 1 narrows to top-K cells)\n{'='*84}")

    # MegaLoc: best over the 4x4 view pairs, so heading offset can't hurt it.
    Im = I_m.to(dev); Qm = Q_m.to(dev)
    err_m = []
    for i in range(len(qpid)):
        sims = torch.einsum("vd,nwd->nvw", Qm[i], Im).amax(dim=(1, 2))
        j = int(sims.argmax())
        err_m.append(hav(qlat[i], qlng[i], ilat[j], ilng[j]))
    del Im, Qm; torch.cuda.empty_cache()

    Io = F.normalize(I_o, dim=-1).to(dev); Qo = F.normalize(Q_o, dim=-1).to(dev)
    err_o = []
    for i in range(len(qpid)):
        j = int((Io @ Qo[i]).argmax())
        err_o.append(hav(qlat[i], qlng[i], ilat[j], ilng[j]))

    results["ours"] = report("our features (as deployed)", err_o)
    results["megaloc"] = report("MegaLoc", err_m)
    results["oracle_nearest"] = report("oracle: nearest indexed", nearest)

    mo, mm = results["ours"]["median_km"], results["megaloc"]["median_km"]
    print(f"\n  MegaLoc vs ours: {mo:.3f} -> {mm:.3f} km "
          f"({(mm-mo)/mo*100:+.1f}%)   ratio {mo/max(mm,1e-9):.1f}x")
    json.dump(results, open(out, "w"), indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    app()
