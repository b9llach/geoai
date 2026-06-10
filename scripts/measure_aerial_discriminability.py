"""Would aerial fusion actually help? — CPU only, no training.

The NeurIPS 2025 continent-scale work fuses a satellite embedding into each
cell code (z_cell = k*z_prototype + z_aerial) and credits it with rescuing
sparse rural coverage — our exact failure mode. A faithful implementation
needs a cross-view encoder trained to align ground queries with overhead
tiles, i.e. a GPU. Before spending that, this answers the prerequisite
question:

    do locations our GROUND model confuses also look alike FROM ABOVE?

If confusable pairs are as distinguishable from orbit as random pairs, aerial
imagery carries the information the ground view lacks and fusion has real
headroom. If they look as similar from above as genuinely co-located places
do, no amount of cross-view training will separate them.

Three groups, same measurement (cosine similarity of satellite-tile
embeddings from a pretrained SigLIP2 tower):
    confusable  — cell pairs with HIGH ground-feature similarity but far apart
    random      — unrelated pairs (upper bound on separability)
    nearby      — pairs <1 km apart (lower bound: genuinely the same area)

    .venv/bin/python scripts/measure_aerial_discriminability.py --n-pairs 40
"""
from __future__ import annotations

import io
import json
import math
import random
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer
from PIL import Image

app = typer.Typer(add_completion=False)

TILE = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
        "MapServer/tile/{z}/{y}/{x}")
UA = {"User-Agent": "Mozilla/5.0"}


def deg2tile(lat, lon, z):
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(math.radians(lat)) +
                            1 / math.cos(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def fetch_tile(lat, lng, z=17, retries=2):
    x, y = deg2tile(lat, lng, z)
    url = TILE.format(z=z, x=x, y=y)
    for _ in range(retries):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                       timeout=20).read()
            im = Image.open(io.BytesIO(b)).convert("RGB")
            # Reject blank/ocean/no-data tiles — near-uniform, no information.
            a = np.asarray(im, dtype=np.float32)
            if a.std() < 6.0:
                return None
            return im
        except Exception:
            continue
    return None


def hav_km(a, b, c, d):
    R = 6371.0
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = math.radians(c - a), math.radians(d - b)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(x)))


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    n_pairs: int = typer.Option(40, help="pairs per group"),
    zoom: int = typer.Option(17),
    far_km: float = typer.Option(300.0, help="'far apart' for a confusable pair"),
    sim_hi: float = typer.Option(0.80, help="ground-feature sim making a pair confusable"),
    out: Path = typer.Option(Path("/data/geolocation/ops/aerial_discriminability.json")),
    seed: int = typer.Option(5),
) -> None:
    from geoai.stage1.protonet import ProtoNetIndex
    from transformers import AutoModel
    from torchvision import transforms

    print("loading index ...", flush=True)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features()
    ll = pn.latlngs.numpy()
    N = ll.shape[0]

    print("loading pretrained SigLIP2 vision tower (aerial encoder) ...", flush=True)
    # Deliberately the PRETRAINED tower, not our finetuned one: ours is tuned on
    # ground panoramas and would be out of distribution on overhead imagery.
    full = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384")
    tower = full.vision_model.eval()
    tx = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor(),
                             transforms.Normalize((0.5,) * 3, (0.5,) * 3)])

    @torch.no_grad()
    def embed(im):
        o = tower(pixel_values=tx(im).unsqueeze(0))
        v = o.pooler_output if getattr(o, "pooler_output", None) is not None \
            else o.last_hidden_state.mean(1)
        return F.normalize(v.float(), dim=-1).squeeze(0)

    rng = np.random.default_rng(seed)
    random.seed(seed)

    # ---- build the three pair groups -------------------------------------
    print("finding confusable pairs (high ground sim, far apart) ...", flush=True)
    probe = rng.choice(N, size=20000, replace=False)
    P = norm[torch.from_numpy(probe)].float()
    confus, near, rand = [], [], []
    tries = 0
    while len(confus) < n_pairs and tries < 4000:
        tries += 1
        a = int(rng.integers(N))
        q = norm[a].float()
        sims = (P @ q).numpy()
        order = np.argsort(-sims)[1:60]
        for j in order:
            b = int(probe[j])
            d = hav_km(ll[a, 0], ll[a, 1], ll[b, 0], ll[b, 1])
            if d >= far_km and sims[j] >= sim_hi:
                confus.append((a, b, float(sims[j]), d))
                break
    print(f"  {len(confus)} confusable pairs (ground sim >= {sim_hi}, >= {far_km} km apart)")

    while len(near) < n_pairs:
        a = int(rng.integers(N))
        q = norm[a].float()
        sims = (P @ q).numpy()
        for j in np.argsort(-sims)[:80]:
            b = int(probe[j])
            d = hav_km(ll[a, 0], ll[a, 1], ll[b, 0], ll[b, 1])
            if 0.02 < d < 1.0:
                near.append((a, b, float(sims[j]), d)); break
        else:
            continue
    while len(rand) < n_pairs:
        a, b = int(rng.integers(N)), int(rng.integers(N))
        d = hav_km(ll[a, 0], ll[a, 1], ll[b, 0], ll[b, 1])
        if d > 2000:
            s = float(norm[a].float() @ norm[b].float())
            rand.append((a, b, s, d))

    groups = {"confusable": confus, "nearby(<1km)": near, "random(>2000km)": rand}
    results = {}
    for name, pairs in groups.items():
        aer, gnd, ok = [], [], 0
        for a, b, gs, d in pairs:
            ta = fetch_tile(float(ll[a, 0]), float(ll[a, 1]), zoom)
            tb = fetch_tile(float(ll[b, 0]), float(ll[b, 1]), zoom)
            if ta is None or tb is None:
                continue
            aer.append(float(embed(ta) @ embed(tb))); gnd.append(gs); ok += 1
        if not aer:
            continue
        results[name] = {"n": ok, "aerial_sim_median": float(np.median(aer)),
                         "aerial_sim_mean": float(np.mean(aer)),
                         "ground_sim_median": float(np.median(gnd))}
        print(f"  {name:16} n={ok:3}  ground sim {np.median(gnd):.3f}   "
              f"AERIAL sim {np.median(aer):.3f}", flush=True)

    json.dump(results, open(out, "w"), indent=1)
    if {"confusable", "nearby(<1km)", "random(>2000km)"} <= set(results):
        c = results["confusable"]["aerial_sim_median"]
        nb = results["nearby(<1km)"]["aerial_sim_median"]
        rd = results["random(>2000km)"]["aerial_sim_median"]
        # Where does the confusable group sit between "same place" and "unrelated"?
        pos = (c - rd) / (nb - rd) if abs(nb - rd) > 1e-6 else float("nan")
        print(f"\nconfusable pairs sit {pos*100:.0f}% of the way from RANDOM({rd:.3f}) "
              f"to NEARBY({nb:.3f}) in aerial space")
        print("  ~0%  => from above they look unrelated -> aerial fusion has real headroom")
        print("  ~100% => they look co-located from above too -> fusion cannot separate them")
    print(f"\n-> {out}")


if __name__ == "__main__":
    app()
