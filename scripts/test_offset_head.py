"""Can the existing features locate a pano WITHIN its L9 cell?

This is the decisive question for offset regression, and it is answerable today
on frozen cached features. The comparison is against the only honest baseline:
predicting the cell centroid, which is exactly what the model does now.

  centroid baseline   error = distance from true position to cell centroid
  offset head         error = distance to (centroid + predicted offset)

If the head cannot beat the centroid, the within-cell signal is absent from the
representation and offset regression needs a backbone that encodes it — the same
conclusion the reranker/verification/reshaping experiments reached, and worth
knowing before spending GPU-weeks.

Trained and evaluated on DISJOINT panos; the val split is never fitted.

    .venv/bin/python scripts/test_offset_head.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import typer

from geoai.processing.s2_cells import s2_cells_for_point
from geoai.stage1.cells import CellVocab
from geoai.stage1.offset import OffsetHead, from_local_km, offset_loss, to_local_km

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
R = 6371.0


def hav_km(la1, ln1, la2, ln2):
    p = math.pi / 180.0
    a1, a2 = la1 * p, la2 * p
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((ln2 - ln1) * p / 2) ** 2
    return 2 * R * np.arcsin(np.minimum(1.0, np.sqrt(h)))


def pct(a):
    a = np.asarray(a)
    return (f"median {np.median(a):6.2f} km   mean {a.mean():6.2f}   "
            f"<=5km {(a <= 5).mean() * 100:5.1f}%   <=10km {(a <= 10).mean() * 100:5.1f}%")


@app.command()
def main(
    npz: Path = typer.Option("/data/geolocation/ops/train_features_60k.npz"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    level: int = typer.Option(9),
    val_frac: float = typer.Option(0.2),
    epochs: int = typer.Option(40),
    bs: int = typer.Option(256),
    lr: float = typer.Option(3e-4),
    device: str = typer.Option("cuda:1"),
    out: Path = typer.Option("/data/geolocation/ops/offset_head_test.json"),
    seed: int = typer.Option(0),
    split_by: str = typer.Option("pano", help="'pano' (leaky upper bound) or 'cell' (honest)"),
) -> None:
    dev = torch.device(device)
    z = np.load(npz, allow_pickle=True)
    X = z["features"].astype(np.float32)
    lat, lng = z["lat"].astype(np.float64), z["lng"].astype(np.float64)
    cells = CellVocab.from_parquet(path=cells_parquet)
    cent = cells.centroids_tensor(level).numpy()

    idx = np.array([cells.index(level, str(s2_cells_for_point(a, b)[level]))
                    for a, b in zip(lat, lng)])
    ok = idx >= 0
    X, lat, lng, idx = X[ok], lat[ok], lng[ok], idx[ok]
    print(f"{len(X):,} panos with an L{level} cell  ({ok.mean()*100:.1f}% of cache)")

    clat, clng = cent[idx, 0], cent[idx, 1]
    base = hav_km(lat, lng, clat, clng)

    rng = np.random.default_rng(seed)
    if split_by == "cell":
        # Hold out whole cells. Splitting by pano lets a training pano 200 m away
        # leak the answer — our split has no spatial separation (median 805 m to
        # the nearest train pano), so a pano-level number is an upper bound, not
        # a generalisation estimate. With unseen cells the embedding is untrained,
        # so conditioning is dropped and the head must work from the image alone.
        uc = np.unique(idx)
        rng.shuffle(uc)
        vcells = set(uc[:max(1, int(len(uc) * val_frac))].tolist())
        mask = np.array([i in vcells for i in idx])
        va, tr = np.where(mask)[0], np.where(~mask)[0]
        print(f"train {len(tr):,}   val {len(va):,}  "
              f"({len(vcells):,} held-out CELLS, embedding disabled)\n")
    else:
        perm = rng.permutation(len(X))
        nval = int(len(X) * val_frac)
        va, tr = perm[:nval], perm[nval:]
        print(f"train {len(tr):,}   val {len(va):,}  (disjoint panos — LEAKY upper bound)\n")

    Xt = torch.tensor(X, device=dev)
    ll = torch.tensor(np.stack([lat, lng], 1), dtype=torch.float32, device=dev)
    cc = torch.tensor(np.stack([clat, clng], 1), dtype=torch.float32, device=dev)
    # Condition on the cell identity, as the real head would via cell_embeds.
    emb = torch.nn.Embedding(cells.vocab_size(level), 256).to(dev)
    ii = torch.tensor(idx, dtype=torch.long, device=dev)

    torch.manual_seed(seed)
    head = OffsetHead().to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(emb.parameters()),
                            lr=lr, weight_decay=0.01)
    t0 = time.time()
    for ep in range(epochs):
        head.train()
        p = torch.tensor(rng.permutation(len(tr)), device=dev)
        for i in range(0, len(tr) - bs + 1, bs):
            b = torch.tensor(tr, device=dev)[p[i:i + bs]]
            ce = torch.zeros(len(b), 256, device=dev) if split_by == 'cell' else emb(ii[b])
            loss = offset_loss(head(Xt[b], ce), ll[b], cc[b])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep+1:>3}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)", flush=True)

    head.eval()
    vb = torch.tensor(va, device=dev)
    with torch.no_grad():
        cev = torch.zeros(len(vb), 256, device=dev) if split_by == 'cell' else emb(ii[vb])
        off = head(Xt[vb], cev)
        plat, plng = from_local_km(off, cc[vb, 0], cc[vb, 1])
    err = hav_km(lat[va], lng[va], plat.cpu().numpy(), plng.cpu().numpy())
    bl = base[va]

    print(f"\n{'='*74}\nWITHIN-CELL LOCALISATION, L{level}, held-out panos (n={len(va):,})\n{'='*74}")
    print(f"  centroid baseline   {pct(bl)}")
    print(f"  + offset head       {pct(err)}")
    d = (np.median(err) - np.median(bl)) / np.median(bl) * 100
    print(f"\n  median change: {d:+.1f}%")
    mag = np.abs(off.cpu().numpy()).mean()
    print(f"  mean |offset| predicted: {mag:.2f} km "
          f"(0.00 would mean the head learned nothing but the centroid)")

    json.dump({"n_val": int(len(va)), "baseline_median_km": float(np.median(bl)),
               "offset_median_km": float(np.median(err)), "delta_pct": float(d),
               "mean_abs_offset_km": float(mag)}, open(out, "w"), indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    app()
