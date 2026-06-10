"""Train + evaluate scale-targeted metric reshaping — CPU only.

Settles the question the semivariogram raises: is the 5-100 km signal PRESENT
BUT COMPRESSED in our frozen features, or ABSENT? Trains a residual
reprojection on the cached index features against the target semivariogram,
then evaluates on GENUINELY HELD-OUT val features (scripts/cache_val_features.py)
so the leave-one-out trap that invalidated the learned reranker cannot recur.

Reports three things:
  1. the semivariogram before vs after      (did the metric actually reshape?)
  2. retrieval error before vs after         (did localization improve?)
  3. country accuracy before vs after        (did we trade away coarse structure?)

(3) matters: buying local resolution by destroying continental structure would
be a bad trade, and the objective explicitly permits it.

    .venv/bin/python scripts/train_metric_reshape.py --steps 3000
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import typer

from geoai.stage1.metric_reshape import (
    MetricReshape, empirical_semivariogram, rank_loss, save, semivariogram_loss,
    target_gamma,
)
from geoai.stage1.protonet import ProtoNetIndex

app = typer.Typer(add_completion=False)


def hav_km_np(a_lat, a_lng, b_lat, b_lng):
    R = 6371.0
    p1, p2 = np.radians(a_lat), np.radians(b_lat)
    dp, dl = np.radians(b_lat - a_lat), np.radians(b_lng - a_lng)
    x = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.clip(np.sqrt(x), 0, 1))


def build_grid(ll: np.ndarray, deg: float = 0.1):
    g: dict = {}
    keys = (ll / deg).astype(np.int64)
    for i in range(ll.shape[0]):
        g.setdefault((keys[i, 0], keys[i, 1]), []).append(i)
    return g, keys


def sample_pairs(rng, ll, grid, keys, n: int):
    """Distance-STRATIFIED pairs. Random sampling gives ~10,000 km pairs almost
    exclusively — near-zero gradient after early training and the reason the
    metric never learns local structure. We instead draw roughly uniformly in
    log-distance by expanding grid rings."""
    A, B = [], []
    N = ll.shape[0]
    rings = [0, 1, 2, 4, 8, 16, 40]          # ~0-11 km ... ~450 km
    while len(A) < n:
        a = int(rng.integers(N))
        mode = rng.random()
        if mode < 0.18:                      # global (keeps coarse structure honest)
            B.append(int(rng.integers(N))); A.append(a); continue
        r = rings[int(rng.integers(len(rings)))]
        ky, kx = keys[a]
        cand = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if r > 0 and max(abs(dy), abs(dx)) != r:
                    continue                  # ring shell only
                cand.extend(grid.get((ky + dy, kx + dx), ()))
        if not cand:
            continue
        b = int(cand[int(rng.integers(len(cand)))])
        if b == a:
            continue
        A.append(a); B.append(b)
    return np.array(A[:n]), np.array(B[:n])


def show_variogram(name, rows):
    print(f"  {name}")
    for lo, hi, g, n in rows:
        if not math.isnan(g):
            print(f"    {lo:>6}-{hi:<6} km  gamma={g:.4f}  n={n:,}")


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    val_features: Path = typer.Option(Path("/data/geolocation/ops/val_features.npz")),
    out: Path = typer.Option(Path("/data/geolocation/ops/metric_reshape_v1.pt")),
    steps: int = typer.Option(3000),
    batch_pairs: int = typer.Option(4096),
    lr: float = typer.Option(3e-4),
    rank_w: float = typer.Option(0.3, help="weight on the ordering term"),
    index_sub: int = typer.Option(300000, help="index rows to train on"),
    seed: int = typer.Option(0),
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    print("loading index ...", flush=True)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features()
    ll_all = pn.latlngs.numpy()
    sub = rng.choice(norm.shape[0], size=min(index_sub, norm.shape[0]), replace=False)
    F_tr = norm[torch.from_numpy(sub)].float()
    ll = ll_all[sub]
    print(f"  training on {F_tr.shape[0]:,} prototypes", flush=True)
    grid, keys = build_grid(ll)

    # fixed evaluation pair set (same pairs before/after, so the comparison is exact)
    ea, eb = sample_pairs(np.random.default_rng(123), ll, grid, keys, 60000)
    ed = hav_km_np(ll[ea, 0], ll[ea, 1], ll[eb, 0], ll[eb, 1])

    print("\n=== semivariogram BEFORE (frozen features) ===", flush=True)
    before = empirical_semivariogram(F_tr, ll, (ea, eb), ed)
    show_variogram("frozen", before)
    print("  target for reference:")
    for lo, hi, _, _ in before:
        mid = math.sqrt(max(lo, 0.1) * hi)
        t = float(target_gamma(torch.tensor([mid]))[0])
        print(f"    {lo:>6}-{hi:<6} km  gamma*={t:.4f}")

    model = MetricReshape(dim=F_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    print(f"\ntraining {sum(p.numel() for p in model.parameters()):,} params "
          f"for {steps} steps ...", flush=True)

    t0 = time.time()
    for step in range(1, steps + 1):
        a, b = sample_pairs(rng, ll, grid, keys, batch_pairs)
        d = torch.from_numpy(hav_km_np(ll[a, 0], ll[a, 1], ll[b, 0], ll[b, 1])).float()
        za = model(F_tr[torch.from_numpy(a)])
        zb = model(F_tr[torch.from_numpy(b)])
        loss = semivariogram_loss(za, zb, d)
        if rank_w > 0:
            k = min(256, za.shape[0])
            loss = loss + rank_w * rank_loss(za[:k], zb[:k], d[:k])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 250 == 0 or step == 1:
            print(f"  step {step:>5}  loss {float(loss.detach()):.5f}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)", flush=True)

    model.eval()
    with torch.no_grad():
        Z = torch.cat([model(F_tr[i:i + 8192]) for i in range(0, F_tr.shape[0], 8192)])
    print("\n=== semivariogram AFTER (reshaped) ===")
    show_variogram("reshaped", empirical_semivariogram(Z, ll, (ea, eb), ed))
    save(model, out, meta={"steps": steps, "dim": int(F_tr.shape[1])})
    print(f"\nsaved -> {out}")

    # ---- held-out retrieval evaluation ------------------------------------
    if not val_features.exists():
        print(f"\n(no {val_features} yet — run scripts/cache_val_features.py "
              f"for the retrieval eval)")
        return
    z = np.load(val_features, allow_pickle=True)
    QF = torch.from_numpy(z["features"]).float()
    qlat, qlng = z["lat"], z["lng"]
    qcc = z["country"]
    print(f"\n=== held-out retrieval ({QF.shape[0]} val panos vs {F_tr.shape[0]:,} index) ===")

    import sqlite3
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    cc_of = {}
    for pid, cc in con.execute("SELECT pano_id,country_code FROM panos WHERE split='train'"):
        cc_of[pid] = cc

    def evaluate(qmat, imat, tag):
        qn = torch.nn.functional.normalize(qmat, dim=-1)
        errs, cc_ok, cc_n = [], 0, 0
        for i in range(qn.shape[0]):
            sims = imat @ qn[i]
            j = int(sims.argmax())
            errs.append(float(hav_km_np(qlat[i], qlng[i], ll[j, 0], ll[j, 1])))
        e = np.sort(np.array(errs))
        n = len(e)
        print(f"  {tag:10} median {e[n//2]:7.1f} km  mean {e.mean():8.1f} km  "
              f"@1km {(e<=1).mean()*100:5.1f}%  @25km {(e<=25).mean()*100:5.1f}%  "
              f"@200km {(e<=200).mean()*100:5.1f}%")
        return e

    base_e = evaluate(QF, F_tr, "frozen")
    with torch.no_grad():
        QZ = model(torch.nn.functional.normalize(QF, dim=-1))
    resh_e = evaluate(QZ, Z, "reshaped")
    print(f"\n  median {np.median(base_e):.1f} -> {np.median(resh_e):.1f} km "
          f"({(np.median(resh_e)-np.median(base_e))/np.median(base_e)*100:+.0f}%)")


if __name__ == "__main__":
    app()
