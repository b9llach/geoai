"""Semivariogram-based hard-negative weights (item #6) — CPU ONLY.

Follows arXiv 2509.21573. A semivariogram is the geostatistics tool for
spatial autocorrelation: bin pairs of points by geographic separation h and
plot the mean dissimilarity gamma(h). Under Tobler's law, gamma rises with h
— near things look alike, distant things do not.

The useful signal is where that BREAKS: pairs that are geographically far but
visually near. Those are the look-alikes the encoder cannot separate, i.e.
genuine hard negatives. We measure, per country, how often its panos violate
the expected curve, and turn that into the per-country sampling multipliers
that `train.py --hardneg-weights-path` already consumes.

Runs off the ProtoNet index (cached features + coordinates), so no GPU and no
re-encoding.

    .venv/bin/python scripts/build_semivariogram_hardnegs.py
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer

from geoai.stage1.cells import CellVocab
from geoai.stage1.protonet import ProtoNetIndex

app = typer.Typer(add_completion=False)

# Log-spaced separation bins in km. The interesting violations live in the
# far bins (>500 km) where visual similarity should have decayed to noise.
BIN_EDGES_KM = (0, 1, 5, 25, 100, 500, 2000, 8000, 20100)


def _haversine_km_vec(lat1, lng1, lat2, lng2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lng2 - lng1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.clip(np.sqrt(a), 0, 1))


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    db: Path = typer.Option("/data/geolocation/processed/metadata.db"),
    out: Path = typer.Option(Path("/data/geolocation/ops/hardneg_weights.json")),
    curve_out: Path = typer.Option(Path("/data/geolocation/ops/semivariogram.json")),
    n_anchors: int = typer.Option(4000, help="anchor prototypes"),
    n_probe: int = typer.Option(20000, help="random partners compared per anchor batch"),
    far_km: float = typer.Option(500.0, help="'geographically distant' threshold"),
    max_weight: float = typer.Option(3.0, help="cap on a country's multiplier"),
    seed: int = typer.Option(11),
) -> None:
    print("loading index (CPU) ...", flush=True)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features()
    latlngs = pn.latlngs.numpy()
    N = norm.shape[0]
    print(f"  {pn}", flush=True)

    cells = CellVocab.from_parquet(path=cells_parquet)
    # prototype row -> L9 cell -> centroid, then centroid -> country via GADM is
    # expensive; instead use the DB's country per pano coordinate grid. Cheap
    # proxy: bucket coordinates at 0.1 deg and look up the modal country.
    con = sqlite3.connect(str(db))
    grid_cc: dict[tuple[int, int], str] = {}
    for la, ln, cc in con.execute(
        "SELECT lat, lng, country_code FROM panos WHERE country_code IS NOT NULL"
    ):
        if la is None:
            continue
        grid_cc.setdefault((int(la * 10), int(ln * 10)), cc)
    print(f"  country grid: {len(grid_cc):,} cells", flush=True)

    def cc_at(la: float, ln: float):
        return grid_cc.get((int(la * 10), int(ln * 10)))

    rng = np.random.default_rng(seed)
    anchors = rng.choice(N, size=min(n_anchors, N), replace=False)
    probes = rng.choice(N, size=min(n_probe, N), replace=False)
    P = norm[torch.from_numpy(probes)].float()
    P = F.normalize(P, dim=-1)
    p_lat, p_lng = latlngs[probes, 0], latlngs[probes, 1]

    # gamma(h): mean visual dissimilarity (1 - cosine) per separation bin
    sums = np.zeros(len(BIN_EDGES_KM) - 1)
    cnts = np.zeros(len(BIN_EDGES_KM) - 1, dtype=np.int64)
    # Per-anchor confusability: how similar is the BEST distant look-alike,
    # relative to the anchor's own near-field similarity. A binary
    # "sims >= near_median" count collapses to ~0 for every country (measured:
    # gamma is ~0.996 beyond 8000 km, so far-field similarity is genuinely
    # rare), so we use this continuous margin instead — it always yields a
    # usable spread to rank countries by.
    conf = defaultdict(list)     # country -> [confusability per anchor]
    t0 = time.time()

    for i, a in enumerate(anchors):
        q = F.normalize(norm[a].float().unsqueeze(0), dim=-1).squeeze(0)
        sims = (P @ q).numpy()                       # [n_probe]
        d = _haversine_km_vec(latlngs[a, 0], latlngs[a, 1], p_lat, p_lng)
        gamma = 1.0 - sims
        idx = np.digitize(d, BIN_EDGES_KM) - 1
        ok = (idx >= 0) & (idx < len(cnts))
        np.add.at(sums, idx[ok], gamma[ok])
        np.add.at(cnts, idx[ok], 1)

        acc = cc_at(latlngs[a, 0], latlngs[a, 1])
        if acc:
            far = d >= far_km
            if far.sum() >= 10:
                far_sims = np.sort(sims[far])[::-1]
                far_top = float(far_sims[:10].mean())   # best distant look-alikes
                near = d < 100
                # Reference = how similar the anchor's OWN neighbourhood looks.
                # A distinctive place has a big gap between near and far; a
                # generic one (rural Japan) has almost none.
                ref = float(np.percentile(sims[near], 75)) if near.sum() >= 5 else 1.0
                conf[acc].append(far_top - ref)         # higher = more confusable

        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(anchors)}  {(time.time()-t0)/(i+1)*1000:.0f} ms/anchor",
                  flush=True)

    gamma_curve = [
        {"bin_km": [BIN_EDGES_KM[j], BIN_EDGES_KM[j + 1]],
         "gamma": (sums[j] / cnts[j]) if cnts[j] else None,
         "pairs": int(cnts[j])}
        for j in range(len(cnts))
    ]
    json.dump(gamma_curve, open(curve_out, "w"), indent=1)
    print("\n=== semivariogram: mean (1 - cosine) by separation ===")
    for row in gamma_curve:
        if row["gamma"] is not None:
            lo, hi = row["bin_km"]
            print(f"  {lo:>6}-{hi:<6} km  gamma={row['gamma']:.4f}  n={row['pairs']:,}")

    # violation rate -> multiplier. Countries whose panos look like distant
    # places get oversampled so the encoder sees more of them per epoch.
    rates = {cc: float(np.mean(v)) for cc, v in conf.items() if len(v) >= 5}
    if not rates:
        print("\nnot enough anchors per country — raise --n-anchors")
        raise typer.Exit(1)
    # Map the confusability margin onto [1, max_weight] by rank: the most
    # confusable country gets max_weight, the median gets 1.0. Rank-based so a
    # single outlier can't distort the scale.
    order = sorted(rates.items(), key=lambda kv: kv[1])        # least -> most
    n_r = len(order)
    weights: dict[str, float] = {}
    for i, (cc, _) in enumerate(order):
        pct = i / max(n_r - 1, 1)                              # 0..1
        w = 1.0 if pct <= 0.5 else 1.0 + (pct - 0.5) / 0.5 * (max_weight - 1.0)
        weights[cc] = round(float(w), 3)
    json.dump(weights, open(out, "w"), indent=1)

    top = sorted(rates.items(), key=lambda kv: -kv[1])[:15]
    print(f"\n=== most confusable countries (distant look-alike margin) ===")
    for cc, r in top:
        print(f"  {cc}  margin={r:+.4f}  weight={weights[cc]}  n={len(conf[cc])}")
    print(f"\nwrote {len(weights)} weights -> {out}")
    print(f"feed to training with:  --hardneg-weights-path {out}")
    print(f"total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    app()
