"""Does the selector want DIFFERENT settings in different regions? — CPU only.

The cheapest possible test of "would specialisation help?". Rather than
training one model per country (which would fragment 2.39M panos into pools of
8-20k and destroy cross-country transfer), this asks whether even the two
selector hyperparameters — how many prototypes to average (k) and how peaked
that average is (temperature) — have region-dependent optima.

If a single global (k, t) is best everywhere, specialisation has nothing to
grab onto at this level. If regions genuinely differ, that is evidence the
deeper idea is worth pursuing, obtained for free.

Regions are chosen to reflect the failure modes the deep eval identified, not
geography for its own sake:
    europe_dense   small adjacent states, harmonised signage, border confusion
    ambiguity      JPN/USA/IND/THA/KOR — high ProtoNet sim, high local error
    data_starved   PHL/IDN/COL/MYS/... — low sim, sparse coverage
    other          everything else

    .venv/bin/python -m scripts.sweep_selector_by_region
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer

from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import _l9_neighbor_map
from geoai.stage1.protonet import ProtoNetIndex

app = typer.Typer(add_completion=False)

EUROPE_DENSE = {"FRA", "DEU", "POL", "AUT", "SVK", "CZE", "HUN", "ITA", "CHE",
                "BEL", "NLD", "LUX", "DNK", "SVN", "HRV", "EST", "LVA", "LTU"}
AMBIGUITY = {"JPN", "USA", "IND", "THA", "KOR", "NPL", "FIN", "SWE", "BGD"}
DATA_STARVED = {"PHL", "IDN", "COL", "MYS", "TUR", "VNM", "BRA", "MEX", "PER"}
SCORE_D = 1491.6


def hav_km(a, b, c, d):
    R = 6371.0
    p1, p2 = np.radians(a), np.radians(c)
    dp, dl = np.radians(c - a), np.radians(d - b)
    x = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.clip(np.sqrt(x), 0, 1))


def region_of(cc: str) -> str:
    if cc in EUROPE_DENSE:
        return "europe_dense"
    if cc in AMBIGUITY:
        return "ambiguity"
    if cc in DATA_STARVED:
        return "data_starved"
    return "other"


def score(e):
    return float((5000 * np.exp(-10 * np.asarray(e) / SCORE_D)).mean())


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    val_features: Path = typer.Option(Path("/data/geolocation/ops/val_features.npz")),
    select_topk: int = typer.Option(500),
    cache_top: int = typer.Option(32),
    out: Path = typer.Option(Path("/data/geolocation/ops/selector_by_region.json")),
) -> None:
    z = np.load(val_features, allow_pickle=True)
    QF = torch.from_numpy(z["features"]).float()
    qlat, qlng, qcc = z["lat"], z["lng"], z["country"]
    print(f"{QF.shape[0]} held-out queries", flush=True)

    cells = CellVocab.from_parquet(path=cells_parquet)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features(); latlngs = pn.latlngs; starts = pn.cell_starts
    nbrs = _l9_neighbor_map(cells)
    from scripts.build_rerank_dataset import HeadsOnly
    heads = HeadsOnly(ckpt)

    cache = []
    for i in range(QF.shape[0]):
        q_raw = QF[i]
        probs = heads.l9_logits(q_raw.unsqueeze(0)).softmax(-1)[0]
        cand = probs.topk(min(select_topk, probs.numel())).indices.tolist()
        q = F.normalize(q_raw.unsqueeze(0), dim=-1).squeeze(0)
        rows_all = []
        for ci in cand:
            segs = []
            for g in [ci] + list(nbrs[ci]):
                a, b = int(starts[g]), int(starts[g + 1])
                if b > a:
                    segs.append(np.arange(a, b, dtype=np.int64))
            rows_all.append(np.concatenate(segs) if segs else np.empty(0, np.int64))
        flat = [r for r in rows_all if r.size]
        if not flat:
            continue
        cat = np.concatenate(flat)
        uniq, inv = np.unique(cat, return_inverse=True)
        sims_u = norm[torch.from_numpy(uniq)].float() @ q
        sims_flat = sims_u[torch.from_numpy(inv)]
        off = 0; per = []
        for rws in rows_all:
            m = rws.size
            if m == 0:
                continue
            s = sims_flat[off:off + m]; off += m
            t = min(cache_top, m)
            tp = s.topk(t)
            per.append((float(s.max()), tp.values.numpy().astype(np.float32),
                        latlngs[torch.from_numpy(rws)][tp.indices].numpy().astype(np.float32)))
        per.sort(key=lambda r: -r[0])
        cache.append((qlat[i], qlng[i], region_of(str(qcc[i])), per[:50]))
        if (i + 1) % 250 == 0:
            print(f"  {i+1}", flush=True)
    print(f"cached {len(cache)}\n", flush=True)

    def err_for(entry, k, temp):
        _, _, _, per = entry
        sims, lls = per[0][1], per[0][2]
        kk = min(k, len(sims))
        w = np.exp((sims[:kk] - sims[:kk].max()) / temp)
        w /= w.sum()
        return hav_km(entry[0], entry[1],
                      float((w * lls[:kk, 0]).sum()), float((w * lls[:kk, 1]).sum()))

    by_region = defaultdict(list)
    for e in cache:
        by_region[e[2]].append(e)

    KS = (1, 2, 3, 5, 8, 12)
    TS = (0.02, 0.05, 0.1)
    results = {}
    print(f"{'region':<15}{'n':>5}  best(k,t)      score   |  global k=2 t=0.02   delta")
    global_best = {}
    for region, entries in sorted(by_region.items(), key=lambda kv: -len(kv[1])):
        best = None
        for k in KS:
            for t in TS:
                e = np.array([err_for(x, k, t) for x in entries])
                s = score(e)
                if best is None or s > best[2]:
                    best = (k, t, s, e)
        g = np.array([err_for(x, 2, 0.02) for x in entries])
        gs = score(g)
        results[region] = {"n": len(entries), "best_k": best[0], "best_t": best[1],
                           "best_score": best[2], "global_score": gs,
                           "best_median": float(np.median(best[3])),
                           "global_median": float(np.median(g))}
        print(f"{region:<15}{len(entries):>5}  k={best[0]:<2} t={best[1]:<5}  "
              f"{best[2]:7.0f}   |   {gs:7.0f}        {best[2]-gs:+6.0f}")
        global_best[region] = (best[0], best[1])

    # What would per-region tuning actually buy end-to-end?
    all_g = np.array([err_for(x, 2, 0.02) for x in cache])
    all_r = np.array([err_for(x, *global_best[x[2]]) for x in cache])
    print(f"\nWHOLE SET (n={len(cache)}):")
    print(f"  one global setting (k=2,t=0.02) : median {np.median(all_g):6.1f} km  score {score(all_g):.0f}")
    print(f"  per-region settings             : median {np.median(all_r):6.1f} km  score {score(all_r):.0f}")
    print(f"  gain from specialising          : {score(all_r)-score(all_g):+.0f} points / 5000")
    print("\n  NOTE: per-region settings are chosen ON this same set, so this is an")
    print("  OPTIMISTIC upper bound (no held-out split for the region choice).")
    json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    app()
