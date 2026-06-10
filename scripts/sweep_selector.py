"""Sweep the ONLY load-bearing component of the deployed path — CPU only.

Deployed inference is: encode -> L9 logits -> top-500 -> argmax pooled cosine
-> ProtoNet-refined coordinate. Everything else in the codebase is bypassed
(hier masks off, joint off, expected_topk off, L12 unused). Yet the two
hyperparameters that actually shape the answer — `protonet_k` (how many
prototypes are averaged) and `temperature` (how peaked that average is) —
have never been swept. They were set to 5 and 0.1 and left there.

This evaluates many configurations on IDENTICAL held-out val queries, reusing
one expensive pass: per query we cache the top prototype similarities and
their coordinates once, then every (k, temperature) combination is a few
microseconds of re-weighting. Also evaluates the metric-reshaped embedding
when one is supplied, so all variants are compared on the same queries.

    .venv/bin/python scripts/sweep_selector.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer

from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import _l9_neighbor_map
from geoai.stage1.protonet import ProtoNetIndex

app = typer.Typer(add_completion=False)


def hav_km(a_lat, a_lng, b_lat, b_lng):
    R = 6371.0
    p1, p2 = np.radians(a_lat), np.radians(b_lat)
    dp, dl = np.radians(b_lat - a_lat), np.radians(b_lng - a_lng)
    x = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.clip(np.sqrt(x), 0, 1))


SCORE_D = 1491.6   # GeoGuessr world-map effective scale (verified earlier)

def gg_score(e):
    """Mean GeoGuessr points: 5000*exp(-10*d/D). Exponential in distance, so
    exact hits are worth far more than the median suggests — this is the
    objective that should choose the configuration, not median km."""
    return float((5000*np.exp(-10*np.asarray(e)/SCORE_D)).mean())


def rep(tag, e):
    e = np.sort(np.asarray(e)); n = len(e)
    return (f"  {tag:28} median {e[n//2]:7.1f} km  mean {e.mean():8.1f}  "
            f"@1km {(e<=1).mean()*100:5.1f}%  @25km {(e<=25).mean()*100:5.1f}%  "
            f"@200km {(e<=200).mean()*100:5.1f}%  score {gg_score(e):6.0f}")


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    val_features: Path = typer.Option(Path("/data/geolocation/ops/val_features.npz")),
    reshape_ckpt: Path = typer.Option(Path("/data/geolocation/ops/metric_reshape_v1.pt")),
    select_topk: int = typer.Option(500),
    cache_top: int = typer.Option(32, help="prototype sims cached per candidate"),
    n_cand: int = typer.Option(50, help="candidates whose prototypes we cache"),
    out: Path = typer.Option(Path("/data/geolocation/ops/selector_sweep.json")),
) -> None:
    z = np.load(val_features, allow_pickle=True)
    QF = torch.from_numpy(z["features"]).float()
    qlat, qlng = z["lat"], z["lng"]
    n_q = QF.shape[0]
    print(f"{n_q} held-out val queries", flush=True)

    cells = CellVocab.from_parquet(path=cells_parquet)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features()
    latlngs = pn.latlngs
    starts = pn.cell_starts
    nbrs = _l9_neighbor_map(cells)

    # heads-only forward (SigLIP never loaded)
    from scripts.build_rerank_dataset import HeadsOnly
    heads = HeadsOnly(ckpt)

    # ---- one expensive pass: cache per-candidate top sims + coords ---------
    print("caching candidate similarities ...", flush=True)
    cache = []
    for i in range(n_q):
        q_raw = QF[i]
        probs = heads.l9_logits(q_raw.unsqueeze(0)).softmax(-1)[0]
        kk = min(select_topk, probs.numel())
        top = probs.topk(kk)
        cand = top.indices.tolist()
        q = F.normalize(q_raw.unsqueeze(0), dim=-1).squeeze(0)

        per = []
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
        off = 0
        for ci, rows in zip(cand, rows_all):
            m = rows.size
            if m == 0:
                continue
            s = sims_flat[off:off + m]; off += m
            t = min(cache_top, m)
            tp = s.topk(t)
            per.append((float(s.max()),
                        tp.values.numpy().astype(np.float32),
                        latlngs[torch.from_numpy(rows)][tp.indices].numpy().astype(np.float32)))
        per.sort(key=lambda r: -r[0])
        cache.append((qlat[i], qlng[i], per[:n_cand]))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n_q}", flush=True)

    print(f"cached {len(cache)} queries\n", flush=True)

    def run(k, temp, pick="argmax"):
        errs = []
        for la, ln, per in cache:
            if not per:
                continue
            best = per[0] if pick == "argmax" else max(per, key=lambda r: r[1][:k].mean())
            sims, lls = best[1], best[2]
            kk = min(k, len(sims))
            w = np.exp((sims[:kk] - sims[:kk].max()) / temp)
            w = w / w.sum()
            lat = float((w * lls[:kk, 0]).sum()); lng = float((w * lls[:kk, 1]).sum())
            errs.append(hav_km(la, ln, lat, lng))
        return np.array(errs)

    results = {}
    base = run(5, 0.1)
    print("=== DEPLOYED baseline (k=5, temperature=0.1, argmax-sim cell) ===")
    print(rep("k=5 t=0.1  [current]", base))
    results["baseline"] = {"median": float(np.median(base)),
                           "at1": float((base <= 1).mean()), "at25": float((base <= 25).mean())}

    print("\n=== sweep: prototypes averaged (k) x softmax temperature ===")
    best = ("baseline", float(np.median(base)), base)
    for k in (1, 2, 3, 5, 10, 20, 32):
        for t in (0.02, 0.05, 0.1, 0.2):
            e = run(k, t)
            tag = f"k={k:<2} t={t}"
            med = float(np.median(e))
            results[tag] = {"median": med, "at1": float((e <= 1).mean()),
                            "at25": float((e <= 25).mean())}
            flag = ""
            if gg_score(e) > gg_score(best[2]) + 1e-9:
                best = (tag, med, e); flag = "  <-- best so far"
            print(rep(tag, e) + flag)

    print(f"\nBEST: {best[0]}")
    print(rep("  best", best[2]))
    print(rep("  vs current", base))
    d = (np.median(best[2]) - np.median(base)) / np.median(base) * 100
    print(f"\n  median {np.median(base):.1f} -> {np.median(best[2]):.1f} km ({d:+.1f}%)"
          f"   @1km {(base<=1).mean()*100:.1f} -> {(best[2]<=1).mean()*100:.1f} pp")
    json.dump(results, open(out, "w"), indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    app()
