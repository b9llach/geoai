"""Rank sigma schedules by training ONLY the heads on cached features.

The backbone is frozen and its output cached once, so a variant costs seconds
instead of 27 hours. That buys a ranking, not a verdict: the backbone can't
reorganise its representation here, so this measures how much the *existing*
features can be decoded under each schedule. A schedule that wins here is worth
a full fine-tune; one that loses here almost certainly isn't worth GPU-weeks.

Heads are re-initialised from scratch every run so no variant inherits an
advantage from the shipped weights.

    .venv/bin/python scripts/sigma_harness.py --train-npz .../train_features_60k.npz
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import typer

from geoai.stage1.cells import CellVocab
from geoai.stage1.loss import (
    DEFAULT_SIGMAS_KM, GEOMETRIC_SIGMAS_KM, annealed_sigmas, hierarchical_loss,
)

app = typer.Typer(add_completion=False)
R = 6371.0


def hav_km(a_lat, a_lng, b_lat, b_lng):
    p = math.pi / 180.0
    la1, la2 = a_lat * p, b_lat * p
    d = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((b_lng - a_lng) * p / 2) ** 2
    return 2 * R * np.arcsin(np.minimum(1.0, np.sqrt(d)))


class Heads(nn.Module):
    """Exactly the head stack from model.py, detached from the backbone."""

    def __init__(self, cells: CellVocab, levels, proj_dim=1024, cond_dim=256):
        super().__init__()
        self.levels = list(levels)
        self.heads = nn.ModuleList()
        self.cell_embeds = nn.ModuleList()
        prev = 0
        for i, lvl in enumerate(self.levels):
            self.heads.append(nn.Linear(proj_dim + prev, cells.vocab_size(lvl)))
            if i < len(self.levels) - 1:
                self.cell_embeds.append(nn.Embedding(cells.vocab_size(lvl), cond_dim))
                prev = cond_dim

    def forward(self, feat, teacher_forcing=None):
        out, prev = {}, None
        last = len(self.levels) - 1
        for i, lvl in enumerate(self.levels):
            x = feat if prev is None else torch.cat([feat, prev], dim=-1)
            logits = self.heads[i](x)
            out[lvl] = logits
            if i == last:
                break
            if teacher_forcing is not None and lvl in teacher_forcing:
                tf = teacher_forcing[lvl].clone()
                bad = tf < 0
                if bad.any():
                    tf[bad] = logits[bad].argmax(-1)
                prev = self.cell_embeds[i](tf)
            else:
                prev = self.cell_embeds[i](logits.argmax(-1))
        return out


def load(npz):
    z = np.load(npz, allow_pickle=True)
    return (z["features"].astype(np.float32), z["lat"].astype(np.float64),
            z["lng"].astype(np.float64))


@app.command()
def main(
    train_npz: Path = typer.Option("/data/geolocation/ops/train_features_60k.npz"),
    val_npz: Path = typer.Option("/data/geolocation/ops/val_features.npz"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    epochs: int = typer.Option(12),
    bs: int = typer.Option(512),
    lr: float = typer.Option(3e-4),
    device: str = typer.Option("cuda:1"),
    out: Path = typer.Option("/data/geolocation/ops/sigma_harness.json"),
) -> None:
    dev = torch.device(device)
    cells = CellVocab.from_parquet(path=cells_parquet)
    levels = list(cells.levels)

    Xtr, latr, lntr = load(train_npz)
    Xva, lava, lnva = load(val_npz)
    print(f"train {Xtr.shape}  val {Xva.shape}  levels {levels}", flush=True)

    cent = {lvl: cells.centroids_tensor(lvl, device=dev).float() for lvl in levels}

    # CellVocab keys on the S2 id string, so derive ids from coordinates.
    from geoai.processing.s2_cells import s2_cells_for_point
    print("mapping coords -> cell indices ...", flush=True)
    idx_np = {lvl: np.empty(len(latr), dtype=np.int64) for lvl in levels}
    for i, (la, ln) in enumerate(zip(latr, lntr)):
        cid = s2_cells_for_point(la, ln)
        for lvl in levels:
            idx_np[lvl][i] = cells.index(lvl, str(cid[lvl]))
    idx_tr = {lvl: torch.tensor(idx_np[lvl], device=dev) for lvl in levels}
    # Keep rows pruned at a FINE level: hierarchical_loss already masks
    # PRUNED_LABEL per level, and L12's vocabulary covers only ~15% of
    # locations, so requiring all four levels would discard 85% of the data.
    # Require only the coarse levels the model can always name.
    keep = torch.ones(len(latr), dtype=torch.bool, device=dev)
    for lvl in levels[:3]:
        keep &= idx_tr[lvl] >= 0
    for lvl in levels:
        cov = float((idx_tr[lvl] >= 0).float().mean())
        print(f"  L{lvl:<2} vocab coverage {cov*100:5.1f}%", flush=True)
    print(f"  usable train rows: {int(keep.sum()):,} / {len(latr):,}", flush=True)

    Xtr_t = torch.tensor(Xtr, device=dev)[keep]
    ll_tr = torch.tensor(np.stack([latr, lntr], 1), dtype=torch.float32, device=dev)[keep]
    idx_tr = {lvl: idx_tr[lvl][keep] for lvl in levels}
    Xva_t = torch.tensor(Xva, device=dev)
    fine = levels[-1]
    cva = cent[fine].cpu().numpy()

    VARIANTS = {
        "current (flat)": lambda p: DEFAULT_SIGMAS_KM,
        "geometric (flat)": lambda p: GEOMETRIC_SIGMAS_KM,
        "annealed -> geometric": lambda p: annealed_sigmas(p),
    }

    results = {}
    for name, sched in VARIANTS.items():
        torch.manual_seed(0)
        net = Heads(cells, levels).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        n = len(Xtr_t)
        steps = max(1, n // bs) * epochs
        t0, k = time.time(), 0
        for ep in range(epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n - bs + 1, bs):
                b = perm[i:i + bs]
                sig = sched(k / steps)
                logits = net(Xtr_t[b], teacher_forcing={l: idx_tr[l][b] for l in levels})
                loss, _ = hierarchical_loss(
                    logits, ll_tr[b], {l: idx_tr[l][b] for l in levels}, cent, sigmas_km=sig)
                opt.zero_grad(); loss.backward(); opt.step()
                k += 1

        net.eval()
        with torch.no_grad():
            pred = net(Xva_t)[fine].argmax(-1).cpu().numpy()
        pl, pn = cva[pred, 0], cva[pred, 1]
        err = hav_km(lava, lnva, pl, pn)
        med = float(np.median(err))
        results[name] = {
            "median_km": med, "mean_km": float(err.mean()),
            "p25_km": float(np.percentile(err, 25)),
            "at25km": float((err <= 25).mean()), "at100km": float((err <= 100).mean()),
            "train_s": round(time.time() - t0, 1),
        }
        print(f"  {name:24} median {med:8.2f} km   <=25km {results[name]['at25km']*100:5.1f}%"
              f"   <=100km {results[name]['at100km']*100:5.1f}%   ({results[name]['train_s']}s)",
              flush=True)

    json.dump(results, open(out, "w"), indent=1)
    base = results["current (flat)"]["median_km"]
    print(f"\nvs current flat schedule:")
    for k2, v in results.items():
        if k2 == "current (flat)":
            continue
        d = (v["median_km"] - base) / base * 100
        print(f"  {k2:24} {d:+6.1f}%  ({base:.2f} -> {v['median_km']:.2f} km)")
    print(f"\n-> {out}")
    print("\nHEADS-ONLY on frozen features: a ranking signal, not a final result.")


if __name__ == "__main__":
    app()
