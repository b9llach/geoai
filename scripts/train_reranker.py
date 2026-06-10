"""Train the learned reranker on cached features — CPU ONLY, minutes not hours.

Items #1 (learned reranker) + #2 (distance-aware ranking loss).

Reports, on a held-out split, the three numbers that matter:
    unlearned  — today's argmax-cosine selector (the bar to beat)
    reranker   — this model's top-1 pick
    oracle     — the best candidate present in the shortlist (the ceiling)

    .venv/bin/python scripts/train_reranker.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import typer

from geoai.stage1.rerank import (
    Reranker, distance_aware_loss, save_reranker, top1_km,
)

app = typer.Typer(add_completion=False)


def report(name: str, km: np.ndarray) -> None:
    k = np.asarray(km)
    print(f"  {name:12} median {np.median(k):7.1f} km   mean {k.mean():8.1f} km   "
          f"@1km {(k<=1).mean()*100:5.1f}%  @25km {(k<=25).mean()*100:5.1f}%  "
          f"@200km {(k<=200).mean()*100:5.1f}%")


@app.command()
def main(
    data: Path = typer.Option(Path("/data/geolocation/ops/rerank_data.npz")),
    out: Path = typer.Option(Path("/data/geolocation/ops/reranker_v1.pt")),
    epochs: int = typer.Option(40),
    batch_size: int = typer.Option(64),
    lr: float = typer.Option(1e-3),
    weight_decay: float = typer.Option(1e-4),
    tau_km: float = typer.Option(25.0, help="distance-aware loss temperature"),
    d_model: int = typer.Option(64),
    n_layers: int = typer.Option(2),
    val_frac: float = typer.Option(0.15),
    seed: int = typer.Option(3),
) -> None:
    torch.manual_seed(seed)
    z = np.load(data)
    X, D, M = z["X"], z["D"], z["M"]
    n = X.shape[0]
    print(f"{n} queries x {X.shape[1]} candidates x {X.shape[2]} features")

    # Feature standardisation over real (unmasked) rows only.
    flat = X[M]
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    Xn = (X - mu) / sd
    Xn[~M] = 0.0

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    va, tr = perm[:n_val], perm[n_val:]

    Xt = torch.from_numpy(Xn).float()
    Dt = torch.from_numpy(D).float()
    Mt = torch.from_numpy(M)

    model = Reranker(d_model=d_model, n_layers=n_layers)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"reranker: {n_par:,} params, {len(tr)} train / {len(va)} val\n")

    # Baselines on the val split. Column 4 == sim_max_pooled (the current rule).
    sim_col = 4
    def unlearned_km(idx: np.ndarray) -> np.ndarray:
        s = np.where(M[idx], X[idx, :, sim_col], -np.inf)
        return D[idx][np.arange(len(idx)), s.argmax(1)]
    def oracle_km(idx: np.ndarray) -> np.ndarray:
        return np.where(M[idx], D[idx], np.inf).min(1)

    best = float("inf")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr)
        tot = 0.0
        for i in range(0, len(tr), batch_size):
            b = tr[i:i + batch_size]
            opt.zero_grad()
            sc = model(Xt[b], Mt[b])
            loss = distance_aware_loss(sc, Dt[b], Mt[b], tau_km=tau_km)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(b)
        sched.step()

        model.eval()
        with torch.no_grad():
            km = top1_km(model(Xt[va], Mt[va]), Dt[va]).numpy()
        med = float(np.median(km))
        if ep % 5 == 0 or ep == 1:
            print(f"  ep {ep:3}  loss {tot/len(tr):.4f}  val median {med:7.1f} km  "
                  f"@25km {(km<=25).mean()*100:.1f}%")
        if med < best:
            best = med
            save_reranker(model, out, meta={
                "mu": mu.tolist(), "sd": sd.tolist(), "tau_km": tau_km,
                "val_median_km": med, "epoch": ep, "n_train": int(len(tr)),
                "shortlist": int(X.shape[1]),
            })

    print(f"\n=== held-out comparison (n={len(va)}) ===")
    report("unlearned", unlearned_km(va))
    with torch.no_grad():
        model.eval()
        report("reranker", top1_km(model(Xt[va], Mt[va]), Dt[va]).numpy())
    report("oracle", oracle_km(va))
    print(f"\nbest val median {best:.1f} km -> {out}   ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    app()
