"""Assert the inference feature path reproduces the TRAINING features exactly.

The reranker's weights are only meaningful if `compute_candidate_stats` +
`make_shortlist` (used at serve time) produce the same 12 numbers per candidate
that `build_rerank_dataset.py` produced while training. This replays specific
stored queries through the shared inference path and diffs against the saved
matrix, so a refactor can never silently desynchronise them.

    .venv/bin/python scripts/verify_rerank_parity.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import typer

from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import _l9_neighbor_map
from geoai.stage1.protonet import ProtoNetIndex
from geoai.stage1.rerank import (
    build_feature_matrix, compute_candidate_stats, make_shortlist,
)
from scripts.build_rerank_dataset import HeadsOnly

app = typer.Typer(add_completion=False)


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    data: Path = typer.Option(Path("/data/geolocation/ops/rerank_data.npz")),
    n_check: int = typer.Option(12),
    prob_topk: int = typer.Option(500),
    shortlist: int = typer.Option(50),
    tol: float = typer.Option(1e-4),
) -> None:
    z = np.load(data)
    X = z["X"]
    meta = json.load(open(str(data) + ".meta.json"))
    print(f"dataset {X.shape}, {len(meta)} meta rows")

    cells = CellVocab.from_parquet(path=cells_parquet)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    pn._normalised_features()
    heads = HeadsOnly(ckpt)
    nbrs = _l9_neighbor_map(cells)
    counts9 = cells.counts_tensor(9).numpy()

    worst = 0.0
    fails = 0
    for i in range(min(n_check, len(meta))):
        row = meta[i]["row"]
        q_raw = pn.features[row].float()
        probs = heads.l9_logits(q_raw.unsqueeze(0)).softmax(-1)[0]
        top = probs.topk(min(prob_topk, probs.numel()))
        cand_cells = top.indices.tolist()
        cand_probs = top.values.tolist()

        stats = compute_candidate_stats(
            pn, counts9, q_raw, cand_cells, cand_probs, nbrs,
            exclude_row=row,           # training used leave-one-out
        )
        keep = make_shortlist(stats, cand_cells[0] if cand_cells else None, shortlist)
        got = build_feature_matrix(keep)
        want = X[i][:len(keep)]
        if got.shape != want.shape:
            print(f"  [{i}] SHAPE MISMATCH got {got.shape} want {want.shape}")
            fails += 1
            continue
        d = float(np.abs(got - want).max())
        worst = max(worst, d)
        flag = "ok" if d <= tol else "MISMATCH"
        if d > tol:
            fails += 1
            bad = int(np.abs(got - want).max(axis=0).argmax())
            print(f"  [{i}] {flag} max|diff|={d:.2e} worst feature #{bad}")
        else:
            print(f"  [{i}] {flag} max|diff|={d:.2e}")

    print(f"\nworst diff {worst:.3e} over {min(n_check, len(meta))} queries; "
          f"{fails} failures")
    if fails:
        print("PARITY BROKEN — do not deploy the reranker until this is fixed.")
        raise typer.Exit(1)
    print("PARITY OK — inference features match the training features.")


if __name__ == "__main__":
    app()
