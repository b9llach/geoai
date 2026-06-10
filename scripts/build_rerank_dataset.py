"""Build reranker training data from the ProtoNet index — CPU ONLY.

The trick that makes this cheap: the ProtoNet index already IS a cache of
1.94M encoded training panos (feature + true lat/lng per prototype). So we
never touch the SigLIP backbone or a GPU. We:

  1. sample prototype rows as QUERIES (their stored lat/lng is the label),
  2. run only the tiny autoregressive HEADS (3 Linears + 2 Embeddings, loaded
     straight out of the safetensors) to get L9 logits,
  3. retrieve the top-500 L9 cells by probability, score each with pooled
     neighbour cosine similarity exactly like the deployed selector,
  4. keep the top-`shortlist` of those BY SIMILARITY as the rerank candidate
     set (the deployed K=500 recall is preserved; the reranker only has to
     reorder a shortlist, which is how retrieve-then-rerank is meant to work),
  5. record 12 features per candidate plus its true haversine error.

LEAVE-ONE-OUT is essential: a query row is excluded from its own cell's
prototypes, otherwise its self-similarity is 1.0 and the task is trivial.

Note the regime this trains in: other panos from the same road are still in
the index, so the reranker learns "a near neighbour is usually available."
That matches deployment (the serve's index has the same property), but it is
the same leakage caveat that applies to all our eval numbers.

    .venv/bin/python scripts/build_rerank_dataset.py --n-queries 8000
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer
from safetensors import safe_open

from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import _l9_neighbor_map
from geoai.stage1.protonet import ProtoNetIndex
from geoai.stage1.rerank import CandidateStats, build_feature_matrix, haversine_km

app = typer.Typer(add_completion=False)


class HeadsOnly:
    """The autoregressive cell heads, lifted out of the checkpoint.

    Index features are already post-`feat_proj` (that is what
    `encode_pooled` returns and what the index stores), so we need only
    heads[0..2] (L3, L6, L9) and cell_embeds[0..1]. The 2.6 GB SigLIP tower
    is never loaded.
    """

    def __init__(self, ckpt: Path, levels=(3, 6, 9, 12)):
        want = {"heads.0.weight", "heads.0.bias", "heads.1.weight", "heads.1.bias",
                "heads.2.weight", "heads.2.bias",
                "cell_embeds.0.weight", "cell_embeds.1.weight"}
        t: dict[str, torch.Tensor] = {}
        with safe_open(str(ckpt / "model.safetensors"), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for k in want:
                for cand in (k, f"_orig_mod.{k}", f"module.{k}"):
                    if cand in keys:
                        t[k] = f.get_tensor(cand).float()
                        break
                else:
                    raise KeyError(f"{k} missing from checkpoint")
        self.t = t

    @torch.no_grad()
    def l9_logits(self, feat: torch.Tensor) -> torch.Tensor:
        """feat [B, 1024] -> L9 logits [B, vocab9]."""
        x = feat
        l3 = F.linear(x, self.t["heads.0.weight"], self.t["heads.0.bias"])
        e3 = F.embedding(l3.argmax(-1), self.t["cell_embeds.0.weight"])
        l6 = F.linear(torch.cat([x, e3], -1), self.t["heads.1.weight"], self.t["heads.1.bias"])
        e6 = F.embedding(l6.argmax(-1), self.t["cell_embeds.1.weight"])
        return F.linear(torch.cat([x, e6], -1), self.t["heads.2.weight"], self.t["heads.2.bias"])


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    out: Path = typer.Option(Path("/data/geolocation/ops/rerank_data.npz")),
    n_queries: int = typer.Option(8000, help="prototype rows to use as queries"),
    prob_topk: int = typer.Option(500, help="candidate pool by L9 probability (deployed = 500)"),
    shortlist: int = typer.Option(50, help="candidates kept by similarity, fed to the reranker"),
    proto_k: int = typer.Option(5, help="top-k prototypes averaged for the refined coord"),
    temperature: float = typer.Option(0.1),
    seed: int = typer.Option(7),
) -> None:
    torch.set_num_threads(max(1, (torch.get_num_threads() or 8)))
    print("loading cells + index (CPU) ...", flush=True)
    cells = CellVocab.from_parquet(path=cells_parquet)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features()          # [N, 1024] fp16, L2-normalised
    latlngs = pn.latlngs                      # [N, 2]
    starts = pn.cell_starts
    print(f"  {pn}", flush=True)
    heads = HeadsOnly(ckpt)
    nbrs = _l9_neighbor_map(cells)
    counts9 = cells.counts_tensor(9).numpy()
    n_cells = pn.num_cells
    print("  neighbour map ready", flush=True)

    # cell id per prototype row, so a query knows which cell to exclude itself from
    row_cell = np.zeros(norm.shape[0], dtype=np.int64)
    s = starts.numpy()
    for c in range(n_cells):
        row_cell[s[c]:s[c + 1]] = c

    rng = np.random.default_rng(seed)
    # Sample only from cells with enough prototypes that leave-one-out leaves
    # something behind.
    eligible = np.flatnonzero((s[1:] - s[:-1]) >= 4)
    q_rows: list[int] = []
    while len(q_rows) < n_queries:
        c = int(rng.choice(eligible))
        q_rows.append(int(rng.integers(s[c], s[c + 1])))
    q_rows = np.array(q_rows[:n_queries])

    X = np.zeros((n_queries, shortlist, 12), dtype=np.float32)
    D = np.full((n_queries, shortlist), 1e6, dtype=np.float32)
    M = np.zeros((n_queries, shortlist), dtype=bool)
    meta = []
    t0 = time.time()

    for qi, row in enumerate(q_rows):
        # The heads need the RAW post-feat_proj vector (its scale carries
        # meaning); cosine similarity needs the L2-normalised one. Mixing
        # these up feeds unit-norm vectors into the heads and the logits
        # become garbage.
        q_raw = pn.features[row].float()
        q = F.normalize(q_raw.unsqueeze(0), dim=-1).squeeze(0)
        truth_lat, truth_lng = float(latlngs[row, 0]), float(latlngs[row, 1])
        own_cell = int(row_cell[row])

        probs = heads.l9_logits(q_raw.unsqueeze(0)).softmax(-1)[0]
        kk = min(prob_topk, probs.numel())
        top = probs.topk(kk)
        cand_cells = top.indices.tolist()
        cand_probs = top.values.tolist()

        # --- one batched matmul over the union of all needed prototype rows
        per_cand_rows: list[np.ndarray] = []
        all_rows: list[np.ndarray] = []
        for ci in cand_cells:
            group = [ci] + nbrs[ci]
            segs = []
            for g in group:
                a, b = int(s[g]), int(s[g + 1])
                if b > a:
                    segs.append(np.arange(a, b, dtype=np.int64))
            rows = np.concatenate(segs) if segs else np.empty(0, dtype=np.int64)
            rows = rows[rows != row]                       # leave-one-out
            per_cand_rows.append(rows)
            all_rows.append(rows)
        flat = np.concatenate([r for r in all_rows if r.size]) if any(r.size for r in all_rows) else np.empty(0, np.int64)
        if flat.size == 0:
            continue
        uniq, inv = np.unique(flat, return_inverse=True)
        sims_u = (norm[torch.from_numpy(uniq)].float() @ q)   # [U]
        sims_flat = sims_u[torch.from_numpy(inv)]

        stats: list[CandidateStats] = []
        off = 0
        for ci, cp, rows in zip(cand_cells, cand_probs, per_cand_rows):
            n = rows.size
            if n == 0:
                off += n
                continue
            sims = sims_flat[off:off + n]
            off += n
            a, b = int(s[ci]), int(s[ci + 1])
            own_mask = torch.from_numpy((rows >= a) & (rows < b))
            n_own = int(own_mask.sum())
            k_eff = min(proto_k, n)
            tp = sims.topk(k_eff)
            w = F.softmax(tp.values / temperature, dim=0)
            ll = latlngs[torch.from_numpy(rows)][tp.indices].float()
            coord = (w.unsqueeze(-1) * ll).sum(0)
            own_sims = sims[own_mask] if n_own else sims[:0]
            stats.append(CandidateStats(
                cell_idx=ci, prob=float(cp),
                lat=float(coord[0]), lng=float(coord[1]),
                sim_max_own=float(own_sims.max()) if n_own else -1.0,
                sim_mean_top5_own=float(own_sims.topk(min(5, n_own)).values.mean()) if n_own else -1.0,
                sim_max_pooled=float(sims.max()),
                sim_mean_top5_pooled=float(tp.values.mean()),
                n_proto_own=n_own, n_proto_pooled=n,
                cell_count=int(counts9[ci]) if ci < len(counts9) else 0,
            ))

        if not stats:
            continue
        # shortlist by similarity (preserves K=500 recall, small rerank input)
        stats.sort(key=lambda c: -c.sim_max_pooled)
        keep = stats[:shortlist]
        # keep the head's rank-0 cell in the set even if its sim is poor
        if cand_cells and all(c.cell_idx != cand_cells[0] for c in keep):
            head_top = next((c for c in stats if c.cell_idx == cand_cells[0]), None)
            if head_top is not None:
                keep[-1] = head_top
        keep.sort(key=lambda c: -c.prob)          # feature layout assumes rank order

        feats = build_feature_matrix(keep)
        k = len(keep)
        X[qi, :k] = feats
        D[qi, :k] = [haversine_km(truth_lat, truth_lng, c.lat, c.lng) for c in keep]
        M[qi, :k] = True
        meta.append({"row": int(row), "cell": own_cell, "k": k,
                     "best_km": float(D[qi, :k].min()),
                     "unlearned_km": float(D[qi, int(np.argmax(feats[:, 4]))])})

        if (qi + 1) % 250 == 0:
            el = time.time() - t0
            print(f"  {qi+1}/{n_queries}  {el/(qi+1)*1000:.0f} ms/query  "
                  f"eta {(n_queries-qi-1)*el/(qi+1)/60:.0f} min", flush=True)

    ok = M.any(axis=1)
    np.savez_compressed(out, X=X[ok], D=D[ok], M=M[ok])
    json.dump(meta, open(str(out) + ".meta.json", "w"))
    # What the current UNLEARNED selector achieves on this exact data — the bar
    # the reranker has to beat.
    un = np.array([m["unlearned_km"] for m in meta])
    bst = np.array([m["best_km"] for m in meta])
    print(f"\nwrote {out}  ({ok.sum()} queries)")
    print(f"  unlearned argmax-sim : median {np.median(un):.1f} km  "
          f"@25km {(un<=25).mean()*100:.1f}%")
    print(f"  oracle (best in list): median {np.median(bst):.1f} km  "
          f"@25km {(bst<=25).mean()*100:.1f}%   <-- reranker headroom")
    print(f"  total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    app()
