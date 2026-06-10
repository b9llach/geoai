"""Learned reranker over the top-K L9 candidates (items #1 + #2).

Today's selector is UNLEARNED: for each of the top-K L9 cells we pool the
cell's prototypes with its 8 S2 neighbours, take the max cosine similarity,
and pick the argmax. That single scalar throws away everything else we know
about a candidate — the head's probability, how many prototypes back it, how
far it sits from the other candidates, how much better its best match is than
the runner-up's.

Pinpoint (arXiv 2606.04133) reports the largest single jump in the whole
paper from exactly this component: retrieval-only 9.1% @1km -> 33.0% with a
learned reranker. This module is our version, with two deliberate choices
that keep it cheap:

  * It scores ENGINEERED features (12 per candidate), not raw 1024-d
    prototypes, so a forward pass is microseconds and training runs on CPU.
  * It is SET-WISE: a small transformer encoder attends across the K
    candidates, so a candidate is scored relative to its competitors — which
    is what "reranking" actually means and what a per-candidate MLP cannot do.

Trained with a DISTANCE-AWARE listwise loss (GeoRanker, arXiv 2505.13731):
the target distribution is softmax(-distance/tau) over the candidates, so a
candidate 3 km from truth earns most of the mass, one 40 km away earns some,
and one 900 km away earns ~none. Plain one-hot "which cell is correct" throws
away that ordering.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- feature layout (dataset builder and serve MUST agree) -----------------

FEATURE_NAMES = (
    "log_prob",          # L9 head log-probability of this candidate
    "rank_frac",         # rank within the top-K, normalized to [0,1)
    "sim_max_own",       # best cosine sim among the cell's own prototypes
    "sim_mean_top5_own",
    "sim_max_pooled",    # best sim once the 8 S2 neighbours are pooled in
    "sim_mean_top5_pooled",
    "log_n_proto_own",
    "log_n_proto_pooled",
    "log_km_to_top1",    # spatial context: distance to the rank-0 candidate
    "sim_margin",        # sim_max_pooled minus the best sim over all candidates
    "log_prob_ratio",    # log(prob) - log(prob of rank-0 candidate)
    "log_cell_count",    # training panos in the cell (density prior)
)
N_FEATURES = len(FEATURE_NAMES)


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class CandidateStats:
    """Everything the reranker needs to know about one L9 candidate."""
    cell_idx: int
    prob: float
    lat: float                 # ProtoNet-refined coordinate for this candidate
    lng: float
    sim_max_own: float
    sim_mean_top5_own: float
    sim_max_pooled: float
    sim_mean_top5_pooled: float
    n_proto_own: int
    n_proto_pooled: int
    cell_count: int
    # Global index of the single best-matching prototype row. Geometric
    # verification needs to fetch that prototype's ACTUAL IMAGE, so we carry
    # the row through; -1 when unknown. Not a feature (see FEATURE_NAMES).
    best_row: int = -1


def build_feature_matrix(cands: Sequence[CandidateStats]) -> np.ndarray:
    """[K, N_FEATURES] float32. `cands` must be in the head's rank order."""
    if not cands:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    top = cands[0]
    best_sim = max(c.sim_max_pooled for c in cands)
    out = np.zeros((len(cands), N_FEATURES), dtype=np.float32)
    for i, c in enumerate(cands):
        out[i] = (
            math.log(max(c.prob, 1e-12)),
            i / max(len(cands) - 1, 1),
            c.sim_max_own,
            c.sim_mean_top5_own,
            c.sim_max_pooled,
            c.sim_mean_top5_pooled,
            math.log1p(c.n_proto_own),
            math.log1p(c.n_proto_pooled),
            math.log1p(haversine_km(top.lat, top.lng, c.lat, c.lng)),
            c.sim_max_pooled - best_sim,
            math.log(max(c.prob, 1e-12)) - math.log(max(top.prob, 1e-12)),
            math.log1p(c.cell_count),
        )
    return out


# ---- candidate scoring (shared by the dataset builder and inference) --------
# The training features and the serve features MUST be produced by identical
# math or the learned scores are meaningless. `scripts/build_rerank_dataset.py`
# generated the training set with this exact procedure; parity is asserted by
# `scripts/verify_rerank_parity.py` against the stored dataset.

def compute_candidate_stats(
    protonet,                      # ProtoNetIndex
    counts_l9: np.ndarray,         # cells.counts_tensor(9).numpy()
    q_raw: torch.Tensor,           # [D] raw post-feat_proj query features
    cand_cells: Sequence[int],
    cand_probs: Sequence[float],
    nbr_map: Sequence[Sequence[int]],
    *,
    proto_k: int = 5,
    temperature: float = 0.1,
    exclude_row: Optional[int] = None,   # leave-one-out (training only)
) -> list[CandidateStats]:
    """Pooled-neighbour similarity stats for every candidate, in ONE matmul.

    Batching over the union of all candidates' prototype rows is both faster
    than per-candidate `refine_multi` calls and how the training data was
    built.
    """
    norm = protonet._normalised_features()
    latlngs = protonet.latlngs
    s = protonet.cell_starts
    q = F.normalize(q_raw.float().unsqueeze(0), dim=-1).squeeze(0)

    per_cand_rows: list[np.ndarray] = []
    for ci in cand_cells:
        segs = []
        for g in [ci] + list(nbr_map[ci]):
            a, b = int(s[g]), int(s[g + 1])
            if b > a:
                segs.append(np.arange(a, b, dtype=np.int64))
        rows = np.concatenate(segs) if segs else np.empty(0, dtype=np.int64)
        if exclude_row is not None:
            rows = rows[rows != exclude_row]
        per_cand_rows.append(rows)

    flat = [r for r in per_cand_rows if r.size]
    if not flat:
        return []
    cat = np.concatenate(flat)
    uniq, inv = np.unique(cat, return_inverse=True)
    sims_u = norm[torch.from_numpy(uniq)].float() @ q
    sims_flat = sims_u[torch.from_numpy(inv)]

    out: list[CandidateStats] = []
    off = 0
    for ci, cp, rows in zip(cand_cells, cand_probs, per_cand_rows):
        n = rows.size
        if n == 0:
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
        best_row = int(rows[int(tp.indices[0])])
        out.append(CandidateStats(
            cell_idx=int(ci), prob=float(cp),
            lat=float(coord[0]), lng=float(coord[1]),
            sim_max_own=float(own_sims.max()) if n_own else -1.0,
            sim_mean_top5_own=(float(own_sims.topk(min(5, n_own)).values.mean())
                               if n_own else -1.0),
            sim_max_pooled=float(sims.max()),
            sim_mean_top5_pooled=float(tp.values.mean()),
            n_proto_own=n_own, n_proto_pooled=n,
            cell_count=int(counts_l9[ci]) if ci < len(counts_l9) else 0,
            best_row=best_row,
        ))
    return out


def make_shortlist(stats: list[CandidateStats], head_top_cell: Optional[int],
                   shortlist: int) -> list[CandidateStats]:
    """Top-`shortlist` by pooled similarity, keeping the head's rank-0 cell,
    returned in head-probability order (the feature layout assumes that)."""
    stats = sorted(stats, key=lambda c: -c.sim_max_pooled)
    keep = stats[:shortlist]
    if head_top_cell is not None and all(c.cell_idx != head_top_cell for c in keep):
        ht = next((c for c in stats if c.cell_idx == head_top_cell), None)
        if ht is not None and keep:
            keep[-1] = ht
    keep.sort(key=lambda c: -c.prob)
    return keep


@torch.no_grad()
def pick_with_reranker(model: "Reranker", keep: list[CandidateStats],
                       mu: np.ndarray, sd: np.ndarray) -> tuple[int, float]:
    """Returns (index into `keep` of the chosen candidate, its score)."""
    X = build_feature_matrix(keep)
    Xn = (X - mu) / sd
    t = torch.from_numpy(Xn).float().unsqueeze(0)               # [1, K, F]
    scores = model(t, torch.ones(1, len(keep), dtype=torch.bool))[0]
    i = int(scores.argmax())
    return i, float(scores[i])


# ---- model ------------------------------------------------------------------

class Reranker(nn.Module):
    """Set-wise scorer: [B, K, N_FEATURES] -> [B, K] scores.

    Padding is supported via `mask` (True = real candidate) so batches can mix
    different K. Deliberately tiny (~50k params) — it runs on CPU inside the
    request path and trains on CPU in minutes.
    """

    def __init__(self, n_features: int = N_FEATURES, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, feats: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.in_proj(feats)
        pad = None if mask is None else ~mask          # True = ignore
        h = self.encoder(h, src_key_padding_mask=pad)
        scores = self.out(h).squeeze(-1)               # [B, K]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return scores


# ---- distance-aware listwise loss (GeoRanker-style) -------------------------

def distance_aware_loss(scores: torch.Tensor, dists_km: torch.Tensor,
                        mask: Optional[torch.Tensor] = None,
                        tau_km: float = 25.0) -> torch.Tensor:
    """KL(target || pred) where target = softmax(-distance / tau_km).

    tau_km sets how much credit a near-miss earns. 25 km matches the headline
    "within 25 km" metric: at tau=25 a candidate 25 km from truth keeps ~1/e
    of the weight of a perfect one, while a 500 km candidate is ~0.
    """
    log_pred = F.log_softmax(scores, dim=-1)
    tgt_logits = -dists_km / tau_km
    if mask is not None:
        tgt_logits = tgt_logits.masked_fill(~mask, float("-inf"))
    target = F.softmax(tgt_logits, dim=-1)
    return F.kl_div(log_pred, target, reduction="batchmean")


def top1_km(scores: torch.Tensor, dists_km: torch.Tensor) -> torch.Tensor:
    """Distance of the argmax-scored candidate — the metric we actually care
    about. Used for eval, not backprop."""
    idx = scores.argmax(dim=-1, keepdim=True)
    return dists_km.gather(-1, idx).squeeze(-1)


# ---- persistence ------------------------------------------------------------

def save_reranker(model: Reranker, path: Path | str, meta: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(),
                "n_features": N_FEATURES,
                "feature_names": list(FEATURE_NAMES),
                "meta": meta or {}}, str(path))


def load_reranker(path: Path | str, device: torch.device | str = "cpu") -> Reranker:
    blob = torch.load(str(path), map_location=device, weights_only=False)
    if list(blob.get("feature_names", FEATURE_NAMES)) != list(FEATURE_NAMES):
        raise ValueError("reranker was trained on a different feature layout")
    m = Reranker(n_features=int(blob.get("n_features", N_FEATURES)))
    m.load_state_dict(blob["state_dict"])
    return m.to(device).eval()
