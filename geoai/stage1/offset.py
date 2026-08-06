"""Continuous offset regression inside the predicted L9 cell.

WHY THIS EXISTS. The resolution ladder terminates at L9. Measured on cells_v3:
L12 has 1,351,631 cells of which 64.6% hold exactly one training pano, so at
min_count=5 it addresses only 20% of panos and at min_count=1 it degenerates
into 1.35M single-example classes. Reaching L12 health would take ~24M
panoramas. Classification therefore bottoms out at the L9 oracle, 5.96 km
median — you cannot classify your way below it.

Regression has none of L12's problems: the target is continuous and bounded,
every pano contributes signal, and there is no vocabulary to prune, so data
density stops mattering. It attacks exactly the 5-100 km band the sigma
analysis showed the classification loss cannot express.

The head predicts a local (north, east) displacement in km from the cell
centroid, conditioned on the pooled features and the cell embedding so it knows
which cell it is offsetting within. Output is tanh-bounded to the cell radius:
a confidently wrong offset can then never throw the answer further than the
cell it already committed to, which is the same containment principle the
Stage 2 precision guard uses.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KM_PER_DEG_LAT = 111.32
# L9 cells are ~18 km across; half-diagonal is the furthest a point inside one
# can sit from its centroid, with headroom for the level's size variation.
DEFAULT_MAX_OFFSET_KM = 14.0


def to_local_km(
    lat: torch.Tensor, lng: torch.Tensor,
    clat: torch.Tensor, clng: torch.Tensor,
) -> torch.Tensor:
    """(lat,lng) relative to a cell centroid -> [B, 2] local (north, east) km.

    Equirectangular about the centroid. Over an 18 km cell the error against a
    proper geodesic is millimetres, and it keeps the target linear in the
    quantity we actually score.
    """
    dn = (lat - clat) * KM_PER_DEG_LAT
    de = (lng - clng) * KM_PER_DEG_LAT * torch.cos(clat * (math.pi / 180.0))
    return torch.stack([dn, de], dim=-1)


def from_local_km(
    off: torch.Tensor, clat: torch.Tensor, clng: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `to_local_km` — offset in km back to absolute (lat, lng)."""
    lat = clat + off[..., 0] / KM_PER_DEG_LAT
    lng = clng + off[..., 1] / (KM_PER_DEG_LAT * torch.cos(clat * (math.pi / 180.0)))
    return lat, lng


class OffsetHead(nn.Module):
    """Pooled features (+ cell embedding) -> bounded (north, east) km offset."""

    def __init__(
        self,
        proj_dim: int = 1024,
        cond_dim: int = 256,
        hidden: int = 512,
        max_offset_km: float = DEFAULT_MAX_OFFSET_KM,
    ) -> None:
        super().__init__()
        self.max_offset_km = max_offset_km
        self.net = nn.Sequential(
            nn.Linear(proj_dim + cond_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2),
        )
        # Start at the centroid: zero-init the last layer so an untrained head
        # is exactly the current behaviour rather than a random displacement.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, cell_embed: torch.Tensor) -> torch.Tensor:
        x = torch.cat([feat, cell_embed], dim=-1)
        return torch.tanh(self.net(x)) * self.max_offset_km


def offset_loss(
    pred_off: torch.Tensor,      # [B, 2] km
    true_latlng: torch.Tensor,   # [B, 2] degrees
    cell_latlng: torch.Tensor,   # [B, 2] degrees, centroid of the TRUE cell
    valid: torch.Tensor | None = None,   # [B] bool; skip pruned rows
    beta_km: float = 2.0,
) -> torch.Tensor:
    """Huber on the local displacement, in kilometres.

    Huber rather than MSE because a pano whose true cell was mispredicted
    upstream produces a large, meaningless residual; squared error would let
    those dominate the gradient. beta_km=2 keeps it quadratic over the range we
    care about and linear beyond.
    """
    tgt = to_local_km(true_latlng[:, 0], true_latlng[:, 1],
                      cell_latlng[:, 0], cell_latlng[:, 1])
    per = F.smooth_l1_loss(pred_off, tgt, beta=beta_km, reduction="none").sum(-1)
    if valid is not None:
        if not valid.any():
            return pred_off.sum() * 0.0
        per = per[valid]
    return per.mean()
