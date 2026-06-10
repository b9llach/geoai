"""Scale-targeted metric reshaping — fixing WHERE the embedding spends itself.

THE MEASUREMENT (ours, scripts/build_semivariogram_hardnegs.py). The empirical
semivariogram of our encoder, gamma(h) = mean(1 - cos) at separation h:

    0-1 km   0.012      100-500 km    0.350
    1-5 km   0.050      500-2000 km   0.779
    5-25 km  0.065      2000-8000 km  0.949
   25-100 km 0.119      8000+ km      0.9985

Roughly 5% of the dynamic range covers 5-100 km; ~80% covers 500-8000 km. The
embedding spends itself separating continents — already trivial — and almost
nothing separating the scale where 100% of our error lives (median ~25 km).

THE CAUSE. `loss.py` uses Gaussian soft targets exp(-d^2/2s^2) with
DEFAULT_SIGMAS_KM[9] = 100 km. A cell 25 km from truth therefore receives
exp(-25^2/2*100^2) = 0.969 of the true cell's weight. The kernel is ~4x wider
than the error we are trying to fix, so the gradient is nearly indifferent at
exactly the scale that matters. The compression is trained in.

THE FIX. Stop letting distance-to-dissimilarity fall out of a classification
kernel and make it an explicit objective: require

    1 - cos(f_i, f_j)  ~=  gamma*(d_ij)

for a TARGET semivariogram gamma* that is uniform in LOG distance across the
band we care about. Related work is close but not this: Rank-N-Contrast
(NeurIPS 2023) enforces ordering for generic regression; the semivariogram
paper (arXiv 2509.21573) uses semivariograms to MINE hard negatives, not to
SHAPE the metric; GT-Loc's soft-target distance loss is applied to time, and
its image-location branch is plain CLIP contrastive.

Trainable as a reprojection on cached features, so the hypothesis — is the
5-100 km signal PRESENT BUT COMPRESSED, or ABSENT? — can be settled on CPU
before committing to a 33 h/epoch retrain. If a reprojection recovers it, the
information is there and the loss is what needs changing.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Band the metric should resolve. Below D_LO everything is "here"; above D_HI
# the country head and coarse cells already dominate and we do not care.
#
# D_LO must NOT be pushed below the scale at which we want near-duplicates to
# stay near-identical. A first attempt with D_LO=0.2 km asked for gamma*=0.036
# in the 0-1 km bin and duly drove the measured floor from 0.012 to 0.075 —
# separating panos of the SAME PLACE, which is exactly backwards for retrieval:
# it shrank the (already thin) margin between "here" and "20 km away". Keeping
# the floor at zero below 1 km and spending the whole range on 1-500 km is the
# point of the exercise.
D_LO_KM = 1.0
D_HI_KM = 500.0


def target_gamma(d_km: torch.Tensor, d_lo: float = D_LO_KM,
                 d_hi: float = D_HI_KM) -> torch.Tensor:
    """Target dissimilarity in [0,1], uniform in log-distance over [d_lo, d_hi].

    Contrast with what the model currently produces: 0.065 at 5-25 km, where
    this asks for ~0.42. That gap IS the objective.
    """
    lo = math.log10(1.0 + d_lo / d_lo)          # = log10(2)
    hi = math.log10(1.0 + d_hi / d_lo)
    x = torch.log10(1.0 + d_km.clamp(min=0.0) / d_lo)
    return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)


class MetricReshape(nn.Module):
    """Residual reprojection of frozen features.

    Residual so it starts near identity and can only improve on the existing
    geometry rather than having to relearn it. Output is L2-normalised, so
    cosine is the metric being shaped.
    """

    def __init__(self, dim: int = 1024, hidden: int = 2048, out_dim: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        out_dim = out_dim or dim
        self.body = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        self.skip = nn.Identity() if out_dim == dim else nn.Linear(dim, out_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.1))   # start close to identity
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.skip(x) + self.scale * self.body(x)
        return F.normalize(self.norm(h), dim=-1)


def semivariogram_loss(z_a: torch.Tensor, z_b: torch.Tensor,
                       d_km: torch.Tensor, *,
                       weight_by_band: bool = True) -> torch.Tensor:
    """MSE between observed dissimilarity and the target semivariogram.

    `weight_by_band` upweights pairs inside the band we actually need resolved,
    so the loss is not dominated by the (already easy, already saturated)
    thousands-of-km pairs that random sampling produces in bulk.
    """
    gamma_obs = 1.0 - (z_a * z_b).sum(-1)
    gamma_tgt = target_gamma(d_km)
    err = (gamma_obs - gamma_tgt) ** 2
    if weight_by_band:
        w = torch.where(d_km <= D_HI_KM, 3.0, 1.0)
        err = err * w
    return err.mean()


def rank_loss(z_a: torch.Tensor, z_b: torch.Tensor, d_km: torch.Tensor,
              margin: float = 0.02) -> torch.Tensor:
    """Rank-N-Contrast-style ordering term: if pair i is geographically closer
    than pair j, it must also be more similar. Complements the regression term
    by constraining ORDER as well as VALUE."""
    gamma = 1.0 - (z_a * z_b).sum(-1)
    n = gamma.shape[0]
    if n < 2:
        return gamma.new_zeros(())
    i, j = torch.triu_indices(n, n, offset=1, device=gamma.device)
    closer = (d_km[i] < d_km[j]).float() * 2 - 1.0        # +1 if i closer
    viol = F.relu(margin - closer * (gamma[j] - gamma[i]))
    return viol.mean()


def empirical_semivariogram(z: torch.Tensor, latlng: np.ndarray,
                            pairs: tuple[np.ndarray, np.ndarray],
                            d_km: np.ndarray,
                            edges=(0, 1, 5, 25, 100, 500, 2000, 8000, 20100)):
    """gamma(h) of an embedding, in the same bins as the original measurement."""
    with torch.no_grad():
        g = (1.0 - (z[pairs[0]] * z[pairs[1]]).sum(-1)).cpu().numpy()
    out = []
    for k in range(len(edges) - 1):
        m = (d_km >= edges[k]) & (d_km < edges[k + 1])
        out.append((edges[k], edges[k + 1],
                    float(g[m].mean()) if m.sum() else float("nan"), int(m.sum())))
    return out


def save(model: MetricReshape, path: Path | str, meta: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, str(path))


def load(path: Path | str, dim: int = 1024, device="cpu") -> MetricReshape:
    blob = torch.load(str(path), map_location=device, weights_only=False)
    m = MetricReshape(dim=dim)
    m.load_state_dict(blob["state_dict"])
    return m.to(device).eval()
