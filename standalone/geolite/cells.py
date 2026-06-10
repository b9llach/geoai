"""Per-level S2 cell vocabulary, built from cells.parquet. (Vendored from geoai.)"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch

PRUNED_LABEL = -1
DEFAULT_LEVELS: tuple[int, ...] = (3, 6, 9, 12)
DEFAULT_MIN_COUNT: Mapping[int, int] = {3: 1, 6: 1, 9: 2, 12: 5}


@dataclass
class _LevelVocab:
    cell_to_index: dict[str, int]
    centroids: np.ndarray   # [N, 2] — (lat, lng), kept-cell order
    counts: np.ndarray      # [N]    — train-pano count per kept cell

    def __len__(self) -> int:
        return len(self.cell_to_index)


class CellVocab:
    def __init__(self, by_level: dict[int, _LevelVocab], levels: tuple[int, ...]):
        self.by_level = by_level
        self.levels = levels

    @classmethod
    def from_parquet(
        cls,
        path: Path,
        levels: tuple[int, ...] = DEFAULT_LEVELS,
        min_count: Mapping[int, int] = DEFAULT_MIN_COUNT,
    ) -> "CellVocab":
        df = pd.read_parquet(path)
        by_level: dict[int, _LevelVocab] = {}
        for lvl in levels:
            sub = df[(df.level == lvl) & (df["count"] >= min_count.get(lvl, 1))]
            sub = sub.sort_values("cell_id_str").reset_index(drop=True)
            by_level[lvl] = _LevelVocab(
                cell_to_index={c: i for i, c in enumerate(sub.cell_id_str.tolist())},
                centroids=sub[["centroid_lat", "centroid_lng"]].to_numpy(np.float32),
                counts=sub["count"].to_numpy(np.int64),
            )
        return cls(by_level=by_level, levels=levels)

    def vocab_size(self, level: int) -> int:
        return len(self.by_level[level])

    def index(self, level: int, cell_id_str: str | None) -> int:
        """Return dense index for a cell, or PRUNED_LABEL if pruned/unknown."""
        if cell_id_str is None:
            return PRUNED_LABEL
        return self.by_level[level].cell_to_index.get(cell_id_str, PRUNED_LABEL)

    def centroids_tensor(self, level: int, device=None) -> torch.Tensor:
        return torch.from_numpy(self.by_level[level].centroids.copy()).to(device)

    def counts_tensor(self, level: int, device=None) -> torch.Tensor:
        return torch.from_numpy(self.by_level[level].counts.copy()).to(device)

    def cell_id_at(self, level: int, dense_idx: int) -> str:
        """Inverse of `index()` — S2 cell ID string for a dense index."""
        if not hasattr(self, "_idx_to_id"):
            self._idx_to_id: dict[int, list[str]] = {}
        if level not in self._idx_to_id:
            cell_to_idx = self.by_level[level].cell_to_index
            ordered: list[str] = [""] * len(cell_to_idx)
            for cid, idx in cell_to_idx.items():
                ordered[idx] = cid
            self._idx_to_id[level] = ordered
        return self._idx_to_id[level][dense_idx]

    def cell_polygon(self, level: int, dense_idx: int) -> list[list[float]]:
        """4 lat/lng corners of an S2 cell as [[lat, lng], ...]."""
        import s2sphere
        cell_id_str = self.cell_id_at(level, dense_idx)
        cell = s2sphere.Cell(s2sphere.CellId(int(cell_id_str)))
        out: list[list[float]] = []
        for i in range(4):
            ll = s2sphere.LatLng.from_point(cell.get_vertex(i))
            out.append([ll.lat().degrees, ll.lng().degrees])
        return out

    def __repr__(self) -> str:
        sizes = ", ".join(f"L{lvl}={self.vocab_size(lvl)}" for lvl in self.levels)
        return f"CellVocab({sizes})"
