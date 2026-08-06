"""Will the new scrape actually make L12 usable?

sigma fixed the loss; it cannot move the resolution ceiling. Classification
bottoms out at the L9 oracle (5.96 km median) because L12 addresses only ~20% of
locations — 64.6% of its cells hold a single pano, so min_count=5 prunes them.

The 1.04M panos in locs15/16 are the only lever on that. Their coordinates are
already known, so the post-scrape L12 distribution can be computed exactly rather
than guessed: take the current per-cell counts, add the incoming panos, and
re-apply the threshold.

CPU only.

    .venv/bin/python scripts/project_l12_coverage.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import typer

from geoai.processing.s2_cells import s2_cells_for_point

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@app.command()
def main(
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    json_dir: Path = typer.Option("/data/geolocation/panos_supplement/json"),
    new_files: str = typer.Option("locs15.json,locs16.json"),
    level: int = typer.Option(12),
) -> None:
    df = pd.read_parquet(cells_parquet)
    cur = df[df.level == level]
    counts = Counter(dict(zip(cur.cell_id_str, cur["count"])))
    base_total = int(cur["count"].sum())
    print(f"current L{level}: {len(counts):,} cells, {base_total:,} panos")

    added = 0
    for name in new_files.split(","):
        pts = json.load(open(json_dir / name))["customCoordinates"]
        for p in pts:
            counts[str(s2_cells_for_point(p["lat"], p["lng"])[level])] += 1
            added += 1
        print(f"  +{name}: {len(pts):,}")
    print(f"\nafter scrape: {len(counts):,} cells, {base_total + added:,} panos "
          f"(+{added/base_total*100:.0f}%)\n")

    tot = sum(counts.values())
    vals = pd.Series(list(counts.values()))
    print(f"{'min_count':>10} {'cells':>12} {'pano coverage':>15}")
    print("-" * 40)
    for t in (1, 2, 3, 5, 10, 20):
        keep = vals[vals >= t]
        print(f"{t:>10} {len(keep):>12,} {keep.sum()/tot*100:>14.1f}%")

    print(f"\nsingle-pano cells: {(vals == 1).mean()*100:.1f}%  "
          f"(was 64.6% before the scrape)")
    print(f"median occupancy : {vals.median():.0f}")

    now = 20.0   # current coverage at min_count=5, measured
    new = float(vals[vals >= 5].sum() / tot * 100)
    print(f"\nL12 coverage at min_count=5: {now:.0f}% -> {new:.1f}%")
    if new < 40:
        print("Still far too sparse to lift the ceiling — L9 oracle (5.96 km) stands.")
    else:
        print("Materially better; a cells rebuild is worth doing before the full run.")


if __name__ == "__main__":
    app()
