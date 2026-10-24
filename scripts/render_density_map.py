"""Render the training-corpus density map.

Only catalog panos are plotted, because the catalog is what training reads.
Capture years come from the locs*.json scrape targets (catalog capture_date is
NULL for every row), joined by pano_id. Do not plot the targets themselves: a
target can be downloaded and never ingested (e.g. ~690k panos from locs17.json),
and those were never trained on. Panos with no year render teal, separate from
the dated ramp.

    .venv/bin/python scripts/render_density_map.py
"""
from __future__ import annotations

import glob
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.colors import Normalize

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)

LAT_MIN, LAT_MAX = -58.0, 78.0
BG = "#0a0a0c"
# Undated panos need a hue the magma ramp never reaches. Magma passes through
# red and orange (~2017-2022), so a red here would be read as a mid-period date;
# cool hues are the only ones that stay unambiguous.
UNDATED = "#2a8f8a"


@app.command()
def main(
    db: Path = typer.Option("/data/geolocation/processed/metadata.db"),
    json_dir: Path = typer.Option("/data/geolocation/panos_supplement/json"),
    gadm: Path = typer.Option("/data/geolocation/gadm_410-levels.gpkg"),
    out: Path = typer.Option("pano_density_map.png"),
    width: int = typer.Option(5600),
    undated_color: str = typer.Option(UNDATED, help="Colour for undated panos. Avoid reds/oranges — magma uses them."),
) -> None:
    # --- coordinates + years -------------------------------------------------
    lat: dict[str, float] = {}
    lng: dict[str, float] = {}
    yr: dict[str, int] = {}

    con = sqlite3.connect(db)
    for pid, a, b in con.execute("SELECT pano_id,lat,lng FROM panos"):
        lat[pid] = a; lng[pid] = b
    print(f"catalog rows: {len(lat):,}", flush=True)

    n_targets = n_uncatalogued = 0
    for f in sorted(glob.glob(str(json_dir / "*.json"))):
        try:
            pts = json.load(open(f)).get("customCoordinates", [])
        except Exception:
            continue
        for p in pts:
            pid = p["panoId"]
            n_targets += 1
            if pid not in lat:
                n_uncatalogued += 1
                continue
            d = str(p.get("imageDate") or "")[:4]
            if d.isdigit():
                yr[pid] = int(d)
    print(f"json targets: {n_targets:,} ({n_uncatalogued:,} not in the catalog, skipped); "
          f"{len(yr):,} catalog panos dated", flush=True)

    ids = list(lat)
    la = np.fromiter((lat[i] for i in ids), dtype=np.float32, count=len(ids))
    ln = np.fromiter((lng[i] for i in ids), dtype=np.float32, count=len(ids))
    ye = np.fromiter((yr.get(i, 0) for i in ids), dtype=np.int16, count=len(ids))

    m = (la >= LAT_MIN) & (la <= LAT_MAX)
    la, ln, ye = la[m], ln[m], ye[m]
    known = ye > 0
    print(f"plotting {len(la):,} ({known.sum():,} dated)", flush=True)

    # --- figure --------------------------------------------------------------
    # Reserve bands above and below the map so the title and legend never sit on
    # top of data — the previous version put the title over North America.
    aspect = 360.0 / (LAT_MAX - LAT_MIN)
    map_h = int(width / aspect)
    head, foot = 200, 150
    h = map_h + head + foot
    fig = plt.figure(figsize=(width / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, foot / h, 1, map_h / h])
    ax.set_facecolor(BG); fig.patch.set_facecolor(BG)
    ax.set_xlim(-180, 180); ax.set_ylim(LAT_MIN, LAT_MAX); ax.axis("off")

    try:
        import geopandas as gpd
        w = gpd.read_file(gadm, layer="ADM_0", columns=["GID_0"], engine="pyogrio")
        w.plot(ax=ax, facecolor="#17171b", edgecolor="#2a2a30", linewidth=0.25, zorder=1)
    except Exception as e:
        print(f"  (land layer skipped: {e!r})")

    # s is in points^2; at 100 dpi anything below ~0.2 renders sub-pixel and
    # disappears entirely, which is what killed the first attempt.
    ax.scatter(ln[~known], la[~known], s=1.6, c=undated_color, marker=".",
               linewidths=0, rasterized=True, zorder=2)
    v = ye[known]
    ax.scatter(ln[known], la[known], s=1.6, c=v, cmap="magma",
               norm=Normalize(vmin=2007, vmax=2026), marker=".",
               linewidths=0, rasterized=True, zorder=3)

    fig.text(0.012, 1 - 62 / h, "geoai training data",
             color="#f4f4f5", fontsize=42, fontweight="bold", va="center")
    fig.text(0.012, 1 - 130 / h,
             f"{len(la):,} street view panoramas · coloured by capture year · teal = undated",
             color="#9a9aa2", fontsize=21, va="center")

    cax = fig.add_axes([0.012, 62 / h, 0.17, 13 / h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(2007, 2026), cmap="magma"),
                      cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([2007, 2012, 2017, 2022, 2026])
    cax.tick_params(colors="#9a9aa2", labelsize=12, length=0)

    fig.savefig(out, facecolor=BG, dpi=100)
    print(f"\nwrote {out} ({Path(out).stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    app()
