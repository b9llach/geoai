"""How much 5-100 km signal does the smoothing kernel actually destroy?

The diagnosis so far has been argued from a round number (sigma=100 km at L9 vs
an 18 km cell). This measures it against the REAL cell layout the model is
trained on, and derives a schedule from the geometry instead of guessing.

For a true position x, the soft target is softmax(-d_i^2 / 2 sigma^2) over cells.
Two quantities matter:

  contrast(d)  target mass on the true cell divided by the mass on a cell d km
               away. At 1.0 the loss cannot tell them apart at all.
  perplexity   effective number of cells sharing the target mass. 1.0 is a hard
               label; large values mean the gradient is spread over a region far
               wider than the resolution we want.

CPU only, no GPU needed.

    python scripts/sigma_analysis.py --level 9
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False)
R = 6371.0
CELLS = "/data/geolocation/processed/cells_v3.parquet"


def hav(lat1, lng1, lat2, lng2):
    p = math.pi / 180.0
    lat1, lat2 = lat1 * p, lat2 * p
    dlat = lat2 - lat1
    dlng = (lng2 - lng1) * p
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2) ** 2
    return 2 * R * np.arcsin(np.minimum(1.0, np.sqrt(a)))


@app.command()
def main(
    level: int = typer.Option(9),
    n_query: int = typer.Option(400, help="Random true positions sampled from cells"),
    seed: int = typer.Option(0),
) -> None:
    df = pd.read_parquet(CELLS)
    lc = [c for c in df.columns if "level" in c.lower()]
    col = lc[0] if lc else None
    sub = df[df[col] == level] if col else df
    latc = [c for c in sub.columns if c.lower() in ("lat", "centroid_lat", "center_lat")][0]
    lngc = [c for c in sub.columns if c.lower() in ("lng", "lon", "centroid_lng", "center_lng")][0]
    C = sub[[latc, lngc]].to_numpy(dtype=np.float64)
    print(f"level {level}: {len(C):,} cells\n")

    rng = np.random.default_rng(seed)
    qi = rng.choice(len(C), size=min(n_query, len(C)), replace=False)

    # Median spacing to the nearest other cell = the resolution actually available.
    samp = C[rng.choice(len(C), size=min(600, len(C)), replace=False)]
    nn = []
    for i in range(len(samp)):
        d = hav(samp[i, 0], samp[i, 1], C[:, 0], C[:, 1])
        d.sort()
        nn.append(d[1])
    print(f"median nearest-cell spacing: {np.median(nn):.1f} km")
    print(f"(a cell is resolvable only if the loss can separate things this far apart)\n")

    SIGMAS = [5, 10, 18, 25, 40, 60, 100, 150, 250, 500, 2000]
    PROBES = [5, 25, 50, 100]
    default = {3: 2000.0, 6: 500.0, 9: 100.0, 12: 20.0}.get(level)

    print(f"{'sigma':>7} {'perplex':>9} {'top1':>7}  " +
          "  ".join(f"{'c@' + str(p) + 'km':>9}" for p in PROBES))
    print("-" * 72)
    rows = []
    for s in SIGMAS:
        perp, top1, contrast = [], [], {p: [] for p in PROBES}
        for i in qi:
            d = hav(C[i, 0], C[i, 1], C[:, 0], C[:, 1])
            lw = -(d ** 2) / (2.0 * s ** 2)
            lw -= lw.max()
            w = np.exp(lw)
            w /= w.sum()
            perp.append(float(np.exp(-(w * np.log(w + 1e-30)).sum())))
            top1.append(float(w.max()))
            # contrast against the nearest cell to each probe distance
            for p in PROBES:
                j = int(np.argmin(np.abs(d - p)))
                if w[j] > 0:
                    contrast[p].append(float(w[i] / w[j]))
        r = {"sigma": s, "perplexity": np.median(perp), "top1": np.median(top1)}
        for p in PROBES:
            r[f"c{p}"] = np.median(contrast[p]) if contrast[p] else float("nan")
        rows.append(r)
        tag = "   <- current" if default is not None and abs(s - default) < 1e-6 else ""
        print(f"{s:>7} {r['perplexity']:>9.1f} {r['top1']:>7.3f}  " +
              "  ".join(f"{r[f'c{p}']:>9.2f}" for p in PROBES) + tag)

    print("\ncontrast = P(true cell) / P(cell d km away).  1.00 means the loss")
    print("assigns them identical weight, i.e. that error is invisible to training.\n")

    t = pd.DataFrame(rows)
    good = t[(t.c25 >= 2.0) & (t.perplexity <= 12)]
    if len(good):
        pick = good.iloc[good.sigma.argmax()]
        print(f"recommended sigma at L{level}: {int(pick.sigma)} km "
              f"(contrast@25km {pick.c25:.1f}x, perplexity {pick.perplexity:.1f})")
    else:
        print("no sigma satisfies contrast@25km >= 2 with perplexity <= 12")


if __name__ == "__main__":
    app()
