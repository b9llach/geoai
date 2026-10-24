#!/usr/bin/env bash
# catalog -> split -> crops -> cell_stats, in the only order that is correct.
#
# Ordering is not cosmetic:
#   * cell_stats AFTER catalog, or the vocabulary misses the new panos and they
#     train with PRUNED fine-level labels (the guard in train.py warns, but the
#     data is still wasted).
#   * crops BEFORE training, or dataset.py's "= 4 crops" filter silently drops
#     those panos with no error at all.
#   * split AFTER catalog so new rows get a split; it is deterministic on
#     blake2b(country:pano_id), so existing assignments do not move.
#
# Each step is resumable on its own. Fail fast: a later step running on a
# half-finished earlier one is how silent corruption gets in.
set -euo pipefail
cd "$(dirname "$0")/.."
V=./.venv/bin
SUPP=/data/geolocation/panos_supplement
PROC=/data/geolocation/processed

step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

step "1/4 catalog — ingest new panos"
$V/geoai-catalog \
  --csv-path "$SUPP/images/panorama_log.csv" \
  --source-dir "$SUPP/images" \
  --source-label panos_supplement \
  --run-label europe_density_ingest

step "2/4 split"
$V/geoai-split

step "3/4 render crops for the new panos"
$V/geoai-render-crops --workers 28

step "4/4 cell stats — rebuild the vocabulary"
$V/geoai-cell-stats --out-path "$PROC/cells_v4.parquet" --split train

step "DONE"
$V/python - <<'PY'
import sqlite3, pandas as pd
c = sqlite3.connect('/data/geolocation/processed/metadata.db')
n = c.execute("select count(*) from panos").fetchone()[0]
tr = c.execute("select count(*) from panos where split='train'").fetchone()[0]
cr = c.execute("select count(*) from (select pano_id from crops group by pano_id having count(*)=4)").fetchone()[0]
print(f"catalog {n:,} panos | train {tr:,} | with 4 crops {cr:,}")
for name in ("cells_v3", "cells_v4"):
    try:
        d = pd.read_parquet(f"/data/geolocation/processed/{name}.parquet")
        b = int(d[d.level == 3]["count"].sum())
        sizes = {int(l): int((d.level == l).sum()) for l in sorted(d.level.unique())}
        print(f"{name}: basis {b:,} panos, cells {sizes}")
    except Exception as e:
        print(f"{name}: {e!r}")
PY
