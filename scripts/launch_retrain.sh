#!/usr/bin/env bash
# Wait for the ingest chain, verify its output, then launch the sigma retrain.
#
# The verification between the two is the point. A retrain started against a
# half-built vocabulary or a missing parquet would run for days and be worthless,
# and every failure mode here is silent by default — which is why each is
# checked explicitly rather than assumed.
set -uo pipefail
cd "$(dirname "$0")/.."
V=./.venv/bin
PROC=/data/geolocation/processed
V4=$PROC/cells_v4.parquet
V3=$PROC/cells_v3.parquet
CKPT=$PROC/checkpoints/stage1_v3_long/epoch_04
OUT=$PROC/checkpoints/stage1_v4

echo "[$(date +%H:%M)] waiting for the ingest chain ..."
while pgrep -f run_ingest_chain.sh >/dev/null; do sleep 300; done
echo "[$(date +%H:%M)] ingest chain exited"

if ! grep -qa "DONE ===" /tmp/ingest_chain.log; then
  echo "ABORT: chain did not reach DONE — not launching a multi-day run on a partial pipeline"
  tr '\r' '\n' < /tmp/ingest_chain.log | grep -aE "Traceback|Error|=== \[" | tail -5
  exit 1
fi
[ -s "$V4" ] || { echo "ABORT: $V4 missing or empty"; exit 1; }

# Vocab must actually cover the new corpus, else the run silently trains the new
# panos with PRUNED fine labels — the exact failure the ingest chain exists to fix.
$V/python - <<'PY' || exit 1
import sqlite3, pandas as pd, sys
d = pd.read_parquet("/data/geolocation/processed/cells_v4.parquet")
basis = int(d[d.level == 3]["count"].sum())
tr = sqlite3.connect("/data/geolocation/processed/metadata.db").execute(
    "select count(*) from panos where split='train'").fetchone()[0]
sizes = {int(l): int((d.level == l).sum()) for l in sorted(d.level.unique())}
print(f"cells_v4: basis {basis:,} panos vs catalog train {tr:,} "
      f"(drift {tr-basis:+,}) | cells {sizes}")
if basis < 0.95 * tr:
    print("ABORT: vocab basis is >5% behind the catalog"); sys.exit(1)
PY

# The serve borrows a GPU while the ingest chain is CPU-bound. Hand it back
# BEFORE accelerate starts: the serve holds ~8 GB of ProtoNet index, and a
# training run that starts alongside it does not fail loudly, it just gets a
# smaller effective batch. Placed after the aborts on purpose — if verification
# fails there is no training run, so there is no reason to downgrade the serve.
if [ -x ./scripts/serve_device.sh ]; then
  ./scripts/serve_device.sh cpu || echo "WARNING: serve did not come back on CPU — check port 6301"
fi

echo "[$(date +%H:%M)] launching retrain -> $OUT"
# --init-from-cells-parquet is NOT optional: the vocabulary changed, so without
# it the cell heads load verbatim and every row points at a different cell.
# freeze_bottom_layers stays 0 — measured, the bottom 13 layers moved MORE than
# the top during finetuning (10.96% vs 9.11%), and this run also changes input
# geometry on 31% of the corpus, which is what those layers encode.
$V/accelerate launch --num_processes 2 $V/geoai-train-stage1 \
  --cells-parquet "$V4" \
  --init-from "$CKPT" \
  --init-from-cells-parquet "$V3" \
  --sigma-l6 81.4 --sigma-l9 10.3 --sigma-l12 1.5 \
  --epochs 5 --compile \
  --wandb-run-name "stage1-v4-geometric-sigma" \
  --out-dir "$OUT"
echo "[$(date +%H:%M)] training exited with $?"
