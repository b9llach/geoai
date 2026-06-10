"""A/B: Stage 1 alone vs Stage 1 + Gemma Stage-2 refinement.

Japan is the target case: our deep eval (2026-06-13) shows JPN is
96% country-correct but 130 km off *within* Japan — the ambiguity wall —
while being saturated with readable text. If VLM refinement pays anywhere,
it pays here.

Runs Stage 1 in-process on CPU (vLLM owns both GPUs) and calls the local
Gemma server for refinement. Reports median/mean error for Stage 1 vs the
refined answer, the commit rate, and a helped/hurt breakdown.

    .venv/bin/python scripts/ab_gemma_stage2.py --country JPN --n 60
"""
from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import time
from pathlib import Path

import torch
import typer
from PIL import Image

from geoai.processing import reverse_geo
from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import load_checkpoint, load_country_vocab_for_ckpt, predict_one
from geoai.stage1.protonet import ProtoNetIndex
from geoai.stage2.gemma_refine import gemma_refine
from geoai.stage1.predict import render_crops_on_the_fly

app = typer.Typer(add_completion=False)

PANO_DIRS = ("/data/geolocation/panos", "/data/geolocation/panos_supplement/images")


def hav(lat1, lng1, lat2, lng2) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def find_equirect(pano_id: str) -> Path | None:
    for d in PANO_DIRS:
        p = Path(d) / f"{pano_id}.jpg"
        if p.exists():
            return p
    return None


def summarize(name: str, errs: list[float]) -> None:
    e = sorted(errs)
    n = len(e)
    w = lambda km: sum(x <= km for x in e) / n * 100
    print(f"  {name:22} median {e[n//2]:8.1f} km   mean {sum(e)/n:8.1f} km   "
          f"@1km {w(1):5.1f}%  @25km {w(25):5.1f}%  @200km {w(200):5.1f}%")


@app.command()
def main(
    country: str = typer.Option("JPN", help="alpha-3 to test"),
    n: int = typer.Option(60, help="how many test panos"),
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    device: str = typer.Option("cpu", help="cpu (vLLM owns the GPUs)"),
    tile_size: int = typer.Option(896),
    urban_only: bool = typer.Option(False, "--urban-only",
        help="restrict to is_urban=1 panos — the population that actually has "
             "signage for a VLM to read"),
    out: Path = typer.Option(Path("/tmp/ab_gemma_stage2.json")),
) -> None:
    dev = torch.device(device)
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    sql = ("SELECT pano_id, lat, lng, country_code, country_name FROM panos "
           "WHERE split='test' AND country_code=?")
    if urban_only:
        sql += " AND is_urban=1"
    rows = con.execute(sql, (country,)).fetchall()
    random.seed(13)
    random.shuffle(rows)

    sample = []
    for pid, lat, lng, cc, cn in rows:
        p = find_equirect(pid)
        if p is not None:
            sample.append((pid, lat, lng, cc, cn, p))
        if len(sample) >= n:
            break
    print(f"{len(sample)} {country} test panos with equirects on disk", flush=True)
    if not sample:
        raise typer.Exit(1)

    print("loading Stage 1 (this is the slow part on CPU) ...", flush=True)
    cells = CellVocab.from_parquet(path=cells_parquet)
    model = load_checkpoint(ckpt, cells, dev)
    cvocab = load_country_vocab_for_ckpt(ckpt)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    pn._normalised_features()
    if dev.type != "cpu":
        pn.features = pn.features[:1].to(dev)
        pn._normalised = pn._normalised.to(dev)
        pn.latlngs = pn.latlngs.to(dev)
        pn.cell_starts = pn.cell_starts.to(dev)
    reverse_geo.load_gadm()
    print("ready\n", flush=True)

    results = []
    t_start = time.time()
    for i, (pid, lat, lng, cc, cn, path) in enumerate(sample, 1):
        try:
            pix = render_crops_on_the_fly(path)
        except Exception as e:
            print(f"[{i}] {pid} crop render failed: {e!r}", flush=True)
            continue

        t0 = time.time()
        s1 = predict_one(
            model, cells, pix, dev,
            protonet=pn, protonet_select_topk=500, protonet_neighbor_pool=True,
            country_vocab=cvocab, hier_l3_topk=0, hier_l6_topk=0, hier_l9_topk=0,
            use_joint=False,
        )
        s1_s = time.time() - t0
        s1_lat, s1_lng = s1["final_lat"], s1["final_lng"]
        s1_err = hav(lat, lng, s1_lat, s1_lng)

        # Stage 1's own country call (what the refiner is constrained to).
        s1_geo = reverse_geo.reverse_geocode(s1_lat, s1_lng) or {}
        s1_cc = s1_geo.get("country_code")
        s1_cn = s1_geo.get("country_name")

        equirect = Image.open(path).convert("RGB")
        ref = gemma_refine(equirect, s1_lat, s1_lng, s1_cc, s1_cn,
                           tile_size=tile_size)

        if ref.used:
            fin_lat, fin_lng = ref.lat, ref.lng
        else:
            fin_lat, fin_lng = s1_lat, s1_lng
        fin_err = hav(lat, lng, fin_lat, fin_lng)

        results.append({
            "pano_id": pid, "truth": [lat, lng],
            "s1": [s1_lat, s1_lng], "s1_err": s1_err, "s1_cc": s1_cc,
            "used": ref.used, "reason": ref.reason, "place": ref.place,
            "confidence": ref.confidence, "n_text": len(ref.text),
            "final_err": fin_err, "km_moved": ref.km_from_stage1,
            "s1_seconds": round(s1_s, 1), "vlm_seconds": round(ref.vlm_seconds, 1),
        })
        tag = "COMMIT" if ref.used else f"defer({ref.reason})"
        delta = f"{s1_err:7.1f} -> {fin_err:7.1f} km"
        print(f"[{i}/{len(sample)}] {delta}  {tag}"
              f"{'  ' + str(ref.place) if ref.place else ''}", flush=True)
        json.dump(results, open(out, "w"), indent=1)

    n_ok = len(results)
    if not n_ok:
        print("no results"); raise typer.Exit(1)
    committed = [r for r in results if r["used"]]
    helped = [r for r in committed if r["final_err"] < r["s1_err"] - 1]
    hurt = [r for r in committed if r["final_err"] > r["s1_err"] + 1]

    print(f"\n{'='*72}\n{country}: Stage 1 vs Stage 1 + Gemma  (n={n_ok})\n{'='*72}")
    summarize("Stage 1 alone", [r["s1_err"] for r in results])
    summarize("Stage 1 + Gemma", [r["final_err"] for r in results])
    print(f"\n  committed: {len(committed)}/{n_ok} ({len(committed)/n_ok*100:.0f}%)   "
          f"helped: {len(helped)}   hurt: {len(hurt)}")
    if committed:
        summarize("  (committed only) s1", [r["s1_err"] for r in committed])
        summarize("  (committed only) s2", [r["final_err"] for r in committed])
    from collections import Counter
    print("\n  defer reasons:", dict(Counter(r["reason"] for r in results if not r["used"])))
    print(f"  mean latency: stage1 {sum(r['s1_seconds'] for r in results)/n_ok:.1f}s  "
          f"gemma {sum(r['vlm_seconds'] for r in results)/n_ok:.1f}s")
    print(f"  total wall {(time.time()-t_start)/60:.1f} min -> {out}")


if __name__ == "__main__":
    app()
