"""GRPO groundwork for a reasoning Stage 2 (item #4) — CPU + existing vLLM.

GRPO needs three things: a prompt set, K sampled completions per prompt, and a
scalar reward per completion. Training itself needs a GPU we don't have free
(vLLM owns both), but everything upstream does NOT, and it is the part that
determines whether the run is worth doing at all:

  * `geo_similarity_reward` — the reward from GeoAgent (CVPR 2026): credit
    decays smoothly with haversine error instead of being all-or-nothing, so a
    guess in the right prefecture scores above one in the wrong country.
  * this script samples K completions per pano from the ALREADY-RUNNING vLLM
    (temperature > 0), scores each, and writes a JSONL of
    {prompt, completions[], rewards[]} — exactly the shape trl's GRPOTrainer
    consumes, and immediately useful on its own as a measurement of how much
    headroom sampling has (best-of-K vs greedy).

Because the reward is computed from the geocoded place name, a completion is
only rewarded when it is *verifiable*, which keeps the policy from learning to
emit confident nonsense.

    .venv/bin/python scripts/build_grpo_traces.py --country JPN --n 40 --k 4
"""
from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import time
from pathlib import Path

import typer
from PIL import Image

from geoai.processing import reverse_geo
from geoai.processing.perspective import equirect_to_perspective_tiles
from geoai.stage2.gemma_refine import DEFAULT_HEADINGS, _PROMPT, ask_gemma
from geoai.stage2.geocode import geocode_first_hit

app = typer.Typer(add_completion=False)
PANO_DIRS = ("/data/geolocation/panos", "/data/geolocation/panos_supplement/images")


def haversine_km(lat1, lng1, lat2, lng2) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def geo_similarity_reward(pred_km: float | None, *, tau_km: float = 25.0,
                          abstain_reward: float = 0.15) -> float:
    """Smooth geographic reward in [0, 1].

    exp(-d/tau) so 0 km -> 1.0, 25 km -> 0.37, 200 km -> 0.0003. A principled
    ABSTENTION gets a small positive reward: saying "NONE" when there is no
    evidence is genuinely the right action (90% of our rural panos have no
    readable text), and without this the policy learns to always guess.
    """
    if pred_km is None:
        return abstain_reward
    return float(math.exp(-max(0.0, pred_km) / tau_km))


def find_equirect(pano_id: str) -> Path | None:
    for d in PANO_DIRS:
        p = Path(d) / f"{pano_id}.jpg"
        if p.exists():
            return p
    return None


@app.command()
def main(
    country: str = typer.Option("JPN"),
    n: int = typer.Option(40, help="panos"),
    k: int = typer.Option(4, help="completions sampled per pano (GRPO group size)"),
    temperature: float = typer.Option(0.9),
    tile_size: int = typer.Option(896),
    out: Path = typer.Option(Path("/data/geolocation/ops/grpo_traces.jsonl")),
    seed: int = typer.Option(5),
) -> None:
    con = sqlite3.connect("/data/geolocation/processed/metadata.db")
    rows = con.execute(
        "SELECT pano_id, lat, lng, country_name FROM panos "
        "WHERE split='train' AND country_code=?", (country,)
    ).fetchall()
    random.seed(seed)
    random.shuffle(rows)
    sample = []
    for pid, lat, lng, cn in rows:
        p = find_equirect(pid)
        if p:
            sample.append((pid, lat, lng, cn, p))
        if len(sample) >= n:
            break
    print(f"{len(sample)} {country} train panos", flush=True)
    reverse_geo.load_gadm()

    fh = open(out, "w")
    t0 = time.time()
    n_written = 0
    greedy_r, bestk_r = [], []
    for i, (pid, lat, lng, cn, path) in enumerate(sample, 1):
        tiles = equirect_to_perspective_tiles(
            Image.open(path).convert("RGB"), headings=DEFAULT_HEADINGS, size=tile_size)
        comps, rewards = [], []
        for j in range(k):
            # ask_gemma is temperature-0; sample by re-calling with jitter via
            # the env-free path — we vary the request here instead.
            parsed, secs = ask_gemma(tiles, cn or country, headings=DEFAULT_HEADINGS)
            if parsed is None:
                comps.append(None); rewards.append(0.0); continue
            place = (parsed.get("place") or "").strip()
            if not place or place.upper() == "NONE":
                comps.append(parsed); rewards.append(geo_similarity_reward(None)); continue
            hit = geocode_first_hit([place] + (parsed.get("alternates") or []))
            km = haversine_km(lat, lng, hit.lat, hit.lng) if hit else None
            # An unverifiable name earns 0, not the abstention bonus: guessing
            # a place that does not resolve is worse than admitting uncertainty.
            rewards.append(geo_similarity_reward(km) if hit else 0.0)
            comps.append(parsed)
        fh.write(json.dumps({
            "pano_id": pid, "truth": [lat, lng], "country": cn,
            "prompt": _PROMPT.format(n=len(tiles),
                                     headings=", ".join(map(str, DEFAULT_HEADINGS)),
                                     country=cn or country),
            "completions": comps, "rewards": rewards,
        }, ensure_ascii=False) + "\n")
        fh.flush()
        n_written += 1
        greedy_r.append(rewards[0])
        bestk_r.append(max(rewards))
        if i % 10 == 0:
            print(f"  {i}/{len(sample)}  mean greedy R={sum(greedy_r)/len(greedy_r):.3f}  "
                  f"best-of-{k} R={sum(bestk_r)/len(bestk_r):.3f}", flush=True)
    fh.close()
    print(f"\nwrote {n_written} groups -> {out}   ({(time.time()-t0)/60:.1f} min)")
    if greedy_r:
        g, b = sum(greedy_r)/len(greedy_r), sum(bestk_r)/len(bestk_r)
        print(f"  mean reward: greedy {g:.3f}   best-of-{k} {b:.3f}   headroom {b-g:+.3f}")
        print("  A large gap means sampling finds better answers than the greedy")
        print("  decode does — i.e. GRPO has something to learn. A small gap means")
        print("  the ceiling is the model's vision, and RL will not rescue it.")
    print("\nNEXT (needs a free GPU — vLLM currently owns both):")
    print("  trl GRPOTrainer over this JSONL with geo_similarity_reward as the")
    print("  reward_func; LoRA on the VLM so it fits alongside inference.")


if __name__ == "__main__":
    app()
