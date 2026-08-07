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


# GeoGuessr World map: score = 5000 * exp(-10 * d / 1491.6 km) = 5000 * exp(-d/149.16).
# Using the game's own scale makes the reward the normalised score, so "reward"
# and "what we are actually optimising" cannot drift apart.
GG_TAU_KM = 149.16

# What we get by NOT overriding Stage 1 — i.e. the value of abstaining. Anchored
# on the deployed median so the policy only overrides when it beats the fallback.
STAGE1_FALLBACK_KM = 24.9


def geo_similarity_reward(pred_km: float | None, *, tau_km: float = GG_TAU_KM,
                          abstain_km: float = STAGE1_FALLBACK_KM) -> float:
    """Normalised GeoGuessr score in [0, 1] for a Stage-2 answer.

    exp(-d/149.16) is the game's own curve, so 0 km -> 1.0, 25 km -> 0.85,
    150 km -> 0.37. The previous tau of 25 km was ~6x sharper than the objective
    it claimed to proxy, which distorted every relative advantage.

    ABSTENTION is scored as the reward of the Stage-1 answer we fall back to,
    not an arbitrary constant. That makes the decision rule correct by
    construction: overriding Stage 1 pays only when the VLM expects to beat it.
    The old pairing (tau 25, abstain 0.15) made abstention optimal beyond 47 km
    expected error — a range where the real game still pays ~3,600 of 5,000
    points — so it trained the policy to stay silent exactly when it was useful.
    """
    if pred_km is None:
        return float(math.exp(-max(0.0, abstain_km) / tau_km))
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
    n_parse_fail = 0
    for i, (pid, lat, lng, cn, path) in enumerate(sample, 1):
        tiles = equirect_to_perspective_tiles(
            Image.open(path).convert("RGB"), headings=DEFAULT_HEADINGS, size=tile_size)
        comps, rewards = [], []
        for j in range(k):
            # GRPO needs DIVERSE completions: the group-relative advantage is
            # computed against the group mean, so identical samples give an
            # advantage of exactly 0 for every completion and the run teaches
            # nothing. ask_gemma used to hard-code temperature 0.0 and this
            # option was never plumbed through, which made best-of-K identical
            # to greedy by construction — and the headroom check below could
            # only ever print "RL will not rescue it". Sample the first
            # completion greedily as the reference, the rest at `temperature`.
            parsed, secs = ask_gemma(
                tiles, cn or country, headings=DEFAULT_HEADINGS,
                temperature=0.0 if j == 0 else temperature,
            )
            if parsed is None:
                # A failed call/parse is a HARNESS or format failure, not a
                # geographic one. Scoring it 0.0 made it worse than abstaining
                # (which also falls back to Stage 1), teaching the policy to
                # avoid the format rather than to locate better. Score it as the
                # fallback and count it separately so a broken endpoint shows up
                # as a failure rate rather than as "the model got worse".
                n_parse_fail += 1
                comps.append(None); rewards.append(geo_similarity_reward(None)); continue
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
    print(f"parse/call failures: {n_parse_fail} of {len(sample)*k} completions")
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
