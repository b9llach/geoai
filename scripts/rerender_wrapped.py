"""Re-render crops for panoramas stored with tile-wrap padding.

Old-generation panos are stored padded to whole 512px tiles, and the padding is
a wrapped COPY of the leftmost columns (see perspective.sphere_view). Every crop
rendered before that fix mapped the padded width onto 360 degrees, so those
panos have systematically wrong view geometry — 7.5-24.4 degrees of yaw error
and ~7.7% horizontal stretch.

crop_runner only renders panos with no crops rows, so it will not touch these:
they already have (wrong) crops. This forces a re-render for exactly the
affected subset, in place, and is resumable — completed ids are appended to a
ledger so an interrupted pass skips what it already did.

    .venv/bin/python scripts/rerender_wrapped.py --scan     # count only
    .venv/bin/python scripts/rerender_wrapped.py --workers 24
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sqlite3
import time
from pathlib import Path

import typer
from PIL import Image
from tqdm import tqdm

from geoai.config import CROP_HEADINGS_DEG, METADATA_DB
from geoai.processing.crop_runner import _expected_crop_paths, _shard_dir
from geoai.processing.perspective import equirect_to_perspective_crops

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)

LEDGER = Path("/data/geolocation/ops/rerender_wrapped.done")


def _dims(args: tuple[str, str]) -> tuple[str, str, int, int]:
    """Header-only read — PIL does not decode pixels for .size."""
    pid, path = args
    try:
        with Image.open(path) as im:
            w, h = im.size
        return pid, path, w, h
    except Exception:
        return pid, path, 0, 0


def _render(args: tuple[str, str]) -> tuple[str, str | None]:
    pid, path = args
    try:
        out_dir = _shard_dir(pid)
        out_dir.mkdir(parents=True, exist_ok=True)
        equirect_to_perspective_crops(Path(path), out_dir, pid)
        return pid, None
    except Exception as e:
        return pid, repr(e)


@app.command()
def main(
    db_path: Path = typer.Option(METADATA_DB),
    workers: int = typer.Option(24),
    scan_only: bool = typer.Option(False, "--scan"),
    limit: int = typer.Option(0),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    con = sqlite3.connect(db_path)
    rows = con.execute(
        "SELECT pano_id, equirect_path FROM panos WHERE equirect_path IS NOT NULL"
    ).fetchall()
    log.info(f"{len(rows):,} catalogued panos; reading image headers with {workers} workers")

    ctx = mp.get_context("spawn")
    t0 = time.time()
    wrapped: list[tuple[str, str]] = []
    n_missing = 0
    with ctx.Pool(workers) as pool:
        for pid, path, w, h in tqdm(
            pool.imap_unordered(_dims, rows, chunksize=512),
            total=len(rows), unit="pano",
        ):
            if w == 0:
                n_missing += 1
            elif w != 2 * h:
                wrapped.append((pid, path))
    log.info(
        f"scan done in {(time.time()-t0)/60:.1f} min: "
        f"{len(wrapped):,} wrapped ({len(wrapped)/max(len(rows),1)*100:.1f}%), "
        f"{n_missing:,} unreadable/missing"
    )
    if scan_only:
        return

    done: set[str] = set()
    if LEDGER.exists():
        done = {ln.strip() for ln in LEDGER.read_text().splitlines() if ln.strip()}
        log.info(f"ledger: {len(done):,} already re-rendered; skipping those")
    todo = [r for r in wrapped if r[0] not in done]
    if limit:
        todo = todo[:limit]
    if not todo:
        log.info("nothing to do")
        return

    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"re-rendering {len(todo):,} panos x {len(CROP_HEADINGS_DEG)} crops")
    n_ok = n_err = 0
    t0 = time.time()
    with ctx.Pool(workers, maxtasksperchild=2_000) as pool, open(LEDGER, "a") as ledger:
        bar = tqdm(pool.imap_unordered(_render, todo, chunksize=16),
                   total=len(todo), unit="pano")
        for pid, err in bar:
            if err:
                n_err += 1
                if n_err <= 10:
                    log.warning(f"{pid}: {err}")
            else:
                n_ok += 1
                ledger.write(pid + "\n")
                if n_ok % 2000 == 0:
                    ledger.flush()
            bar.set_postfix(ok=n_ok, err=n_err,
                            rate=f"{n_ok/max(time.time()-t0,1):.0f}/s")
    log.info(f"done: {n_ok:,} re-rendered, {n_err:,} errors, "
             f"{(time.time()-t0)/60:.1f} min")
    log.info("NEXT: rebuild the ProtoNet index — its prototypes encode the old, "
             "distorted crops and are now inconsistent with the corpus.")


if __name__ == "__main__":
    app()
