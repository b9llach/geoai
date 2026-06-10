"""geoai standalone — single-file API around the Stage 1 geolocation model.

Run:
    python main.py            # CPU
    python main.py --gpu      # CUDA if available
    python main.py --port 9000

Then open http://localhost:8000/ for the drag-and-drop map UI, or:

    curl -X POST http://localhost:8000/predict -F "file=@photo.jpg"

Response: {"lat": ..., "lng": ..., "country_top": ["USA", ...], ...}

Expects the model files in ./weights/ :
    model.safetensors      Stage 1 checkpoint (SigLIP2 + hierarchical heads)
    protonet_l9.pt         prototype index (per-cell training-pano features)
    cells.parquet          S2 cell vocabulary
    country_vocab.json     country-head label list
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from geolite.cells import CellVocab
from geolite.country_vocab import CountryVocab
from geolite.infer import l9_neighbor_map, load_checkpoint, predict_one, process_image
from geolite.protonet import ProtoNetIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("main")

HERE = Path(__file__).resolve().parent
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    wd = _state["weights_dir"]
    device = _state["device"]
    t0 = time.time()

    log.info(f"loading cell vocab from {wd / 'cells.parquet'} ...")
    cells = CellVocab.from_parquet(path=wd / "cells.parquet")
    log.info(f"  {cells}")

    log.info(f"loading model on {device} ...")
    model = load_checkpoint(wd, cells, device)

    cv_path = wd / "country_vocab.json"
    country_vocab = CountryVocab.from_json(cv_path) if cv_path.exists() else None

    log.info("loading ProtoNet index (this is the big file) ...")
    pn_path = wd / "protonet_l9.pt"
    protonet = None
    if pn_path.exists():
        protonet = ProtoNetIndex.from_file(pn_path, device="cpu")
        log.info(f"  {protonet}")
        # Normalize on CPU (avoids the fp32 upcast spike on small GPUs), then
        # move only what inference needs to the target device.
        protonet._normalised_features()
        protonet.features = protonet.features[:1].to(device)  # stub keeps .device/.dim
        protonet._normalised = protonet._normalised.to(device)
        protonet.latlngs = protonet.latlngs.to(device)
        protonet.cell_starts = protonet.cell_starts.to(device)
    else:
        log.warning("protonet_l9.pt not found — falling back to cell centroids "
                    "(noticeably worse accuracy)")

    log.info("building L9 neighbor map ...")
    l9_neighbor_map(cells)

    _state.update(model=model, cells=cells, protonet=protonet,
                  country_vocab=country_vocab, lock=asyncio.Lock())
    log.info(f"ready in {time.time() - t0:.0f}s on {device}")
    yield


app = FastAPI(title="geoai standalone", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return (HERE / "index.html").read_text()


@app.get("/health")
async def health():
    return {"ok": _state.get("model") is not None, "device": str(_state["device"])}


@app.post("/predict")
async def predict(file: UploadFile = File(...), mode: str = Form("auto")):
    if _state.get("model") is None:
        raise HTTPException(503, "Model still loading")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(400, "Empty file")

    try:
        pixel_values, input_label = process_image(image_bytes, mode)
    except Exception as e:
        raise HTTPException(400, f"Failed to process image: {e!r}")

    t0 = time.time()
    async with _state["lock"]:
        result = predict_one(
            _state["model"], _state["cells"], pixel_values, _state["device"],
            protonet=_state["protonet"], country_vocab=_state["country_vocab"],
        )
    elapsed = time.time() - t0

    per_level = {
        str(lvl): [
            {"prob": c["prob"], "lat": c["lat"], "lng": c["lng"]}
            for c in cands[:5]
        ]
        for lvl, cands in result["per_level"].items()
    }
    return JSONResponse({
        "lat": result["final_lat"],
        "lng": result["final_lng"],
        "final_lat": result["final_lat"],
        "final_lng": result["final_lng"],
        "country_top": result["country_top"],
        "country_probs": result["country_probs"],
        "fallback_used": result["fallback_used"],
        "protonet_used": result["protonet_used"],
        "protonet_info": result["protonet_info"],
        "per_level": per_level,
        "input_type": input_label,
        "seconds": round(elapsed, 2),
    })


def main():
    ap = argparse.ArgumentParser(description="geoai standalone inference API")
    ap.add_argument("--gpu", action="store_true",
                    help="run on CUDA (default: CPU)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--weights", type=Path, default=HERE / "weights",
                    help="directory holding model.safetensors / protonet_l9.pt / "
                         "cells.parquet / country_vocab.json")
    args = ap.parse_args()

    if args.gpu:
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            log.warning("--gpu requested but CUDA is not available — using CPU")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    _state["device"] = device
    _state["weights_dir"] = args.weights

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
