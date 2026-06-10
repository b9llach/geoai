# geoai standalone

Self-contained inference API for the Stage 1 Street View geolocation model.
Give someone this folder (including `weights/`) and they can run the model
with one command — no repo, no database, no GPU required.

## Setup

```bash
pip install -r requirements.txt
```

First run downloads the SigLIP2 backbone *config* from Hugging Face
(weights come from `weights/model.safetensors`, so it's a small download).

## Run

```bash
python main.py           # CPU (a prediction takes a few seconds)
python main.py --gpu     # CUDA — sub-second predictions (needs ~12 GB VRAM)
python main.py --port 9000
```

Startup loads ~6.5 GB of weights and builds a cell-neighbor map — allow
~1–2 minutes. Then open <http://localhost:8000/> for a drag-and-drop map UI.

## API

```bash
curl -X POST http://localhost:8000/predict -F "file=@photo.jpg"
```

```json
{
  "lat": 48.8566, "lng": 2.3522,
  "country_top": ["FRA", "BEL", "CHE"],
  "country_probs": [0.97, 0.01, 0.01],
  "protonet_used": true,
  "per_level": {"3": [...], "6": [...], "9": [...], "12": [...]},
  "input_type": "panorama (4 crops rendered, aspect=2.00)",
  "seconds": 4.9
}
```

- **Equirectangular panoramas** (aspect ~2:1) are rendered into the four
  90° perspective crops the model was trained on — best accuracy.
- **Any other photo** is accepted too (`mode=single` is forced by aspect),
  tiled across the 4 views; expect degraded accuracy.
- `mode` form field: `auto` (default) / `panorama` / `single`.

## Files

```
main.py           the API (FastAPI + uvicorn), python main.py and go
index.html        browser UI (Leaflet map, drag/drop/paste)
geolite/          minimal inference library (model, cells, ProtoNet)
weights/
  model.safetensors    Stage 1 checkpoint  (~2.6 GB)
  protonet_l9.pt       prototype index     (~3.8 GB)
  cells.parquet        S2 cell vocabulary  (~45 MB)
  country_vocab.json   country labels
```
