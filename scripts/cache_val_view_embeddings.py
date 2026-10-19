"""Cache per-view backbone embeddings for a fixed val sample, so decoders can be compared cheaply."""
import sys, json, random, torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from geoai.stage1.cells import CellVocab
from geoai.stage1.dataset import PanoDataset, collate
from geoai.stage1.predict import load_checkpoint, load_country_vocab_for_ckpt

ckpt, parquet, out, dev = Path(sys.argv[1]), sys.argv[2], sys.argv[3], torch.device(sys.argv[4])
N = int(sys.argv[5]) if len(sys.argv) > 5 else 8000
cells = CellVocab.from_parquet(parquet, levels=(3, 6, 9, 12), min_count={3: 1, 6: 1, 9: 2, 12: 5})
if (ckpt / "cells_signature.json").exists():
    sig = json.load(open(ckpt / "cells_signature.json"))
else:
    from safetensors import safe_open
    with safe_open(str(ckpt / "model.safetensors"), "pt") as f:
        ks = {k.replace("_orig_mod.", "").replace("module.", ""): k for k in f.keys()}
        sig = {str(l): f.get_slice(ks[f"heads.{i}.weight"]).get_shape()[0] for i, l in enumerate((3, 6, 9, 12))}
got = {str(l): cells.vocab_size(l) for l in cells.levels}
assert got == sig, (got, sig)
cv = load_country_vocab_for_ckpt(ckpt)
model = load_checkpoint(ckpt, cells, dev)
ds = PanoDataset(cells, split="val", augment=False, countries=cv)
idx = sorted(random.Random(0).sample(range(len(ds)), N))
dl = DataLoader(Subset(ds, idx), batch_size=16, num_workers=8, collate_fn=collate)
E, LL, CI, CC, PID = [], [], {l: [] for l in cells.levels}, [], []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for i, b in enumerate(dl):
        E.append(model.encode_views_unconcat(b["pixel_values"].to(dev)).float().half().cpu())
        LL.append(b["latlng"]); CC.append(b["country_idx"]); PID += b["pano_ids"]
        for l in cells.levels: CI[l].append(b["cell_indices"][l])
        if i % 50 == 0: print(i * 16, flush=True)
torch.save({"emb": torch.cat(E), "latlng": torch.cat(LL), "country_idx": torch.cat(CC),
            "cells": {l: torch.cat(v) for l, v in CI.items()}, "pano_ids": PID}, out)
print("done", out)
