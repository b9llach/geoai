"""Does the (unused) country head fix Europe's border mix-ups? — CPU only.

The deployed path calls predict_one with hier_*_topk=0 and no country_vocab,
so the auxiliary country head — measured at 96.1% top-1 in the deep eval — is
computed and then thrown away. ProtoNet's argmax is free to select a cell
across a national border even when the country head is confident.

That matters far more in Europe than anywhere else. Measured country accuracy:
USA 1.00, India 1.00, Brazil 0.99 versus Norway 0.88, Croatia 0.87, Denmark
0.91, Netherlands 0.91, Poland 0.94, France 0.95. European states are small and
adjacent, so a 50-100 km localization error lands in a different country, and
EU signage harmonisation removes many of the visual metas that separate
countries elsewhere.

This restricts the candidate pool to the country head's top-N countries and
measures the effect, globally and on European queries specifically.

A note on prior evidence: an earlier eval found country masking net-harmful,
but that was the FULL heuristic cascade (hier masks + L6-from-L9 + L12
fallback) where masking compounded with other filters. Masking the ProtoNet
candidate pool alone has never been isolated.

    .venv/bin/python -m scripts.ab_country_mask --val-features /tmp/val_snap.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer
from safetensors import safe_open

from geoai.processing import reverse_geo
from geoai.stage1.cells import CellVocab
from geoai.stage1.country_vocab import CountryVocab
from geoai.stage1.predict import _l9_neighbor_map
from geoai.stage1.protonet import ProtoNetIndex

app = typer.Typer(add_completion=False)

EUROPE = {
    "FRA", "DEU", "POL", "AUT", "SVK", "CZE", "HUN", "ITA", "CHE", "BEL", "NLD",
    "LUX", "DNK", "SWE", "NOR", "FIN", "EST", "LVA", "LTU", "SVN", "HRV", "ESP",
    "PRT", "IRL", "GBR", "ROU", "BGR", "SRB", "GRC",
}
SCORE_D = 1491.6


def hav_km(a, b, c, d):
    R = 6371.0
    p1, p2 = np.radians(a), np.radians(c)
    dp, dl = np.radians(c - a), np.radians(d - b)
    x = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.clip(np.sqrt(x), 0, 1))


def rep(tag, e):
    e = np.sort(np.asarray(e)); n = len(e)
    s = float((5000 * np.exp(-10 * e / SCORE_D)).mean())
    print(f"  {tag:30} n={n:<4} median {e[n//2]:7.1f} km  @25km {(e<=25).mean()*100:5.1f}%  "
          f"@200km {(e<=200).mean()*100:5.1f}%  score {s:6.0f}")


@app.command()
def main(
    ckpt: Path = typer.Option("/data/geolocation/processed/checkpoints/stage1_v3_long/epoch_04"),
    cells_parquet: Path = typer.Option("/data/geolocation/processed/cells_v3.parquet"),
    val_features: Path = typer.Option(Path("/data/geolocation/ops/val_features.npz")),
    select_topk: int = typer.Option(500),
    n_cand: int = typer.Option(50),
    proto_k: int = typer.Option(2, help="k=2 was the sweep winner"),
    temperature: float = typer.Option(0.02),
    out: Path = typer.Option(Path("/data/geolocation/ops/ab_country_mask.json")),
) -> None:
    z = np.load(val_features, allow_pickle=True)
    QF = torch.from_numpy(z["features"]).float()
    qlat, qlng, qcc = z["lat"], z["lng"], z["country"]
    print(f"{QF.shape[0]} held-out queries", flush=True)

    cells = CellVocab.from_parquet(path=cells_parquet)
    pn = ProtoNetIndex.from_file(ckpt / "protonet_l9.pt", device="cpu")
    norm = pn._normalised_features(); latlngs = pn.latlngs; starts = pn.cell_starts
    nbrs = _l9_neighbor_map(cells)
    cvocab = CountryVocab.from_json(ckpt / "country_vocab.json")
    from scripts.build_rerank_dataset import HeadsOnly
    heads = HeadsOnly(ckpt)

    # country head weights straight out of the checkpoint
    W = b = None
    with safe_open(str(ckpt / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in ("country_head.weight", "_orig_mod.country_head.weight"):
            if k in keys:
                W = f.get_tensor(k).float()
                b = f.get_tensor(k.replace("weight", "bias")).float()
    if W is None:
        raise SystemExit("no country head in checkpoint")
    print(f"country head: {W.shape[0]} classes", flush=True)
    reverse_geo.load_gadm()

    rows = []
    for i in range(QF.shape[0]):
        q_raw = QF[i]
        probs = heads.l9_logits(q_raw.unsqueeze(0)).softmax(-1)[0]
        cand = probs.topk(min(select_topk, probs.numel())).indices.tolist()
        q = F.normalize(q_raw.unsqueeze(0), dim=-1).squeeze(0)

        cp = F.softmax(F.linear(q_raw.unsqueeze(0), W, b), dim=-1)[0]
        ctop = cp.topk(3)
        pred_cc = [cvocab.code_at(int(j)) for j in ctop.indices.tolist()]
        pred_p = [float(v) for v in ctop.values.tolist()]

        per = []
        rows_all = []
        for ci in cand:
            segs = []
            for g in [ci] + list(nbrs[ci]):
                a, bb = int(starts[g]), int(starts[g + 1])
                if bb > a:
                    segs.append(np.arange(a, bb, dtype=np.int64))
            rows_all.append(np.concatenate(segs) if segs else np.empty(0, np.int64))
        flat = [r for r in rows_all if r.size]
        if not flat:
            continue
        cat = np.concatenate(flat)
        uniq, inv = np.unique(cat, return_inverse=True)
        sims_u = norm[torch.from_numpy(uniq)].float() @ q
        sims_flat = sims_u[torch.from_numpy(inv)]
        off = 0
        for rws in rows_all:
            m = rws.size
            if m == 0:
                continue
            s = sims_flat[off:off + m]; off += m
            t = min(8, m)
            tp = s.topk(t)
            w = torch.softmax(tp.values / temperature, dim=0)[:proto_k]
            w = w / w.sum()
            ll = latlngs[torch.from_numpy(rws)][tp.indices][:proto_k].float()
            coord = (w.unsqueeze(-1) * ll).sum(0)
            per.append((float(s.max()), float(coord[0]), float(coord[1])))
        per.sort(key=lambda r: -r[0])
        per = per[:n_cand]
        # country of each candidate (GADM on its refined coordinate)
        per = [(s, la, ln, (reverse_geo.reverse_geocode(la, ln) or {}).get("country_code"))
               for s, la, ln in per]
        rows.append({"lat": float(qlat[i]), "lng": float(qlng[i]), "cc": str(qcc[i]),
                     "pred_cc": pred_cc, "pred_p": pred_p, "cand": per})
        if (i + 1) % 100 == 0:
            print(f"  {i+1}", flush=True)

    def pick(r, mode, topn=1):
        cands = r["cand"]
        if mode == "mask":
            allow = set(r["pred_cc"][:topn])
            f = [c for c in cands if c[3] in allow]
            if f:
                cands = f
        return cands[0]

    def errs(mode, topn=1):
        return np.array([hav_km(r["lat"], r["lng"], *pick(r, mode, topn)[1:3]) for r in rows])

    def cc_acc(mode, topn=1):
        ok = [1 for r in rows if pick(r, mode, topn)[3] == r["cc"]]
        return len(ok) / len(rows) * 100

    eu = [i for i, r in enumerate(rows) if r["cc"] in EUROPE]
    print(f"\n{len(rows)} queries; {len(eu)} European\n")
    base, m1, m2 = errs("none"), errs("mask", 1), errs("mask", 2)
    print("=== GLOBAL ===")
    rep("no country mask [current]", base)
    rep("mask -> country top-1", m1)
    rep("mask -> country top-2", m2)
    print(f"  country accuracy: {cc_acc('none'):.1f}% -> top1 {cc_acc('mask',1):.1f}% "
          f"-> top2 {cc_acc('mask',2):.1f}%")
    if eu:
        print("\n=== EUROPE ===")
        rep("no country mask [current]", base[eu])
        rep("mask -> country top-1", m1[eu])
        rep("mask -> country top-2", m2[eu])
        eur = [rows[i] for i in eu]
        a0 = sum(1 for r in eur if pick(r, "none")[3] == r["cc"]) / len(eur) * 100
        a1 = sum(1 for r in eur if pick(r, "mask", 1)[3] == r["cc"]) / len(eur) * 100
        print(f"  country accuracy: {a0:.1f}% -> {a1:.1f}%")
    json.dump({"n": len(rows), "n_eu": len(eu)}, open(out, "w"))


if __name__ == "__main__":
    app()
