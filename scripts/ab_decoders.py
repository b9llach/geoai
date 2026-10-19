"""Usage: ab_decoders.py <ckpt> <cells.parquet> <cache from cache_val_view_embeddings.py> <device> [--tta]

Compare Stage 1 decoders on cached val embeddings. Same model, same features, only the decode changes."""
import sys, math, json, torch, numpy as np
from pathlib import Path
from geoai.stage1.cells import CellVocab
from geoai.stage1.predict import load_checkpoint, load_country_vocab_for_ckpt
from geoai.stage1.train import _build_cell_to_country

ckpt, parquet, cache, dev = Path(sys.argv[1]), sys.argv[2], sys.argv[3], torch.device(sys.argv[4])
TTA = "--tta" in sys.argv
LV = (3, 6, 9, 12)
cells = CellVocab.from_parquet(parquet, levels=LV, min_count={3: 1, 6: 1, 9: 2, 12: 5})
m = load_checkpoint(ckpt, cells, dev)
cv = load_country_vocab_for_ckpt(ckpt)
D = torch.load(cache)
N = D["emb"].shape[0]
C = {l: cells.centroids_tensor(l, dev).double() for l in LV}
PM = {(c, p): cells.parent_map(c, p).to(dev) for c, p in [(6, 3), (9, 6), (12, 9), (9, 3)]}
c2c9 = _build_cell_to_country(cells, cv)[9].to(dev) if (cv and m.country_head is not None) else None
SCALE = 2000.0

def hav(a, b):  # [...,2] deg -> km, broadcast
    a, b = torch.deg2rad(a.double()), torch.deg2rad(b.double())
    dl, dg = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    h = torch.sin(dl / 2) ** 2 + torch.cos(a[..., 0]) * torch.cos(b[..., 0]) * torch.sin(dg / 2) ** 2
    return 2 * 6371.0 * torch.asin(torch.clamp(h.sqrt(), max=1.0))

def feats(e):
    shifts = range(4) if TTA else [0]
    return [m.project_pooled(e, shift=s) for s in shifts]

def head(i, f, prev_idx=None, soft=None):
    if i == 0: x = f
    else:
        emb = m.cell_embeds[i - 1].weight
        pe = soft @ emb if soft is not None else emb[prev_idx]
        x = torch.cat([f, pe], -1)
    return m.heads[i](x).float()

def avg(fs, fn):  # average logits over TTA shifts
    return torch.stack([fn(f) for f in fs]).mean(0)

def beam_marginal(fs, B=(5, 10, 10)):
    """Strict factorization P(c)=P(c3)P(c6|c3)P(c9|c6)P(c12|c9), each conditional restricted to
    the parent's children and renormalised; beam B at each parent level. Returns per-level marginals."""
    bs = fs[0].shape[0]
    out = {3: avg(fs, lambda f: head(0, f)).softmax(-1)}
    for i, (lvl, par) in enumerate([(6, 3), (9, 6), (12, 9)], start=1):
        pp = out[par]
        tv, ti = pp.topk(B[i - 1], -1)
        tv = tv / tv.sum(-1, keepdim=True)
        pm = PM[(lvl, par)]
        marg = torch.zeros(bs, cells.vocab_size(lvl), device=dev)
        for j in range(ti.shape[1]):
            lg = avg(fs, lambda f: head(i, f, prev_idx=ti[:, j]))
            lg = lg.masked_fill(pm[None, :] != ti[:, j:j + 1], -1e9)
            marg += tv[:, j:j + 1] * lg.softmax(-1)
        out[lvl] = marg
    return out

def mbr(p, lvl, ncand=300, nsupp=3000, snap_km=None):
    """Choose the candidate centroid maximising expected GeoGuessr score under p (over lvl cells)."""
    sv, si = p.topk(min(nsupp, p.shape[-1]), -1)
    sv = sv / sv.sum(-1, keepdim=True)
    cand = si[:, :ncand]
    d = hav(C[lvl][cand][:, :, None, :], C[lvl][si][:, None, :, :])       # [B,nc,ns]
    es = (torch.exp(-d / SCALE) * sv[:, None, :].double()).sum(-1)         # [B,nc]
    pick = cand.gather(1, es.argmax(-1, keepdim=True))[:, 0]
    if snap_km is None: return C[lvl][pick]
    # keep MBR's region choice, then take the most probable cell within snap_km of it
    dd = hav(C[lvl][pick][:, None, :], C[lvl][cand])
    s = torch.where(dd < snap_km, sv[:, :ncand].double(), torch.tensor(-1.0, device=dev, dtype=torch.double))
    return C[lvl][cand.gather(1, s.argmax(-1, keepdim=True))[:, 0]]

R = {}
def add(name, ll):
    R.setdefault(name, []).append(ll)

with torch.no_grad():
    for s in range(0, N, 64):
        e = D["emb"][s:s + 64].to(dev).float()
        tl = D["latlng"][s:s + 64].to(dev)
        tc = {l: D["cells"][l][s:s + 64].to(dev) for l in LV}
        fs = feats(e)
        # --- greedy argmax chain (= train-time val metric), per level
        lg = {}
        prev = None
        for i, lvl in enumerate(LV):
            lg[lvl] = avg(fs, lambda f: head(i, f, prev_idx=prev))
            prev = lg[lvl].argmax(-1)
        add("greedy L12 argmax (train metric)", C[12][lg[12].argmax(-1)])
        add("greedy L9 argmax", C[9][lg[9].argmax(-1)])
        # --- oracle parents (diagnostic: how much is chain error)
        prev = None
        for i, lvl in enumerate(LV):
            lo = avg(fs, lambda f: head(i, f, prev_idx=prev))
            if lvl == 9: add("ORACLE-parents L9 argmax", C[9][lo.argmax(-1)])
            t = tc[lvl]; prev = torch.where(t < 0, lo.argmax(-1), t)
        # --- soft (expected-embedding) conditioning
        soft, sl = None, {}
        for i, lvl in enumerate(LV):
            sl[lvl] = avg(fs, lambda f: head(i, f, soft=soft)); soft = sl[lvl].softmax(-1)
        add("soft-cond L9 argmax", C[9][sl[9].argmax(-1)])
        # --- unmasked mixture: weight each parent branch's FULL child distribution by the parent prob
        mix = {3: sl[3].softmax(-1)}
        for i, (lvl, par) in enumerate([(6, 3), (9, 6)], start=1):
            tv, ti = mix[par].topk(5, -1); tv = tv / tv.sum(-1, keepdim=True)
            mix[lvl] = sum(tv[:, j:j+1] * avg(fs, lambda f: head(i, f, prev_idx=ti[:, j])).softmax(-1) for j in range(5))
        add("mixture(top5 parents, unmasked) L9 argmax", C[9][mix[9].argmax(-1)])
        # --- bottom-up refinement: re-derive parent posteriors from the FINE head's mass, re-condition softly
        p9 = sl[9].softmax(-1)
        for it in range(2):
            p6 = torch.zeros(p9.shape[0], cells.vocab_size(6), device=dev).index_add_(1, PM[(9, 6)].clamp(min=0), p9)
            p3 = torch.zeros(p9.shape[0], cells.vocab_size(3), device=dev).index_add_(1, PM[(9, 3)].clamp(min=0), p9)
            l6 = avg(fs, lambda f: head(1, f, soft=p3)); p6 = 0.5 * p6 + 0.5 * l6.softmax(-1)
            l9 = avg(fs, lambda f: head(2, f, soft=p6)); p9 = l9.softmax(-1)
            add(f"bottom-up soft refine x{it+1} L9 argmax", C[9][p9.argmax(-1)])
        ps = sl[9].softmax(-1)
        add("soft-cond + MBR", mbr(ps, 9))
        if c2c9 is not None:
            cp = avg(fs, lambda f: m.country_head(f).float()).softmax(-1)
            w = torch.where(c2c9[None] >= 0, cp.gather(1, c2c9.clamp(min=0)[None].expand(cp.shape[0], -1)), torch.zeros_like(ps))
            pc = ps * w; pc = pc / pc.sum(-1, keepdim=True)
            add("soft-cond + country product L9 argmax", C[9][pc.argmax(-1)])
            pc2 = ps * w.sqrt(); pc2 = pc2 / pc2.sum(-1, keepdim=True)
            add("soft-cond + sqrt(country) L9 argmax", C[9][pc2.argmax(-1)])
        # --- beam marginal
        bm = beam_marginal(fs)
        add("beam-marginal L9 argmax", C[9][bm[9].argmax(-1)])
        add("beam-marginal L12 argmax", C[12][bm[12].argmax(-1)])
        p9 = bm[9]
        if c2c9 is not None:
            cp = avg(fs, lambda f: m.country_head(f).float()).softmax(-1)
            w = torch.where(c2c9[None] >= 0, cp.gather(1, c2c9.clamp(min=0)[None].expand(cp.shape[0], -1)), torch.zeros_like(p9))
            p9c = p9 * w; p9c = p9c / p9c.sum(-1, keepdim=True)
            add("beam + country-head product, L9 argmax", C[9][p9c.argmax(-1)])
            add("beam + country + MBR", mbr(p9c, 9))
            add("beam + country + MBR-region, snap 250km", mbr(p9c, 9, snap_km=250))
        add("beam + MBR (GeoGuessr-optimal)", mbr(p9, 9))
        add("beam + MBR-region, snap 250km", mbr(p9, 9, snap_km=250))
        add("greedy + MBR", mbr(lg[9].softmax(-1), 9))
        R.setdefault("_truth", []).append(tl)

T = torch.cat(R.pop("_truth"))
base = None
print(f"{ckpt}  n={N}  tta={TTA}")
print(f"{'decoder':44s} {'median':>8s} {'mean':>7s} {'<25km':>6s} {'>2500':>6s} {'score':>6s} {'Δscore±se':>12s}")
for k, v in R.items():
    if v[0] is None: continue
    d = hav(torch.cat(v), T).cpu().numpy()
    sc = 5000 * np.exp(-d / SCALE)
    if base is None: base = sc
    diff = sc - base
    print(f"{k:44s} {np.median(d):8.1f} {d.mean():7.0f} {100*(d<25).mean():5.1f}% {100*(d>2500).mean():5.2f}% {sc.mean():6.0f} "
          f"{diff.mean():+6.0f}±{diff.std()/math.sqrt(len(d)):.0f}")
