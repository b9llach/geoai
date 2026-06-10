"""Inference: checkpoint loading, image -> 4-crop tensor, and the deployed
prediction path (TTA -> hierarchical heads -> ProtoNet top-K content selection
with neighbor pooling -> L9/L12 fallback policy). Vendored/trimmed from
geoai.stage1.predict — behavior matches the production serve's predict_one
call (protonet_select_topk=500, neighbor pooling on, no hier cascade masks,
no joint rerank, no country-prior masking).
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import py360convert
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

from geolite.cells import CellVocab
from geolite.config import (
    CROP_FOV_DEG,
    CROP_HEADINGS_DEG,
    CROP_SIZE,
    SIGLIP_MEAN,
    SIGLIP_STD,
)
from geolite.country_vocab import CountryVocab
from geolite.model import HierarchicalGeocellClassifier
from geolite.protonet import ProtoNetIndex, ProtoNetRefinement
from geolite.refinement import apply_l9_fallback

log = logging.getLogger("geolite")

_TX = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=SIGLIP_MEAN, std=SIGLIP_STD),
])


# ---- checkpoint loading -----------------------------------------------------

def _strip_prefixes(state: dict) -> dict:
    """torch.compile / DDP wrap keys with `_orig_mod.` / `module.` — strip."""
    out = {}
    for k, v in state.items():
        for pref in ("_orig_mod.", "module."):
            if k.startswith(pref):
                k = k[len(pref):]
        out[k] = v
    return out


def load_checkpoint(
    weights_dir: Path, cells: CellVocab, device: torch.device
) -> HierarchicalGeocellClassifier:
    """Build the model and load `<weights_dir>/model.safetensors`."""
    state = load_file(weights_dir / "model.safetensors")
    state = _strip_prefixes(state)

    num_countries = 0
    if "country_head.weight" in state:
        num_countries = int(state["country_head.weight"].shape[0])
        log.info(f"checkpoint has a country head with {num_countries} classes")

    model = HierarchicalGeocellClassifier(cells=cells, num_countries=num_countries)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning(f"missing keys: {len(missing)} (first 3: {missing[:3]})")
    if unexpected:
        log.warning(f"unexpected keys: {len(unexpected)} (first 3: {unexpected[:3]})")
    return model.to(device).eval()


# ---- image -> [4, 3, 384, 384] ---------------------------------------------

def crop_black_bars(img: Image.Image) -> Image.Image:
    """Trim solid-black borders left over from missing pano edge tiles."""
    arr = np.asarray(img.convert("RGB"))
    nonblack = arr.sum(axis=2) > 0
    if not nonblack.any():
        return img
    rows = nonblack.any(axis=1)
    cols = nonblack.any(axis=0)
    rmin = int(rows.argmax())
    rmax = int(len(rows) - 1 - rows[::-1].argmax())
    cmin = int(cols.argmax())
    cmax = int(len(cols) - 1 - cols[::-1].argmax())
    if rmin == 0 and cmin == 0 and rmax == img.height - 1 and cmax == img.width - 1:
        return img
    return img.crop((cmin, rmin, cmax + 1, rmax + 1))


def render_crops(equirect: Image.Image) -> torch.Tensor:
    """Equirectangular pano -> the 4 cardinal 90-degree perspective crops."""
    arr = np.asarray(equirect.convert("RGB"))
    views = []
    for heading in CROP_HEADINGS_DEG:
        crop = py360convert.e2p(
            arr,
            fov_deg=(CROP_FOV_DEG, CROP_FOV_DEG),
            u_deg=heading,
            v_deg=0.0,
            out_hw=(CROP_SIZE, CROP_SIZE),
            in_rot_deg=0,
            mode="bilinear",
        )
        views.append(_TX(Image.fromarray(crop)))
    return torch.stack(views, dim=0)


def process_image(image_bytes: bytes, mode: str = "auto") -> tuple[torch.Tensor, str]:
    """Bytes + mode -> ([4, 3, 384, 384] tensor, label describing the path).

    mode: "auto" (aspect 1.85-2.25 -> equirect), "panorama", or "single".
    Equirect panos are rendered to the 4 crops the model was trained on;
    anything else is tiled 4x (works, but expect degraded accuracy).
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    aspect = img.size[0] / img.size[1]

    if mode == "auto":
        is_equirect = 1.85 <= aspect <= 2.25
    elif mode == "panorama":
        is_equirect = True
    elif mode == "single":
        is_equirect = False
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    if is_equirect:
        img = crop_black_bars(img)
        pixel_values = render_crops(img)
        label = f"panorama (4 crops rendered, aspect={aspect:.2f})"
    else:
        single = _TX(img)
        pixel_values = single.unsqueeze(0).expand(4, -1, -1, -1).contiguous()
        label = f"single image (tiled 4x, aspect={aspect:.2f}, degraded accuracy)"
    return pixel_values, label


# ---- L9 neighbor map (for ProtoNet neighbor pooling) ------------------------

def l9_neighbor_map(cells: CellVocab) -> list[list[int]]:
    """dense L9 idx -> dense idxs of its 8 S2 neighbors that exist in the
    vocab. Built once (~119k cells, a few seconds); cached on the vocab."""
    cached = getattr(cells, "_l9_neighbors", None)
    if cached is not None:
        return cached
    import s2sphere
    n = cells.vocab_size(9)
    out: list[list[int]] = []
    for i in range(n):
        cid = s2sphere.CellId(int(cells.cell_id_at(9, i)))
        nbrs = []
        for nb in cid.get_all_neighbors(9):
            j = cells.index(9, str(nb.id()))
            if j >= 0:
                nbrs.append(j)
        out.append(nbrs)
    cells._l9_neighbors = out
    return out


# ---- the deployed prediction path -------------------------------------------

@torch.no_grad()
def predict_one(
    model: HierarchicalGeocellClassifier,
    cells: CellVocab,
    pixel_values: torch.Tensor,        # [4, 3, H, W]
    device: torch.device,
    protonet: ProtoNetIndex | None = None,
    country_vocab: CountryVocab | None = None,
    k: int = 5,
    # Swept on 1500 held-out val panos: k=2 / t=0.02 beats the original
    # 5 / 0.1 (median 24.5 -> 23.8 km, @1km 4.0 -> 6.1%). Score degrades
    # monotonically for k >= 3, so 5 was on the wrong side of the optimum.
    protonet_k: int = 2,
    protonet_temperature: float = 0.02,
    protonet_select_topk: int = 500,
    protonet_neighbor_pool: bool = True,
    l12_min_count_to_trust: int = 10,
    tta: bool = True,
) -> dict:
    """Single-pano forward + ProtoNet content selection + L9/L12 fallback.

    TTA: SigLIP runs once on the 4 views; feat_proj + heads run 4x under
    cyclic heading shifts and the logits are averaged (~+10% latency,
    typically -2 to -5 km median).
    """
    pix = pixel_values.unsqueeze(0).to(device)
    has_country_head = model.country_head is not None
    country_logits: torch.Tensor | None = None

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        if tta:
            view_emb = model.encode_views_unconcat(pix)        # [1, V, backbone_dim]
            n_shifts = view_emb.shape[1]
            features = []
            level_logits_acc: dict[int, torch.Tensor] = {}
            country_logits_acc: torch.Tensor | None = None
            for shift in range(n_shifts):
                f = model.project_pooled(view_emb, shift=shift)  # [1, proj_dim]
                features.append(f)
                ll = model.heads_forward(f)
                for lvl, lg in ll.items():
                    level_logits_acc[lvl] = (level_logits_acc.get(lvl, 0) + lg)
                if has_country_head:
                    cl = model.country_head(f)
                    country_logits_acc = cl if country_logits_acc is None else (country_logits_acc + cl)
            feat = torch.stack(features, dim=0).mean(dim=0)      # [1, proj_dim]
            logits_per_level = {lvl: v / n_shifts for lvl, v in level_logits_acc.items()}
            if country_logits_acc is not None:
                country_logits = country_logits_acc / n_shifts
        else:
            feat = model.encode_pooled(pix)
            logits_per_level = model.heads_forward(feat)
            if has_country_head:
                country_logits = model.country_head(feat)

    # ---- country head top-1 (report only; no masking in the deployed path) --
    top_country_codes: list[str] = []
    top_country_probs: list[float] = []
    if country_logits is not None and country_vocab is not None:
        probs = country_logits.float().softmax(dim=-1)[0]
        topk = probs.topk(k=min(3, probs.shape[-1]))
        top_country_codes = [
            country_vocab.code_at(int(i)) or "?" for i in topk.indices.cpu().tolist()
        ]
        top_country_probs = [float(p) for p in topk.values.cpu().tolist()]

    # ---- top-K extraction per level -----------------------------------------
    out: dict[int, list[dict]] = {}
    for lvl, logits in logits_per_level.items():
        probs = logits.softmax(dim=-1)
        topk = probs.topk(k=min(k, probs.shape[-1]), dim=-1)
        idxs = topk.indices[0].cpu().tolist()
        ps = topk.values[0].cpu().tolist()
        centroids = cells.centroids_tensor(lvl).cpu().numpy()
        out[lvl] = [
            {"cell_idx": idx, "prob": float(p),
             "lat": float(centroids[idx, 0]), "lng": float(centroids[idx, 1])}
            for idx, p in zip(idxs, ps)
        ]

    # ---- ProtoNet as content-aware selector over the top-K L9 candidates ----
    proto_info: ProtoNetRefinement | None = None
    _protonet_selected = False
    _final_pn_lat = _final_pn_lng = None
    if protonet is not None and protonet_select_topk > 0:
        n_l9 = logits_per_level[9].shape[-1]
        kk = min(protonet_select_topk, n_l9)
        cand_idx = logits_per_level[9].softmax(dim=-1)[0].float().topk(kk).indices.cpu().tolist()
        best_sim, best_ref, best_ci = -1.0, None, None
        nbr_map = l9_neighbor_map(cells) if protonet_neighbor_pool else None
        for ci in cand_idx:
            if nbr_map is not None:
                ref = protonet.refine_multi(feat, [ci] + nbr_map[ci], k=protonet_k,
                                            temperature=protonet_temperature)
            else:
                ref = protonet.refine(feat, cell_idx=ci, k=protonet_k,
                                      temperature=protonet_temperature)
            if ref is not None and ref.top_similarity > best_sim:
                best_sim, best_ref, best_ci = ref.top_similarity, ref, ci
        if best_ref is not None:
            proto_info = best_ref
            _final_pn_lat, _final_pn_lng = best_ref.lat, best_ref.lng
            _protonet_selected = True
            out[9][0]["lat_centroid"] = out[9][0]["lat"]
            out[9][0]["lng_centroid"] = out[9][0]["lng"]
            out[9][0]["lat"] = best_ref.lat
            out[9][0]["lng"] = best_ref.lng
            out[9][0]["cell_idx"] = best_ci
            out[9][0]["protonet_selected"] = True
            out[9][0]["protonet_top_sim"] = best_ref.top_similarity
            out[9][0]["protonet_select_k"] = kk

    # ---- final point selection (same policy as the production serve) --------
    l9_top = out[9][0]
    l12_top = out[12][0]
    l9_pt = torch.tensor([[l9_top["lat"], l9_top["lng"]]])
    l12_pt = torch.tensor([[l12_top["lat"], l12_top["lng"]]])
    fb_naive = apply_l9_fallback(l9_pt, l12_pt)
    catastrophic = bool(fb_naive.fallback_used[0])

    try:
        l12_count = int(cells.counts_tensor(12)[l12_top["cell_idx"]].item())
    except Exception:
        l12_count = 0

    pn_avail = (proto_info is not None and _final_pn_lat is not None)
    if _protonet_selected and _final_pn_lat is not None:
        # SELECT mode: the similarity-selected refined coord IS the answer.
        final_lat, final_lng = _final_pn_lat, _final_pn_lng
        fallback_used = False
    elif catastrophic:
        if pn_avail:
            final_lat, final_lng = _final_pn_lat, _final_pn_lng
        else:
            final_lat, final_lng = l9_top["lat"], l9_top["lng"]
        fallback_used = True
    else:
        if l12_count >= l12_min_count_to_trust:
            final_lat, final_lng = l12_top["lat"], l12_top["lng"]
        elif pn_avail:
            final_lat, final_lng = _final_pn_lat, _final_pn_lng
        else:
            final_lat, final_lng = l12_top["lat"], l12_top["lng"]
        fallback_used = False
    out[12][0]["cell_count"] = l12_count

    return {
        "per_level": out,
        "final_lat": float(final_lat),
        "final_lng": float(final_lng),
        "fallback_used": fallback_used,
        "protonet_used": proto_info is not None,
        "protonet_info": (
            None if proto_info is None
            else {"n_prototypes": proto_info.n_prototypes,
                  "n_used": proto_info.n_used,
                  "top_similarity": proto_info.top_similarity}
        ),
        "country_top": top_country_codes,
        "country_probs": top_country_probs,
    }
