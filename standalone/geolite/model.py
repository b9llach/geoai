"""Hierarchical S2-cell classifier (Stage 1). (Vendored from geoai.)

4 perspective views (384x384) -> SigLIP2 vision encoder -> concat across
views -> project to 1024 -> autoregressive heads for S2 levels 3/6/9/12,
each conditioned on a 256-d embedding of the previous level's prediction,
plus an auxiliary country head.
"""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
from transformers import AutoModel

from geolite.cells import PRUNED_LABEL, CellVocab
from geolite.config import DEFAULT_BACKBONE

PROJ_DIM = 1024
COND_DIM = 256


class HierarchicalGeocellClassifier(nn.Module):
    def __init__(
        self,
        cells: CellVocab,
        backbone_name: str = DEFAULT_BACKBONE,
        proj_dim: int = PROJ_DIM,
        cond_dim: int = COND_DIM,
        num_countries: int = 0,
    ):
        super().__init__()
        self.cells = cells
        self.levels = cells.levels
        self.num_countries = num_countries

        # SigLIP2 ships as a vision+text dual encoder; we want the vision tower only.
        full = AutoModel.from_pretrained(backbone_name)
        self.backbone = full.vision_model
        self.backbone_dim = self.backbone.config.hidden_size

        # Concat 4 views, project to a manageable hidden dim.
        self.feat_proj = nn.Sequential(
            nn.Linear(4 * self.backbone_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
        )

        # One head per level; each sees pooled features + prior level's cell
        # embedding. Embedding tables exist only for non-final levels.
        self.heads = nn.ModuleList()
        self.cell_embeds = nn.ModuleList()
        prev_cond = 0
        for i, lvl in enumerate(self.levels):
            self.heads.append(nn.Linear(proj_dim + prev_cond, cells.vocab_size(lvl)))
            if i < len(self.levels) - 1:
                self.cell_embeds.append(nn.Embedding(cells.vocab_size(lvl), cond_dim))
                prev_cond = cond_dim

        # Auxiliary country head (V2+); absent on V1-shape checkpoints.
        if num_countries > 0:
            self.country_head = nn.Linear(proj_dim, num_countries)
        else:
            self.country_head = None

    def encode_views_unconcat(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[B, V, 3, H, W] -> [B, V, backbone_dim] per-view embeddings."""
        B, V, C, H, W = pixel_values.shape
        flat = pixel_values.reshape(B * V, C, H, W)
        out = self.backbone(pixel_values=flat)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            view_emb = out.pooler_output
        else:
            view_emb = out.last_hidden_state.mean(dim=1)
        return view_emb.reshape(B, V, -1)

    def encode_views(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[B, V, 3, H, W] -> [B, V*backbone_dim] concat-pooled across views."""
        view_emb = self.encode_views_unconcat(pixel_values)
        B, V, D = view_emb.shape
        return view_emb.reshape(B, V * D)

    def encode_pooled(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[B, 4, 3, H, W] -> [B, proj_dim] post-projection pooled features."""
        return self.feat_proj(self.encode_views(pixel_values))

    def project_pooled(self, view_emb: torch.Tensor, shift: int = 0) -> torch.Tensor:
        """[B, V, backbone_dim] (already encoded) -> [B, proj_dim].

        Optional cyclic heading shift along V before concat — used by
        heading-shift TTA to get 4 cheap pooled features from one encode.
        """
        if shift != 0:
            view_emb = torch.roll(view_emb, shifts=shift, dims=1)
        B, V, D = view_emb.shape
        return self.feat_proj(view_emb.reshape(B, V * D))

    def heads_forward(
        self,
        feat: torch.Tensor,                                        # [B, proj_dim]
        teacher_forcing: Mapping[int, torch.Tensor] | None = None,
    ) -> dict[int, torch.Tensor]:
        """Run only the hierarchical heads on already-pooled features."""
        logits_per_level: dict[int, torch.Tensor] = {}
        prev_embed: torch.Tensor | None = None

        last_i = len(self.levels) - 1
        for i, lvl in enumerate(self.levels):
            x = feat if prev_embed is None else torch.cat([feat, prev_embed], dim=-1)
            logits = self.heads[i](x)
            logits_per_level[lvl] = logits

            if i == last_i:
                break
            if teacher_forcing is not None and lvl in teacher_forcing:
                tf = teacher_forcing[lvl]
                argmax = logits.argmax(dim=-1)
                next_idx = torch.where(tf == PRUNED_LABEL, argmax, tf)
            else:
                next_idx = logits.argmax(dim=-1)
            prev_embed = self.cell_embeds[i](next_idx)

        return logits_per_level
