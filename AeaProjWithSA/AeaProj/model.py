# from __future__ import annotations
#
# import torch
# import torch.nn as nn
# from typing import List
#
#
# class NodeEncoder(nn.Module):
#     def __init__(self, d_model: int = 128):
#         super().__init__()
#         self.lin = nn.Sequential(
#             nn.Linear(2, d_model),
#             nn.ReLU(),
#             nn.Linear(d_model, d_model),
#         )
#
#     def forward(self, coords: torch.Tensor) -> torch.Tensor:
#         # coords: (B, N, 2) -> (B, N, d_model)
#         return self.lin(coords)
#
#
# class GraphAttentionLayer(nn.Module):
#     def __init__(self, d_model: int = 128, n_heads: int = 8):
#         super().__init__()
#         assert d_model % n_heads == 0
#         self.mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
#         self.norm1 = nn.LayerNorm(d_model)
#         self.ff = nn.Sequential(
#             nn.Linear(d_model, d_model * 4),
#             nn.ReLU(),
#             nn.Linear(d_model * 4, d_model),
#         )
#         self.norm2 = nn.LayerNorm(d_model)
#
#     def forward(self, h: torch.Tensor) -> torch.Tensor:
#         # h: (B, N, d_model)
#         attn_out, _ = self.mha(h, h, h)
#         h = self.norm1(h + attn_out)
#         h = self.norm2(h + self.ff(h))
#         return h
#
#
# class EdgeScorer(nn.Module):
#     """Scores candidate edges by concatenating source and neighbour embeddings."""
#
#     def __init__(self, d_model: int = 128):
#         super().__init__()
#         self.proj = nn.Linear(d_model * 2, 1)
#
#     def forward(self, h_i: torch.Tensor, h_j: torch.Tensor) -> torch.Tensor:
#         # h_i, h_j: (B, N, K, d_model) -> scores: (B, N, K)
#         pair = torch.cat([h_i, h_j], dim=-1)
#         return self.proj(pair).squeeze(-1)
#
#
# class NeuroLKHModel(nn.Module):
#     """Graph attention network that estimates edge probabilities for LKH candidate lists.
#
#     Input:  coords (B, N, 2) normalised to [0,1], candidate_idx (B, N, K)
#     Output: edge probabilities (B, N, K)
#     """
#
#     def __init__(
#         self,
#         d_model: int = 128,
#         n_heads: int = 8,
#         n_layers: int = 6,
#         k_candidates: int = 10,
#     ):
#         super().__init__()
#         self.k_candidates = k_candidates
#         self.encoder = NodeEncoder(d_model)
#         self.layers = nn.ModuleList(
#             [GraphAttentionLayer(d_model, n_heads) for _ in range(n_layers)]
#         )
#         self.scorer = EdgeScorer(d_model)
#
#     def forward(
#         self,
#         coords: torch.Tensor,        # (B, N, 2)
#         candidate_idx: torch.Tensor, # (B, N, K)
#     ) -> torch.Tensor:               # (B, N, K) probabilities
#         B, N, _ = coords.shape
#         K = candidate_idx.shape[-1]
#
#         h = self.encoder(coords)
#         for layer in self.layers:
#             h = layer(h)
#
#         idx_exp = candidate_idx.unsqueeze(-1).expand(B, N, K, h.shape[-1])
#         h_exp = h.unsqueeze(2).expand(B, N, K, h.shape[-1])
#         h_j = torch.gather(
#             h.unsqueeze(1).expand(B, N, N, h.shape[-1]),
#             2,
#             idx_exp,
#         )
#
#         scores = self.scorer(h_exp, h_j)
#         return torch.sigmoid(scores)
#
#
# def build_neural_candidates(
#     probs: torch.Tensor,         # (N, K)
#     candidate_idx: torch.Tensor, # (N, K)
#     k_out: int = 10,
# ) -> List[List[int]]:
#     """Rerank candidate neighbours by descending edge probability."""
#     N = probs.shape[0]
#     candidates: List[List[int]] = []
#     for i in range(N):
#         order = torch.argsort(probs[i], descending=True)
#         top_k = candidate_idx[i][order[:k_out]].tolist()
#         candidates.append([int(x) for x in top_k])
#     return candidates
# =========================================================
# model.py
# =========================================================

from __future__ import annotations

import torch
import torch.nn as nn
from typing import List


# =========================================================
# Node encoder
# =========================================================

class NodeEncoder(nn.Module):

    def __init__(
        self,
        d_model: int = 128,
    ):
        super().__init__()

        self.lin = nn.Sequential(
            nn.Linear(2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        coords: torch.Tensor,
    ) -> torch.Tensor:

        return self.lin(coords)


# =========================================================
# Attention layer
# =========================================================

class GraphAttentionLayer(nn.Module):

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
    ):
        super().__init__()

        self.mha = nn.MultiheadAttention(
            d_model,
            n_heads,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )

        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        h: torch.Tensor,
    ) -> torch.Tensor:

        attn_out, _ = self.mha(h, h, h)

        h = self.norm1(h + attn_out)

        h = self.norm2(h + self.ff(h))

        return h


# =========================================================
# Edge scorer WITH DISTANCE
# =========================================================

class EdgeScorer(nn.Module):

    def __init__(
        self,
        d_model: int = 128,
    ):
        super().__init__()

        self.proj = nn.Sequential(

            nn.Linear(
                d_model * 2 + 1,
                d_model,
            ),

            nn.ReLU(),

            nn.Linear(
                d_model,
                1,
            ),
        )

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        d_ij: torch.Tensor,
    ) -> torch.Tensor:

        pair = torch.cat(
            [
                h_i,
                h_j,
                d_ij,
            ],
            dim=-1,
        )

        return self.proj(pair).squeeze(-1)


# =========================================================
# Main model
# =========================================================

class NeuroLKHModel(nn.Module):

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 6,
        k_candidates: int = 40,
    ):
        super().__init__()

        self.encoder = NodeEncoder(d_model)

        self.layers = nn.ModuleList([
            GraphAttentionLayer(
                d_model,
                n_heads,
            )
            for _ in range(n_layers)
        ])

        self.scorer = EdgeScorer(d_model)

    def forward(
        self,
        coords: torch.Tensor,
        candidate_idx: torch.Tensor,
    ) -> torch.Tensor:

        B, N, _ = coords.shape

        K = candidate_idx.shape[-1]

        # -------------------------------------------------
        # Encode nodes
        # -------------------------------------------------

        h = self.encoder(coords)

        for layer in self.layers:

            h = layer(h)

        # -------------------------------------------------
        # Gather neighbour embeddings
        # -------------------------------------------------

        idx_exp = candidate_idx.unsqueeze(-1).expand(
            B,
            N,
            K,
            h.shape[-1],
        )

        h_exp = h.unsqueeze(2).expand(
            B,
            N,
            K,
            h.shape[-1],
        )

        h_j = torch.gather(
            h.unsqueeze(1).expand(
                B,
                N,
                N,
                h.shape[-1],
            ),
            2,
            idx_exp,
        )

        # -------------------------------------------------
        # Distances
        # -------------------------------------------------

        coords_i = coords.unsqueeze(2).expand(
            B,
            N,
            K,
            2,
        )

        coords_j = torch.gather(
            coords.unsqueeze(1).expand(
                B,
                N,
                N,
                2,
            ),
            2,
            candidate_idx.unsqueeze(-1).expand(
                B,
                N,
                K,
                2,
            ),
        )

        d_ij = torch.norm(
            coords_i - coords_j,
            dim=-1,
            keepdim=True,
        )

        # -------------------------------------------------
        # Score edges
        # -------------------------------------------------

        scores = self.scorer(
            h_exp,
            h_j,
            d_ij,
        )

        return scores
def build_neural_candidates(
    scores: torch.Tensor,        # (N, K)
    candidate_idx: torch.Tensor, # (N, K)
    k_out: int = 10,
) -> List[List[int]]:

    N = scores.shape[0]

    candidates = []

    for i in range(N):

        order = torch.argsort(
            scores[i],
            descending=True,
        )

        top_k = candidate_idx[i][
            order[:k_out]
        ].tolist()

        candidates.append(
            [int(x) for x in top_k]
        )

    return candidates