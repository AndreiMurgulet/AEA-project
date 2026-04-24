from __future__ import annotations

import torch
import numpy as np
from pathlib import Path
from typing import List, Optional

from reader import MTSPInstance
from model import NeuroLKHModel, build_neural_candidates
from lkh import lkh_mtsp, _build_candidate_lists

K_CANDIDATES = 10
CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"


def _normalise_coords(coords: List) -> torch.Tensor:
    arr = np.array(coords, dtype=np.float32)
    arr_min = arr.min(axis=0)
    arr_max = arr.max(axis=0)
    denom = arr_max - arr_min
    denom[denom == 0] = 1.0
    arr = (arr - arr_min) / denom
    return torch.tensor(arr).unsqueeze(0)  # (1, N, 2)


def _build_candidate_tensor(dist: List[List[int]], n: int, k: int) -> torch.Tensor:
    candidates = _build_candidate_lists(dist, k)
    return torch.tensor(candidates, dtype=torch.long).unsqueeze(0)  # (1, N, K)


def neurolkh_mtsp(
    instance: MTSPInstance,
    model: Optional[NeuroLKHModel] = None,
    device: str = "mps" if torch.backends.mps.is_available() else "cpu",
) -> List[List[int]]:
    dist = instance.dist_matrix
    n = instance.dimension

    coords_tensor = _normalise_coords(instance.coords).to(device)
    cand_idx_tensor = _build_candidate_tensor(dist, n, K_CANDIDATES).to(device)

    if model is None:
        model = NeuroLKHModel(k_candidates=K_CANDIDATES)
        if CHECKPOINT.exists():
            model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        probs = model(coords_tensor, cand_idx_tensor)  # (1, N, K)

    probs_single = probs.squeeze(0).cpu()
    cand_idx_single = cand_idx_tensor.squeeze(0).cpu()

    neural_candidates = build_neural_candidates(probs_single, cand_idx_single, k_out=K_CANDIDATES)
    return lkh_mtsp(instance, candidate_edges=neural_candidates)
