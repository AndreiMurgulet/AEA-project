from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from reader import MTSPInstance
from model import NeuroLKHModel
from lkh import lkh_mtsp, _build_candidate_lists


K_CANDIDATES = 20
K_NEURAL = 10
K_NEAREST = 10
CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"

_CACHED_MODEL: Optional[NeuroLKHModel] = None
_CACHED_DEVICE: Optional[str] = None


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _normalise_coords(coords: List) -> torch.Tensor:
    arr = np.array(coords, dtype=np.float32)
    arr_min = arr.min(axis=0)
    arr_max = arr.max(axis=0)

    denom = arr_max - arr_min
    denom[denom == 0] = 1.0

    arr = (arr - arr_min) / denom
    return torch.tensor(arr).unsqueeze(0)


def _build_candidate_tensor(dist: List[List[int]], k: int) -> torch.Tensor:
    candidates = _build_candidate_lists(dist, k)
    return torch.tensor(candidates, dtype=torch.long).unsqueeze(0)


def _load_model(device: str) -> NeuroLKHModel:
    global _CACHED_MODEL, _CACHED_DEVICE

    if _CACHED_MODEL is not None and _CACHED_DEVICE == device:
        return _CACHED_MODEL

    model = NeuroLKHModel(k_candidates=K_CANDIDATES)

    if CHECKPOINT.exists():
        model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    else:
        print(f"[WARN] Nu exista checkpoint: {CHECKPOINT}. NeuroLKH ruleaza cu model neantrenat.")

    model = model.to(device)
    model.eval()

    _CACHED_MODEL = model
    _CACHED_DEVICE = device
    return model


def _build_hybrid_candidates(
    probs: torch.Tensor,
    candidate_idx: torch.Tensor,
    nearest_candidates: List[List[int]],
    k_neural: int = K_NEURAL,
    k_nearest: int = K_NEAREST,
) -> List[List[int]]:
    """
    Lista finala = top neural + top nearest geometric.
    Avantaj: reteaua poate prioritiza muchii bune, dar nu pierde fallback-ul clasic LKH.
    """
    n = probs.shape[0]
    hybrid: List[List[int]] = []

    for i in range(n):
        order = torch.argsort(probs[i], descending=True)

        merged = []

        for idx in order[:k_neural]:
            node = int(candidate_idx[i][idx])
            if node not in merged:
                merged.append(node)

        for node in nearest_candidates[i][:k_nearest]:
            node = int(node)
            if node not in merged:
                merged.append(node)

        hybrid.append(merged[:K_CANDIDATES])

    return hybrid


def neurolkh_mtsp(
    instance: MTSPInstance,
    model: Optional[NeuroLKHModel] = None,
    device: Optional[str] = None,
) -> List[List[int]]:
    """
    NeuroLKH hybrid:
    - modelul scor-eaza candidatii geometrici
    - candidatii finali combina top neural + nearest-neighbor
    - apoi se ruleaza LKH peste lista hibrida
    """
    if device is None:
        device = _get_device()

    dist = instance.dist_matrix

    coords_tensor = _normalise_coords(instance.coords).to(device)
    cand_idx_tensor = _build_candidate_tensor(dist, K_CANDIDATES).to(device)

    if model is None:
        model = _load_model(device)
    else:
        model = model.to(device)
        model.eval()

    with torch.no_grad():
        probs = model(coords_tensor, cand_idx_tensor)

    probs_single = probs.squeeze(0).cpu()
    cand_idx_single = cand_idx_tensor.squeeze(0).cpu()

    nearest_candidates = _build_candidate_lists(dist, K_CANDIDATES)

    hybrid_candidates = _build_hybrid_candidates(
        probs_single,
        cand_idx_single,
        nearest_candidates,
        k_neural=K_NEURAL,
        k_nearest=K_NEAREST,
    )

    return lkh_mtsp(instance, candidate_edges=hybrid_candidates)
