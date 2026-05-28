from __future__ import annotations

import torch
import numpy as np
from pathlib import Path
from typing import List, Optional

from reader import MTSPInstance
from model import NeuroLKHModel, build_neural_candidates
from lkh import _build_candidate_lists

from simulated_annealing import simulated_annealing_mtsp


K_CANDIDATES = 10

CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"


# =========================================================
# Normalize coords
# =========================================================

def _normalise_coords(coords: List) -> torch.Tensor:

    arr = np.array(coords, dtype=np.float32)

    arr_min = arr.min(axis=0)

    arr_max = arr.max(axis=0)

    denom = arr_max - arr_min

    denom[denom == 0] = 1.0

    arr = (arr - arr_min) / denom

    return torch.tensor(arr).unsqueeze(0)


# =========================================================
# Build candidate tensor
# =========================================================

def _build_candidate_tensor(
    dist,
    n,
    k,
):

    candidates = _build_candidate_lists(
        dist,
        k,
    )

    return torch.tensor(
        candidates,
        dtype=torch.long,
    ).unsqueeze(0)


# =========================================================
# NeuroSA
# =========================================================

def neurolkh_mtsp(
    instance: MTSPInstance,
    model: Optional[NeuroLKHModel] = None,
    device: str = "mps" if torch.backends.mps.is_available() else "cpu",
):

    dist = instance.dist_matrix

    n = instance.dimension

    coords_tensor = _normalise_coords(
        instance.coords
    ).to(device)

    cand_idx_tensor = _build_candidate_tensor(
        dist,
        n,
        K_CANDIDATES,
    ).to(device)

    # -----------------------------------------------------
    # Load model
    # -----------------------------------------------------

    if model is None:

        model = NeuroLKHModel(
            k_candidates=K_CANDIDATES
        )

        if CHECKPOINT.exists():

            model.load_state_dict(
                torch.load(
                    CHECKPOINT,
                    map_location=device,
                )
            )

    model = model.to(device)

    model.eval()

    # -----------------------------------------------------
    # Predict neural candidates
    # -----------------------------------------------------

    with torch.no_grad():

        scores = model(
            coords_tensor,
            cand_idx_tensor,
        )

    scores_single = scores.squeeze(0).cpu()

    cand_idx_single = cand_idx_tensor.squeeze(0).cpu()

    neural_candidates = build_neural_candidates(
        scores_single,
        cand_idx_single,
        k_out=K_CANDIDATES,
    )

    # -----------------------------------------------------
    # Run SA guided by neural candidates
    # -----------------------------------------------------

    routes = simulated_annealing_mtsp(
        instance,
        candidate_edges=neural_candidates,
    )

    return routes