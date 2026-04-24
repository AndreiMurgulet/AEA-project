from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import List, Set, Tuple

from reader import MTSPInstance, build_distance_matrix
from lkh import lkh_mtsp, _build_candidate_lists, K_CANDIDATES
from model import NeuroLKHModel
from neurolkh import _normalise_coords

CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"

# --- Hyperparameters ----------------------------------------------------------
N_NODES     = 75     # noduri per instanta (mai aproape de benchmark-uri: 51-99)
M_SALESMEN  = 3
N_INSTANCES = 5000   # instante generate (LKH rulat o singura data pe fiecare)
BATCH_SIZE  = 16
N_EPOCHS    = 100
LR          = 1e-4
# ------------------------------------------------------------------------------


def _generate_instance(n: int, m: int, rng: np.random.Generator) -> MTSPInstance:
    coords_arr = rng.uniform(0, 1000, size=(n, 2))
    coords = [(float(x), float(y)) for x, y in coords_arr]
    dist_matrix = build_distance_matrix(coords, rounded=True)
    return MTSPInstance(
        name="random",
        dimension=n,
        m=m,
        depot=0,
        coords=coords,
        dist_matrix=dist_matrix,
    )


def _routes_to_edge_set(routes: List[List[int]]) -> Set[Tuple[int, int]]:
    edges = set()
    for route in routes:
        for i in range(len(route) - 1):
            u, v = route[i], route[i + 1]
            edges.add((min(u, v), max(u, v)))
    return edges


def _build_labels(candidate_idx: torch.Tensor, edge_set: Set[Tuple[int, int]]) -> torch.Tensor:
    N, K = candidate_idx.shape
    labels = torch.zeros(N, K, dtype=torch.float32)
    for i in range(N):
        for k in range(K):
            j = int(candidate_idx[i, k])
            if (min(i, j), max(i, j)) in edge_set:
                labels[i, k] = 1.0
    return labels


def _build_dataset(instances: List[MTSPInstance]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-calculeaza coords, candidate_idx si labels pentru toate instantele.
    LKH este rulat o singura data per instanta, nu la fiecare epoca."""
    coords_list, idx_list, label_list = [], [], []
    t0 = time.perf_counter()

    for i, inst in enumerate(instances):
        candidates = _build_candidate_lists(inst.dist_matrix, K_CANDIDATES)
        cand_idx   = torch.tensor(candidates, dtype=torch.long)       # (N, K)
        routes     = lkh_mtsp(inst)
        edge_set   = _routes_to_edge_set(routes)
        labels     = _build_labels(cand_idx, edge_set)                # (N, K)
        coords     = _normalise_coords(inst.coords).squeeze(0)        # (N, 2)

        coords_list.append(coords)
        idx_list.append(cand_idx)
        label_list.append(labels)

        if (i + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  Dataset: {i + 1}/{len(instances)} instante  ({elapsed:.1f}s)")

    return (
        torch.stack(coords_list),   # (N_INST, N, 2)
        torch.stack(idx_list),      # (N_INST, N, K)
        torch.stack(label_list),    # (N_INST, N, K)
    )


def train():
    rng = np.random.default_rng(42)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    print(f"\nGenerare {N_INSTANCES} instante (n={N_NODES}, m={M_SALESMEN})...")
    instances = [_generate_instance(N_NODES, M_SALESMEN, rng) for _ in range(N_INSTANCES)]

    print("Calcul dataset (LKH + labels)...")
    all_coords, all_idx, all_labels = _build_dataset(instances)
    print(f"Dataset gata: {all_coords.shape[0]} instante\n")

    model     = NeuroLKHModel(k_candidates=K_CANDIDATES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    loss_fn   = nn.BCELoss()

    n_batches = N_INSTANCES // BATCH_SIZE
    t_train   = time.perf_counter()

    for epoch in range(1, N_EPOCHS + 1):
        perm = torch.randperm(N_INSTANCES)
        epoch_loss = 0.0

        for b in range(n_batches):
            idx_b    = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            coords   = all_coords[idx_b].to(device)
            cand_idx = all_idx[idx_b].to(device)
            labels   = all_labels[idx_b].to(device)

            optimizer.zero_grad()
            probs = model(coords, cand_idx)
            loss  = loss_fn(probs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        elapsed = time.perf_counter() - t_train
        print(f"Epoch {epoch:>3}/{N_EPOCHS}  loss={epoch_loss / n_batches:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.1e}  timp={elapsed:.0f}s")

    torch.save(model.state_dict(), CHECKPOINT)
    print(f"\nModel salvat: {CHECKPOINT}")


if __name__ == "__main__":
    train()
