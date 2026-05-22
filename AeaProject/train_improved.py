from __future__ import annotations

import time
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from reader import MTSPInstance, build_distance_matrix
from lkh import _build_candidate_lists
from model import NeuroLKHModel
from neurolkh import _normalise_coords
from lkh_random import lkh_mtsp_best_of_k


CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"

MIN_NODES = 50
MAX_NODES = 150
M_SALESMEN = 3

N_INSTANCES = 6000
BATCH_SIZE = 16
N_EPOCHS = 120
LR = 1e-4

K_CANDIDATES = 20
BEST_OF_K = 5


def _generate_instance(n: int, m: int, rng: np.random.Generator) -> MTSPInstance:
    coords_arr = rng.uniform(0, 1000, size=(n, 2))
    coords = [(float(x), float(y)) for x, y in coords_arr]
    dist_matrix = build_distance_matrix(coords, rounded=True)

    return MTSPInstance(
        name=f"random-n{n}",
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
    n, k = candidate_idx.shape
    labels = torch.zeros(n, k, dtype=torch.float32)

    for i in range(n):
        for kk in range(k):
            j = int(candidate_idx[i, kk])
            if (min(i, j), max(i, j)) in edge_set:
                labels[i, kk] = 1.0

    return labels


def _build_one_training_item(
    instance: MTSPInstance,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    candidates = _build_candidate_lists(instance.dist_matrix, K_CANDIDATES)
    cand_idx = torch.tensor(candidates, dtype=torch.long)

    routes = lkh_mtsp_best_of_k(
        instance,
        k_runs=BEST_OF_K,
        base_seed=seed,
        top_k_random=5,
    )

    edge_set = _routes_to_edge_set(routes)
    labels = _build_labels(cand_idx, edge_set)
    coords = _normalise_coords(instance.coords).squeeze(0)

    return coords, cand_idx, labels


def _pad_batch(
    coords_list: List[torch.Tensor],
    idx_list: List[torch.Tensor],
    labels_list: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(coords_list)
    max_n = max(x.shape[0] for x in coords_list)
    k = idx_list[0].shape[1]

    coords_batch = torch.zeros(batch_size, max_n, 2, dtype=torch.float32)
    idx_batch = torch.zeros(batch_size, max_n, k, dtype=torch.long)
    labels_batch = torch.zeros(batch_size, max_n, k, dtype=torch.float32)
    mask_batch = torch.zeros(batch_size, max_n, k, dtype=torch.float32)

    for b, (coords, idx, labels) in enumerate(zip(coords_list, idx_list, labels_list)):
        n = coords.shape[0]
        coords_batch[b, :n] = coords
        idx_batch[b, :n] = idx
        labels_batch[b, :n] = labels
        mask_batch[b, :n] = 1.0

    return coords_batch, idx_batch, labels_batch, mask_batch


def _masked_bce_loss(
    probs: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy(probs, labels, reduction="none")
    loss = loss * mask
    return loss.sum() / mask.sum().clamp_min(1.0)


def train():
    rng = np.random.default_rng(42)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Device: {device}")
    print(
        f"Training NeuroLKH improved: "
        f"n in [{MIN_NODES}, {MAX_NODES}], "
        f"instances={N_INSTANCES}, epochs={N_EPOCHS}, "
        f"K={K_CANDIDATES}, best_of={BEST_OF_K}"
    )

    coords_all: List[torch.Tensor] = []
    idx_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []

    t0 = time.perf_counter()

    for i in range(N_INSTANCES):
        n = int(rng.integers(MIN_NODES, MAX_NODES + 1))
        instance = _generate_instance(n, M_SALESMEN, rng)

        coords, cand_idx, labels = _build_one_training_item(instance, seed=10_000 + i)

        coords_all.append(coords)
        idx_all.append(cand_idx)
        labels_all.append(labels)

        if (i + 1) % 100 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  Dataset: {i + 1}/{N_INSTANCES} instante ({elapsed:.1f}s)")

    model = NeuroLKHModel(k_candidates=K_CANDIDATES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    n_batches = N_INSTANCES // BATCH_SIZE
    t_train = time.perf_counter()

    for epoch in range(1, N_EPOCHS + 1):
        perm = torch.randperm(N_INSTANCES)
        epoch_loss = 0.0

        model.train()

        for b in range(n_batches):
            batch_ids = perm[b * BATCH_SIZE : (b + 1) * BATCH_SIZE].tolist()

            coords_batch, idx_batch, labels_batch, mask_batch = _pad_batch(
                [coords_all[i] for i in batch_ids],
                [idx_all[i] for i in batch_ids],
                [labels_all[i] for i in batch_ids],
            )

            coords_batch = coords_batch.to(device)
            idx_batch = idx_batch.to(device)
            labels_batch = labels_batch.to(device)
            mask_batch = mask_batch.to(device)

            optimizer.zero_grad()
            probs = model(coords_batch, idx_batch)
            loss = _masked_bce_loss(probs, labels_batch, mask_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()

        elapsed = time.perf_counter() - t_train
        print(
            f"Epoch {epoch:>3}/{N_EPOCHS} "
            f"loss={epoch_loss / n_batches:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.1e} "
            f"timp={elapsed:.0f}s"
        )

    torch.save(model.state_dict(), CHECKPOINT)
    print(f"\nModel salvat: {CHECKPOINT}")


if __name__ == "__main__":
    train()
