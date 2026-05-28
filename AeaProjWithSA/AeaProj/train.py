# from __future__ import annotations
#
# import time
# import numpy as np
# import torch
# import torch.nn as nn
# from pathlib import Path
# from typing import List, Set, Tuple
# import random
# from reader import MTSPInstance, build_distance_matrix
# from lkh import lkh_mtsp, _build_candidate_lists, K_CANDIDATES
# from model import NeuroLKHModel
# from neurolkh import _normalise_coords
# from simulated_annealing import simulated_annealing_mtsp
# CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"
#
# # --- Hyperparameters ----------------------------------------------------------
# N_NODES     = 75
# M_SALESMEN  = 3
# N_INSTANCES = 5000
# BATCH_SIZE  = 16
# N_EPOCHS    = 100
# LR          = 1e-4
# # ------------------------------------------------------------------------------
#
#
# def _generate_instance(n: int, m: int, rng: np.random.Generator) -> MTSPInstance:
#     coords_arr = rng.uniform(0, 1000, size=(n, 2))
#     coords = [(float(x), float(y)) for x, y in coords_arr]
#     dist_matrix = build_distance_matrix(coords, rounded=True)
#     return MTSPInstance(
#         name="random",
#         dimension=n,
#         m=m,
#         depot=0,
#         coords=coords,
#         dist_matrix=dist_matrix,
#     )
#
#
# def _routes_to_edge_set(routes: List[List[int]]) -> Set[Tuple[int, int]]:
#     edges = set()
#     for route in routes:
#         for i in range(len(route) - 1):
#             u, v = route[i], route[i + 1]
#             edges.add((min(u, v), max(u, v)))
#     return edges
#
#
# def _build_labels(candidate_idx: torch.Tensor, edge_set: Set[Tuple[int, int]]) -> torch.Tensor:
#     N, K = candidate_idx.shape
#     labels = torch.zeros(N, K, dtype=torch.float32)
#     for i in range(N):
#         for k in range(K):
#             j = int(candidate_idx[i, k])
#             if (min(i, j), max(i, j)) in edge_set:
#                 labels[i, k] = 1.0
#     return labels
#
#
# def _build_dataset(instances: List[MTSPInstance]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     """Pre-calculeaza coords, candidate_idx si labels pentru toate instantele.
#     LKH este rulat o singura data per instanta, nu la fiecare epoca."""
#     coords_list, idx_list, label_list = [], [], []
#     t0 = time.perf_counter()
#
#     for i, inst in enumerate(instances):
#         candidates = _build_candidate_lists(inst.dist_matrix, K_CANDIDATES)
#         cand_idx   = torch.tensor(candidates, dtype=torch.long)       # (N, K)
#         routes = simulated_annealing_mtsp(inst)
#         edge_set   = _routes_to_edge_set(routes)
#         labels     = _build_labels(cand_idx, edge_set)                # (N, K)
#         coords     = _normalise_coords(inst.coords).squeeze(0)        # (N, 2)
#
#         coords_list.append(coords)
#         idx_list.append(cand_idx)
#         label_list.append(labels)
#
#         if (i + 1) % 200 == 0:
#             elapsed = time.perf_counter() - t0
#             print(f"  Dataset: {i + 1}/{len(instances)} instante  ({elapsed:.1f}s)")
#
#     return (
#         torch.stack(coords_list),   # (N_INST, N, 2)
#         torch.stack(idx_list),      # (N_INST, N, K)
#         torch.stack(label_list),    # (N_INST, N, K)
#     )
#
#
# def train():
#     random.seed(42)
#     np.random.seed(42)
#     torch.manual_seed(42)
#     rng = np.random.default_rng(42)
#     if torch.cuda.is_available():
#         device = "cuda"
#     elif torch.backends.mps.is_available():
#         device = "mps"
#     else:
#         device = "cpu"
#     print(f"Device: {device}")
#
#     print(f"\nGenerare {N_INSTANCES} instante (n={N_NODES}, m={M_SALESMEN})...")
#     instances = [_generate_instance(N_NODES, M_SALESMEN, rng) for _ in range(N_INSTANCES)]
#
#     print("Calcul dataset (SA + labels)...")
#     all_coords, all_idx, all_labels = _build_dataset(instances)
#     print(f"Dataset gata: {all_coords.shape[0]} instante\n")
#
#     model     = NeuroLKHModel(k_candidates=K_CANDIDATES).to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=LR)
#     scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
#     loss_fn   = nn.BCELoss()
#
#     n_batches = N_INSTANCES // BATCH_SIZE
#     t_train   = time.perf_counter()
#
#     for epoch in range(1, N_EPOCHS + 1):
#         perm = torch.randperm(N_INSTANCES)
#         epoch_loss = 0.0
#
#         for b in range(n_batches):
#             idx_b    = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
#             coords   = all_coords[idx_b].to(device)
#             cand_idx = all_idx[idx_b].to(device)
#             labels   = all_labels[idx_b].to(device)
#
#             optimizer.zero_grad()
#             probs = model(coords, cand_idx)
#             loss  = loss_fn(probs, labels)
#             loss.backward()
#             optimizer.step()
#             epoch_loss += loss.item()
#
#         scheduler.step()
#         elapsed = time.perf_counter() - t_train
#         print(f"Epoch {epoch:>3}/{N_EPOCHS}  loss={epoch_loss / n_batches:.4f}  "
#               f"lr={scheduler.get_last_lr()[0]:.1e}  timp={elapsed:.0f}s")
#
#     torch.save(model.state_dict(), CHECKPOINT)
#     print(f"\nModel salvat: {CHECKPOINT}")
#
#
# if __name__ == "__main__":
#     train()

from __future__ import annotations

import time
import random
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from reader import MTSPInstance, build_distance_matrix
from lkh import _build_candidate_lists
from model import NeuroLKHModel
from neurolkh import _normalise_coords
from simulated_annealing import simulated_annealing_mtsp
from lkh import lkh_mtsp

CHECKPOINT = Path(__file__).parent / "neurolkh_model.pt"

# =========================================================
# Training config
# =========================================================

MIN_NODES = 50
MAX_NODES = 150

M_SALESMEN = 3

N_INSTANCES = 3000

BATCH_SIZE = 32

N_EPOCHS = 100

LR = 1e-4

K_CANDIDATES = 40

VALIDATION_SPLIT = 0.1


# =========================================================
# Dataset generation
# =========================================================


def _generate_instance(
    n: int,
    m: int,
    rng: np.random.Generator,
) -> MTSPInstance:

    mode = rng.choice([
        "uniform",
        "clustered",
    ])

    # -----------------------------------------------------
    # Uniform random
    # -----------------------------------------------------

    if mode == "uniform":

        coords_arr = rng.uniform(
            0,
            1000,
            size=(n, 2),
        )

    # -----------------------------------------------------
    # Clustered
    # -----------------------------------------------------

    else:

        n_clusters = int(
            rng.integers(3, 8)
        )

        centers = rng.uniform(
            100,
            900,
            size=(n_clusters, 2),
        )

        coords = []

        for _ in range(n):

            c = centers[
                rng.integers(0, n_clusters)
            ]

            point = c + rng.normal(
                0,
                80,
                size=2,
            )

            coords.append(point)

        coords_arr = np.array(coords)

    coords = [
        (float(x), float(y))
        for x, y in coords_arr
    ]

    dist_matrix = build_distance_matrix(
        coords,
        rounded=True,
    )

    return MTSPInstance(
        name=f"random-n{n}",
        dimension=n,
        m=m,
        depot=0,
        coords=coords,
        dist_matrix=dist_matrix,
    )


# =========================================================
# Labels
# =========================================================


def _routes_to_edge_set(
    routes: List[List[int]]
) -> Set[Tuple[int, int]]:

    edges = set()

    for route in routes:

        for i in range(len(route) - 1):

            u = route[i]
            v = route[i + 1]

            edges.add(
                (min(u, v), max(u, v))
            )

    return edges


# =========================================================
# NEW LABELS
# =========================================================

def _build_labels(
    candidate_idx,
    edge_set,
):

    n, k = candidate_idx.shape

    labels = torch.full(
        (n,),
        -1,
        dtype=torch.long,
    )

    for i in range(n):

        positives = []

        for kk in range(k):

            j = int(candidate_idx[i, kk])

            if (min(i, j), max(i, j)) in edge_set:

                positives.append(kk)

        if positives:

            labels[i] = positives[0]

    return labels
# =========================================================
# Build one sample
# =========================================================


def _build_one_training_item(
    instance: MTSPInstance,
):

    candidates = _build_candidate_lists(
        instance.dist_matrix,
        K_CANDIDATES,
    )

    cand_idx = torch.tensor(
        candidates,
        dtype=torch.long,
    )

    # -----------------------------------------------------
    # Teacher = Simulated Annealing
    # -----------------------------------------------------

    routes = simulated_annealing_mtsp(
        instance,
        initial_temp=500,
        cooling_rate=0.985,
        min_temp=0.5,
        iterations_per_temp=40,
    )
    #routes = lkh_mtsp(instance)

    edge_set = _routes_to_edge_set(routes)

    labels = _build_labels(
        cand_idx,
        edge_set,
    )

    coords = _normalise_coords(
        instance.coords
    ).squeeze(0)

    return coords, cand_idx, labels


# =========================================================
# NEW PAD FUNCTION
# =========================================================

def _pad_batch(
    coords_list,
    idx_list,
    labels_list,
):

    batch_size = len(coords_list)

    max_n = max(
        x.shape[0]
        for x in coords_list
    )

    k = idx_list[0].shape[1]

    coords_batch = torch.zeros(
        batch_size,
        max_n,
        2,
    )

    idx_batch = torch.zeros(
        batch_size,
        max_n,
        k,
        dtype=torch.long,
    )

    labels_batch = torch.full(
        (batch_size, max_n),
        -1,
        dtype=torch.long,
    )

    mask_batch = torch.zeros(
        batch_size,
        max_n,
    )

    for b, (coords, idx, labels) in enumerate(
        zip(
            coords_list,
            idx_list,
            labels_list,
        )
    ):

        n = coords.shape[0]

        coords_batch[b, :n] = coords

        idx_batch[b, :n] = idx

        labels_batch[b, :n] = labels

        mask_batch[b, :n] = 1

    return (
        coords_batch,
        idx_batch,
        labels_batch,
        mask_batch,
    )

# =========================================================
# Loss
# =========================================================


# def _masked_loss(
#     logits: torch.Tensor,
#     labels: torch.Tensor,
#     mask: torch.Tensor,
#     loss_fn,
# ):
#
#     loss = loss_fn(
#         logits,
#         labels,
#     )
#
#     loss = loss * mask
#
#     return (
#         loss.sum()
#         / mask.sum().clamp_min(1.0)
#     )

loss_fn = nn.CrossEntropyLoss(
    ignore_index=-1
)
# =========================================================
# Validation
# =========================================================


@torch.no_grad()
def evaluate(
    model,
    dataset,
    device,
    loss_fn,
):

    model.eval()

    coords_all, idx_all, labels_all = dataset

    total_loss = 0.0

    n_batches = len(coords_all) // BATCH_SIZE

    for b in range(n_batches):

        batch_ids = range(
            b * BATCH_SIZE,
            (b + 1) * BATCH_SIZE,
        )

        coords_batch, idx_batch, labels_batch, mask_batch = _pad_batch(
            [coords_all[i] for i in batch_ids],
            [idx_all[i] for i in batch_ids],
            [labels_all[i] for i in batch_ids],
        )

        coords_batch = coords_batch.to(device)

        idx_batch = idx_batch.to(device)

        labels_batch = labels_batch.to(device)

        mask_batch = mask_batch.to(device)

        # =========================================================
        # TRAINING LOOP
        # =========================================================

        logits = model(
            coords_batch,
            idx_batch,
        )

        B, N, K = logits.shape

        loss = loss_fn(

            logits.reshape(
                B * N,
                K,
            ),

            labels_batch.reshape(
                B * N
            ),
        )
        total_loss += loss.item()

    return total_loss / max(n_batches, 1)


# =========================================================
# Train
# =========================================================


def train():

    # -----------------------------------------------------
    # Seeds
    # -----------------------------------------------------

    random.seed(42)

    np.random.seed(42)

    torch.manual_seed(42)

    rng = np.random.default_rng(42)

    # -----------------------------------------------------
    # Device
    # -----------------------------------------------------

    if torch.cuda.is_available():

        device = "cuda"

    elif torch.backends.mps.is_available():

        device = "mps"

    else:

        device = "cpu"

    print(f"Device: {device}")

    print(
        f"\nGenerating dataset..."
    )

    coords_all = []

    idx_all = []

    labels_all = []

    t0 = time.perf_counter()

    # -----------------------------------------------------
    # Dataset generation
    # -----------------------------------------------------

    for i in range(N_INSTANCES):

        n = int(
            rng.integers(
                MIN_NODES,
                MAX_NODES + 1,
            )
        )

        instance = _generate_instance(
            n,
            M_SALESMEN,
            rng,
        )

        coords, cand_idx, labels = _build_one_training_item(
            instance
        )

        coords_all.append(coords)

        idx_all.append(cand_idx)

        labels_all.append(labels)

        if (i + 1) % 100 == 0:

            elapsed = time.perf_counter() - t0

            print(
                f"  Dataset: "
                f"{i + 1}/{N_INSTANCES} "
                f"({elapsed:.1f}s)"
            )

    # -----------------------------------------------------
    # Train / validation split
    # -----------------------------------------------------
    indices = np.random.permutation(N_INSTANCES)

    coords_all = [coords_all[i] for i in indices]
    idx_all = [idx_all[i] for i in indices]
    labels_all = [labels_all[i] for i in indices]
    split_idx = int(
        (1.0 - VALIDATION_SPLIT)
        * N_INSTANCES
    )

    train_dataset = (
        coords_all[:split_idx],
        idx_all[:split_idx],
        labels_all[:split_idx],
    )

    val_dataset = (
        coords_all[split_idx:],
        idx_all[split_idx:],
        labels_all[split_idx:],
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = NeuroLKHModel(
        k_candidates=K_CANDIDATES
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=30,
        gamma=0.5,
    )




    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    n_train = len(train_dataset[0])

    n_batches = n_train // BATCH_SIZE

    best_val_loss = float("inf")

    t_train = time.perf_counter()

    print("\nTraining started...\n")

    for epoch in range(1, N_EPOCHS + 1):

        model.train()

        perm = torch.randperm(n_train)

        epoch_loss = 0.0

        for b in range(n_batches):

            batch_ids = perm[
                b * BATCH_SIZE:
                (b + 1) * BATCH_SIZE
            ].tolist()

            coords_batch, idx_batch, labels_batch, mask_batch = _pad_batch(
                [train_dataset[0][i] for i in batch_ids],
                [train_dataset[1][i] for i in batch_ids],
                [train_dataset[2][i] for i in batch_ids],
            )

            coords_batch = coords_batch.to(device)

            idx_batch = idx_batch.to(device)

            labels_batch = labels_batch.to(device)

            mask_batch = mask_batch.to(device)

            optimizer.zero_grad()

            logits = model(
                coords_batch,
                idx_batch,
            )

            B, N, K = logits.shape

            loss = loss_fn(

                logits.reshape(
                    B * N,
                    K,
                ),

                labels_batch.reshape(
                    B * N
                ),
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()

        val_loss = evaluate(
            model,
            val_dataset,
            device,
            loss_fn,
        )

        elapsed = time.perf_counter() - t_train

        print(
            f"Epoch {epoch:>3}/{N_EPOCHS} | "
            f"train={epoch_loss / n_batches:.4f} | "
            f"val={val_loss:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.1e} | "
            f"time={elapsed:.0f}s"
        )

        # -------------------------------------------------
        # Save best model
        # -------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT,
            )

            print(
                f"  -> best model saved "
                f"(val={val_loss:.4f})"
            )

    print(
        f"\nTraining finished."
    )

    print(
        f"Best model saved at:\n{CHECKPOINT}"
    )


if __name__ == "__main__":

    train()

