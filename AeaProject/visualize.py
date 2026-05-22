from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List

from reader import MTSPInstance
from utils import total_cost, route_cost

COLORS = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
]


def plot_solution(
    instance: MTSPInstance,
    routes: List[List[int]],
    method_name: str,
    elapsed: float,
):
    coords = instance.coords
    dist   = instance.dist_matrix
    depot  = instance.depot

    fig, ax = plt.subplots(figsize=(8, 6))

    # cities
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    ax.scatter(xs, ys, s=30, color="gray", zorder=3)

    # depot
    ax.scatter(coords[depot][0], coords[depot][1],
               s=120, color="black", marker="*", zorder=5, label="Depot")

    # city labels
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i), (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=6, color="dimgray")

    # routes
    legend_patches = []
    for r_idx, route in enumerate(routes):
        color = COLORS[r_idx % len(COLORS)]
        cost  = route_cost(route, dist)
        for i in range(len(route) - 1):
            x0, y0 = coords[route[i]]
            x1, y1 = coords[route[i + 1]]
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.4),
                zorder=4,
            )
        patch = mpatches.Patch(color=color, label=f"Salesman {r_idx + 1}  (cost {cost})")
        legend_patches.append(patch)

    legend_patches.append(
        mpatches.Patch(color="black", label=f"Total cost: {total_cost(routes, dist)}")
    )

    ax.legend(handles=legend_patches, fontsize=8, loc="upper right")
    ax.set_title(
        f"{instance.name}  |  {method_name}\n"
        f"Execution time: {elapsed:.4f}s  |  Salesmens: {instance.m}",
        fontsize=10,
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()
