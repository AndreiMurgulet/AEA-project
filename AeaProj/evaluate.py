"""Evaluate and compare all three strategies on the TSPLIB benchmark instances."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List

from reader import read_tsplib_file, MTSPInstance
from utils import total_cost
from greedy import greedy_mtsp
from lkh import lkh_mtsp
from neurolkh import neurolkh_mtsp

DATA_DIR = Path(__file__).parent / "data"

INSTANCES = [
    ("eil51.tsp",   3),
    ("berlin52.tsp", 3),
    ("eil76.tsp",   4),
    ("rat99.tsp",   5),
]


def run_strategy(name: str, fn: Callable, instance: MTSPInstance) -> tuple:
    t0 = time.perf_counter()
    routes = fn(instance)
    elapsed = time.perf_counter() - t0
    cost = total_cost(routes, instance.dist_matrix)
    return cost, elapsed


def main():
    header = f"{'Instance':<14} {'m':>3}  {'Greedy':>10}  {'LKH':>10}  {'NeuroLKH':>10}  {'t_Greedy':>9}  {'t_LKH':>9}  {'t_NeuroLKH':>11}"
    print(header)
    print("-" * len(header))

    for fname, m in INSTANCES:
        path = DATA_DIR / fname
        instance = read_tsplib_file(path, m=m)

        c_g, t_g = run_strategy("Greedy",   greedy_mtsp,    instance)
        c_l, t_l = run_strategy("LKH",      lkh_mtsp,       instance)
        c_n, t_n = run_strategy("NeuroLKH", neurolkh_mtsp,  instance)

        print(
            f"{instance.name:<14} {m:>3}  "
            f"{c_g:>10}  {c_l:>10}  {c_n:>10}  "
            f"{t_g:>9.3f}s  {t_l:>9.3f}s  {t_n:>11.3f}s"
        )


if __name__ == "__main__":
    main()
