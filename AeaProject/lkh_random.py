from __future__ import annotations

import random
from typing import List, Optional
from copy import deepcopy

from reader import MTSPInstance
from utils import total_cost
from lkh import _build_candidate_lists, _two_opt, _or_opt_single


K_CANDIDATES = 20


def _randomized_nearest_neighbor_init(
    instance: MTSPInstance,
    rng: random.Random,
    top_k: int = 5,
) -> List[List[int]]:
    """
    Initializare randomizata:
    in loc sa alegem mereu cel mai apropiat oras, alegem random dintre primii top_k vecini apropiati.
    """
    n = instance.dimension
    m = instance.m
    depot = instance.depot
    dist = instance.dist_matrix

    routes: List[List[int]] = [[depot] for _ in range(m)]
    unvisited = set(range(n))
    unvisited.remove(depot)

    salesman = 0

    while unvisited:
        current = routes[salesman][-1]

        nearest = sorted(unvisited, key=lambda c: dist[current][c])
        pool = nearest[: min(top_k, len(nearest))]
        next_city = rng.choice(pool)

        routes[salesman].append(next_city)
        unvisited.remove(next_city)

        salesman = (salesman + 1) % m

    for route in routes:
        route.append(depot)

    return routes


def lkh_mtsp_randomized(
    instance: MTSPInstance,
    candidate_edges: Optional[List[List[int]]] = None,
    seed: Optional[int] = None,
    top_k_random: int = 5,
) -> List[List[int]]:
    """
    O versiune randomizata de LKH:
    - initializare randomizata nearest-neighbor
    - apoi acelasi 2-opt + or-opt ca in lkh.py
    """
    rng = random.Random(seed)
    dist = instance.dist_matrix

    if candidate_edges is None:
        candidates = _build_candidate_lists(dist, K_CANDIDATES)
    else:
        candidates = candidate_edges

    routes = _randomized_nearest_neighbor_init(instance, rng, top_k=top_k_random)
    routes = [_two_opt(route, dist, candidates) for route in routes]
    routes = _or_opt_single(routes, dist, candidates)
    routes = [_two_opt(route, dist, candidates) for route in routes]

    return routes


def lkh_mtsp_best_of_k(
    instance: MTSPInstance,
    k_runs: int = 5,
    base_seed: int = 0,
    candidate_edges: Optional[List[List[int]]] = None,
    top_k_random: int = 5,
) -> List[List[int]]:
    """
    Ruleaza LKH randomizat de k ori si pastreaza cea mai buna solutie.
    Asta produce target-uri mai bune pentru training decat LKH determinist.
    """
    best_routes = None
    best_cost = float("inf")

    for r in range(k_runs):
        routes = lkh_mtsp_randomized(
            instance,
            candidate_edges=candidate_edges,
            seed=base_seed + r,
            top_k_random=top_k_random,
        )
        cost = total_cost(routes, instance.dist_matrix)

        if cost < best_cost:
            best_cost = cost
            best_routes = deepcopy(routes)

    assert best_routes is not None
    return best_routes
