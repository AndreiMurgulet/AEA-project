from __future__ import annotations

from typing import List, Set
from reader import MTSPInstance


def nearest_unvisited(current_node: int, unvisited: Set[int], dist_matrix: List[List[int]]) -> int:
    return min(unvisited, key=lambda node: dist_matrix[current_node][node])


def greedy_mtsp(instance: MTSPInstance) -> List[List[int]]:
    n = instance.dimension
    m = instance.m
    depot = instance.depot
    dist = instance.dist_matrix

    routes: List[List[int]] = [[depot] for _ in range(m)]
    unvisited: Set[int] = set(range(n))
    unvisited.remove(depot)

    current_salesman = 0

    while unvisited:
        current_route = routes[current_salesman]
        current_node = current_route[-1]

        next_city = nearest_unvisited(current_node, unvisited, dist)
        current_route.append(next_city)
        unvisited.remove(next_city)

        current_salesman = (current_salesman + 1) % m

    for route in routes:
        route.append(depot)

    return routes