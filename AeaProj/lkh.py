from __future__ import annotations

from typing import List, Optional
from reader import MTSPInstance


K_CANDIDATES = 10


def _build_candidate_lists(dist: List[List[int]], k: int) -> List[List[int]]:
    n = len(dist)
    candidates: List[List[int]] = []
    for i in range(n):
        neighbours = sorted(
            [j for j in range(n) if j != i],
            key=lambda j: dist[i][j]
        )
        candidates.append(neighbours[:k])
    return candidates


def _two_opt(route: List[int], dist: List[List[int]],
             candidates: List[List[int]]) -> List[int]:
    improved = True
    while improved:
        improved = False
        n = len(route)
        for i in range(1, n - 2):
            ci = route[i]
            for cj in candidates[ci]:
                try:
                    j = route.index(cj, i + 1, n - 1)
                except ValueError:
                    continue
                gain = (dist[route[i - 1]][ci] + dist[cj][route[j + 1]]
                        - dist[route[i - 1]][cj] - dist[ci][route[j + 1]])
                if gain > 0:
                    route[i:j + 1] = route[i:j + 1][::-1]
                    improved = True
                    break
    return route


def _or_opt_single(routes: List[List[int]], dist: List[List[int]],
                   candidates: List[List[int]]) -> List[List[int]]:
    improved = True
    while improved:
        improved = False
        for r_src in range(len(routes)):
            src = routes[r_src]
            for pos in range(1, len(src) - 1):
                city = src[pos]
                removal_gain = (dist[src[pos - 1]][city] + dist[city][src[pos + 1]]
                                - dist[src[pos - 1]][src[pos + 1]])

                best_gain = 0
                best_r, best_pos = -1, -1

                for r_dst in range(len(routes)):
                    if r_dst == r_src:
                        continue  # inter-route only  intra-route handled by 2-opt
                    dst = routes[r_dst]
                    for q in range(len(dst) - 1):
                        insertion_cost = (dist[dst[q]][city] + dist[city][dst[q + 1]]
                                         - dist[dst[q]][dst[q + 1]])
                        gain = removal_gain - insertion_cost
                        if gain > best_gain:
                            best_gain = gain
                            best_r = r_dst
                            best_pos = q

                if best_gain > 0:
                    src.pop(pos)
                    routes[best_r].insert(best_pos + 1, city)
                    improved = True
                    break
            if improved:
                break
    return routes


def _nearest_neighbor_init(instance: MTSPInstance) -> List[List[int]]:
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
        nearest = min(unvisited, key=lambda c: dist[current][c])
        routes[salesman].append(nearest)
        unvisited.remove(nearest)
        salesman = (salesman + 1) % m

    for route in routes:
        route.append(depot)

    return routes


def lkh_mtsp(
    instance: MTSPInstance,
    candidate_edges: Optional[List[List[int]]] = None,
) -> List[List[int]]:
    dist = instance.dist_matrix

    if candidate_edges is None:
        candidates = _build_candidate_lists(dist, K_CANDIDATES)
    else:
        candidates = candidate_edges

    routes = _nearest_neighbor_init(instance)
    routes = [_two_opt(route, dist, candidates) for route in routes]
    routes = _or_opt_single(routes, dist, candidates)
    routes = [_two_opt(route, dist, candidates) for route in routes]

    return routes
