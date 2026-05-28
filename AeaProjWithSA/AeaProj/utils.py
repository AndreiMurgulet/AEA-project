from typing import List


def route_cost(route: List[int], dist_matrix: List[List[int]]) -> int:
    cost = 0
    for i in range(len(route) - 1):
        cost += dist_matrix[route[i]][route[i + 1]]
    return cost


def total_cost(routes: List[List[int]], dist_matrix: List[List[int]]) -> int:
    return sum(route_cost(route, dist_matrix) for route in routes)