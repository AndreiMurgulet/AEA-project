from __future__ import annotations

import math
import random

from copy import deepcopy

from typing import List, Optional

from reader import MTSPInstance

from greedy import greedy_mtsp

from utils import total_cost


# =========================================================
# Find route containing city
# =========================================================

def _find_city(routes, city):

    for r_idx, route in enumerate(routes):

        if city in route:

            return r_idx, route.index(city)

    return None, None


# =========================================================
# Guided neighbour generation
# =========================================================

def generate_neighbour(
    routes,
    candidate_edges=None,
):

    new_routes = deepcopy(routes)

    # -----------------------------------------------------
    # Classic random SA
    # -----------------------------------------------------

    if candidate_edges is None:

        op = random.randint(0, 2)

        # intra swap
        if op == 0:

            r = random.randrange(len(new_routes))

            route = new_routes[r]

            if len(route) > 4:

                i, j = sorted(
                    random.sample(
                        range(1, len(route) - 1),
                        2,
                    )
                )

                route[i], route[j] = route[j], route[i]

        # relocate
        elif op == 1:

            valid = [
                i
                for i, r in enumerate(new_routes)
                if len(r) > 3
            ]

            if valid:

                r1 = random.choice(valid)

                r2 = random.choice(
                    [
                        i
                        for i in range(len(new_routes))
                        if i != r1
                    ]
                )

                route1 = new_routes[r1]

                route2 = new_routes[r2]

                i = random.randint(
                    1,
                    len(route1) - 2,
                )

                city = route1.pop(i)

                j = random.randint(
                    1,
                    len(route2) - 1,
                )

                route2.insert(j, city)

        # inter swap
        else:

            valid = [
                i
                for i, r in enumerate(new_routes)
                if len(r) > 2
            ]

            if len(valid) >= 2:

                r1, r2 = random.sample(valid, 2)

                route1 = new_routes[r1]

                route2 = new_routes[r2]

                i = random.randint(
                    1,
                    len(route1) - 2,
                )

                j = random.randint(
                    1,
                    len(route2) - 2,
                )

                route1[i], route2[j] = (
                    route2[j],
                    route1[i],
                )

        return new_routes

    # =====================================================
    # Neural-guided SA
    # =====================================================

    city = random.randint(
        1,
        len(candidate_edges) - 1,
    )

    possible = candidate_edges[city]

    if not possible:

        return new_routes

    target = random.choice(possible)

    r1, i = _find_city(
        new_routes,
        city,
    )

    r2, j = _find_city(
        new_routes,
        target,
    )

    if r1 is None or r2 is None:

        return new_routes

    if i == 0 or j == 0:

        return new_routes

    if i == len(new_routes[r1]) - 1:

        return new_routes

    if j == len(new_routes[r2]) - 1:

        return new_routes

    # -----------------------------------------------------
    # Same route -> reverse segment
    # -----------------------------------------------------

    if r1 == r2:

        a = min(i, j)

        b = max(i, j)

        if b - a >= 2:

            new_routes[r1][a:b] = reversed(
                new_routes[r1][a:b]
            )

    # -----------------------------------------------------
    # Different routes -> swap
    # -----------------------------------------------------

    else:

        new_routes[r1][i], new_routes[r2][j] = (
            new_routes[r2][j],
            new_routes[r1][i],
        )

    return new_routes


# =========================================================
# Simulated Annealing
# =========================================================

def simulated_annealing_mtsp(
    instance: MTSPInstance,
    initial_temp: float = 500,
    cooling_rate: float = 0.985,
    min_temp: float = 0.1,
    iterations_per_temp: int = 40,
    candidate_edges: Optional[List[List[int]]] = None,
):

    dist = instance.dist_matrix

    current_routes = greedy_mtsp(instance)

    current_cost = total_cost(
        current_routes,
        dist,
    )

    best_routes = deepcopy(current_routes)

    best_cost = current_cost

    T = initial_temp

    while T > min_temp:

        for _ in range(iterations_per_temp):

            neighbour = generate_neighbour(
                current_routes,
                candidate_edges,
            )

            neighbour_cost = total_cost(
                neighbour,
                dist,
            )

            delta = (
                neighbour_cost
                - current_cost
            )

            # better
            if delta < 0:

                current_routes = neighbour

                current_cost = neighbour_cost

                if current_cost < best_cost:

                    best_routes = deepcopy(
                        current_routes
                    )

                    best_cost = current_cost

            # probabilistic
            else:

                prob = math.exp(
                    -delta / T
                )

                if random.random() < prob:

                    current_routes = neighbour

                    current_cost = neighbour_cost

        T *= cooling_rate

    return best_routes