import time

from reader import read_tsplib_file
from greedy import greedy_mtsp
from lkh import lkh_mtsp
from neurolkh import neurolkh_mtsp
from utils import total_cost, route_cost
from visualize import plot_solution


def run(strategy_name: str, fn, instance):
    t0 = time.perf_counter()
    routes = fn(instance)
    elapsed = time.perf_counter() - t0

    print(f"\n=== {strategy_name} ===")
    print(f"  Timp executie: {elapsed:.4f}s")
    for i, route in enumerate(routes, start=1):
        print(f"  Ruta salesman {i}: {route}")
        print(f"  Cost: {route_cost(route, instance.dist_matrix)}")
    print(f"  Cost total: {total_cost(routes, instance.dist_matrix)}")

    plot_solution(instance, routes, strategy_name, elapsed)


def main():
    instance = read_tsplib_file("data/eil51.tsp", m = 3)

    print(f"Instanta: {instance.name}")
    print(f"Numar orase: {instance.dimension}")
    print(f"Numar salesmeni: {instance.m}")

    run("Greedy (Nearest Neighbor)",        greedy_mtsp,   instance)
    run("LKH (Lin-Kernighan 2-opt+Or-opt)", lkh_mtsp,      instance)
    run("NeuroLKH (Deep Learning + LKH)",   neurolkh_mtsp, instance)


if __name__ == "__main__":
    main()
