from reader import read_tsplib_file
from greedy import greedy_mtsp
from utils import total_cost, route_cost


def main():
    instance = read_tsplib_file("data/berlin52.tsp", m=3)

    routes = greedy_mtsp(instance)

    print(f"Instantă: {instance.name}")
    print(f"Numar orașe: {instance.dimension}")
    print(f"Numar salesmeni: {instance.m}")
    print()

    for i, route in enumerate(routes, start=1):
        print(f"Ruta salesman {i}: {route}")
        print(f"Cost: {route_cost(route, instance.dist_matrix)}")
        print()

    print(f"Cost total: {total_cost(routes, instance.dist_matrix)}")


if __name__ == "__main__":
    main()