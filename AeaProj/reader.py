from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional
import math
import re


@dataclass
class MTSPInstance:
    name: str
    dimension: int
    m: int
    depot: int
    coords: List[Tuple[float, float]]
    dist_matrix: List[List[int]]


def euclidean_distance(
    a: Tuple[float, float],
    b: Tuple[float, float],
    rounded: bool = True
) -> int | float:
    dist = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
    return int(round(dist)) if rounded else dist


def build_distance_matrix(
    coords: List[Tuple[float, float]],
    rounded: bool = True
) -> List[List[int]]:
    n = len(coords)
    dist = [[0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            d = euclidean_distance(coords[i], coords[j], rounded=rounded)
            dist[i][j] = d
            dist[j][i] = d

    return dist


def parse_m_from_name(name: str) -> Optional[int]:
    match = re.search(r"-m(\d+)", name.lower())
    if match:
        return int(match.group(1))
    return None


def read_tsplib_file(
    file_path: str | Path,
    m: Optional[int] = None,
    rounded_distances: bool = True
) -> MTSPInstance:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Fișierul nu exista: {file_path}")

    name = file_path.stem
    inferred_m = parse_m_from_name(name)

    if m is None:
        m = inferred_m if inferred_m is not None else 2

    dimension = None
    edge_weight_type = None
    coords: List[Tuple[float, float]] = []
    in_node_coord_section = False

    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("DIMENSION"):
                parts = re.split(r"\s*:\s*|\s+", line)
                dimension = int(parts[-1])

            elif line.startswith("EDGE_WEIGHT_TYPE"):
                parts = re.split(r"\s*:\s*|\s+", line)
                edge_weight_type = parts[-1]

            elif line == "NODE_COORD_SECTION":
                in_node_coord_section = True

            elif line == "EOF":
                break

            elif in_node_coord_section:
                parts = line.split()
                if len(parts) >= 3:
                    _, x, y = parts[:3]
                    coords.append((float(x), float(y)))

    if dimension is None:
        raise ValueError(f"Nu am gasit DIMENSION ij {file_path}")

    if len(coords) != dimension:
        raise ValueError(
            f"Numarul de coordonate citite ({len(coords)}) nu este egal cu "
            f"DIMENSION ({dimension}) pentru fișierul {file_path}"
        )

    dist_matrix = build_distance_matrix(coords, rounded=rounded_distances)

    return MTSPInstance(
        name=name,
        dimension=dimension,
        m=m,
        depot=0,
        coords=coords,
        dist_matrix=dist_matrix
    )


if __name__ == "__main__":
    instance = read_tsplib_file("data/rat99.tsp", m=3)

    print("Nume instanta:", instance.name)
    print("Numar orase:", instance.dimension)
    print("Numar salesmen:", instance.m)
    print("Depozit:", instance.depot)
    print("Primele 5 coordonate:", instance.coords[:5])
    print("Distanta dintre orașul 0 și 1:", instance.dist_matrix[0][1])