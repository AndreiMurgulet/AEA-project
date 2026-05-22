from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path
from typing import Callable, Iterable

from reader import read_tsplib_file, parse_m_from_name, MTSPInstance
from utils import total_cost
from greedy import greedy_mtsp
from lkh import lkh_mtsp
from neurolkh import neurolkh_mtsp


Strategy = tuple[str, Callable[[MTSPInstance], list[list[int]]]]


def run_strategy(fn: Callable[[MTSPInstance], list[list[int]]], instance: MTSPInstance) -> tuple[int, float]:
    """Ruleaza o strategie o singura data si intoarce costul + timpul."""
    t0 = time.perf_counter()
    routes = fn(instance)
    elapsed = time.perf_counter() - t0
    cost = total_cost(routes, instance.dist_matrix)
    return cost, elapsed


def infer_m(path: Path, default_m: int) -> int:
    """Incearca sa citeasca m din nume, ex: instanta-m3.tsp; altfel foloseste default_m."""
    return parse_m_from_name(path.stem) or default_m


def benchmark(
    data_dir: Path,
    output_csv: Path,
    runs: int = 10,
    default_m: int = 3,
    include_neurolkh: bool = True,
) -> None:
    strategies: list[Strategy] = [
        ("Greedy", greedy_mtsp),
        ("LKH", lkh_mtsp),
    ]
    if include_neurolkh:
        strategies.append(("NeuroLKH", neurolkh_mtsp))

    tsp_files = sorted(data_dir.glob("*.tsp"))
    if not tsp_files:
        raise FileNotFoundError(f"Nu am gasit fisiere .tsp in folderul: {data_dir}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "instance", "dimension", "m", "method", "run", "cost", "time_seconds"
    ]

    all_rows: list[dict[str, object]] = []

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for tsp_path in tsp_files:
            m = infer_m(tsp_path, default_m)
            instance = read_tsplib_file(tsp_path, m=m)
            print(f"\nInstanta: {instance.name} | n={instance.dimension} | m={instance.m}")

            for method_name, fn in strategies:
                costs: list[int] = []
                times: list[float] = []

                for run_idx in range(1, runs + 1):
                    cost, elapsed = run_strategy(fn, instance)
                    costs.append(cost)
                    times.append(elapsed)

                    row = {
                        "instance": instance.name,
                        "dimension": instance.dimension,
                        "m": instance.m,
                        "method": method_name,
                        "run": run_idx,
                        "cost": cost,
                        "time_seconds": round(elapsed, 6),
                    }
                    writer.writerow(row)
                    all_rows.append(row)

                    print(
                        f"  {method_name:<8} run {run_idx:>2}/{runs}: "
                        f"cost={cost:<8} time={elapsed:.4f}s"
                    )

    print(f"\nRezultate brute salvate in: {output_csv}")

    summary_csv = output_csv.with_name(output_csv.stem + "_summary.csv")
    write_summary(all_rows, summary_csv)
    print(f"Rezumat salvat in: {summary_csv}")


def write_summary(rows: Iterable[dict[str, object]], summary_csv: Path) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["instance"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)

    fieldnames = [
        "instance", "method", "runs", "best_cost", "worst_cost", "mean_cost",
        "stdev_cost", "mean_time_seconds", "stdev_time_seconds"
    ]

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for (instance, method), group_rows in sorted(grouped.items()):
            costs = [float(r["cost"]) for r in group_rows]
            times = [float(r["time_seconds"]) for r in group_rows]
            writer.writerow({
                "instance": instance,
                "method": method,
                "runs": len(group_rows),
                "best_cost": min(costs),
                "worst_cost": max(costs),
                "mean_cost": round(statistics.mean(costs), 3),
                "stdev_cost": round(statistics.stdev(costs), 3) if len(costs) > 1 else 0,
                "mean_time_seconds": round(statistics.mean(times), 6),
                "stdev_time_seconds": round(statistics.stdev(times), 6) if len(times) > 1 else 0,
            })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ruleaza benchmark pe toate fisierele .tsp din folderul data."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_results.csv"))
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--default-m", type=int, default=3)
    parser.add_argument(
        "--no-neurolkh",
        action="store_true",
        help="Exclude NeuroLKH din benchmark.",
    )
    args = parser.parse_args()

    benchmark(
        data_dir=args.data_dir,
        output_csv=args.output,
        runs=args.runs,
        default_m=args.default_m,
        include_neurolkh=not args.no_neurolkh,
    )


if __name__ == "__main__":
    main()
