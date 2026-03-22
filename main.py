import csv
import os
import time

import numpy as np
from multiprocessing import Pool

CHUNK_SIZE: int = 10_000_000
N_VALUES: list[int] = [
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
]
M_VALUES: list[int] = [1, 2, 4, 8, 16, 32, 64, 128]


def _count_inside(args: tuple[int, int]) -> int:
    n_points: int
    seed: int
    n_points, seed = args
    rng: np.random.Generator = np.random.Generator(np.random.PCG64(seed))
    inside: int = 0
    remaining: int = n_points

    while remaining > 0:
        batch: int = min(CHUNK_SIZE, remaining)
        x: np.ndarray = rng.uniform(0.0, 1.0, batch)
        y: np.ndarray = rng.uniform(0.0, 1.0, batch)
        inside += int(np.sum(x * x + y * y <= 1.0))
        remaining -= batch

    return inside


def monte_carlo_pi_parallel(n: int, m: int) -> tuple[float, float]:
    base_batch: int = n // m
    remainder: int = n % m
    batches: list[int] = [base_batch + (1 if i < remainder else 0) for i in range(m)]

    seed_seq: np.random.SeedSequence = np.random.SeedSequence()
    seeds: list[np.random.SeedSequence] = seed_seq.spawn(m)

    start: float = time.perf_counter()

    with Pool(processes=m) as pool:
        results: list[int] = pool.map(_count_inside, list(zip(batches, seeds)))

    elapsed: float = time.perf_counter() - start

    total_inside: int = sum(results)
    pi_estimate: float = 4.0 * total_inside / n
    return pi_estimate, elapsed


def main() -> None:
    os.makedirs("results", exist_ok=True)
    output_path: str = os.path.join("results", "pi_monte_carlo_parallel_results.csv")

    results: dict[int, dict[int, float]] = {}

    for n in N_VALUES:
        results[n] = {}
        for m in M_VALUES:
            print(f"N = {n:_}, M = {m} ...")
            _: float
            elapsed: float
            _, elapsed = monte_carlo_pi_parallel(n, m)
            results[n][m] = elapsed
            print(f"  time = {elapsed:.4f}s")

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N"] + [str(m) for m in M_VALUES])

        for n in N_VALUES:
            row = [n] + [f"{results[n][m]:.4f}" for m in M_VALUES]
            writer.writerow(row)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
