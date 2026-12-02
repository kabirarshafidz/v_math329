import time
from q1 import construct_matrix
from q3 import construct_AC


def benchmark_fn(fn, n: int, repeats: int = 5) -> float:
    """Devuelve el tiempo mínimo en segundos para `repeats` ejecuciones con entrada `n`."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(n)
        elapsed = time.perf_counter() - start
        if elapsed < best:
            best = elapsed
    return best


def main() -> None:
    sizes = [1, 5, 10, 20, 50, 75, 100]
    repeats = 5

    for n in sizes:
        t_q1 = benchmark_fn(construct_matrix, n, repeats)
        t_q3 = benchmark_fn(construct_AC, n, repeats)
        print(f"n={n:3d} | construct_matrix: {t_q1 * 1000:8.3f} ms | construct_AC: {t_q3 * 1000:8.3f} ms")


if __name__ == "__main__":
    main()
