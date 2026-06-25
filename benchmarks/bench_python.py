"""Pure Python baseline for benchmarks."""
import time


def fib(n: int) -> int:
    if n <= 1:
        return n
    a: int = 0
    b: int = 1
    for i in range(2, n + 1):
        temp: int = a + b
        a = b
        b = temp
    return b


def sum_squares(n: int) -> int:
    total: int = 0
    for i in range(n):
        total += i * i
    return total


def dot_product(n: int) -> float:
    s: float = 0.0
    for i in range(n):
        x: float = 0.001 * float(i)
        y: float = 0.002 * float(i)
        s += x * y
    return s


def bench_fib(iterations: int = 200) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        fib(40)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def bench_sum_squares(iterations: int = 100) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        sum_squares(100_000)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def bench_dot_product(iterations: int = 100) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        dot_product(100_000)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


if __name__ == "__main__":
    print("=== Pure Python Benchmarks ===")
    t_fib = bench_fib()
    print(f"  fib(40):           {t_fib*1000:.3f} ms")
    t_sq = bench_sum_squares()
    print(f"  sum_squares(100K): {t_sq*1000:.3f} ms")
    t_dp = bench_dot_product()
    print(f"  dot_product(100K): {t_dp*1000:.3f} ms")
