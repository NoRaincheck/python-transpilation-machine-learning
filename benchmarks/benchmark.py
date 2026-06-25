"""Benchmark: transpiled Odin vs pure Python."""
import ctypes
import os
import sys
import time
from pathlib import Path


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


def bench_python_fib(iterations: int = 200) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        fib(40)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def bench_python_sum_squares(iterations: int = 100) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        sum_squares(1_000)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def bench_python_dot_product(iterations: int = 100) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        dot_product(100_000)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def load_odin_lib():
    lib_path = Path(__file__).parent / "fib.dylib"
    if not lib_path.exists():
        print("Building shared library...")
        os.system(
            f"cd {Path(__file__).parent.parent.parent} && "
            f"odin build benchmarks -build-mode:shared "
            f"-out:benchmarks/fib.dylib "
            f"-collection:nidhogg_runtime=src/nidhogg/runtime"
        )
    if not lib_path.exists():
        print("Failed to build shared library")
        sys.exit(1)

    lib = ctypes.CDLL(str(lib_path))

    lib.fib.argtypes = [ctypes.c_int32]
    lib.fib.restype = ctypes.c_int32

    lib.sum_squares.argtypes = [ctypes.c_int32]
    lib.sum_squares.restype = ctypes.c_int32

    lib.dot_product.argtypes = [ctypes.c_int32]
    lib.dot_product.restype = ctypes.c_float

    return lib


def bench_odin_fib(lib, iterations: int = 500) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        lib.fib(40)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def bench_odin_sum_squares(lib, iterations: int = 500) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        lib.sum_squares(1_000)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def bench_odin_dot_product(lib, iterations: int = 500) -> float:
    start = time.perf_counter()
    for _ in range(iterations):
        lib.dot_product(100_000)
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def main():
    lib = load_odin_lib()

    print("=" * 60)
    print("  Nidhogg Benchmark: Transpiled Odin vs Pure Python")
    print("=" * 60)
    print()

    py_fib = fib(40)
    od_fib = lib.fib(40)
    py_sq = sum_squares(1_000)
    od_sq = lib.sum_squares(1_000)
    py_dp = dot_product(100_000)
    od_dp = lib.dot_product(100_000)

    print("Correctness check:")
    print(f"  fib(40):           Python={py_fib},  Odin={od_fib}  {'OK' if py_fib == od_fib else 'FAIL'}")
    print(f"  sum_squares(1K):   Python={py_sq}, Odin={od_sq}  {'OK' if py_sq == od_sq else 'FAIL'}")
    print(f"  dot_product(100K): Python={py_dp:.6f}, Odin={od_dp:.6f}  {'OK' if abs(py_dp - od_dp) < 1.0 else 'FAIL'}")
    print()

    print("Benchmarking fib(40)...")
    t_py_fib = bench_python_fib()
    t_od_fib = bench_odin_fib(lib)
    speedup_fib = t_py_fib / t_od_fib if t_od_fib > 0 else float("inf")

    print(f"  Python:  {t_py_fib*1000:.3f} ms")
    print(f"  Odin:    {t_od_fib*1000:.3f} ms")
    print(f"  Speedup: {speedup_fib:.1f}x")
    print()

    print("Benchmarking sum_squares(1,000)...")
    t_py_sq = bench_python_sum_squares()
    t_od_sq = bench_odin_sum_squares(lib)
    speedup_sq = t_py_sq / t_od_sq if t_od_sq > 0 else float("inf")

    print(f"  Python:  {t_py_sq*1000:.3f} ms")
    print(f"  Odin:    {t_od_sq*1000:.3f} ms")
    print(f"  Speedup: {speedup_sq:.1f}x")
    print()

    print("Benchmarking dot_product(100,000)...")
    t_py_dp = bench_python_dot_product()
    t_od_dp = bench_odin_dot_product(lib)
    speedup_dp = t_py_dp / t_od_dp if t_od_dp > 0 else float("inf")

    print(f"  Python:  {t_py_dp*1000:.3f} ms")
    print(f"  Odin:    {t_od_dp*1000:.3f} ms")
    print(f"  Speedup: {speedup_dp:.1f}x")
    print()

    print("=" * 60)
    print("  Summary")
    print("=" * 60)
    avg_speedup = (speedup_fib + speedup_sq + speedup_dp) / 3
    print(f"  Average speedup: {avg_speedup:.1f}x faster with Odin transpilation")
    print()


if __name__ == "__main__":
    main()
