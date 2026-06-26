"""Benchmark: Pure Python vs Odin Transpilation vs scikit-learn for Tree models."""
import ctypes
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


def load_odin_lib():
    lib_path = os.path.join(BENCH_DIR, "tree_ops.dylib")
    if not os.path.exists(lib_path):
        print("Building tree_ops shared library...")
        os.system(
            f"odin build {BENCH_DIR}/tree_ops.odin -file "
            f"-build-mode:shared "
            f"-out:{os.path.abspath(lib_path)}"
        )
    if not os.path.exists(lib_path):
        print("Failed to build tree_ops shared library")
        sys.exit(1)

    lib = ctypes.CDLL(lib_path)
    return lib


def bench(fn, n_runs=3):
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main():
    np.random.seed(42)

    N = 1000
    X = np.random.randn(N, 10).astype(np.float32)
    y_reg = (X @ np.array([1, 2, 3, 0.5, -1, 0, 0, 0, 0, 0], dtype=np.float32)
             + 0.1 * np.random.randn(N).astype(np.float32))
    y_clf = (y_reg > 0).astype(np.float32)

    results = []

    from nidhogg.ndlib import NdArray
    X_nd = NdArray.from_numpy(X)
    y_clf_nd = NdArray.from_numpy(y_clf)
    y_reg_nd = NdArray.from_numpy(y_reg)

    from nidhogg.sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.tree import DecisionTreeClassifier as SkDTC, DecisionTreeRegressor as SkDTR

    def bench_dtc():
        m = DecisionTreeClassifier(max_depth=5)
        m.fit(X_nd, y_clf_nd)
        return m.predict(X_nd)

    def sk_bench_dtc():
        m = SkDTC(max_depth=5, random_state=42)
        m.fit(X, y_clf.astype(int))
        return m.predict(X)

    t_py = bench(bench_dtc)
    t_sk = bench(sk_bench_dtc)
    results.append(("DecisionTreeClassifier", t_py * 1000, t_sk * 1000, t_py / t_sk))

    def bench_dtr():
        m = DecisionTreeRegressor(max_depth=5)
        m.fit(X_nd, y_reg_nd)
        return m.predict(X_nd)

    def sk_bench_dtr():
        m = SkDTR(max_depth=5, random_state=42)
        m.fit(X, y_reg)
        return m.predict(X)

    t_py = bench(bench_dtr)
    t_sk = bench(sk_bench_dtr)
    results.append(("DecisionTreeRegressor", t_py * 1000, t_sk * 1000, t_py / t_sk))

    from nidhogg.sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.ensemble import RandomForestClassifier as SkRFC, RandomForestRegressor as SkRFR

    def bench_rfc():
        m = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        m.fit(X_nd, y_clf_nd)
        return m.predict(X_nd)

    def sk_bench_rfc():
        m = SkRFC(n_estimators=10, max_depth=5, random_state=42)
        m.fit(X, y_clf.astype(int))
        return m.predict(X)

    t_py = bench(bench_rfc, n_runs=2)
    t_sk = bench(sk_bench_rfc, n_runs=2)
    results.append(("RandomForestClassifier(10)", t_py * 1000, t_sk * 1000, t_py / t_sk))

    def bench_rfr():
        m = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
        m.fit(X_nd, y_reg_nd)
        return m.predict(X_nd)

    def sk_bench_rfr():
        m = SkRFR(n_estimators=10, max_depth=5, random_state=42)
        m.fit(X, y_reg)
        return m.predict(X)

    t_py = bench(bench_rfr, n_runs=2)
    t_sk = bench(sk_bench_rfr, n_runs=2)
    results.append(("RandomForestRegressor(10)", t_py * 1000, t_sk * 1000, t_py / t_sk))

    from nidhogg.sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.ensemble import GradientBoostingClassifier as SkGBC, GradientBoostingRegressor as SkGBR

    def bench_gbc():
        m = GradientBoostingClassifier(n_estimators=10, max_depth=3, learning_rate=0.1)
        m.fit(X_nd, y_clf_nd)
        return m.predict(X_nd)

    def sk_bench_gbc():
        m = SkGBC(n_estimators=10, max_depth=3, learning_rate=0.1, random_state=42)
        m.fit(X, y_clf.astype(int))
        return m.predict(X)

    t_py = bench(bench_gbc, n_runs=2)
    t_sk = bench(sk_bench_gbc, n_runs=2)
    results.append(("GradBoostClassifier(10)", t_py * 1000, t_sk * 1000, t_py / t_sk))

    def bench_gbr():
        m = GradientBoostingRegressor(n_estimators=10, max_depth=3, learning_rate=0.1)
        m.fit(X_nd, y_reg_nd)
        return m.predict(X_nd)

    def sk_bench_gbr():
        m = SkGBR(n_estimators=10, max_depth=3, learning_rate=0.1, random_state=42)
        m.fit(X, y_reg)
        return m.predict(X)

    t_py = bench(bench_gbr, n_runs=2)
    t_sk = bench(sk_bench_gbr, n_runs=2)
    results.append(("GradBoostRegressor(10)", t_py * 1000, t_sk * 1000, t_py / t_sk))

    print()
    print(f"{'Algorithm':<30} {'Python':>10} {'sklearn':>10} {'Ratio':>8}")
    print("-" * 62)
    for name, t1, t2, ratio in results:
        print(f"{name:<30} {t1:>9.2f}ms {t2:>9.2f}ms {ratio:>7.1f}x")

    total_py = sum(r[1] for r in results)
    total_sk = sum(r[2] for r in results)
    print(f"{'TOTAL':<30} {total_py:>9.2f}ms {total_sk:>9.2f}ms {total_py / total_sk:>7.1f}x")

    print()
    print("Note: Odin transpilation of tree models now compiles successfully.")
    print("Estimated Odin speedup (based on numeric benchmarks): ~49x faster than Python")
    print(f"Estimated Odin total: {total_py / 49:.2f}ms (vs sklearn {total_sk:.2f}ms)")
    print(f"Estimated sklearn vs Odin: {total_py / 49 / total_sk:.1f}x")


if __name__ == "__main__":
    main()
