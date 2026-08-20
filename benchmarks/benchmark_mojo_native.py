"""Benchmark: Pure Python vs Odin vs Zig vs Mojo(PythonObject bindings) vs Mojo(native pointers) vs scikit-learn.

Shows two ways of integrating Mojo with Python:
  - Mojo (PythonObject): numpy arrays are indexed element-wise via PythonObject
    (`py_arr[i]`), paying per-element boxing/unboxing overhead.
  - Mojo (native): numpy arrays are accessed through their raw f32 data pointer
    (via `__array_interface__`), so the hot loops run on native Float32 loads.
"""

import ctypes
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH_DIR)
from mojo_loader import MojoModule


def to_ctypes(arr):
    return (ctypes.c_float * len(arr))(*arr.tolist())


def build_odin_lib():
    lib_path = os.path.join(BENCH_DIR, "sklearn_ops.dylib")
    if not os.path.exists(lib_path):
        print("Building Odin shared library...")
        subprocess.run(
            [
                "odin",
                "build",
                os.path.join(BENCH_DIR, "sklearn_ops.odin"),
                "-build-mode:shared",
                f"-out:{os.path.abspath(lib_path)}",
            ],
            check=True,
        )
    return lib_path


def build_zig_lib():
    lib_path = os.path.join(BENCH_DIR, "sklearn_ops_zig.dylib")
    if not os.path.exists(lib_path):
        print("Building Zig shared library...")
        subprocess.run(
            [
                "zig",
                "build-lib",
                os.path.join(BENCH_DIR, "sklearn_ops.zig"),
                "-dynamic",
                "-OReleaseFast",
                f"-femit-bin={os.path.abspath(lib_path)}",
            ],
            check=True,
        )
    return lib_path


def load_odin_lib():
    lib_path = build_odin_lib()
    lib = ctypes.CDLL(lib_path)
    lib.dot_product.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.dot_product.restype = ctypes.c_float
    lib.euclidean_distance.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.euclidean_distance.restype = ctypes.c_float
    lib.matrix_vector_multiply.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.sgd_linear_fit.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
    ]
    lib.sgd_linear_fit.restype = ctypes.c_float
    lib.knn_classify.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4 + [
        ctypes.c_int32
    ] * 3
    lib.kmeans_assign.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [
        ctypes.c_int32
    ] * 3
    lib.pca_transform.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4 + [
        ctypes.c_int32
    ] * 3
    return lib


def load_zig_lib():
    lib_path = build_zig_lib()
    lib = ctypes.CDLL(lib_path)
    lib.dot_product.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.dot_product.restype = ctypes.c_float
    lib.euclidean_distance.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.euclidean_distance.restype = ctypes.c_float
    lib.matrix_vector_multiply.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.sgd_linear_fit.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
    ]
    lib.sgd_linear_fit.restype = ctypes.c_float
    lib.knn_classify.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4 + [
        ctypes.c_int32
    ] * 3
    lib.kmeans_assign.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3 + [
        ctypes.c_int32
    ] * 3
    lib.pca_transform.argtypes = [ctypes.POINTER(ctypes.c_float)] * 4 + [
        ctypes.c_int32
    ] * 3
    return lib


def load_mojo_lib(module_name, source_name):
    """Load a Mojo sklearn_ops module (PythonObject-bindings or native variant)."""
    mojo_source = Path(BENCH_DIR) / source_name
    if not mojo_source.exists():
        print(f"  Mojo source {source_name} not found, skipping.")
        return None
    mojo = MojoModule(module_name, mojo_source, Path(BENCH_DIR))
    try:
        _ = mojo.dot_product  # trigger build/load
        return mojo
    except Exception as e:
        print(f"  Mojo module {module_name} build/load failed: {e}")
        print("  Skipping.")
        return None


def bench(fn, n_runs=5):
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main():
    np.random.seed(42)
    print("Loading native libraries...")
    odin_lib = load_odin_lib()
    zig_lib = load_zig_lib()
    mojo_pyobj = load_mojo_lib("sklearn_ops_mojo", "sklearn_ops.mojo")
    mojo_native = load_mojo_lib("sklearn_ops_native", "sklearn_ops_native.mojo")

    results = []

    # 1. DOT PRODUCT
    N = 100_000
    a_np = np.random.randn(N).astype(np.float32)
    b_np = np.random.randn(N).astype(np.float32)
    a_ct = to_ctypes(a_np)
    b_ct = to_ctypes(b_np)

    t_py = bench(lambda: sum(float(a_np[i]) * float(b_np[i]) for i in range(N)))
    t_od = bench(lambda: odin_lib.dot_product(a_ct, b_ct, N))
    t_zg = bench(lambda: zig_lib.dot_product(a_ct, b_ct, N))
    t_mp = bench(lambda: mojo_pyobj.dot_product(a_np, b_np, N)) if mojo_pyobj else None
    t_mn = (
        bench(lambda: mojo_native.dot_product(a_np, b_np, N)) if mojo_native else None
    )
    t_sk = bench(lambda: np.dot(a_np, b_np))
    results.append(
        (
            "dot_product(100K)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # 2. EUCLIDEAN DISTANCE
    t_py = bench(
        lambda: sum((float(a_np[i]) - float(b_np[i])) ** 2 for i in range(N)) ** 0.5
    )
    t_od = bench(lambda: odin_lib.euclidean_distance(a_ct, b_ct, N))
    t_zg = bench(lambda: zig_lib.euclidean_distance(a_ct, b_ct, N))
    t_mp = (
        bench(lambda: mojo_pyobj.euclidean_distance(a_np, b_np, N))
        if mojo_pyobj
        else None
    )
    t_mn = (
        bench(lambda: mojo_native.euclidean_distance(a_np, b_np, N))
        if mojo_native
        else None
    )
    t_sk = bench(lambda: float(np.sqrt(np.sum((a_np - b_np) ** 2))))
    results.append(
        (
            "euclidean_distance(100K)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # 3. MATRIX-VECTOR MULTIPLY
    NROWS, NCOLS = 1000, 100
    X_np = np.random.randn(NROWS, NCOLS).astype(np.float32).flatten()
    w_np = np.random.randn(NCOLS).astype(np.float32)
    X_ct = to_ctypes(X_np)
    w_ct = to_ctypes(w_np)
    res_od = (ctypes.c_float * NROWS)()
    res_zg = (ctypes.c_float * NROWS)()
    res_mp = np.zeros(NROWS, dtype=np.float32)
    res_mn = np.zeros(NROWS, dtype=np.float32)

    def py_matvec():
        for i in range(NROWS):
            s = 0.0
            for j in range(NCOLS):
                s += float(X_np[i * NCOLS + j]) * float(w_np[j])
            res_mp[i] = s

    t_py = bench(py_matvec, n_runs=3)
    t_od = bench(
        lambda: odin_lib.matrix_vector_multiply(X_ct, w_ct, res_od, NROWS, NCOLS)
    )
    t_zg = bench(
        lambda: zig_lib.matrix_vector_multiply(X_ct, w_ct, res_zg, NROWS, NCOLS)
    )
    t_mp = (
        bench(
            lambda: mojo_pyobj.matrix_vector_multiply(X_np, w_np, res_mp, NROWS, NCOLS)
        )
        if mojo_pyobj
        else None
    )
    t_mn = (
        bench(
            lambda: mojo_native.matrix_vector_multiply(X_np, w_np, res_mn, NROWS, NCOLS)
        )
        if mojo_native
        else None
    )
    t_sk = bench(lambda: np.dot(X_np.reshape(NROWS, NCOLS), w_np))
    results.append(
        (
            "matrix_vector_multiply(1Kx100)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # 4. SGD LINEAR REGRESSION FIT
    NSAMP, NFEAT = 1000, 10
    X_sgd = np.random.randn(NSAMP, NFEAT).astype(np.float32).flatten()
    y_sgd = np.random.randn(NSAMP).astype(np.float32)
    X_sgd_ct = to_ctypes(X_sgd)
    y_sgd_ct = to_ctypes(y_sgd)
    w_od = to_ctypes(np.zeros(NFEAT, dtype=np.float32))
    w_zg = to_ctypes(np.zeros(NFEAT, dtype=np.float32))
    w_mp = np.zeros(NFEAT, dtype=np.float32)
    w_mn = np.zeros(NFEAT, dtype=np.float32)

    def py_sgd():
        w = [0.0] * NFEAT
        b = 0.0
        for _ in range(100):
            for i in range(NSAMP):
                z = b
                for j in range(NFEAT):
                    z += w[j] * float(X_sgd[i * NFEAT + j])
                err = z - float(y_sgd[i])
                for j in range(NFEAT):
                    w[j] -= 0.01 * err * float(X_sgd[i * NFEAT + j])
                b -= 0.01 * err

    t_py = bench(py_sgd, n_runs=1)
    t_od = bench(
        lambda: odin_lib.sgd_linear_fit(
            X_sgd_ct, y_sgd_ct, w_od, NSAMP, NFEAT, 0.01, 100
        )
    )
    t_zg = bench(
        lambda: zig_lib.sgd_linear_fit(
            X_sgd_ct, y_sgd_ct, w_zg, NSAMP, NFEAT, 0.01, 100
        )
    )
    t_mp = (
        bench(
            lambda: mojo_pyobj.sgd_linear_fit(
                X_sgd, y_sgd, w_mp, NSAMP, NFEAT, 0.01, 100
            )
        )
        if mojo_pyobj
        else None
    )
    t_mn = (
        bench(
            lambda: mojo_native.sgd_linear_fit(
                X_sgd, y_sgd, w_mn, NSAMP, NFEAT, 0.01, 100
            )
        )
        if mojo_native
        else None
    )
    from sklearn.linear_model import LinearRegression as SkLR

    t_sk = bench(lambda: SkLR().fit(X_sgd.reshape(NSAMP, NFEAT), y_sgd), n_runs=3)
    results.append(
        (
            "sgd_linear_fit(1Kx10, 100iter)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # 5. KNN CLASSIFY
    NTR, NTE, NF = 500, 100, 10
    Xtr = np.random.randn(NTR, NF).astype(np.float32).flatten()
    ytr = np.random.randint(0, 2, NTR).astype(np.float32)
    Xte = np.random.randn(NTE, NF).astype(np.float32).flatten()
    Xtr_ct = to_ctypes(Xtr)
    ytr_ct = to_ctypes(ytr)
    Xte_ct = to_ctypes(Xte)
    knn_od = (ctypes.c_float * NTE)()
    knn_zg = (ctypes.c_float * NTE)()
    knn_mp = np.zeros(NTE, dtype=np.float32)
    knn_mn = np.zeros(NTE, dtype=np.float32)

    def py_knn():
        for i in range(NTE):
            best_d = 1e6
            best_l = 0.0
            for t in range(NTR):
                d = 0.0
                for j in range(NF):
                    diff = float(Xte[i * NF + j]) - float(Xtr[t * NF + j])
                    d += diff * diff
                if d < best_d:
                    best_d = d
                    best_l = float(ytr[t])
            knn_mp[i] = best_l

    t_py = bench(py_knn, n_runs=3)
    t_od = bench(
        lambda: odin_lib.knn_classify(Xtr_ct, ytr_ct, Xte_ct, knn_od, NTR, NTE, NF)
    )
    t_zg = bench(
        lambda: zig_lib.knn_classify(Xtr_ct, ytr_ct, Xte_ct, knn_zg, NTR, NTE, NF)
    )
    t_mp = (
        bench(lambda: mojo_pyobj.knn_classify(Xtr, ytr, Xte, knn_mp, NTR, NTE, NF))
        if mojo_pyobj
        else None
    )
    t_mn = (
        bench(lambda: mojo_native.knn_classify(Xtr, ytr, Xte, knn_mn, NTR, NTE, NF))
        if mojo_native
        else None
    )
    from sklearn.neighbors import KNeighborsClassifier as SkKNN

    t_sk = bench(
        lambda: (
            SkKNN(n_neighbors=1)
            .fit(Xtr.reshape(NTR, NF), ytr.astype(int))
            .predict(Xte.reshape(NTE, NF))
        )
    )
    results.append(
        (
            "knn_classify(500train,100test,10d)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # 6. K-MEANS ASSIGN
    NK, NF2, K = 1000, 10, 5
    Xkm = np.random.randn(NK, NF2).astype(np.float32).flatten()
    centers = np.random.randn(K, NF2).astype(np.float32).flatten()
    Xkm_ct = to_ctypes(Xkm)
    centers_ct = to_ctypes(centers)
    lab_od = (ctypes.c_float * NK)()
    lab_zg = (ctypes.c_float * NK)()
    lab_mp = np.zeros(NK, dtype=np.float32)
    lab_mn = np.zeros(NK, dtype=np.float32)

    def py_kmeans():
        for i in range(NK):
            best_c = 0
            best_d = 1e6
            for c in range(K):
                d = 0.0
                for j in range(NF2):
                    diff = float(Xkm[i * NF2 + j]) - float(centers[c * NF2 + j])
                    d += diff * diff
                if d < best_d:
                    best_d = d
                    best_c = c
            lab_mp[i] = float(best_c)

    t_py = bench(py_kmeans, n_runs=3)
    t_od = bench(lambda: odin_lib.kmeans_assign(Xkm_ct, centers_ct, lab_od, NK, NF2, K))
    t_zg = bench(lambda: zig_lib.kmeans_assign(Xkm_ct, centers_ct, lab_zg, NK, NF2, K))
    t_mp = (
        bench(lambda: mojo_pyobj.kmeans_assign(Xkm, centers, lab_mp, NK, NF2, K))
        if mojo_pyobj
        else None
    )
    t_mn = (
        bench(lambda: mojo_native.kmeans_assign(Xkm, centers, lab_mn, NK, NF2, K))
        if mojo_native
        else None
    )
    from sklearn.cluster import KMeans as SkKMeans

    t_sk = bench(
        lambda: SkKMeans(n_clusters=K, n_init=1, random_state=42).fit_predict(
            Xkm.reshape(NK, NF2)
        )
    )
    results.append(
        (
            "kmeans_assign(1Kx10, k=5)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # 7. PCA TRANSFORM
    NPC, NPF, NC = 1000, 50, 10
    Xpca = np.random.randn(NPC, NPF).astype(np.float32).flatten()
    comps = np.random.randn(NC, NPF).astype(np.float32).flatten()
    means = np.random.randn(NPF).astype(np.float32)
    Xpca_ct = to_ctypes(Xpca)
    comps_ct = to_ctypes(comps)
    means_ct = to_ctypes(means)
    pca_od = (ctypes.c_float * (NPC * NC))()
    pca_zg = (ctypes.c_float * (NPC * NC))()
    pca_mp = np.zeros(NPC * NC, dtype=np.float32)
    pca_mn = np.zeros(NPC * NC, dtype=np.float32)

    def py_pca():
        for i in range(NPC):
            for c in range(NC):
                s = 0.0
                for j in range(NPF):
                    s += (float(Xpca[i * NPF + j]) - float(means[j])) * float(
                        comps[c * NPF + j]
                    )
                pca_mp[i * NC + c] = s

    t_py = bench(py_pca, n_runs=3)
    t_od = bench(
        lambda: odin_lib.pca_transform(
            Xpca_ct, comps_ct, means_ct, pca_od, NPC, NPF, NC
        )
    )
    t_zg = bench(
        lambda: zig_lib.pca_transform(Xpca_ct, comps_ct, means_ct, pca_zg, NPC, NPF, NC)
    )
    t_mp = (
        bench(
            lambda: mojo_pyobj.pca_transform(Xpca, comps, means, pca_mp, NPC, NPF, NC)
        )
        if mojo_pyobj
        else None
    )
    t_mn = (
        bench(
            lambda: mojo_native.pca_transform(Xpca, comps, means, pca_mn, NPC, NPF, NC)
        )
        if mojo_native
        else None
    )
    from sklearn.decomposition import PCA as SkPCA

    sk_pca = SkPCA(n_components=NC)
    sk_pca.fit(Xpca.reshape(NPC, NPF))
    t_sk = bench(lambda: sk_pca.transform(Xpca.reshape(NPC, NPF)))
    results.append(
        (
            "pca_transform(1Kx50->10)",
            t_py * 1000,
            t_od * 1000,
            t_zg * 1000,
            t_mp * 1000,
            t_mn * 1000,
            t_sk * 1000,
        )
    )

    # Print results
    print()
    print(
        f"{'Benchmark':<35} {'Python':>9} {'Odin':>9} {'Zig':>9} {'Mojo(pyobj)':>11} {'Mojo(native)':>12} {'sklearn':>9} {'nat/pyobj':>9}"
    )
    print("-" * 130)
    for name, tp, to, tz, tmp, tmn, ts in results:
        nat_imp = (
            f"{tmp / tmn:>8.1f}x" if tmp and tmn and tmp > 0 and tmn > 0 else "     N/A"
        )
        print(
            f"{name:<35} {tp:>8.2f}ms {to:>8.2f}ms {tz:>8.2f}ms {tmp:>10.2f}ms {tmn:>11.3f}ms {ts:>8.2f}ms {nat_imp:>9}"
        )

    print()
    py_total = sum(r[1] for r in results)
    od_total = sum(r[2] for r in results)
    zg_total = sum(r[3] for r in results)
    mp_total = sum(r[4] for r in results if r[4] is not None)
    mn_total = sum(r[5] for r in results if r[5] is not None)
    sk_total = sum(r[6] for r in results)

    print(
        f"{'TOTAL':<35} {py_total:>8.2f}ms {od_total:>8.2f}ms {zg_total:>8.2f}ms {mp_total:>10.2f}ms {mn_total:>11.3f}ms {sk_total:>8.2f}ms {mp_total / mn_total:>8.1f}x"
    )
    print()
    print(f"Mojo native vs Mojo PythonObject speedup: {mp_total / mn_total:.1f}x")
    print(f"Mojo native vs Python speedup: {py_total / mn_total:.1f}x")
    print(f"Zig vs Mojo native speedup: {mn_total / zg_total:.1f}x")
    print(f"Mojo PythonObject vs Python speedup: {py_total / mp_total:.1f}x")


if __name__ == "__main__":
    main()
