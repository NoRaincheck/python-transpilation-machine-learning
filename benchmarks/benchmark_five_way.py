"""Benchmark: Pure Python vs Odin vs Zig vs Mojo vs scikit-learn."""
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
MOJO_LOADER_PATH = os.path.join(BENCH_DIR, "mojo_loader.py")
sys.path.insert(0, BENCH_DIR)
from mojo_loader import MojoModule


def make_float_array(data):
    arr = (ctypes.c_float * len(data))(*data)
    return arr


def to_ctypes(arr):
    return (ctypes.c_float * len(arr))(*arr.tolist())


def build_odin_lib():
    lib_path = os.path.join(BENCH_DIR, "sklearn_ops.dylib")
    if not os.path.exists(lib_path):
        print("Building Odin shared library...")
        subprocess.run([
            "odin", "build", os.path.join(BENCH_DIR, "sklearn_ops.odin"),
            "-build-mode:shared",
            f"-out:{os.path.abspath(lib_path)}",
        ], check=True)
    return lib_path


def build_zig_lib():
    lib_path = os.path.join(BENCH_DIR, "sklearn_ops_zig.dylib")
    if not os.path.exists(lib_path):
        print("Building Zig shared library...")
        subprocess.run([
            "zig", "build-lib",
            os.path.join(BENCH_DIR, "sklearn_ops.zig"),
            "-dynamic",
            "-OReleaseFast",
            f"-femit-bin={os.path.abspath(lib_path)}",
        ], check=True)
    return lib_path


def load_odin_lib():
    lib_path = build_odin_lib()
    lib = ctypes.CDLL(lib_path)

    lib.dot_product.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.dot_product.restype = ctypes.c_float

    lib.euclidean_distance.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.euclidean_distance.restype = ctypes.c_float

    lib.matrix_vector_multiply.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32,
    ]
    lib.matrix_vector_multiply.restype = None

    lib.sgd_linear_fit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32,
    ]
    lib.sgd_linear_fit.restype = ctypes.c_float

    lib.knn_classify.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.knn_classify.restype = None

    lib.kmeans_assign.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kmeans_assign.restype = None

    lib.pca_transform.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.pca_transform.restype = None

    return lib


def load_zig_lib():
    lib_path = build_zig_lib()
    lib = ctypes.CDLL(lib_path)

    lib.dot_product.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.dot_product.restype = ctypes.c_float

    lib.euclidean_distance.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.euclidean_distance.restype = ctypes.c_float

    lib.matrix_vector_multiply.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32,
    ]
    lib.matrix_vector_multiply.restype = None

    lib.sgd_linear_fit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32,
    ]
    lib.sgd_linear_fit.restype = ctypes.c_float

    lib.knn_classify.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.knn_classify.restype = None

    lib.kmeans_assign.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.kmeans_assign.restype = None

    lib.pca_transform.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.pca_transform.restype = None

    return lib


def load_mojo_lib():
    """Load the Mojo sklearn_ops module."""
    mojo_source = Path(BENCH_DIR) / "sklearn_ops.mojo"
    if not mojo_source.exists():
        print("  Mojo source not found, skipping Mojo benchmark.")
        return None
    mojo = MojoModule("sklearn_ops_mojo", mojo_source, Path(BENCH_DIR))
    try:
        _ = mojo.dot_product  # trigger build/load
        return mojo
    except Exception as e:
        print(f"  Mojo build/load failed: {e}")
        print("  Skipping Mojo benchmark.")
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
    mojo_lib = load_mojo_lib()

    results = []

    # ============================================================
    # 1. DOT PRODUCT
    # ============================================================
    N = 100_000
    a_np = np.random.randn(N).astype(np.float32)
    b_np = np.random.randn(N).astype(np.float32)
    a_ct = to_ctypes(a_np)
    b_ct = to_ctypes(b_np)

    t_py = bench(lambda: sum(float(a_np[i]) * float(b_np[i]) for i in range(N)))
    t_od = bench(lambda: odin_lib.dot_product(a_ct, b_ct, N))
    t_zg = bench(lambda: zig_lib.dot_product(a_ct, b_ct, N))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.dot_product(a_np, b_np, N))
    else:
        t_mo = None
    t_sk = bench(lambda: np.dot(a_np, b_np))
    results.append(("dot_product(100K)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # 2. EUCLIDEAN DISTANCE
    # ============================================================
    t_py = bench(lambda: sum((float(a_np[i]) - float(b_np[i])) ** 2 for i in range(N)) ** 0.5)
    t_od = bench(lambda: odin_lib.euclidean_distance(a_ct, b_ct, N))
    t_zg = bench(lambda: zig_lib.euclidean_distance(a_ct, b_ct, N))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.euclidean_distance(a_np, b_np, N))
    else:
        t_mo = None
    t_sk = bench(lambda: float(np.sqrt(np.sum((a_np - b_np) ** 2))))
    results.append(("euclidean_distance(100K)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # 3. MATRIX-VECTOR MULTIPLY
    # ============================================================
    NROWS, NCOLS = 1000, 100
    X_np = np.random.randn(NROWS, NCOLS).astype(np.float32).flatten()
    w_np = np.random.randn(NCOLS).astype(np.float32)
    res_np = np.zeros(NROWS, dtype=np.float32)
    X_ct = to_ctypes(X_np)
    w_ct = to_ctypes(w_np)
    res_od_ct = (ctypes.c_float * NROWS)()
    res_zg_ct = (ctypes.c_float * NROWS)()
    res_mo = np.zeros(NROWS, dtype=np.float32)

    def py_matvec():
        for i in range(NROWS):
            s = 0.0
            for j in range(NCOLS):
                s += float(X_np[i * NCOLS + j]) * float(w_np[j])
            res_np[i] = s

    t_py = bench(py_matvec, n_runs=3)
    t_od = bench(lambda: odin_lib.matrix_vector_multiply(X_ct, w_ct, res_od_ct, NROWS, NCOLS))
    t_zg = bench(lambda: zig_lib.matrix_vector_multiply(X_ct, w_ct, res_zg_ct, NROWS, NCOLS))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.matrix_vector_multiply(X_np, w_np, res_mo, NROWS, NCOLS))
    else:
        t_mo = None
    t_sk = bench(lambda: np.dot(X_np.reshape(NROWS, NCOLS), w_np))
    results.append(("matrix_vector_multiply(1Kx100)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # 4. SGD LINEAR REGRESSION FIT
    # ============================================================
    NSAMP, NFEAT = 1000, 10
    X_sgd = np.random.randn(NSAMP, NFEAT).astype(np.float32).flatten()
    y_sgd = np.random.randn(NSAMP).astype(np.float32)
    w_sgd_od = to_ctypes(np.zeros(NFEAT, dtype=np.float32))
    w_sgd_zg = to_ctypes(np.zeros(NFEAT, dtype=np.float32))
    w_sgd_mo = np.zeros(NFEAT, dtype=np.float32)
    X_sgd_ct = to_ctypes(X_sgd)
    y_sgd_ct = to_ctypes(y_sgd)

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
    t_od = bench(lambda: odin_lib.sgd_linear_fit(X_sgd_ct, y_sgd_ct, w_sgd_od, NSAMP, NFEAT, 0.01, 100))
    t_zg = bench(lambda: zig_lib.sgd_linear_fit(X_sgd_ct, y_sgd_ct, w_sgd_zg, NSAMP, NFEAT, 0.01, 100))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.sgd_linear_fit(X_sgd, y_sgd, w_sgd_mo, NSAMP, NFEAT, 0.01, 100))
    else:
        t_mo = None
    from sklearn.linear_model import LinearRegression as SkLR
    t_sk = bench(lambda: SkLR().fit(X_sgd.reshape(NSAMP, NFEAT), y_sgd), n_runs=3)
    results.append(("sgd_linear_fit(1Kx10, 100iter)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # 5. KNN CLASSIFY
    # ============================================================
    NTR, NTE, NF = 500, 100, 10
    Xtr = np.random.randn(NTR, NF).astype(np.float32).flatten()
    ytr = np.random.randint(0, 2, NTR).astype(np.float32)
    Xte = np.random.randn(NTE, NF).astype(np.float32).flatten()
    knn_res_ct = (ctypes.c_float * NTE)()
    knn_res_zg = (ctypes.c_float * NTE)()
    knn_res_mo = np.zeros(NTE, dtype=np.float32)

    Xtr_ct = to_ctypes(Xtr)
    ytr_ct = to_ctypes(ytr)
    Xte_ct = to_ctypes(Xte)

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
            knn_res_ct[i] = best_l

    t_py = bench(py_knn, n_runs=3)
    t_od = bench(lambda: odin_lib.knn_classify(Xtr_ct, ytr_ct, Xte_ct, knn_res_ct, NTR, NTE, NF))
    t_zg = bench(lambda: zig_lib.knn_classify(Xtr_ct, ytr_ct, Xte_ct, knn_res_zg, NTR, NTE, NF))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.knn_classify(Xtr, ytr, Xte, knn_res_mo, NTR, NTE, NF))
    else:
        t_mo = None
    from sklearn.neighbors import KNeighborsClassifier as SkKNN
    t_sk = bench(lambda: SkKNN(n_neighbors=1).fit(Xtr.reshape(NTR, NF), ytr.astype(int)).predict(Xte.reshape(NTE, NF)))
    results.append(("knn_classify(500train,100test,10d)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # 6. K-MEANS ASSIGN
    # ============================================================
    NK, NF2, K = 1000, 10, 5
    Xkm = np.random.randn(NK, NF2).astype(np.float32).flatten()
    centers = np.random.randn(K, NF2).astype(np.float32).flatten()
    labels_ct = (ctypes.c_float * NK)()
    labels_zg = (ctypes.c_float * NK)()
    labels_mo = np.zeros(NK, dtype=np.float32)

    Xkm_ct = to_ctypes(Xkm)
    centers_ct = to_ctypes(centers)

    def py_kmeans_assign():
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
            labels_ct[i] = float(best_c)

    t_py = bench(py_kmeans_assign, n_runs=3)
    t_od = bench(lambda: odin_lib.kmeans_assign(Xkm_ct, centers_ct, labels_ct, NK, NF2, K))
    t_zg = bench(lambda: zig_lib.kmeans_assign(Xkm_ct, centers_ct, labels_zg, NK, NF2, K))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.kmeans_assign(Xkm, centers, labels_mo, NK, NF2, K))
    else:
        t_mo = None
    from sklearn.cluster import KMeans as SkKMeans
    t_sk = bench(lambda: SkKMeans(n_clusters=K, n_init=1, random_state=42).fit_predict(Xkm.reshape(NK, NF2)))
    results.append(("kmeans_assign(1Kx10, k=5)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # 7. PCA TRANSFORM
    # ============================================================
    NPC, NPF, NC = 1000, 50, 10
    Xpca = np.random.randn(NPC, NPF).astype(np.float32).flatten()
    comps = np.random.randn(NC, NPF).astype(np.float32).flatten()
    means = np.random.randn(NPF).astype(np.float32)
    pca_res_ct = (ctypes.c_float * (NPC * NC))()
    pca_res_zg = (ctypes.c_float * (NPC * NC))()
    pca_res_mo = np.zeros(NPC * NC, dtype=np.float32)

    Xpca_ct = to_ctypes(Xpca)
    comps_ct = to_ctypes(comps)
    means_ct = to_ctypes(means)

    def py_pca():
        for i in range(NPC):
            for c in range(NC):
                s = 0.0
                for j in range(NPF):
                    s += (float(Xpca[i * NPF + j]) - float(means[j])) * float(comps[c * NPF + j])
                pca_res_ct[i * NC + c] = s

    t_py = bench(py_pca, n_runs=3)
    t_od = bench(lambda: odin_lib.pca_transform(Xpca_ct, comps_ct, means_ct, pca_res_ct, NPC, NPF, NC))
    t_zg = bench(lambda: zig_lib.pca_transform(Xpca_ct, comps_ct, means_ct, pca_res_zg, NPC, NPF, NC))
    if mojo_lib:
        t_mo = bench(lambda: mojo_lib.pca_transform(Xpca, comps, means, pca_res_mo, NPC, NPF, NC))
    else:
        t_mo = None
    from sklearn.decomposition import PCA as SkPCA
    sk_pca = SkPCA(n_components=NC)
    sk_pca.fit(Xpca.reshape(NPC, NPF))
    t_sk = bench(lambda: sk_pca.transform(Xpca.reshape(NPC, NPF)))
    results.append(("pca_transform(1Kx50->10)", t_py * 1000, t_od * 1000, t_zg * 1000, t_mo, t_sk * 1000))

    # ============================================================
    # Print results
    # ============================================================
    print()
    print(f"{'Benchmark':<35} {'Python':>10} {'Odin':>10} {'Zig':>10} {'Mojo':>10} {'sklearn':>10} {'Mo/Py':>8} {'Zg/Py':>8} {'Od/Py':>8} {'sk/Mo':>8}")
    print("-" * 130)
    for name, tp, to, tz, tm, ts in results:
        mo_str = f"{tm:>9.2f}ms" if tm is not None else "       N/A"
        mo_py = f"{tp/tm:>7.1f}x" if tm and tm > 0 else "     N/A"
        sk_mo = f"{tz/ts:>7.1f}x" if ts and ts > 0 and tm is None else (f"{tm/ts:>7.1f}x" if tm and ts and ts > 0 else "     N/A")
        od_py = f"{tp/to:>7.1f}x" if to > 0 else "     N/A"
        zg_py = f"{tp/tz:>7.1f}x" if tz > 0 else "     N/A"
        print(f"{name:<35} {tp:>9.2f}ms {to:>9.2f}ms {tz:>9.2f}ms {mo_str} {ts:>9.2f}ms {mo_py:>8} {zg_py:>8} {od_py:>8} {sk_mo:>8}")

    print()
    py_total = sum(r[1] for r in results)
    od_total = sum(r[2] for r in results)
    zg_total = sum(r[3] for r in results)
    mojo_total = sum(r[4] for r in results if r[4] is not None)
    sk_total = sum(r[5] for r in results)
    mojo_count = sum(1 for r in results if r[4] is not None)

    print(f"{'TOTAL':<35} {py_total:>9.2f}ms {od_total:>9.2f}ms {zg_total:>9.2f}ms {mojo_total:>9.2f}ms {sk_total:>9.2f}ms")
    if mojo_total > 0:
        print(f"{'TOTAL (Mojo only)':<35} {'':>10} {'':>10} {'':>10} {py_total/mojo_total:>7.1f}x {'':>10}")
    print()
    print(f"Odin vs Python speedup: {py_total/od_total:.1f}x")
    print(f"Zig vs Python speedup: {py_total/zg_total:.1f}x")
    if mojo_total > 0:
        print(f"Mojo vs Python speedup: {py_total/mojo_total:.1f}x")
    print(f"sklearn vs Zig speedup: {zg_total/sk_total:.1f}x")
    print(f"sklearn vs Python speedup: {py_total/sk_total:.1f}x")


if __name__ == "__main__":
    main()
