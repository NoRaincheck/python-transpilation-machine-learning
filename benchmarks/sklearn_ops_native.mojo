# sklearn_ops_native.mojo - Machine learning ops exposed via Python bindings
# Alternative integration style: numpy arrays are accessed through their raw
# f32 data pointers (via __array_interface__), so the hot loops run on native
# Float32 loads/stores with zero per-element PythonObject boxing.
# Requires C-contiguous float32 numpy arrays as inputs.
# Arithmetic matches the transpiled Odin/Zig kernels (same f32 accumulators).

from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

# ─── helpers ───

def _ptr_of(py_arr: PythonObject) raises -> Pointer[mut=True, Float32, MutAnyOrigin]:
    var addr = Int(py=py_arr.__array_interface__["data"][0])
    return Pointer[mut=True, Float32, MutAnyOrigin](unsafe_from_address=addr)


def _from_f32(v: Float32) raises -> PythonObject:
    return Python.float(v)


# ─── dot_product ───
def dot_product(py_a: PythonObject, py_b: PythonObject, py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var pa = _ptr_of(py_a)
    var pb = _ptr_of(py_b)
    var s: Float32 = 0.0
    for i in range(n):
        s += pa.unsafe_load(i) * pb.unsafe_load(i)
    return _from_f32(s)


# ─── euclidean_distance ───
# Matches the transpiled Odin/Zig kernels (and the Python source): returns the
# sum of squared differences, NOT the square root.
def euclidean_distance(py_a: PythonObject, py_b: PythonObject, py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var pa = _ptr_of(py_a)
    var pb = _ptr_of(py_b)
    var sum_sq: Float32 = 0.0
    for i in range(n):
        var diff = pa.unsafe_load(i) - pb.unsafe_load(i)
        sum_sq += diff * diff
    return _from_f32(sum_sq)


# ─── matrix_vector_multiply ───
def matrix_vector_multiply(py_X: PythonObject, py_w: PythonObject, py_result: PythonObject, py_nrows: PythonObject, py_ncols: PythonObject) raises -> PythonObject:
    var nrows = Int(py=py_nrows)
    var ncols = Int(py=py_ncols)
    var X = _ptr_of(py_X)
    var w = _ptr_of(py_w)
    var result = _ptr_of(py_result)
    for i in range(nrows):
        var s: Float32 = 0.0
        for j in range(ncols):
            s += X.unsafe_load(i * ncols + j) * w.unsafe_load(j)
        result.unsafe_store(i, s)
    return Python.none()


# ─── sgd_linear_fit (7 args → uses def_py_function with args tuple) ───
# Matches the Python source: bias term b is updated each step and returned.
def _sgd_linear_fit_impl(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var X = _ptr_of(args[0])
    var y = _ptr_of(args[1])
    var w = _ptr_of(args[2])
    var nsamp = Int(py=args[3])
    var nfeat = Int(py=args[4])
    var lr = Float32(py=args[5])
    var iters = Int(py=args[6])

    var b: Float32 = 0.0
    for _iter in range(iters):
        for i in range(nsamp):
            var z: Float32 = b
            for j in range(nfeat):
                z += w.unsafe_load(j) * X.unsafe_load(i * nfeat + j)
            var err: Float32 = z - y.unsafe_load(i)
            for j in range(nfeat):
                var wj = w.unsafe_load(j) - lr * err * X.unsafe_load(i * nfeat + j)
                w.unsafe_store(j, wj)
            b = b - lr * err
    return _from_f32(b)


# ─── knn_classify (7 args → uses def_py_function with args tuple) ───
def _knn_classify_impl(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var Xtr = _ptr_of(args[0])
    var ytr = _ptr_of(args[1])
    var Xte = _ptr_of(args[2])
    var result = _ptr_of(args[3])
    var ntr = Int(py=args[4])
    var nte = Int(py=args[5])
    var nf = Int(py=args[6])

    for i in range(nte):
        var best_d: Float32 = 1e6
        var best_l: Float32 = 0.0
        for t in range(ntr):
            var d: Float32 = 0.0
            for j in range(nf):
                var diff = Xte.unsafe_load(i * nf + j) - Xtr.unsafe_load(t * nf + j)
                d += diff * diff
            if d < best_d:
                best_d = d
                best_l = ytr.unsafe_load(t)
        result.unsafe_store(i, best_l)
    return Python.none()


# ─── kmeans_assign (6 args — OK for def_function) ───
def kmeans_assign(py_X: PythonObject, py_centers: PythonObject, py_labels: PythonObject, py_nk: PythonObject, py_nf: PythonObject, py_k: PythonObject) raises -> PythonObject:
    var nk = Int(py=py_nk)
    var nf = Int(py=py_nf)
    var k = Int(py=py_k)
    var X = _ptr_of(py_X)
    var centers = _ptr_of(py_centers)
    var labels = _ptr_of(py_labels)

    for i in range(nk):
        var best_c: Int = 0
        var best_d: Float32 = 1e6
        for c in range(k):
            var d: Float32 = 0.0
            for j in range(nf):
                var diff = X.unsafe_load(i * nf + j) - centers.unsafe_load(c * nf + j)
                d += diff * diff
            if d < best_d:
                best_d = d
                best_c = c
        labels.unsafe_store(i, Float32(best_c))
    return Python.none()


# ─── pca_transform (7 args → uses def_py_function with args tuple) ───
def _pca_transform_impl(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var X = _ptr_of(args[0])
    var comps = _ptr_of(args[1])
    var means = _ptr_of(args[2])
    var result = _ptr_of(args[3])
    var npc = Int(py=args[4])
    var npf = Int(py=args[5])
    var nc = Int(py=args[6])

    for i in range(npc):
        for c in range(nc):
            var s: Float32 = 0.0
            for j in range(npf):
                s += (X.unsafe_load(i * npf + j) - means.unsafe_load(j)) * comps.unsafe_load(c * npf + j)
            result.unsafe_store(i * nc + c, s)
    return Python.none()


# ─── Python module entry point ───
@export
def PyInit_sklearn_ops_native() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("sklearn_ops_native")
        m.def_function[dot_product]("dot_product")
        m.def_function[euclidean_distance]("euclidean_distance")
        m.def_function[matrix_vector_multiply]("matrix_vector_multiply")
        m.def_py_function[_sgd_linear_fit_impl]("sgd_linear_fit")
        m.def_py_function[_knn_classify_impl]("knn_classify")
        m.def_function[kmeans_assign]("kmeans_assign")
        m.def_py_function[_pca_transform_impl]("pca_transform")
        return m.finalize()
    except e:
        abort(String("error creating Python Mojo module: ", e))