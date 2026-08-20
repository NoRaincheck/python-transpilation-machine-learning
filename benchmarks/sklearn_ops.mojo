# sklearn_ops.mojo - Machine learning ops exposed via Python bindings
# Uses PythonObject indexing for numpy array I/O, Mojo for control flow.
# Arithmetic matches the Odin/Zig kernels: all accumulators are Float32 (f32).

from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

# ─── helpers ───

def _to_f32(py_obj: PythonObject) raises -> Float32:
    return Float32(py=py_obj)


def _from_f32(v: Float32) raises -> PythonObject:
    return Python.float(v)


# ─── dot_product ───
def dot_product(py_a: PythonObject, py_b: PythonObject, py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var s: Float32 = 0.0
    for i in range(n):
        s += _to_f32(py_a[i]) * _to_f32(py_b[i])
    return _from_f32(s)


# ─── euclidean_distance ───
# Matches the transpiled Odin/Zig kernels (and the Python source): returns the
# sum of squared differences, NOT the square root.
def euclidean_distance(py_a: PythonObject, py_b: PythonObject, py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var sum_sq: Float32 = 0.0
    for i in range(n):
        var diff = _to_f32(py_a[i]) - _to_f32(py_b[i])
        sum_sq += diff * diff
    return _from_f32(sum_sq)


# ─── matrix_vector_multiply ───
def matrix_vector_multiply(py_X: PythonObject, py_w: PythonObject, py_result: PythonObject, py_nrows: PythonObject, py_ncols: PythonObject) raises -> PythonObject:
    var nrows = Int(py=py_nrows)
    var ncols = Int(py=py_ncols)
    for i in range(nrows):
        var s: Float32 = 0.0
        for j in range(ncols):
            s += _to_f32(py_X[i * ncols + j]) * _to_f32(py_w[j])
        py_result[i] = _from_f32(s)
    return Python.none()


# ─── sgd_linear_fit (7 args → uses def_py_function with args tuple) ───
# Matches the Python source: bias term b is updated each step and returned.
def _sgd_linear_fit_impl(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var X = args[0]
    var y = args[1]
    var w = args[2]
    var nsamp = Int(py=args[3])
    var nfeat = Int(py=args[4])
    var lr = _to_f32(args[5])
    var iters = Int(py=args[6])

    var b: Float32 = 0.0
    for _iter in range(iters):
        for i in range(nsamp):
            var z: Float32 = b
            for j in range(nfeat):
                z += _to_f32(w[j]) * _to_f32(X[i * nfeat + j])
            var err: Float32 = z - _to_f32(y[i])
            for j in range(nfeat):
                w[j] = _from_f32(_to_f32(w[j]) - lr * err * _to_f32(X[i * nfeat + j]))
            b = b - lr * err
    return _from_f32(b)


# ─── knn_classify (7 args → uses def_py_function with args tuple) ───
def _knn_classify_impl(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var Xtr = args[0]
    var ytr = args[1]
    var Xte = args[2]
    var result = args[3]
    var ntr = Int(py=args[4])
    var nte = Int(py=args[5])
    var nf = Int(py=args[6])

    for i in range(nte):
        var best_d: Float32 = 1e6
        var best_l: Float32 = 0.0
        for t in range(ntr):
            var d: Float32 = 0.0
            for j in range(nf):
                var diff = _to_f32(Xte[i * nf + j]) - _to_f32(Xtr[t * nf + j])
                d += diff * diff
            if d < best_d:
                best_d = d
                best_l = _to_f32(ytr[t])
        result[i] = _from_f32(best_l)
    return Python.none()


# ─── kmeans_assign (6 args — OK for def_function) ───
def kmeans_assign(py_X: PythonObject, py_centers: PythonObject, py_labels: PythonObject, py_nk: PythonObject, py_nf: PythonObject, py_k: PythonObject) raises -> PythonObject:
    var nk = Int(py=py_nk)
    var nf = Int(py=py_nf)
    var k = Int(py=py_k)

    for i in range(nk):
        var best_c: Int = 0
        var best_d: Float32 = 1e6
        for c in range(k):
            var d: Float32 = 0.0
            for j in range(nf):
                var diff = _to_f32(py_X[i * nf + j]) - _to_f32(py_centers[c * nf + j])
                d += diff * diff
            if d < best_d:
                best_d = d
                best_c = c
        py_labels[i] = _from_f32(Float32(best_c))
    return Python.none()


# ─── pca_transform (7 args → uses def_py_function with args tuple) ───
def _pca_transform_impl(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var X = args[0]
    var comps = args[1]
    var means = args[2]
    var result = args[3]
    var npc = Int(py=args[4])
    var npf = Int(py=args[5])
    var nc = Int(py=args[6])

    for i in range(npc):
        for c in range(nc):
            var s: Float32 = 0.0
            for j in range(npf):
                s += (_to_f32(X[i * npf + j]) - _to_f32(means[j])) * _to_f32(comps[c * npf + j])
            result[i * nc + c] = _from_f32(s)
    return Python.none()


# ─── Python module entry point ───
@export
def PyInit_sklearn_ops_mojo() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("sklearn_ops_mojo")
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
