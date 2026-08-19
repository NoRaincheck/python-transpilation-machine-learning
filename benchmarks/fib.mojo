# fib.mojo - Simple benchmark functions exposed via Python bindings

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

# ─── fib ───
def fib(py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    if n <= 1:
        return PythonObject(n)
    var a: Int = 0
    var b: Int = 1
    for _i in range(2, n + 1):
        var temp: Int = a + b
        a = b
        b = temp
    return PythonObject(b)


# ─── sum_squares ───
def sum_squares(py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var total: Int = 0
    for i in range(n):
        total += i * i
    return PythonObject(total)


# ─── dot_product ───
def dot_product(py_n: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var s: Float64 = 0.0
    for i in range(n):
        var x: Float64 = 0.001 * Float64(i)
        var y: Float64 = 0.002 * Float64(i)
        s += x * y
    return PythonObject(s)


# ─── Python module entry point ───
@export
def PyInit_fib() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("fib")
        m.def_function[fib]("fib")
        m.def_function[sum_squares]("sum_squares")
        m.def_function[dot_product]("dot_product")
        return m.finalize()
    except e:
        abort(String("error creating Python Mojo module: ", e))
