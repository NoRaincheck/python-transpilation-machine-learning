import ast

from nidhogg.transpiler.codegen import OdinCodegen


def transpile(source: str) -> str:
    tree = ast.parse(source)
    codegen = OdinCodegen(source_file="test.py")
    return codegen.generate(tree)


def test_simple_function():
    source = """
def add(a: int, b: int) -> int:
    return a + b
"""
    result = transpile(source)
    assert "add :: proc(a: i32, b: i32) -> i32" in result
    assert "return (a + b)" in result


def test_float_function():
    source = """
def multiply(x: float, y: float) -> float:
    return x * y
"""
    result = transpile(source)
    assert "multiply :: proc(x: f32, y: f32) -> f32" in result
    assert "return (x * y)" in result


def test_if_else():
    source = """
def check(x: int) -> int:
    if x > 0:
        return 1
    else:
        return -1
"""
    result = transpile(source)
    assert "if (x > 0)" in result
    assert "return 1" in result
    assert "} else {" in result


def test_if_elif_else():
    source = """
def classify(x: int) -> int:
    if x > 0:
        return 1
    elif x < 0:
        return -1
    else:
        return 0
"""
    result = transpile(source)
    assert "} else " in result


def test_while_loop():
    source = """
def countdown(n: int) -> int:
    while n > 0:
        n -= 1
    return n
"""
    result = transpile(source)
    assert "while (n > 0)" in result


def test_for_range():
    source = """
def sum_range(n: int) -> int:
    total: int = 0
    for i in range(n):
        total += i
    return total
"""
    result = transpile(source)
    assert "for i in 0..<n" in result


def test_for_range_two_args():
    source = """
def sum_range(start: int, end: int) -> int:
    total: int = 0
    for i in range(start, end):
        total += i
    return total
"""
    result = transpile(source)
    assert "for i in start..<end" in result


def test_class_basic():
    source = """
class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
"""
    result = transpile(source)
    assert "Point :: struct" in result
    assert "x: f32" in result
    assert "y: f32" in result
    assert "Point_init :: proc" in result


def test_class_with_method():
    source = """
class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance(self) -> float:
        return (self.x * self.x + self.y * self.y)
"""
    result = transpile(source)
    assert "Point :: struct" in result
    assert "Point_distance :: proc" in result


def test_boolean_ops():
    source = """
def check(a: bool, b: bool) -> bool:
    return a and b
"""
    result = transpile(source)
    assert "&&" in result


def test_comparison():
    source = """
def eq(a: int, b: int) -> bool:
    return a == b
"""
    result = transpile(source)
    assert "==" in result


def test_augmented_assignment():
    source = """
def inc(x: int) -> int:
    x += 1
    return x
"""
    result = transpile(source)
    assert "x += 1" in result


def test_string_literal():
    source = """
def greet() -> str:
    return "hello"
"""
    result = transpile(source)
    assert '"hello"' in result


def test_bool_literal():
    source = """
def flag() -> bool:
    return True
"""
    result = transpile(source)
    assert "true" in result


def test_import_ndlib():
    source = """
import ndlib

def main() -> None:
    pass
"""
    result = transpile(source)
    assert 'import "nidhogg_runtime"' in result
    assert 'import "nidhogg_runtime:tensor"' in result


def test_import_numpy_as_np():
    source = """
import numpy as np

def main() -> None:
    pass
"""
    result = transpile(source)
    assert 'import "nidhogg_runtime"' in result
    assert 'import "nidhogg_runtime:tensor"' in result


def test_import_numpy_bare():
    source = """
import numpy

def main() -> None:
    pass
"""
    result = transpile(source)
    assert 'import "nidhogg_runtime"' in result
    assert 'import "nidhogg_runtime:tensor"' in result


def test_numpy_array_call():
    source = """
import numpy as np

def main() -> None:
    x = np.array([1, 2, 3])
"""
    result = transpile(source)
    assert "tensor.array_f32" in result


def test_numpy_zeros_call():
    source = """
import numpy as np

def main() -> None:
    x = np.zeros(5)
"""
    result = transpile(source)
    assert "tensor.zeros_f32" in result


def test_numpy_ones_call():
    source = """
import numpy as np

def main() -> None:
    x = np.ones(5)
"""
    result = transpile(source)
    assert "tensor.ones_f32" in result


def test_numpy_matmul_call():
    source = """
import numpy as np

def main() -> None:
    x = np.matmul(a, b)
"""
    result = transpile(source)
    assert "tensor.matmul_f32" in result


def test_numpy_dot_call():
    source = """
import numpy as np

def main() -> None:
    x = np.dot(a, b)
"""
    result = transpile(source)
    assert "tensor.dot_f32" in result


def test_numpy_maximum_call():
    source = """
import numpy as np

def main() -> None:
    x = np.maximum(a, b)
"""
    result = transpile(source)
    assert "tensor.maximum_f32" in result


def test_numpy_NdArray_type_annotation():
    source = """
import numpy as np

def process(x: np.NdArray) -> np.NdArray:
    return x
"""
    result = transpile(source)
    assert "NdArray" in result


def test_ndlib_equivalent_to_numpy():
    ndlib_source = """
import ndlib

def main() -> None:
    x = ndlib.array([1, 2, 3])
"""
    numpy_source = """
import numpy as np

def main() -> None:
    x = np.array([1, 2, 3])
"""
    assert transpile(ndlib_source) == transpile(numpy_source)
