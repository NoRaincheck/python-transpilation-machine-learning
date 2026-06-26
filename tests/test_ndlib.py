import ast

import numpy as np
import pytest

from nidhogg.transpiler.codegen import OdinCodegen


def transpile(source: str) -> str:
    tree = ast.parse(source)
    codegen = OdinCodegen(source_file="test.py")
    return codegen.generate(tree)


def test_ndlib_transpose_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.transpose(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.transpose_f32" in result


def test_ndlib_sum_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.sum(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.sum_f32" in result


def test_ndlib_mean_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.mean(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.mean_f32" in result


def test_ndlib_var_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.var(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.var_f32" in result


def test_ndlib_std_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.std(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.std_f32" in result


def test_ndlib_argmax_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.argmax(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.argmax_f32" in result


def test_ndlib_argmin_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.argmin(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.argmin_f32" in result


def test_ndlib_abs_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.abs(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.abs_f32" in result


def test_ndlib_sqrt_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.sqrt(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.sqrt_f32" in result


def test_ndlib_exp_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.exp(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.exp_f32" in result


def test_ndlib_log_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.log(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.log_f32" in result


def test_ndlib_clip_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.clip(a, 0.0, 1.0)
"""
    result = transpile(source)
    assert "nidhogg_runtime.clip_f32" in result


def test_ndlib_where_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.where(cond, a, b)
"""
    result = transpile(source)
    assert "nidhogg_runtime.where_f32" in result


def test_ndlib_sort_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.sort(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.sort_f32" in result


def test_ndlib_argsort_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.argsort(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.argsort_f32" in result


def test_ndlib_linspace_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.linspace(0.0, 1.0, 10)
"""
    result = transpile(source)
    assert "nidhogg_runtime.linspace_f32" in result


def test_ndlib_arange_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.arange(0.0, 10.0, 1.0)
"""
    result = transpile(source)
    assert "nidhogg_runtime.arange_f32" in result


def test_ndlib_random_uniform_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.random_uniform(100)
"""
    result = transpile(source)
    assert "nidhogg_runtime.random_uniform_f32" in result


def test_ndlib_random_normal_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.random_normal(100)
"""
    result = transpile(source)
    assert "nidhogg_runtime.random_normal_f32" in result


def test_ndlib_minimum_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.minimum(a, b)
"""
    result = transpile(source)
    assert "nidhogg_runtime.minimum_f32" in result


def test_ndlib_add_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.add(a, b)
"""
    result = transpile(source)
    assert "nidhogg_runtime.add_f32" in result


def test_ndlib_subtract_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.subtract(a, b)
"""
    result = transpile(source)
    assert "nidhogg_runtime.sub_f32" in result


def test_ndlib_multiply_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.multiply(a, b)
"""
    result = transpile(source)
    assert "nidhogg_runtime.mul_f32" in result


def test_ndlib_divide_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.divide(a, b)
"""
    result = transpile(source)
    assert "nidhogg_runtime.div_f32" in result


def test_ndlib_flatten_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.flatten(a)
"""
    result = transpile(source)
    assert "nidhogg_runtime.flatten_f32" in result


def test_ndlib_reshape_codegen():
    source = """
import ndlib

def main() -> None:
    x = ndlib.reshape(a, {3, 4})
"""
    result = transpile(source)
    assert "nidhogg_runtime.reshape_f32" in result


def test_matmul_operator_codegen():
    source = """
import ndlib

def main() -> None:
    x = a @ b
"""
    result = transpile(source)
    assert "nidhogg_runtime.matmul_f32(a, b)" in result


class TestNdlibPython:
    def test_transpose_1d(self):
        from nidhogg.ndlib import array, transpose

        a = array([1.0, 2.0, 3.0])
        result = transpose(a)
        np.testing.assert_array_almost_equal(result.data, [1.0, 2.0, 3.0])

    def test_transpose_2d(self):
        from nidhogg.ndlib import array, transpose

        a = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        result = transpose(a)
        expected = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype=np.float32)
        np.testing.assert_array_almost_equal(result.data, expected)

    def test_sum(self):
        from nidhogg.ndlib import array, sum

        a = array([1.0, 2.0, 3.0, 4.0])
        assert sum(a) == pytest.approx(10.0)

    def test_mean(self):
        from nidhogg.ndlib import array, mean

        a = array([1.0, 2.0, 3.0, 4.0])
        assert mean(a) == pytest.approx(2.5)

    def test_var(self):
        from nidhogg.ndlib import array, var

        a = array([1.0, 2.0, 3.0, 4.0])
        assert var(a) == pytest.approx(1.25)

    def test_std(self):
        from nidhogg.ndlib import array, std

        a = array([1.0, 2.0, 3.0, 4.0])
        assert std(a) == pytest.approx(np.sqrt(1.25))

    def test_argmax(self):
        from nidhogg.ndlib import argmax, array

        a = array([1.0, 5.0, 3.0, 2.0])
        assert argmax(a) == 1

    def test_argmin(self):
        from nidhogg.ndlib import argmin, array

        a = array([1.0, 5.0, 3.0, 2.0])
        assert argmin(a) == 0

    def test_abs_positive(self):
        from nidhogg.ndlib import abs, array

        a = array([1.0, 2.0, 3.0])
        result = abs(a)
        np.testing.assert_array_almost_equal(result.data, [1.0, 2.0, 3.0])

    def test_abs_negative(self):
        from nidhogg.ndlib import abs, array

        a = array([-1.0, -2.0, 3.0])
        result = abs(a)
        np.testing.assert_array_almost_equal(result.data, [1.0, 2.0, 3.0])

    def test_sqrt(self):
        from nidhogg.ndlib import array, sqrt

        a = array([4.0, 9.0, 16.0])
        result = sqrt(a)
        np.testing.assert_array_almost_equal(result.data, [2.0, 3.0, 4.0])

    def test_exp(self):
        from nidhogg.ndlib import array, exp

        a = array([0.0, 1.0, 2.0])
        result = exp(a)
        np.testing.assert_array_almost_equal(result.data, np.exp([0.0, 1.0, 2.0]))

    def test_log(self):
        from nidhogg.ndlib import array, log

        a = array([1.0, np.e, np.e**2])
        result = log(a)
        np.testing.assert_array_almost_equal(result.data, [0.0, 1.0, 2.0])

    def test_clip(self):
        from nidhogg.ndlib import array, clip

        a = array([-1.0, 0.5, 2.0])
        result = clip(a, 0.0, 1.0)
        np.testing.assert_array_almost_equal(result.data, [0.0, 0.5, 1.0])

    def test_where(self):
        from nidhogg.ndlib import array, where

        cond = array([1.0, 0.0, 1.0])
        x = array([10.0, 20.0, 30.0])
        y = array([1.0, 2.0, 3.0])
        result = where(cond, x, y)
        np.testing.assert_array_almost_equal(result.data, [10.0, 2.0, 30.0])

    def test_sort(self):
        from nidhogg.ndlib import array, sort

        a = array([3.0, 1.0, 4.0, 1.0, 5.0])
        result = sort(a)
        np.testing.assert_array_almost_equal(result.data, [1.0, 1.0, 3.0, 4.0, 5.0])

    def test_argsort(self):
        from nidhogg.ndlib import argsort, array

        a = array([3.0, 1.0, 4.0])
        result = argsort(a)
        np.testing.assert_array_almost_equal(result.data, [1.0, 0.0, 2.0])

    def test_linspace(self):
        from nidhogg.ndlib import linspace

        result = linspace(0.0, 1.0, 5)
        np.testing.assert_array_almost_equal(result.data, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_arange(self):
        from nidhogg.ndlib import arange

        result = arange(0.0, 5.0, 1.0)
        np.testing.assert_array_almost_equal(result.data, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_minimum(self):
        from nidhogg.ndlib import array, minimum

        a = array([1.0, 5.0, 3.0])
        b = array([4.0, 2.0, 6.0])
        result = minimum(a, b)
        np.testing.assert_array_almost_equal(result.data, [1.0, 2.0, 3.0])

    def test_add(self):
        from nidhogg.ndlib import add, array

        a = array([1.0, 2.0, 3.0])
        b = array([4.0, 5.0, 6.0])
        result = add(a, b)
        np.testing.assert_array_almost_equal(result.data, [5.0, 7.0, 9.0])

    def test_subtract(self):
        from nidhogg.ndlib import array, subtract

        a = array([4.0, 5.0, 6.0])
        b = array([1.0, 2.0, 3.0])
        result = subtract(a, b)
        np.testing.assert_array_almost_equal(result.data, [3.0, 3.0, 3.0])

    def test_multiply(self):
        from nidhogg.ndlib import array, multiply

        a = array([1.0, 2.0, 3.0])
        b = array([4.0, 5.0, 6.0])
        result = multiply(a, b)
        np.testing.assert_array_almost_equal(result.data, [4.0, 10.0, 18.0])

    def test_divide(self):
        from nidhogg.ndlib import array, divide

        a = array([4.0, 10.0, 18.0])
        b = array([2.0, 5.0, 6.0])
        result = divide(a, b)
        np.testing.assert_array_almost_equal(result.data, [2.0, 2.0, 3.0])

    def test_flatten(self):
        from nidhogg.ndlib import array, flatten

        a = array([[1.0, 2.0], [3.0, 4.0]])
        result = flatten(a)
        np.testing.assert_array_almost_equal(result.data, [1.0, 2.0, 3.0, 4.0])

    def test_matmul(self):
        from nidhogg.ndlib import array, matmul

        a = array([[1.0, 2.0], [3.0, 4.0]])
        b = array([[5.0, 6.0], [7.0, 8.0]])
        result = matmul(a, b)
        expected = np.array([[19.0, 22.0], [43.0, 50.0]], dtype=np.float32)
        np.testing.assert_array_almost_equal(result.data, expected)

    def test_dot(self):
        from nidhogg.ndlib import array, dot

        a = array([1.0, 2.0, 3.0])
        b = array([4.0, 5.0, 6.0])
        result = dot(a, b)
        assert float(result.data) == pytest.approx(32.0)
