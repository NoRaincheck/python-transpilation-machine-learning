from pathlib import Path

from nidhogg.transpiler.parser import parse_file
from nidhogg.transpiler.codegen import OdinCodegen

FIXTURES = Path(__file__).parent / "fixtures"


def transpile_fixture(name: str) -> str:
    py_file = FIXTURES / f"{name}.py"
    tree = parse_file(py_file)
    codegen = OdinCodegen(source_file=py_file.name)
    return codegen.generate(tree)


def test_simple_add():
    result = transpile_fixture("simple_add")
    assert "add :: proc(a: i32, b: i32) -> i32" in result
    assert "main :: proc()" in result


def test_class_point():
    result = transpile_fixture("class_point")
    assert "Point :: struct" in result
    assert "x: f32" in result
    assert "y: f32" in result
    assert "Point_init :: proc" in result
    assert "Point_distance :: proc" in result


def test_array_ops():
    result = transpile_fixture("array_ops")
    assert 'import "nidhogg_runtime"' in result
    assert 'import "nidhogg_runtime:tensor"' in result
    assert "main :: proc()" in result
