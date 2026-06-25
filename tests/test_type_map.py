import ast

from nidhogg.transpiler.type_map import (
    DEFAULT_FLOAT_TYPE,
    DEFAULT_INT_TYPE,
    python_type_annotation_to_odin,
    odin_type_for_value,
)


def test_basic_types():
    assert python_type_annotation_to_odin(ast.Name(id="int")) == "i32"
    assert python_type_annotation_to_odin(ast.Name(id="float")) == "f32"
    assert python_type_annotation_to_odin(ast.Name(id="bool")) == "b8"
    assert python_type_annotation_to_odin(ast.Name(id="str")) == "cstring"


def test_custom_type():
    assert python_type_annotation_to_odin(ast.Name(id="NdArray")) == "nidhogg_runtime.NdArray(f32)"


def test_numpy_NdArray_attribute():
    node = ast.Attribute(value=ast.Name(id="np"), attr="NdArray")
    assert python_type_annotation_to_odin(node) == "nidhogg_runtime.NdArray(f32)"


def test_numpy_NdArray_subscript():
    node = ast.Subscript(
        value=ast.Attribute(value=ast.Name(id="np"), attr="NdArray"),
        slice=ast.Name(id="float"),
    )
    assert python_type_annotation_to_odin(node) == "nidhogg_runtime.NdArray(f32)(f32)"


def test_list_subscript():
    node = ast.Subscript(
        value=ast.Name(id="list"),
        slice=ast.Name(id="float"),
    )
    assert python_type_annotation_to_odin(node) == "[dynamic]f32"


def test_dict_subscript():
    node = ast.Subscript(
        value=ast.Name(id="dict"),
        slice=ast.Tuple(elts=[ast.Name(id="str"), ast.Name(id="int")]),
    )
    result = python_type_annotation_to_odin(node)
    assert "map" in result


def test_tuple():
    node = ast.Tuple(elts=[ast.Name(id="float"), ast.Name(id="int")])
    result = python_type_annotation_to_odin(node)
    assert "_0: f32" in result
    assert "_1: i32" in result


def test_odin_type_for_value():
    assert odin_type_for_value(42) == DEFAULT_INT_TYPE
    assert odin_type_for_value(3.14) == DEFAULT_FLOAT_TYPE
    assert odin_type_for_value(True) == "b8"
    assert odin_type_for_value("hello") == "cstring"
    assert odin_type_for_value(None) == "nil"
