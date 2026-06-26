from __future__ import annotations

import ast
from enum import Enum, auto

DEFAULT_INT_TYPE = "i32"
DEFAULT_FLOAT_TYPE = "f32"
DEFAULT_BOOL_TYPE = "b8"

PYTHON_TO_ODIN = {
    "int": "i32",
    "float": "f32",
    "bool": "b8",
    "str": "cstring",
    "None": "nil",
}

ODIN_TO_CTYPE = {
    "i32": "c_int32",
    "f32": "c_float",
    "b8": "c_bool",
    "i64": "c_int64",
    "f64": "c_double",
    "cstring": "c_char_p",
}


class Dtype(Enum):
    INT = auto()
    FLOAT = auto()
    BOOL = auto()
    STRING = auto()
    NONE = auto()
    NDARRAY = auto()
    UNKNOWN = auto()


def python_type_annotation_to_odin(
    annotation: ast.expr, aliases: dict[str, str] | None = None
) -> str:
    if isinstance(annotation, ast.Name):
        name = annotation.id
        if aliases and name in aliases:
            return aliases[name]
        if name == "NdArray":
            return "nidhogg_runtime.NdArray(f32)"
        return PYTHON_TO_ODIN.get(name, name)

    if isinstance(annotation, ast.Attribute):
        if annotation.attr == "NdArray":
            return "nidhogg_runtime.NdArray(f32)"
        return f"{annotation.attr}"

    if isinstance(annotation, ast.Subscript):
        outer = python_type_annotation_to_odin(annotation.value, aliases)
        inner = python_type_annotation_to_odin(annotation.slice, aliases)
        if outer == "list":
            return f"[dynamic]{inner}"
        if outer == "dict":
            if isinstance(annotation.slice, ast.Tuple) and len(annotation.slice.elts) == 2:
                key_type = python_type_annotation_to_odin(annotation.slice.elts[0], aliases)
                val_type = python_type_annotation_to_odin(annotation.slice.elts[1], aliases)
                return f"map[{key_type}]{val_type}"
            return f"map[/* unknown key */]{inner}"
        if outer == "tuple":
            return inner
        return f"{outer}({inner})"

    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        left = python_type_annotation_to_odin(annotation.left, aliases)
        right = python_type_annotation_to_odin(annotation.right, aliases)
        if right == "nil" or left == "nil":
            non_nil = right if left == "nil" else left
            if non_nil.startswith("[dynamic]"):
                return non_nil
            return f"^{non_nil}"
        return f"union {{ {left}, {right} }}"

    if isinstance(annotation, ast.Tuple):
        elts = [python_type_annotation_to_odin(e, aliases) for e in annotation.elts]
        fields = ", ".join(f"_{i}: {t}" for i, t in enumerate(elts))
        return f"struct {{ {fields} }}"

    if isinstance(annotation, ast.Constant):
        if annotation.value is None:
            return "nil"
        if isinstance(annotation.value, bool):
            return "b8"
        return str(annotation.value)

    return "/* unknown type */"


def odin_type_for_value(value: object) -> str:
    if isinstance(value, bool):
        return "b8"
    if isinstance(value, int):
        return DEFAULT_INT_TYPE
    if isinstance(value, float):
        return DEFAULT_FLOAT_TYPE
    if isinstance(value, str):
        return "cstring"
    return "nil"
