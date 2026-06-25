import ast
from pathlib import Path

from nidhogg.transpiler.parser import parse_file, parse_source, get_top_level_functions, get_top_level_classes, get_imports


def test_parse_source():
    tree = parse_source("def foo(): pass")
    assert isinstance(tree, ast.Module)


def test_parse_file(tmp_path):
    f = tmp_path / "test.py"
    f.write_text("def bar(): pass")
    tree = parse_file(f)
    assert isinstance(tree, ast.Module)


def test_get_top_level_functions():
    tree = parse_source("def a(): pass\ndef b(): pass")
    funcs = get_top_level_functions(tree)
    assert len(funcs) == 2
    assert funcs[0].name == "a"
    assert funcs[1].name == "b"


def test_get_top_level_classes():
    tree = parse_source("class Foo:\n    pass\nclass Bar:\n    pass")
    classes = get_top_level_classes(tree)
    assert len(classes) == 2


def test_get_imports():
    tree = parse_source("import os\nfrom sys import path")
    imports = get_imports(tree)
    assert len(imports) == 2
