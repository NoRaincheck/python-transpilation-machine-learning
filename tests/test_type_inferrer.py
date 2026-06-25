import ast

from nidhogg.transpiler.type_inferrer import TypeInferrer


def infer_types(source: str) -> dict[int, str]:
    tree = ast.parse(source)
    inferrer = TypeInferrer()
    return inferrer.infer_module(tree)


def test_infer_int_constant():
    tree = ast.parse("x = 42")
    inferrer = TypeInferrer()
    inferrer.infer_module(tree)
    const_node = tree.body[0].value  # type: ignore
    assert inferrer.typed_nodes.get(id(const_node)) == "i32"


def test_infer_float_constant():
    tree = ast.parse("x = 3.14")
    inferrer = TypeInferrer()
    inferrer.infer_module(tree)
    const_node = tree.body[0].value  # type: ignore
    assert inferrer.typed_nodes.get(id(const_node)) == "f32"


def test_infer_bool_constant():
    tree = ast.parse("x = True")
    inferrer = TypeInferrer()
    inferrer.infer_module(tree)
    const_node = tree.body[0].value  # type: ignore
    assert inferrer.typed_nodes.get(id(const_node)) == "b8"


def test_infer_binop_int():
    tree = ast.parse("x = 1 + 2")
    inferrer = TypeInferrer()
    inferrer.infer_module(tree)
    binop = tree.body[0].value  # type: ignore
    assert inferrer.typed_nodes.get(id(binop)) == "i32"


def test_infer_binop_float_mixed():
    tree = ast.parse("x = 1 + 2.0")
    inferrer = TypeInferrer()
    inferrer.infer_module(tree)
    binop = tree.body[0].value  # type: ignore
    assert inferrer.typed_nodes.get(id(binop)) == "f32"


def test_scope_bind_and_resolve():
    from nidhogg.transpiler.type_inferrer import TypeScope

    scope = TypeScope()
    scope.bind("x", "i32")
    assert scope.resolve("x") == "i32"
    assert scope.resolve("y") is None


def test_scope_parent():
    from nidhogg.transpiler.type_inferrer import TypeScope

    parent = TypeScope()
    parent.bind("x", "i32")
    child = TypeScope(parent=parent)
    assert child.resolve("x") == "i32"
    child.bind("y", "f32")
    assert child.resolve("y") == "f32"
    assert parent.resolve("y") is None
