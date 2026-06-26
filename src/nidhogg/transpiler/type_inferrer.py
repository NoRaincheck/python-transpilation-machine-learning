from __future__ import annotations

import ast

from .type_map import DEFAULT_FLOAT_TYPE, DEFAULT_INT_TYPE, python_type_annotation_to_odin


class TypeScope:
    def __init__(self, parent: TypeScope | None = None):
        self.parent = parent
        self.vars: dict[str, str] = {}

    def resolve(self, name: str) -> str | None:
        if name in self.vars:
            return self.vars[name]
        if self.parent:
            return self.parent.resolve(name)
        return None

    def bind(self, name: str, odin_type: str):
        self.vars[name] = odin_type


class TypeInferrer:
    def __init__(self):
        self.scope = TypeScope()
        self.typed_nodes: dict[int, str] = {}
        self.errors: list[str] = []
        self.func_return_types: dict[str, str] = {}

    def infer_module(self, tree: ast.Module) -> dict[int, str]:
        for node in ast.iter_child_nodes(tree):
            self._infer_node(node)
        return self.typed_nodes

    def _infer_node(self, node: ast.AST) -> str | None:
        handler = getattr(self, f"_infer_{type(node).__name__}", None)
        if handler:
            return handler(node)
        return None

    def _infer_Constant(self, node: ast.Constant) -> str:
        v = node.value
        if isinstance(v, bool):
            t = "b8"
        elif isinstance(v, int):
            t = DEFAULT_INT_TYPE
        elif isinstance(v, float):
            t = DEFAULT_FLOAT_TYPE
        elif isinstance(v, str):
            t = "cstring"
        else:
            t = "nil"
        self.typed_nodes[id(node)] = t
        return t

    def _infer_Name(self, node: ast.Name) -> str | None:
        return self.scope.resolve(node.id)

    def _infer_BinOp(self, node: ast.BinOp) -> str | None:
        left = self._infer_node(node.left)
        right = self._infer_node(node.right)
        if left and right:
            if left == right:
                self.typed_nodes[id(node)] = left
                return left
            if {left, right} <= {DEFAULT_INT_TYPE, DEFAULT_FLOAT_TYPE}:
                result = DEFAULT_FLOAT_TYPE if DEFAULT_FLOAT_TYPE in (left, right) else DEFAULT_INT_TYPE
                self.typed_nodes[id(node)] = result
                return result
        self.errors.append(f"Cannot infer type for binary op at line {getattr(node, 'lineno', '?')}")
        return None

    def _infer_UnaryOp(self, node: ast.UnaryOp) -> str | None:
        return self._infer_node(node.operand)

    def _infer_Compare(self, node: ast.Compare) -> str | None:
        self._infer_node(node.left)
        for comparator in node.comparators:
            self._infer_node(comparator)
        self.typed_nodes[id(node)] = "b8"
        return "b8"

    def _infer_BoolOp(self, node: ast.BoolOp) -> str | None:
        for v in node.values:
            self._infer_node(v)
        self.typed_nodes[id(node)] = "b8"
        return "b8"

    def _infer_If(self, node: ast.If) -> None:
        self._infer_node(node.test)
        for stmt in node.body:
            self._infer_node(stmt)
        for stmt in node.orelse:
            self._infer_node(stmt)

    def _infer_While(self, node: ast.While) -> None:
        self._infer_node(node.test)
        for stmt in node.body:
            self._infer_node(stmt)

    def _infer_For(self, node: ast.For) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            iter_type = self._infer_node(node.iter)
            if iter_type and iter_type.startswith("[dynamic]"):
                elem_type = iter_type.removeprefix("[dynamic]").strip("()")
                self.scope.bind(target.id, elem_type)
            elif iter_type == "range":
                self.scope.bind(target.id, DEFAULT_INT_TYPE)
        for stmt in node.body:
            self._infer_node(stmt)

    def _infer_Assign(self, node: ast.Assign) -> None:
        val_type = self._infer_node(node.value)
        if val_type:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.scope.bind(target.id, val_type)

    def _infer_AugAssign(self, node: ast.AugAssign) -> None:
        self._infer_node(node.value)

    def _infer_Return(self, node: ast.Return) -> None:
        if node.value:
            self._infer_node(node.value)

    def _infer_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.returns:
            self.func_return_types[node.name] = python_type_annotation_to_odin(node.returns)

        child_scope = TypeScope(parent=self.scope)
        old_scope = self.scope
        self.scope = child_scope

        for arg in node.args.args:
            if arg.annotation:
                odin_type = python_type_annotation_to_odin(arg.annotation)
                self.scope.bind(arg.arg, odin_type)

        for stmt in node.body:
            self._infer_node(stmt)

        self.scope = old_scope

    def _infer_ClassDef(self, node: ast.ClassDef) -> None:
        for item in node.body:
            self._infer_node(item)

    def _infer_Call(self, node: ast.Call) -> str | None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id == "range":
                return "range"
            if func.id == "len":
                return DEFAULT_INT_TYPE
            if func.id == "isinstance":
                return "b8"
            if func.id in self.func_return_types:
                return_type = self.func_return_types[func.id]
                self.typed_nodes[id(node)] = return_type
                return return_type
        if isinstance(func, ast.Attribute):
            if func.attr == "append":
                return "nil"
            if func.attr == "shape":
                self.typed_nodes[id(node)] = "[dynamic]i32"
                return "[dynamic]i32"
        for arg in node.args:
            self._infer_node(arg)
        return None

    def _infer_Subscript(self, node: ast.Subscript) -> str | None:
        val_type = self._infer_node(node.value)
        if val_type and val_type.startswith("[dynamic]"):
            return val_type.removeprefix("[dynamic]").strip("()")
        return val_type

    def _infer_Attribute(self, node: ast.Attribute) -> str | None:
        return self._infer_node(node.value)

    def _infer_List(self, node: ast.List) -> str | None:
        if node.elts:
            elem_type = self._infer_node(node.elts[0])
            if elem_type:
                return f"[dynamic]{elem_type}"
        return "[dynamic]/* unknown */"

    def _infer_Tuple(self, node: ast.Tuple) -> str | None:
        elts = [self._infer_node(e) for e in node.elts]
        return f"struct {{ {', '.join(f'_{i}: {t or '/* unknown */'}' for i, t in enumerate(elts))} }}"

    def _infer_Dict(self, node: ast.Dict) -> str | None:
        return "map[/* unknown */]/* unknown */"
