from __future__ import annotations

import ast

from .type_inferrer import TypeInferrer
from .type_map import (
    python_type_annotation_to_mojo,
    python_type_annotation_to_odin,
    python_type_annotation_to_zig,
)


class OdinCodegen:
    def __init__(self, source_file: str = "<string>"):
        self.source_file = source_file
        self.lines: list[str] = []
        self.indent_level = 0
        self.inferrer = TypeInferrer()
        self.imports: set[str] = set()
        self._has_main = False
        self._known_classes: set[str] = set()
        self._class_methods: dict[str, set[str]] = {}
        self._declared_vars: set[str] = set()
        self._numpy_aliases: set[str] = set()
        self._func_nodes: dict[str, ast.FunctionDef] = {}
        self._func_calls: dict[str, set[str]] = {}
        self._recursive_funcs: set[str] = set()
        self._current_func: str = ""
        self._runtime_import_path: str = "nidhogg_runtime"
        self._is_method: bool = False

    def generate(self, tree: ast.Module) -> str:
        self.inferrer.infer_module(tree)

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                self._known_classes.add(node.name)
                methods = set()
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name != "__init__":
                        methods.add(item.name)
                self._class_methods[node.name] = methods

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                self._func_nodes[node.name] = node

        self._analyze_recursion()

        pkg_name = self.source_file.removesuffix(".py").replace("-", "_").replace(".", "_")
        self.lines.append(f"package {pkg_name}\n")

        self._process_imports(tree)

        if self._recursive_funcs:
            self._emit_forward_declarations()

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                self._emit_function(node)
            elif isinstance(node, ast.ClassDef):
                self._emit_class(node)
            elif isinstance(node, ast.Assign):
                self._emit_module_level_assign(node)

        return "\n".join(self.lines)

    def _class_has_method(self, class_name: str, method_name: str) -> bool:
        return method_name in self._class_methods.get(class_name, set())

    def _analyze_recursion(self) -> None:
        for name, node in self._func_nodes.items():
            self._func_calls[name] = set()
            self._collect_calls(node, name)

        WHITE, GRAY, BLACK = 0, 1, 2
        color = {name: WHITE for name in self._func_nodes}

        def dfs(node_name: str) -> list[str] | None:
            color[node_name] = GRAY
            for callee in self._func_calls.get(node_name, set()):
                if callee not in color:
                    continue
                if color[callee] == GRAY:
                    return [callee]
                if color[callee] == WHITE:
                    cycle = dfs(callee)
                    if cycle:
                        if node_name not in cycle:
                            cycle.append(node_name)
                        return cycle
            color[node_name] = BLACK
            return None

        for name in self._func_nodes:
            if color[name] == WHITE:
                cycle = dfs(name)
                if cycle:
                    self._recursive_funcs.update(cycle)

    def _collect_calls(self, node: ast.AST, current_func: str) -> None:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                callee = node.func.id
                if callee in self._func_nodes:
                    self._func_calls[current_func].add(callee)
            for arg in node.args:
                self._collect_calls(arg, current_func)
        elif isinstance(node, ast.FunctionDef):
            for stmt in node.body:
                self._collect_calls(stmt, current_func)
        elif isinstance(node, (ast.If, ast.While)):
            self._collect_calls(node.test, current_func)
            for stmt in node.body:
                self._collect_calls(stmt, current_func)
            for stmt in node.orelse:
                self._collect_calls(stmt, current_func)
        elif isinstance(node, ast.For):
            self._collect_calls(node.iter, current_func)
            for stmt in node.body:
                self._collect_calls(stmt, current_func)
        elif isinstance(node, ast.Return) and node.value:
            self._collect_calls(node.value, current_func)
        elif isinstance(node, ast.Assign):
            self._collect_calls(node.value, current_func)
        elif isinstance(node, ast.BinOp):
            self._collect_calls(node.left, current_func)
            self._collect_calls(node.right, current_func)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                self._collect_calls(v, current_func)
        elif isinstance(node, ast.Compare):
            self._collect_calls(node.left, current_func)
            for c in node.comparators:
                self._collect_calls(c, current_func)

    def _emit_forward_declarations(self) -> None:
        pass

    def _emit_function(self, node: ast.FunctionDef) -> None:
        self._declared_vars = set()
        name = node.name
        self._current_func = name
        for arg in node.args.args:
            self._declared_vars.add(arg.arg)
        params = self._emit_params(node.args)
        return_type = self._emit_return_type(node.returns)
        if name != "main":
            self._emit("@(export)")
        if name in self._recursive_funcs:
            self._emit("@(forward)")
        self._emit(f"{name} :: proc({params}){return_type} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")
        self._emit("")

    def _emit(self, text: str):
        self.lines.append("    " * self.indent_level + text)

    def _process_imports(self, tree: ast.Module) -> None:
        has_ndlib = False
        self._numpy_aliases = set()
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "ndlib" in node.module:
                has_ndlib = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "ndlib" in alias.name:
                        has_ndlib = True
                    elif "numpy" in alias.name:
                        has_ndlib = True
                        if alias.asname:
                            self._numpy_aliases.add(alias.asname)
                        else:
                            self._numpy_aliases.add(alias.name.split(".")[-1])

        if has_ndlib:
            self._emit(f'import "{self._runtime_import_path}"')
            self._emit("")
            self._has_ndlib = True
        else:
            self._has_ndlib = False

        self._emit('import "core:fmt"')
        self._emit("")

    def _emit_function(self, node: ast.FunctionDef) -> None:
        self._declared_vars = set()
        name = node.name
        self._current_func = name
        for arg in node.args.args:
            self._declared_vars.add(arg.arg)
        params = self._emit_params(node.args)
        return_type = self._emit_return_type(node.returns)
        if name != "main":
            self._emit("@(export)")
        self._emit(f"{name} :: proc({params}){return_type} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")
        self._emit("")

    def _emit_class(self, node: ast.ClassDef) -> None:
        name = node.name
        init_method = None
        fields: list[tuple[str, str]] = []
        methods: list[ast.FunctionDef] = []

        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                if item.name == "__init__":
                    init_method = item
                    for arg in item.args.args:
                        if arg.arg != "self" and arg.annotation:
                            odin_type = python_type_annotation_to_odin(arg.annotation)
                            fields.append((arg.arg, odin_type))
                    for stmt in item.body:
                        if isinstance(stmt, ast.AnnAssign):
                            if isinstance(stmt.target, ast.Attribute):
                                if isinstance(stmt.target.value, ast.Name) and stmt.target.value.id == "self":
                                    odin_type = python_type_annotation_to_odin(stmt.annotation)
                                    fields.append((stmt.target.attr, odin_type))
                else:
                    methods.append(item)

        self._emit(f"{name} :: struct {{")
        self.indent_level += 1
        for fname, ftype in fields:
            self._emit(f"{fname}: {ftype},")
        self.indent_level -= 1
        self._emit("}")
        self._emit("")

        if init_method:
            self._emit_init(init_method, name)

        for method in methods:
            self._emit_method(method, name)

    def _emit_method(self, node: ast.FunctionDef, class_name: str) -> None:
        name = f"{class_name}_{node.name}"
        self._declared_vars = set()
        self._current_func = name
        self._is_method = True
        for arg in node.args.args:
            self._declared_vars.add(arg.arg)
        params = self._emit_method_params(node.args, class_name)
        return_type = self._emit_return_type(node.returns)
        self._emit(f"{name} :: proc({params}){return_type} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")
        self._emit("")
        self._is_method = False

    def _emit_init(self, node: ast.FunctionDef, class_name: str) -> None:
        params = []
        for arg in node.args.args:
            if arg.arg == "self":
                continue
            if arg.annotation:
                odin_type = python_type_annotation_to_odin(arg.annotation)
                params.append(f"{arg.arg}: {odin_type}")
            else:
                params.append(f"{arg.arg}: any")
        params_str = ", ".join(params)
        self._emit(f"{class_name}_init :: proc({params_str}) -> {class_name} {{")
        self.indent_level += 1
        self._emit(f"result: {class_name}")
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Attribute):
                        if isinstance(target.value, ast.Name) and target.value.id == "self":
                            val = self._emit_expr(stmt.value)
                            self._emit(f"result.{target.attr} = {val}")
                            continue
            self._emit_stmt(stmt)
        self._emit("return result")
        self.indent_level -= 1
        self._emit("}")
        self._emit("")

    def _emit_module_level_assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                val = self._emit_expr(node.value)
                name = target.id
                odin_type = self.inferrer.typed_nodes.get(id(node.value), "")
                if odin_type and odin_type not in ("nil",):
                    self._emit(f"{name} : {odin_type} = {val}")
                else:
                    self._emit(f"{name} := {val}")
        self._emit("")

    def _emit_stmt(self, node: ast.AST) -> None:
        handler = getattr(self, f"_emit_stmt_{type(node).__name__}", None)
        if handler:
            handler(node)
        else:
            self._emit(f"// TODO: unhandled {type(node).__name__}")

    def _emit_stmt_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
            tuple_target = node.targets[0]
            val = self._emit_expr(node.value)
            tmp_var = f"_tuple_tmp_{id(node)}"
            self._emit(f"{tmp_var} := {val}")
            for i, elt in enumerate(tuple_target.elts):
                if isinstance(elt, ast.Name):
                    self._emit(f"{elt.id} := {tmp_var}._{i}")
                    self._declared_vars.add(elt.id)
        else:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    val = self._emit_expr(node.value)
                    op = "=" if target.id in self._declared_vars else ":="
                    self._emit(f"{target.id} {op} {val}")
                    self._declared_vars.add(target.id)
                elif isinstance(target, ast.Subscript):
                    val = self._emit_expr(node.value)
                    target_str = self._emit_expr(target)
                    self._emit(f"{target_str} = {val}")

    def _emit_stmt_AugAssign(self, node: ast.AugAssign) -> None:
        target = self._emit_expr(node.target)
        op = self._binop_to_odin(node.op)
        val = self._emit_expr(node.value)
        self._emit(f"{target} {op}= {val}")

    def _emit_stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value:
            name = node.target.id
            odin_type = python_type_annotation_to_odin(node.annotation)
            val = self._emit_expr(node.value)
            self._emit(f"{name} : {odin_type} = {val}")
            self._declared_vars.add(name)
        elif isinstance(node.target, ast.Name):
            name = node.target.id
            odin_type = python_type_annotation_to_odin(node.annotation)
            default = self._odin_default(odin_type)
            self._emit(f"{name} : {odin_type} = {default}")
            self._declared_vars.add(name)

    def _odin_default(self, odin_type: str) -> str:
        defaults = {
            "i32": "0",
            "f32": "0.0",
            "b8": "false",
            "cstring": '""',
            "nil": "nil",
        }
        if odin_type in defaults:
            return defaults[odin_type]
        if odin_type.startswith("[dynamic]"):
            return "{}"
        if odin_type.startswith("map["):
            return "{}"
        if odin_type.startswith("^"):
            return "nil"
        return "nil"

    def _emit_stmt_If(self, node: ast.If) -> None:
        test = self._emit_expr(node.test)
        self._emit(f"if {test} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        if node.orelse:
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                self._emit("} else ")
                self._emit_stmt_If(node.orelse[0])
            else:
                self._emit("} else {")
                self.indent_level += 1
                for stmt in node.orelse:
                    self._emit_stmt(stmt)
                self.indent_level -= 1
                self._emit("}")
        else:
            self._emit("}")

    def _emit_stmt_While(self, node: ast.While) -> None:
        test = self._emit_expr(node.test)
        self._emit(f"while {test} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")

    def _emit_stmt_For(self, node: ast.For) -> None:
        target = self._emit_expr(node.target)
        iter_expr = self._emit_expr(node.iter)
        if isinstance(node.iter, ast.Call):
            func = node.iter.func
            if isinstance(func, ast.Name) and func.id == "range":
                args = node.iter.args
                if len(args) == 1:
                    n = self._emit_expr(args[0])
                    self._emit(f"for {target} in 0..<{n} {{")
                elif len(args) == 2:
                    start = self._emit_expr(args[0])
                    end = self._emit_expr(args[1])
                    self._emit(f"for {target} in {start}..<{end} {{")
                else:
                    self._emit(f"for {target} in {iter_expr} {{")
            elif isinstance(func, ast.Name) and func.id == "enumerate":
                args = node.iter.args
                if len(args) == 1 and isinstance(node.target, ast.Tuple):
                    seq = self._emit_expr(args[0])
                    targets = node.target.elts
                    if len(targets) == 2:
                        idx_var = self._emit_expr(targets[0])
                        val_var = self._emit_expr(targets[1])
                        self._emit(f"for {idx_var} in 0..<nidhogg_runtime.len({seq}) {{")
                        self.indent_level += 1
                        self._emit(f"{val_var} := {seq}[{idx_var}]")
                        self._declared_vars.add(idx_var)
                        self._declared_vars.add(val_var)
                        for stmt in node.body:
                            self._emit_stmt(stmt)
                        self.indent_level -= 1
                        self._emit("}")
                        return
                self._emit(f"for {target} in {iter_expr} {{")
            else:
                self._emit(f"for {target} in {iter_expr} {{")
        else:
            self._emit(f"for {target} in {iter_expr} {{")
        self._declared_vars.add(target)
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")

    def _emit_stmt_Return(self, node: ast.Return) -> None:
        if node.value:
            val = self._emit_expr(node.value)
            self._emit(f"return {val}")
        else:
            self._emit("return")

    def _emit_stmt_Expr(self, node: ast.Expr) -> None:
        expr = self._emit_expr(node.value)
        self._emit(expr)

    def _emit_stmt_Pass(self, node: ast.Pass) -> None:
        self._emit("_ = 0")

    def _emit_stmt_Break(self, node: ast.Break) -> None:
        self._emit("break")

    def _emit_stmt_Continue(self, node: ast.Continue) -> None:
        self._emit("continue")

    def _emit_expr(self, node: ast.AST) -> str:
        handler = getattr(self, f"_emit_expr_{type(node).__name__}", None)
        if handler:
            return handler(node)
        return f"/* TODO: {type(node).__name__} */"

    def _emit_expr_Constant(self, node: ast.Constant) -> str:
        v = node.value
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, (int, float)):
            return str(v)
        if v is None:
            return "nil"
        return str(v)

    def _emit_expr_Name(self, node: ast.Name) -> str:
        name_map = {"True": "true", "False": "false", "None": "nil"}
        name = name_map.get(node.id, node.id)
        if self._is_method and node.id == "self":
            return "self^"
        return name

    def _emit_expr_BinOp(self, node: ast.BinOp) -> str:
        if isinstance(node.op, ast.Mult):
            if isinstance(node.left, ast.List) and len(node.left.elts) == 1:
                count = self._emit_expr(node.right)
                return f"make([dynamic]f32, {count})"
            if isinstance(node.right, ast.List) and len(node.right.elts) == 1:
                count = self._emit_expr(node.left)
                return f"make([dynamic]f32, {count})"
        left = self._emit_expr(node.left)
        right = self._emit_expr(node.right)
        if isinstance(node.op, ast.MatMult):
            return f"nidhogg_runtime.matmul_f32({left}, {right})"
        op = self._binop_to_odin(node.op)
        if op == "**":
            return f"math.pow({left}, {right})"
        return f"({left} {op} {right})"

    def _emit_expr_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self._emit_expr(node.operand)
        if isinstance(node.op, ast.USub):
            return f"-{operand}"
        if isinstance(node.op, ast.UAdd):
            return f"+{operand}"
        if isinstance(node.op, ast.Not):
            return f"!{operand}"
        if isinstance(node.op, ast.Invert):
            return f"~{operand}"
        return operand

    def _emit_expr_BoolOp(self, node: ast.BoolOp) -> str:
        op = " && " if isinstance(node.op, ast.And) else " || "
        parts = [self._emit_expr(v) for v in node.values]
        return f"({op.join(parts)})"

    def _emit_expr_Compare(self, node: ast.Compare) -> str:
        left = self._emit_expr(node.left)
        parts = []
        for op, comparator in zip(node.ops, node.comparators):
            right = self._emit_expr(comparator)
            parts.append(f"({left} {self._cmpop_to_odin(op)} {right})")
            left = right
        if len(parts) == 1:
            return parts[0]
        return "(" + " && ".join(parts) + ")"

    def _emit_expr_Call(self, node: ast.Call) -> str:
        func = node.func
        func_name = self._emit_expr(func)
        args = ", ".join(self._emit_expr(a) for a in node.args)

        if isinstance(func, ast.Attribute):
            if func.attr == "append":
                obj = self._emit_expr(func.value)
                return f"append(&{obj}, {args})"
            if func.attr == "shape":
                obj = self._emit_expr(func.value)
                return f"{obj}.shape"
            if func.attr == "dot":
                obj = self._emit_expr(func.value)
                return f"nidhogg_runtime.dot_f32({obj}, {args})"
            if func.attr == "matmul":
                obj = self._emit_expr(func.value)
                return f"nidhogg_runtime.matmul_f32({obj}, {args})"
            if isinstance(func.value, ast.Name):
                obj = func.value.id
                method_name = func.attr
                if obj == "ndlib" or obj in self._numpy_aliases:
                    builtin_map_local = {
                        "array": "nidhogg_runtime.array_f32",
                        "zeros": "nidhogg_runtime.zeros_f32",
                        "ones": "nidhogg_runtime.ones_f32",
                        "matmul": "nidhogg_runtime.matmul_f32",
                        "dot": "nidhogg_runtime.dot_f32",
                        "maximum": "nidhogg_runtime.maximum_f32",
                        "minimum": "nidhogg_runtime.minimum_f32",
                        "add": "nidhogg_runtime.add_f32",
                        "subtract": "nidhogg_runtime.sub_f32",
                        "multiply": "nidhogg_runtime.mul_f32",
                        "divide": "nidhogg_runtime.div_f32",
                        "transpose": "nidhogg_runtime.transpose_f32",
                        "reshape": "nidhogg_runtime.reshape_f32",
                        "flatten": "nidhogg_runtime.flatten_f32",
                        "sum": "nidhogg_runtime.sum_f32",
                        "mean": "nidhogg_runtime.mean_f32",
                        "var": "nidhogg_runtime.var_f32",
                        "std": "nidhogg_runtime.std_f32",
                        "argmax": "nidhogg_runtime.argmax_f32",
                        "argmin": "nidhogg_runtime.argmin_f32",
                        "abs": "nidhogg_runtime.abs_f32",
                        "sqrt": "nidhogg_runtime.sqrt_f32",
                        "exp": "nidhogg_runtime.exp_f32",
                        "log": "nidhogg_runtime.log_f32",
                        "clip": "nidhogg_runtime.clip_f32",
                        "where": "nidhogg_runtime.where_f32",
                        "sort": "nidhogg_runtime.sort_f32",
                        "argsort": "nidhogg_runtime.argsort_f32",
                        "linspace": "nidhogg_runtime.linspace_f32",
                        "arange": "nidhogg_runtime.arange_f32",
                        "random_uniform": "nidhogg_runtime.random_uniform_f32",
                        "random_normal": "nidhogg_runtime.random_normal_f32",
                    }
                    if method_name in builtin_map_local:
                        return f"{builtin_map_local[method_name]}({args})"
                if obj in self._known_classes:
                    return f"{obj}_{method_name}({args})"
                for cls_name in self._known_classes:
                    if self._class_has_method(cls_name, method_name):
                        return f"{cls_name}_{method_name}(&{obj}, {args})" if args else f"{cls_name}_{method_name}(&{obj})"
                return f"{obj}_{method_name}(&{obj}, {args})" if args else f"{obj}_{method_name}(&{obj})"

        if isinstance(func, ast.Name) and func.id == "sum" and len(node.args) == 1:
            arg = node.args[0]
            if isinstance(arg, ast.Name):
                return f"nidhogg_runtime.sum_list_f32({self._emit_expr(arg)})"
            elif isinstance(arg, ast.List):
                list_val = self._emit_expr(arg)
                tmp_var = f"_sum_tmp_{id(node)}"
                self._declared_vars.add(tmp_var)
                return f"nidhogg_runtime.sum_list_f32({list_val})"

        builtin_map = {
            "print": "fmt.println",
            "len": "nidhogg_runtime.len",
            "range": "range_int",
            "isinstance": "nidhogg_runtime.isinstance",
            "int": "i32",
            "float": "f32",
            "array": "nidhogg_runtime.array_f32",
            "zeros": "nidhogg_runtime.zeros_f32",
            "ones": "nidhogg_runtime.ones_f32",
            "matmul": "nidhogg_runtime.matmul_f32",
            "dot": "nidhogg_runtime.dot_f32",
            "maximum": "nidhogg_runtime.maximum_f32",
            "minimum": "nidhogg_runtime.minimum_f32",
            "add": "nidhogg_runtime.add_f32",
            "subtract": "nidhogg_runtime.sub_f32",
            "multiply": "nidhogg_runtime.mul_f32",
            "divide": "nidhogg_runtime.div_f32",
            "transpose": "nidhogg_runtime.transpose_f32",
            "reshape": "nidhogg_runtime.reshape_f32",
            "flatten": "nidhogg_runtime.flatten_f32",
            "mean": "nidhogg_runtime.mean_f32",
            "var": "nidhogg_runtime.var_f32",
            "std": "nidhogg_runtime.std_f32",
            "argmax": "nidhogg_runtime.argmax_f32",
            "argmin": "nidhogg_runtime.argmin_f32",
            "abs": "nidhogg_runtime.abs_f32",
            "sqrt": "nidhogg_runtime.sqrt_f32",
            "exp": "nidhogg_runtime.exp_f32",
            "log": "nidhogg_runtime.log_f32",
            "clip": "nidhogg_runtime.clip_f32",
            "where": "nidhogg_runtime.where_f32",
            "sort": "nidhogg_runtime.sort_f32",
            "argsort": "nidhogg_runtime.argsort_f32",
            "linspace": "nidhogg_runtime.linspace_f32",
            "arange": "nidhogg_runtime.arange_f32",
            "random_uniform": "nidhogg_runtime.random_uniform_f32",
            "random_normal": "nidhogg_runtime.random_normal_f32",
        }

        if func_name in builtin_map:
            func_name = builtin_map[func_name]
        elif func_name.startswith("ndlib.") or any(func_name.startswith(f"{a}.") for a in self._numpy_aliases):
            short_name = func_name.split(".", 1)[1] if "." in func_name else func_name
            if short_name in builtin_map:
                func_name = builtin_map[short_name]
        elif func_name in self._known_classes:
            func_name = f"{func_name}_init"

        return f"{func_name}({args})"

    def _emit_expr_Subscript(self, node: ast.Subscript) -> str:
        value = self._emit_expr(node.value)
        sl = self._emit_expr(node.slice)
        return f"{value}[{sl}]"

    def _emit_expr_Attribute(self, node: ast.Attribute) -> str:
        value = self._emit_expr(node.value)
        if node.attr == "flat":
            return value
        return f"{value}.{node.attr}"

    def _emit_expr_NameConstant(self, node: ast.NameConstant) -> str:
        if node.value is True:
            return "true"
        if node.value is False:
            return "false"
        return "nil"

    def _emit_expr_List(self, node: ast.List) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"&.{{ {elts} }}"

    def _emit_expr_Set(self, node: ast.Set) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"&.{{ {elts} }}"

    def _emit_expr_Tuple(self, node: ast.Tuple) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f".{{ {elts} }}"

    def _emit_expr_Dict(self, node: ast.Dict) -> str:
        pairs = []
        for k, v in zip(node.keys, node.values):
            pairs.append(f"{self._emit_expr(k)}: {self._emit_expr(v)}")
        return "{ " + ", ".join(pairs) + " }"

    def _emit_expr_ListComp(self, node: ast.ListComp) -> str:
        return "/* TODO: ListComp - use explicit loop instead */"

    def _emit_expr_SetComp(self, node: ast.SetComp) -> str:
        return "/* TODO: SetComp - use explicit loop instead */"

    def _emit_expr_GeneratorExp(self, node: ast.GeneratorExp) -> str:
        return "/* TODO: GeneratorExp - use explicit loop instead */"

    def _emit_params(self, args: ast.arguments) -> str:
        params = []
        for arg in args.args:
            if arg.annotation:
                odin_type = python_type_annotation_to_odin(arg.annotation)
                params.append(f"{arg.arg}: {odin_type}")
            else:
                params.append(f"{arg.arg}: any")
        return ", ".join(params)

    def _emit_method_params(self, args: ast.arguments, class_name: str) -> str:
        params = []
        for i, arg in enumerate(args.args):
            if i == 0 and arg.arg == "self":
                params.append(f"self: ^{class_name}")
            elif arg.annotation:
                odin_type = python_type_annotation_to_odin(arg.annotation)
                params.append(f"{arg.arg}: {odin_type}")
            else:
                params.append(f"{arg.arg}: any")
        return ", ".join(params)

    def _emit_return_type(self, returns: ast.expr | None) -> str:
        if returns is None:
            return ""
        odin_type = python_type_annotation_to_odin(returns)
        if odin_type == "nil":
            return ""
        return f" -> {odin_type}"

    def _binop_to_odin(self, op: ast.operator) -> str:
        mapping = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "/",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.LShift: "<<",
            ast.RShift: ">>",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
        }
        return mapping.get(type(op), "?")

    def _cmpop_to_odin(self, op: ast.cmpop) -> str:
        mapping = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        return mapping.get(type(op), "==")


class ZigCodegen:
    def __init__(self, source_file: str = "<string>"):
        self.source_file = source_file
        self.lines: list[str] = []
        self.indent_level = 0
        self.inferrer = TypeInferrer()
        self._has_main = False
        self._known_classes: set[str] = set()
        self._class_methods: dict[str, set[str]] = {}
        self._declared_vars: set[str] = set()
        self._mutable_vars: set[str] = set()
        self._numpy_aliases: set[str] = set()
        self._func_nodes: dict[str, ast.FunctionDef] = {}
        self._func_calls: dict[str, set[str]] = {}
        self._recursive_funcs: set[str] = set()
        self._current_func: str = ""
        self._is_method: bool = False
        self._loop_counter = 0
        self._int_vars: set[str] = set()

    def generate(self, tree: ast.Module) -> str:
        self.inferrer.infer_module(tree)

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                self._known_classes.add(node.name)
                methods = set()
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name != "__init__":
                        methods.add(item.name)
                self._class_methods[node.name] = methods

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                self._func_nodes[node.name] = node

        self.lines.append('const std = @import("std");')
        self.lines.append("")

        self._process_imports(tree)

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                self._emit_function(node)
            elif isinstance(node, ast.ClassDef):
                self._emit_class(node)

        return "\n".join(self.lines)

    def _emit(self, text: str):
        self.lines.append("    " * self.indent_level + text)

    def _process_imports(self, tree: ast.Module) -> None:
        pass

    def _emit_function(self, node: ast.FunctionDef) -> None:
        self._declared_vars = set()
        self._mutable_vars = set()
        self._loop_counter = 0
        name = node.name
        self._current_func = name
        for arg in node.args.args:
            self._declared_vars.add(arg.arg)
        self._scan_mutations(node.body)
        params = self._emit_params(node.args)
        return_type = self._emit_return_type(node.returns)
        if name != "main":
            self._emit(f"export fn {name}({params}){return_type} {{")
        else:
            self._emit(f"pub fn {name}() !void {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")
        self._emit("")

    def _scan_mutations(self, body: list[ast.stmt]) -> None:
        decl_count: dict[str, int] = {}
        self._scan_decls_and_assigns(body, decl_count)
        for name, count in decl_count.items():
            if count > 1:
                self._mutable_vars.add(name)

    def _scan_decls_and_assigns(self, body: list[ast.stmt], decl_count: dict[str, int]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        decl_count[target.id] = decl_count.get(target.id, 0) + 1
                    elif isinstance(target, ast.Subscript):
                        if isinstance(target.value, ast.Name):
                            self._mutable_vars.add(target.value.id)
            elif isinstance(stmt, ast.AnnAssign):
                if isinstance(stmt.target, ast.Name):
                    decl_count[stmt.target.id] = decl_count.get(stmt.target.id, 0) + 1
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    self._mutable_vars.add(stmt.target.id)
                elif isinstance(stmt.target, ast.Subscript):
                    if isinstance(stmt.target.value, ast.Name):
                        self._mutable_vars.add(stmt.target.value.id)
            elif isinstance(stmt, (ast.If, ast.While)):
                self._scan_decls_and_assigns(stmt.body, decl_count)
                self._scan_decls_and_assigns(stmt.orelse, decl_count)
            elif isinstance(stmt, ast.For):
                self._scan_decls_and_assigns(stmt.body, decl_count)

    def _emit_class(self, node: ast.ClassDef) -> None:
        name = node.name
        fields: list[tuple[str, str]] = []
        methods: list[ast.FunctionDef] = []

        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                if item.name == "__init__":
                    for arg in item.args.args:
                        if arg.arg != "self" and arg.annotation:
                            zig_type = python_type_annotation_to_zig(arg.annotation)
                            fields.append((arg.arg, zig_type))
                else:
                    methods.append(item)

        self._emit(f"const {name} = struct {{")
        self.indent_level += 1
        for fname, ftype in fields:
            self._emit(f"{fname}: {ftype},")
        self.indent_level -= 1
        self._emit("};")
        self._emit("")

        for method in methods:
            self._emit_method(method, name)

    def _emit_method(self, node: ast.FunctionDef, class_name: str) -> None:
        name = f"{class_name}_{node.name}"
        self._declared_vars = set()
        self._current_func = name
        self._is_method = True
        for arg in node.args.args:
            self._declared_vars.add(arg.arg)
        params = self._emit_method_params(node.args, class_name)
        return_type = self._emit_return_type(node.returns)
        self._emit(f"fn {name}({params}){return_type} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")
        self._emit("")
        self._is_method = False

    def _emit_stmt(self, node: ast.AST) -> None:
        handler = getattr(self, f"_emit_stmt_{type(node).__name__}", None)
        if handler:
            handler(node)
        else:
            self._emit(f"// TODO: unhandled {type(node).__name__}")

    def _emit_stmt_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                val = self._emit_expr(node.value)
                if target.id in self._declared_vars:
                    self._emit(f"{target.id} = {val};")
                    self._mutable_vars.add(target.id)
                else:
                    kw = "const" if target.id not in self._mutable_vars else "var"
                    self._emit(f"{kw} {target.id} = {val};")
                    self._declared_vars.add(target.id)
            elif isinstance(target, ast.Subscript):
                val = self._emit_expr(node.value)
                target_str = self._emit_expr(target)
                if isinstance(node.value, ast.Name) and node.value.id in self._int_vars:
                    self._emit(f"{target_str} = @as(f32, @floatFromInt({val}));")
                else:
                    self._emit(f"{target_str} = {val};")

    def _emit_stmt_AugAssign(self, node: ast.AugAssign) -> None:
        target = self._emit_expr(node.target)
        op = self._binop_to_zig(node.op)
        val = self._emit_expr(node.value)
        if isinstance(node.target, ast.Name):
            self._mutable_vars.add(node.target.id)
        self._emit(f"{target} {op}= {val};")

    def _emit_stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value:
            name = node.target.id
            zig_type = python_type_annotation_to_zig(node.annotation)
            val = self._emit_expr(node.value)
            kw = "const" if name not in self._mutable_vars else "var"
            self._emit(f"{kw} {name}: {zig_type} = {val};")
            self._declared_vars.add(name)
            if zig_type == "i32":
                self._int_vars.add(name)
        elif isinstance(node.target, ast.Name):
            name = node.target.id
            zig_type = python_type_annotation_to_zig(node.annotation)
            default = self._zig_default(zig_type)
            kw = "const" if name not in self._mutable_vars else "var"
            self._emit(f"{kw} {name}: {zig_type} = {default};")
            self._declared_vars.add(name)
            if zig_type == "i32":
                self._int_vars.add(name)

    def _zig_default(self, zig_type: str) -> str:
        defaults = {
            "i32": "0",
            "f32": "0.0",
            "bool": "false",
            "[]const u8": '""',
            "null": "null",
        }
        if zig_type in defaults:
            return defaults[zig_type]
        if zig_type.startswith("[]"):
            return "&[_]{}"
        if zig_type.startswith("?"):
            return "null"
        return "undefined"

    def _emit_stmt_If(self, node: ast.If) -> None:
        test = self._emit_expr(node.test)
        self._emit(f"if ({test}) {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        if node.orelse:
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                self._emit("} else ")
                self._emit_stmt_If(node.orelse[0])
            else:
                self._emit("} else {")
                self.indent_level += 1
                for stmt in node.orelse:
                    self._emit_stmt(stmt)
                self.indent_level -= 1
                self._emit("}")
        else:
            self._emit("}")

    def _emit_stmt_While(self, node: ast.While) -> None:
        test = self._emit_expr(node.test)
        self._emit(f"while ({test}) {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")

    def _emit_stmt_For(self, node: ast.For) -> None:
        target = self._emit_expr(node.target)
        if isinstance(node.iter, ast.Call):
            func = node.iter.func
            if isinstance(func, ast.Name) and func.id == "range":
                args = node.iter.args
                if len(args) == 1:
                    n = self._emit_expr(args[0])
                    if target == "_":
                        self._loop_counter += 1
                        target = f"_iter{self._loop_counter}"
                    if target not in self._declared_vars:
                        self._emit(f"var {target}: i32 = 0;")
                        self._declared_vars.add(target)
                    else:
                        self._emit(f"{target} = 0;")
                    self._emit(f"while ({target} < {n}) : ({target} += 1) {{")
                elif len(args) == 2:
                    start = self._emit_expr(args[0])
                    end = self._emit_expr(args[1])
                    if target == "_":
                        self._loop_counter += 1
                        target = f"_iter{self._loop_counter}"
                    if target not in self._declared_vars:
                        self._emit(f"var {target}: i32 = {start};")
                        self._declared_vars.add(target)
                    else:
                        self._emit(f"{target} = {start};")
                    self._emit(f"while ({target} < {end}) : ({target} += 1) {{")
                else:
                    self._emit(f"for ({target}) |item| {{")
            else:
                iter_expr = self._emit_expr(node.iter)
                self._emit(f"for ({iter_expr}) |{target}| {{")
        else:
            iter_expr = self._emit_expr(node.iter)
            self._emit(f"for ({iter_expr}) |{target}| {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")

    def _emit_stmt_Return(self, node: ast.Return) -> None:
        if node.value:
            val = self._emit_expr(node.value)
            self._emit(f"return {val};")
        else:
            self._emit("return;")

    def _emit_stmt_Expr(self, node: ast.Expr) -> None:
        expr = self._emit_expr(node.value)
        self._emit(f"{expr};")

    def _emit_stmt_Pass(self, node: ast.Pass) -> None:
        self._emit("_ = 0;")

    def _emit_stmt_Break(self, node: ast.Break) -> None:
        self._emit("break;")

    def _emit_stmt_Continue(self, node: ast.Continue) -> None:
        self._emit("continue;")

    def _emit_expr(self, node: ast.AST) -> str:
        handler = getattr(self, f"_emit_expr_{type(node).__name__}", None)
        if handler:
            return handler(node)
        return f"/* TODO: {type(node).__name__} */"

    def _emit_expr_Constant(self, node: ast.Constant) -> str:
        v = node.value
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return str(v)
        if v is None:
            return "null"
        return str(v)

    def _emit_expr_Name(self, node: ast.Name) -> str:
        name_map = {"True": "true", "False": "false", "None": "null"}
        name = name_map.get(node.id, node.id)
        if self._is_method and node.id == "self":
            return "self.*"
        return name

    def _emit_expr_BinOp(self, node: ast.BinOp) -> str:
        left = self._emit_expr(node.left)
        right = self._emit_expr(node.right)
        if isinstance(node.op, ast.MatMult):
            return f"matmul_f32({left}, {right})"
        op = self._binop_to_zig(node.op)
        if op == "**":
            return f"std.math.pow(f32, {left}, {right})"
        return f"({left} {op} {right})"

    def _emit_expr_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self._emit_expr(node.operand)
        if isinstance(node.op, ast.USub):
            return f"-{operand}"
        if isinstance(node.op, ast.UAdd):
            return f"+{operand}"
        if isinstance(node.op, ast.Not):
            return f"!{operand}"
        return operand

    def _emit_expr_BoolOp(self, node: ast.BoolOp) -> str:
        op = " and " if isinstance(node.op, ast.And) else " or "
        parts = [self._emit_expr(v) for v in node.values]
        return f"({op.join(parts)})"

    def _emit_expr_Compare(self, node: ast.Compare) -> str:
        left = self._emit_expr(node.left)
        parts = []
        for op, comparator in zip(node.ops, node.comparators):
            right = self._emit_expr(comparator)
            parts.append(f"({left} {self._cmpop_to_zig(op)} {right})")
            left = right
        if len(parts) == 1:
            return parts[0]
        return "(" + " and ".join(parts) + ")"

    def _emit_expr_Call(self, node: ast.Call) -> str:
        func = node.func
        func_name = self._emit_expr(func)
        args = ", ".join(self._emit_expr(a) for a in node.args)

        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name):
                obj = func.value.id
                method_name = func.attr
                if obj in self._known_classes:
                    return f"{obj}_{method_name}({args})"

        builtin_map = {
            "print": "std.debug.print",
            "range": "range",
            "float": "@as(f32, @floatFromInt",
            "int": "@as(i32, @intFromFloat",
        }

        if func_name in builtin_map:
            func_name = builtin_map[func_name]
            if func_name.startswith("@as(f32, @floatFromInt"):
                return f"@as(f32, @floatFromInt({args}))"
            if func_name.startswith("@as(i32, @intFromFloat"):
                return f"@as(i32, @intFromFloat({args}))"

        if func_name == "std.debug.print":
            if args:
                return f'std.debug.print("{{d}}\\n", .{{{args}}})'
            return "std.debug.print(\"\\n\", .{})"

        return f"{func_name}({args})"

    def _emit_expr_Subscript(self, node: ast.Subscript) -> str:
        value = self._emit_expr(node.value)
        sl = self._emit_expr(node.slice)
        return f"{value}[@intCast({sl})]"

    def _emit_expr_Attribute(self, node: ast.Attribute) -> str:
        value = self._emit_expr(node.value)
        if node.attr == "flat":
            return value
        return f"{value}.{node.attr}"

    def _emit_expr_List(self, node: ast.List) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"&.{{ {elts} }}"

    def _emit_expr_Tuple(self, node: ast.Tuple) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f".{{ {elts} }}"

    def _emit_params(self, args: ast.arguments) -> str:
        params = []
        for arg in args.args:
            if arg.annotation:
                zig_type = python_type_annotation_to_zig(arg.annotation)
                params.append(f"{arg.arg}: {zig_type}")
            else:
                params.append(f"{arg.arg}: anytype")
        return ", ".join(params)

    def _emit_method_params(self, args: ast.arguments, class_name: str) -> str:
        params = []
        for i, arg in enumerate(args.args):
            if i == 0 and arg.arg == "self":
                params.append(f"self: *{class_name}")
            elif arg.annotation:
                zig_type = python_type_annotation_to_zig(arg.annotation)
                params.append(f"{arg.arg}: {zig_type}")
            else:
                params.append(f"{arg.arg}: anytype")
        return ", ".join(params)

    def _emit_return_type(self, returns: ast.expr | None) -> str:
        if returns is None:
            return " void"
        zig_type = python_type_annotation_to_zig(returns)
        if zig_type == "null":
            return " void"
        return f" {zig_type}"

    def _binop_to_zig(self, op: ast.operator) -> str:
        mapping = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "/",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.LShift: "<<",
            ast.RShift: ">>",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
        }
        return mapping.get(type(op), "?")

    def _cmpop_to_zig(self, op: ast.cmpop) -> str:
        mapping = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        return mapping.get(type(op), "==")


class MojoCodegen:
    """Generate Mojo source with Python bindings from Python AST.
    
    All functions accept PythonObject arguments and return PythonObject.
    Generates PyInit_<module>() entry point with PythonModuleBuilder.
    """

    def __init__(self, source_file: str = "<string>"):
        self.source_file = source_file
        self.lines: list[str] = []
        self.indent_level = 0
        self.inferrer = TypeInferrer()
        self._known_classes: set[str] = set()
        self._class_methods: dict[str, set[str]] = {}
        self._declared_vars: set[str] = set()
        self._numpy_aliases: set[str] = set()
        self._func_nodes: dict[str, ast.FunctionDef] = {}
        self._func_calls: dict[str, set[str]] = {}
        self._recursive_funcs: set[str] = set()
        self._current_func: str = ""
        self._is_method: bool = False
        self._loop_counter = 0
        self._int_vars: set[str] = set()
        self._float_vars: set[str] = set()
        self._bool_vars: set[str] = set()
        self._mutable_vars: set[str] = set()
        self._module_name: str = ""

    def generate(self, tree: ast.Module) -> str:
        self.inferrer.infer_module(tree)

        # Extract module name from source file
        self._module_name = self.source_file.removesuffix(".py").replace("-", "_").replace(".", "_")

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                self._known_classes.add(node.name)
                methods = set()
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name != "__init__":
                        methods.add(item.name)
                self._class_methods[node.name] = methods

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                self._func_nodes[node.name] = node

        self._analyze_recursion()

        # Emit imports
        self.lines.append('from std.python import PythonObject')
        self.lines.append('from std.python.bindings import PythonModuleBuilder')
        self.lines.append('from std import math')
        self.lines.append('from std.os import abort')
        self.lines.append('')

        self._process_imports(tree)

        # Emit functions
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                self._emit_function(node)
            elif isinstance(node, ast.ClassDef):
                self._emit_class(node)

        # Emit Python module entry point
        self._emit_module_entry()

        return "\n".join(self.lines)

    def _analyze_recursion(self) -> None:
        for name, node in self._func_nodes.items():
            self._func_calls[name] = set()
            self._collect_calls(node, name)

        WHITE, GRAY, BLACK = 0, 1, 2
        color = {name: WHITE for name in self._func_nodes}

        def dfs(node_name: str) -> list[str] | None:
            color[node_name] = GRAY
            for callee in self._func_calls.get(node_name, set()):
                if callee not in color:
                    continue
                if color[callee] == GRAY:
                    return [callee]
                if color[callee] == WHITE:
                    cycle = dfs(callee)
                    if cycle:
                        if node_name not in cycle:
                            cycle.append(node_name)
                        return cycle
            color[node_name] = BLACK
            return None

        for name in self._func_nodes:
            if color[name] == WHITE:
                cycle = dfs(name)
                if cycle:
                    self._recursive_funcs.update(cycle)

    def _collect_calls(self, node: ast.AST, current_func: str) -> None:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                callee = node.func.id
                if callee in self._func_nodes:
                    self._func_calls[current_func].add(callee)
            for arg in node.args:
                self._collect_calls(arg, current_func)
        elif isinstance(node, ast.FunctionDef):
            for stmt in node.body:
                self._collect_calls(stmt, current_func)
        elif isinstance(node, (ast.If, ast.While)):
            self._collect_calls(node.test, current_func)
            for stmt in node.body:
                self._collect_calls(stmt, current_func)
            for stmt in node.orelse:
                self._collect_calls(stmt, current_func)
        elif isinstance(node, ast.For):
            self._collect_calls(node.iter, current_func)
            for stmt in node.body:
                self._collect_calls(stmt, current_func)
        elif isinstance(node, ast.Return) and node.value:
            self._collect_calls(node.value, current_func)
        elif isinstance(node, ast.Assign):
            self._collect_calls(node.value, current_func)
        elif isinstance(node, ast.BinOp):
            self._collect_calls(node.left, current_func)
            self._collect_calls(node.right, current_func)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                self._collect_calls(v, current_func)
        elif isinstance(node, ast.Compare):
            self._collect_calls(node.left, current_func)
            for c in node.comparators:
                self._collect_calls(c, current_func)

    def _emit(self, text: str):
        self.lines.append("    " * self.indent_level + text)

    def _process_imports(self, tree: ast.Module) -> None:
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "ndlib" in node.module:
                pass  # ndlib calls handled inline
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "numpy" in alias.name:
                        if alias.asname:
                            self._numpy_aliases.add(alias.asname)
                        else:
                            self._numpy_aliases.add(alias.name.split(".")[-1])

    def _emit_function(self, node: ast.FunctionDef) -> None:
        self._declared_vars = set()
        self._mutable_vars = set()
        self._int_vars = set()
        self._float_vars = set()
        self._bool_vars = set()
        self._loop_counter = 0
        name = node.name
        self._current_func = name

        # All params are PythonObject
        params = ", ".join(f"{arg.arg}: PythonObject" for arg in node.args.args)
        self._emit(f"def {name}({params}) raises -> PythonObject:")
        self.indent_level += 1

        # Declare local variables and convert PythonObject args to native types
        for arg in node.args.args:
            arg_name = arg.arg
            # Determine the native type to convert to
            native_type = self._infer_param_type(arg)
            if native_type == "Int":
                self._emit(f"var {arg_name} = Int(py={arg_name})")
                self._int_vars.add(arg_name)
                self._declared_vars.add(arg_name)
            elif native_type == "Float":
                self._emit(f"var {arg_name} = Float(py={arg_name})")
                self._float_vars.add(arg_name)
                self._declared_vars.add(arg_name)
            elif native_type == "Bool":
                self._emit(f"var {arg_name} = Bool(py={arg_name})")
                self._bool_vars.add(arg_name)
                self._declared_vars.add(arg_name)
            elif native_type == "String":
                self._emit(f"var {arg_name} = String(py={arg_name})")
                self._declared_vars.add(arg_name)
            else:
                # Default: treat as Int
                self._emit(f"var {arg_name} = Int(py={arg_name})")
                self._int_vars.add(arg_name)
                self._declared_vars.add(arg_name)

        # Generate function body
        for stmt in node.body:
            self._emit_stmt(stmt)

        self.indent_level -= 1
        self._emit("")

    def _infer_param_type(self, arg: ast.arg) -> str:
        """Infer the native Mojo type for a Python function parameter."""
        if arg.annotation:
            return python_type_annotation_to_mojo(arg.annotation)
        # Use type inference
        node_id = id(arg)
        inferred = self.inferrer.typed_nodes.get(node_id, "")
        if "float" in inferred.lower() or "f32" in inferred.lower():
            return "Float"
        if "bool" in inferred.lower():
            return "Bool"
        if "str" in inferred.lower():
            return "String"
        return "Int"

    def _emit_class(self, node: ast.ClassDef) -> None:
        # For Mojo bindings, classes are simplified
        name = node.name
        self._emit(f"struct {name}:\n")
        self.indent_level += 1

        # Emit fields from __init__
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                for arg in item.args.args:
                    if arg.arg != "self" and arg.annotation:
                        mojo_type = python_type_annotation_to_mojo(arg.annotation)
                        self._emit(f"var {arg.arg}: {mojo_type}")
                break

        self.indent_level -= 1
        self._emit("")

    def _emit_module_entry(self) -> None:
        """Generate PyInit_<module>() with PythonModuleBuilder."""
        self._emit("@export")
        self._emit(f"def PyInit_{self._module_name}() abi(\"C\") -> PythonObject:")
        self.indent_level += 1
        self._emit("    try:")
        self.indent_level += 1
        self._emit(f'        var m = PythonModuleBuilder("{self._module_name}")')

        # Register all top-level functions
        for name in self._func_nodes:
            self._emit(f'        m.def_function[{name}]("{name}", docstring="Auto-generated from Python")')

        self._emit("        return m.finalize()")
        self.indent_level -= 1
        self._emit("    except e:")
        self._emit('        abort(String("error creating Python Mojo module:", e))')
        self._emit("")

    def _emit_stmt(self, node: ast.AST) -> None:
        handler = getattr(self, f"_emit_stmt_{type(node).__name__}", None)
        if handler:
            handler(node)
        else:
            self._emit(f"# TODO: {type(node).__name__}")

    def _emit_stmt_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
            tuple_target = node.targets[0]
            val = self._emit_expr(node.value)
            tmp_var = f"_tuple_tmp_{id(node)}"
            self._emit(f"var {tmp_var} = {val}")
            for i, elt in enumerate(tuple_target.elts):
                if isinstance(elt, ast.Name):
                    self._emit(f"var {elt.id} = {tmp_var}.{i}")
                    self._declared_vars.add(elt.id)
        else:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    val = self._emit_expr(node.value)
                    if target.id in self._declared_vars:
                        self._emit(f"{target.id} = {val}")
                    else:
                        self._emit(f"var {target.id} = {val}")
                    self._declared_vars.add(target.id)
                    self._track_var_type(target.id, node.value)
                elif isinstance(target, ast.Subscript):
                    val = self._emit_expr(node.value)
                    target_str = self._emit_expr(target)
                    self._emit(f"{target_str} = {val}")

    def _track_var_type(self, var_name: str, value_node: ast.AST) -> None:
        """Track the inferred type of a variable for later conversion."""
        if isinstance(value_node, ast.Constant):
            if isinstance(value_node.value, float):
                self._float_vars.add(var_name)
                if var_name in self._int_vars:
                    self._int_vars.discard(var_name)
            elif isinstance(value_node.value, bool):
                self._bool_vars.add(var_name)
            else:
                self._int_vars.add(var_name)
        elif isinstance(value_node, ast.BinOp):
            if isinstance(value_node.op, ast.Div):
                self._float_vars.add(var_name)
            elif isinstance(value_node.op, ast.FloorDiv):
                self._int_vars.add(var_name)

    def _emit_stmt_AugAssign(self, node: ast.AugAssign) -> None:
        target = self._emit_expr(node.target)
        op = self._binop_to_mojo(node.op)
        val = self._emit_expr(node.value)
        self._emit(f"{target} {op}= {val}")

    def _emit_stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value:
            name = node.target.id
            mojo_type = python_type_annotation_to_mojo(node.annotation)
            val = self._emit_expr(node.value)
            self._emit(f"var {name}: {mojo_type} = {val}")
            self._declared_vars.add(name)
            self._track_var_type(name, node.value)

    def _emit_stmt_If(self, node: ast.If) -> None:
        test = self._emit_expr(node.test)
        self._emit(f"if {test}:")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        if node.orelse:
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                self._emit("elif " + self._emit_expr(node.orelse[0].test) + ":")
                self.indent_level += 1
                for stmt in node.orelse[0].body:
                    self._emit_stmt(stmt)
                self.indent_level -= 1
            else:
                self._emit("else:")
                self.indent_level += 1
                for stmt in node.orelse:
                    self._emit_stmt(stmt)
                self.indent_level -= 1

    def _emit_stmt_While(self, node: ast.While) -> None:
        test = self._emit_expr(node.test)
        self._emit(f"while {test}:")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1

    def _emit_stmt_For(self, node: ast.For) -> None:
        target = self._emit_expr(node.target)
        if isinstance(node.iter, ast.Call):
            func = node.iter.func
            if isinstance(func, ast.Name) and func.id == "range":
                args = node.iter.args
                if len(args) == 1:
                    n = self._emit_expr(args[0])
                    self._emit(f"for {target} in 0..<{n}:")
                elif len(args) == 2:
                    start = self._emit_expr(args[0])
                    end = self._emit_expr(args[1])
                    self._emit(f"for {target} in {start}..<{end}:")
                else:
                    iter_expr = self._emit_expr(node.iter)
                    self._emit(f"for {target} in {iter_expr}:")
            else:
                iter_expr = self._emit_expr(node.iter)
                self._emit(f"for {target} in {iter_expr}:")
        else:
            iter_expr = self._emit_expr(node.iter)
            self._emit(f"for {target} in {iter_expr}:")
        self._declared_vars.add(target)
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1

    def _emit_stmt_Return(self, node: ast.Return) -> None:
        if node.value:
            val = self._emit_expr(node.value)
            # Wrap return value in PythonObject
            self._emit(f"return PythonObject({val})")
        else:
            self._emit("return PythonObject(0)")

    def _emit_stmt_Expr(self, node: ast.Expr) -> None:
        expr = self._emit_expr(node.value)
        self._emit(expr)

    def _emit_stmt_Pass(self, node: ast.Pass) -> None:
        self._emit("_ = 0")

    def _emit_stmt_Break(self, node: ast.Break) -> None:
        self._emit("break")

    def _emit_stmt_Continue(self, node: ast.Continue) -> None:
        self._emit("continue")

    def _emit_expr(self, node: ast.AST) -> str:
        handler = getattr(self, f"_emit_expr_{type(node).__name__}", None)
        if handler:
            return handler(node)
        return f"# TODO: {type(node).__name__}"

    def _emit_expr_Constant(self, node: ast.Constant) -> str:
        v = node.value
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, (int, float)):
            return str(v)
        if v is None:
            return "0"
        return str(v)

    def _emit_expr_Name(self, node: ast.Name) -> str:
        name_map = {"True": "true", "False": "false", "None": "0"}
        return name_map.get(node.id, node.id)

    def _emit_expr_BinOp(self, node: ast.BinOp) -> str:
        left = self._emit_expr(node.left)
        right = self._emit_expr(node.right)
        if isinstance(node.op, ast.MatMult):
            return f"matmul_f32({left}, {right})"
        op = self._binop_to_mojo(node.op)
        if op == "**":
            return f"math.pow({left}, {right})"
        return f"({left} {op} {right})"

    def _emit_expr_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self._emit_expr(node.operand)
        if isinstance(node.op, ast.USub):
            return f"-{operand}"
        if isinstance(node.op, ast.UAdd):
            return f"+{operand}"
        if isinstance(node.op, ast.Not):
            return f"!{operand}"
        return operand

    def _emit_expr_BoolOp(self, node: ast.BoolOp) -> str:
        op = " and " if isinstance(node.op, ast.And) else " or "
        parts = [self._emit_expr(v) for v in node.values]
        return f"({op.join(parts)})"

    def _emit_expr_Compare(self, node: ast.Compare) -> str:
        left = self._emit_expr(node.left)
        parts = []
        for op, comparator in zip(node.ops, node.comparators):
            right = self._emit_expr(comparator)
            parts.append(f"({left} {self._cmpop_to_mojo(op)} {right})")
            left = right
        if len(parts) == 1:
            return parts[0]
        return "(" + " and ".join(parts) + ")"

    def _emit_expr_Call(self, node: ast.Call) -> str:
        func = node.func
        func_name = self._emit_expr(func)
        args = ", ".join(self._emit_expr(a) for a in node.args)

        if isinstance(func, ast.Attribute):
            if func.attr == "append":
                obj = self._emit_expr(func.value)
                return f"append({obj}, {args})"
            if func.attr == "shape":
                obj = self._emit_expr(func.value)
                return f"{obj}.shape"
            if isinstance(func.value, ast.Name):
                obj = func.value.id
                method_name = func.attr
                if obj in self._known_classes:
                    return f"{obj}_{method_name}({args})"
                return f"{obj}_{method_name}({args})"

        builtin_map = {
            "print": "print",
            "len": "len",
            "range": "range",
            "isinstance": "isinstance",
            "int": "Int",
            "float": "Float",
            "sum": "sum",
            "max": "max",
            "min": "min",
            "abs": "abs",
            "sqrt": "math.sqrt",
            "exp": "math.exp",
            "log": "math.log",
        }

        if func_name in builtin_map:
            func_name = builtin_map[func_name]

        return f"{func_name}({args})"

    def _emit_expr_Subscript(self, node: ast.Subscript) -> str:
        value = self._emit_expr(node.value)
        sl = self._emit_expr(node.slice)
        return f"{value}[{sl}]"

    def _emit_expr_Attribute(self, node: ast.Attribute) -> str:
        value = self._emit_expr(node.value)
        if node.attr == "flat":
            return value
        return f"{value}.{node.attr}"

    def _emit_expr_List(self, node: ast.List) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"[{elts}]"

    def _emit_expr_Tuple(self, node: ast.Tuple) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"({elts})"

    def _emit_expr_Dict(self, node: ast.Dict) -> str:
        pairs = []
        for k, v in zip(node.keys, node.values):
            pairs.append(f"{self._emit_expr(k)}: {self._emit_expr(v)}")
        return f"{{{', '.join(pairs)}}}"

    def _emit_expr_ListComp(self, node: ast.ListComp) -> str:
        return "# TODO: ListComp"

    def _emit_expr_Set(self, node: ast.Set) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"{{{elts}}}"

    def _emit_expr_GeneratorExp(self, node: ast.GeneratorExp) -> str:
        return "# TODO: GeneratorExp"

    def _binop_to_mojo(self, op: ast.operator) -> str:
        mapping = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.LShift: "<<",
            ast.RShift: ">>",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
        }
        return mapping.get(type(op), "?")

    def _cmpop_to_mojo(self, op: ast.cmpop) -> str:
        mapping = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        return mapping.get(type(op), "==")
