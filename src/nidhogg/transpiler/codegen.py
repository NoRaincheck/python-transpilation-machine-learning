from __future__ import annotations

import ast

from .type_inferrer import TypeInferrer
from .type_map import python_type_annotation_to_odin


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

        pkg_name = self.source_file.removesuffix(".py").replace("-", "_").replace(".", "_")
        self.lines.append(f"package {pkg_name}\n")

        self._process_imports(tree)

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
            self._emit('import "nidhogg_runtime"')
            self._emit('import "nidhogg_runtime:tensor"')
            self._emit("")
            self._has_ndlib = True
        else:
            self._has_ndlib = False

        self._emit('import "core:fmt"')
        self._emit("")

    def _emit_function(self, node: ast.FunctionDef) -> None:
        self._declared_vars = set()
        name = node.name
        for arg in node.args.args:
            self._declared_vars.add(arg.arg)
        params = self._emit_params(node.args)
        return_type = self._emit_return_type(node.returns)
        if name != "main":
            self._emit(f"@(export)")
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
        params = self._emit_method_params(node.args, class_name)
        return_type = self._emit_return_type(node.returns)
        self._emit(f"{name} :: proc({params}){return_type} {{")
        self.indent_level += 1
        for stmt in node.body:
            self._emit_stmt(stmt)
        self.indent_level -= 1
        self._emit("}")
        self._emit("")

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
        for target in node.targets:
            if isinstance(target, ast.Name):
                val = self._emit_expr(node.value)
                op = "=" if target.id in self._declared_vars else ":="
                self._emit(f"{target.id} {op} {val}")
                self._declared_vars.add(target.id)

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
        return name_map.get(node.id, node.id)

    def _emit_expr_BinOp(self, node: ast.BinOp) -> str:
        left = self._emit_expr(node.left)
        right = self._emit_expr(node.right)
        if isinstance(node.op, ast.MatMult):
            return f"tensor.matmul_f32({left}, {right})"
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
                return f"tensor.dot_f32({obj}, {args})"
            if func.attr == "matmul":
                obj = self._emit_expr(func.value)
                return f"tensor.matmul_f32({obj}, {args})"
            if isinstance(func.value, ast.Name):
                obj = func.value.id
                method_name = func.attr
                if obj == "ndlib" or obj in self._numpy_aliases:
                    builtin_map_local = {
                        "array": "tensor.array_f32",
                        "zeros": "tensor.zeros_f32",
                        "ones": "tensor.ones_f32",
                        "matmul": "tensor.matmul_f32",
                        "dot": "tensor.dot_f32",
                        "maximum": "tensor.maximum_f32",
                        "minimum": "tensor.minimum_f32",
                        "add": "tensor.add_f32",
                        "subtract": "tensor.sub_f32",
                        "multiply": "tensor.mul_f32",
                        "divide": "tensor.div_f32",
                        "transpose": "tensor.transpose_f32",
                        "reshape": "tensor.reshape_f32",
                        "flatten": "tensor.flatten_f32",
                        "sum": "tensor.sum_f32",
                        "mean": "tensor.mean_f32",
                        "var": "tensor.var_f32",
                        "std": "tensor.std_f32",
                        "argmax": "tensor.argmax_f32",
                        "argmin": "tensor.argmin_f32",
                        "abs": "tensor.abs_f32",
                        "sqrt": "tensor.sqrt_f32",
                        "exp": "tensor.exp_f32",
                        "log": "tensor.log_f32",
                        "clip": "tensor.clip_f32",
                        "where": "tensor.where_f32",
                        "sort": "tensor.sort_f32",
                        "argsort": "tensor.argsort_f32",
                        "linspace": "tensor.linspace_f32",
                        "arange": "tensor.arange_f32",
                        "random_uniform": "tensor.random_uniform_f32",
                        "random_normal": "tensor.random_normal_f32",
                    }
                    if method_name in builtin_map_local:
                        return f"{builtin_map_local[method_name]}({args})"
                if obj in self._known_classes:
                    return f"{obj}_{method_name}({args})"
                for cls_name in self._known_classes:
                    if self._class_has_method(cls_name, method_name):
                        return f"{cls_name}_{method_name}(&{obj}, {args})" if args else f"{cls_name}_{method_name}(&{obj})"
                return f"{obj}_{method_name}(&{obj}, {args})" if args else f"{obj}_{method_name}(&{obj})"

        builtin_map = {
            "print": "fmt.println",
            "len": "nidhogg_runtime.len",
            "range": "range_int",
            "enumerate": "enumerate",
            "zip": "zip",
            "isinstance": "nidhogg_runtime.isinstance",
            "int": "i32",
            "float": "f32",
            "array": "tensor.array_f32",
            "zeros": "tensor.zeros_f32",
            "ones": "tensor.ones_f32",
            "matmul": "tensor.matmul_f32",
            "dot": "tensor.dot_f32",
            "maximum": "tensor.maximum_f32",
            "minimum": "tensor.minimum_f32",
            "add": "tensor.add_f32",
            "subtract": "tensor.sub_f32",
            "multiply": "tensor.mul_f32",
            "divide": "tensor.div_f32",
            "transpose": "tensor.transpose_f32",
            "reshape": "tensor.reshape_f32",
            "flatten": "tensor.flatten_f32",
            "sum": "tensor.sum_f32",
            "mean": "tensor.mean_f32",
            "var": "tensor.var_f32",
            "std": "tensor.std_f32",
            "argmax": "tensor.argmax_f32",
            "argmin": "tensor.argmin_f32",
            "abs": "tensor.abs_f32",
            "sqrt": "tensor.sqrt_f32",
            "exp": "tensor.exp_f32",
            "log": "tensor.log_f32",
            "clip": "tensor.clip_f32",
            "where": "tensor.where_f32",
            "sort": "tensor.sort_f32",
            "argsort": "tensor.argsort_f32",
            "linspace": "tensor.linspace_f32",
            "arange": "tensor.arange_f32",
            "random_uniform": "tensor.random_uniform_f32",
            "random_normal": "tensor.random_normal_f32",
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
        return f"{value}.{node.attr}"

    def _emit_expr_NameConstant(self, node: ast.NameConstant) -> str:
        if node.value is True:
            return "true"
        if node.value is False:
            return "false"
        return "nil"

    def _emit_expr_List(self, node: ast.List) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"{{ {elts} }}"

    def _emit_expr_Tuple(self, node: ast.Tuple) -> str:
        elts = ", ".join(self._emit_expr(e) for e in node.elts)
        return f"{{ {elts} }}"

    def _emit_expr_Dict(self, node: ast.Dict) -> str:
        pairs = []
        for k, v in zip(node.keys, node.vals):
            pairs.append(f"{self._emit_expr(k)}: {self._emit_expr(v)}")
        return "{ " + ", ".join(pairs) + " }"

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
