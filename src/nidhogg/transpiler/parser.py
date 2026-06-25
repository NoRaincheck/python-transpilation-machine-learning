import ast
from pathlib import Path


def parse_source(source: str, filename: str = "<string>") -> ast.Module:
    return ast.parse(source, filename=filename)


def parse_file(path: Path) -> ast.Module:
    return parse_source(path.read_text(), filename=str(path))


def get_top_level_functions(tree: ast.Module) -> list[ast.FunctionDef]:
    return [node for node in ast.iter_child_nodes(tree) if isinstance(node, ast.FunctionDef)]


def get_top_level_classes(tree: ast.Module) -> list[ast.ClassDef]:
    return [node for node in ast.iter_child_nodes(tree) if isinstance(node, ast.ClassDef)]


def get_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    return [
        node
        for node in ast.iter_child_nodes(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
