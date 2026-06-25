import sys
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="nidhogg",
        description="Python-to-Odin transpiler for ML/scientific computing",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_transpile = subparsers.add_parser("transpile", help="Transpile Python to Odin")
    p_transpile.add_argument("file", type=Path, help="Python file to transpile")
    p_transpile.add_argument("-o", "--output", type=Path, help="Output .odin file")

    p_build = subparsers.add_parser("build", help="Transpile and compile to shared library")
    p_build.add_argument("file", type=Path, help="Python file to build")
    p_build.add_argument("-o", "--output", type=Path, help="Output .so/.dylib file")

    p_run = subparsers.add_parser("run", help="Transpile, build, and run")
    p_run.add_argument("file", type=Path, help="Python file to run")

    args = parser.parse_args()

    if args.command == "transpile":
        _cmd_transpile(args)
    elif args.command == "build":
        _cmd_build(args)
    elif args.command == "run":
        _cmd_run(args)


def _cmd_transpile(args):
    from .transpiler.parser import parse_file
    from .transpiler.codegen import OdinCodegen

    tree = parse_file(args.file)
    codegen = OdinCodegen(source_file=args.file.name)
    odin_source = codegen.generate(tree)

    output = args.output or args.file.with_suffix(".odin")
    output.write_text(odin_source)
    print(f"Transpiled to {output}")


def _cmd_build(args):
    from .transpiler.parser import parse_file
    from .transpiler.codegen import OdinCodegen
    from .builder.compiler import OdinCompiler
    from .transpiler.errors import TranspileErrorCollection

    tree = parse_file(args.file)
    codegen = OdinCodegen(source_file=args.file.name)
    odin_source = codegen.generate(tree)

    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    output = args.output or args.file.with_suffix(suffix)
    compiler = OdinCompiler()
    errors = TranspileErrorCollection()
    result = compiler.compile_to_shared_lib(odin_source, output, args.file.stem, errors)
    if result:
        print(f"Built to {output}")
    else:
        errors.raise_if_errors()


def _cmd_run(args):
    from .transpiler.parser import parse_file
    from .transpiler.codegen import OdinCodegen
    from .builder.compiler import OdinCompiler
    from .bridge.calling import TranspiledModule
    from .transpiler.errors import TranspileErrorCollection

    tree = parse_file(args.file)
    codegen = OdinCodegen(source_file=args.file.name)
    odin_source = codegen.generate(tree)

    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = args.file.with_suffix(suffix)
    compiler = OdinCompiler()
    errors = TranspileErrorCollection()
    result = compiler.compile_to_shared_lib(odin_source, lib_path, args.file.stem, errors)
    if not result:
        errors.raise_if_errors()

    module = TranspiledModule(lib_path)
    if module.has_function("main"):
        module.call("main")
    else:
        print("No main() function found in transpiled module")
