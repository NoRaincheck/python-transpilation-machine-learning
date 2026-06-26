import sys
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="nidhogg",
        description="Python-to-Odin/Zig transpiler for ML/scientific computing",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_transpile = subparsers.add_parser("transpile", help="Transpile Python to Odin/Zig")
    p_transpile.add_argument("file", type=Path, help="Python file to transpile")
    p_transpile.add_argument("-o", "--output", type=Path, help="Output .odin/.zig file")
    p_transpile.add_argument("--target", choices=["odin", "zig"], default="odin", help="Target language (default: odin)")

    p_build = subparsers.add_parser("build", help="Transpile and compile to shared library")
    p_build.add_argument("file", type=Path, help="Python file to build")
    p_build.add_argument("-o", "--output", type=Path, help="Output .so/.dylib file")
    p_build.add_argument("--target", choices=["odin", "zig"], default="odin", help="Target language (default: odin)")

    p_run = subparsers.add_parser("run", help="Transpile, build, and run")
    p_run.add_argument("file", type=Path, help="Python file to run")
    p_run.add_argument("--target", choices=["odin", "zig"], default="odin", help="Target language (default: odin)")

    args = parser.parse_args()

    if args.command == "transpile":
        _cmd_transpile(args)
    elif args.command == "build":
        _cmd_build(args)
    elif args.command == "run":
        _cmd_run(args)


def _cmd_transpile(args):
    from .transpiler.parser import parse_file
    from .transpiler.codegen import OdinCodegen, ZigCodegen

    tree = parse_file(args.file)

    if args.target == "zig":
        codegen = ZigCodegen(source_file=args.file.name)
        source = codegen.generate(tree)
        output = args.output or args.file.with_suffix(".zig")
    else:
        codegen = OdinCodegen(source_file=args.file.name)
        source = codegen.generate(tree)
        output = args.output or args.file.with_suffix(".odin")

    output.write_text(source)
    print(f"Transpiled to {output}")


def _cmd_build(args):
    from .transpiler.parser import parse_file
    from .transpiler.codegen import OdinCodegen, ZigCodegen
    from .builder.compiler import OdinCompiler, ZigCompiler
    from .transpiler.errors import TranspileErrorCollection

    tree = parse_file(args.file)
    errors = TranspileErrorCollection()

    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    output = args.output or args.file.with_suffix(suffix)

    if args.target == "zig":
        codegen = ZigCodegen(source_file=args.file.name)
        source = codegen.generate(tree)
        compiler = ZigCompiler()
    else:
        codegen = OdinCodegen(source_file=args.file.name)
        source = codegen.generate(tree)
        compiler = OdinCompiler()

    result = compiler.compile_to_shared_lib(source, output, args.file.stem, errors)
    if result:
        print(f"Built to {output}")
    else:
        errors.raise_if_errors()


def _cmd_run(args):
    from .transpiler.parser import parse_file
    from .transpiler.codegen import OdinCodegen, ZigCodegen
    from .builder.compiler import OdinCompiler, ZigCompiler
    from .bridge.calling import TranspiledModule
    from .transpiler.errors import TranspileErrorCollection

    tree = parse_file(args.file)
    errors = TranspileErrorCollection()

    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = args.file.with_suffix(suffix)

    if args.target == "zig":
        codegen = ZigCodegen(source_file=args.file.name)
        source = codegen.generate(tree)
        compiler = ZigCompiler()
    else:
        codegen = OdinCodegen(source_file=args.file.name)
        source = codegen.generate(tree)
        compiler = OdinCompiler()

    result = compiler.compile_to_shared_lib(source, lib_path, args.file.stem, errors)
    if not result:
        errors.raise_if_errors()

    module = TranspiledModule(lib_path)
    if module.has_function("main"):
        module.call("main")
    else:
        print("No main() function found in transpiled module")
