"""Beerus: Zig runtime for Nidhogg transpilation.

Provides ctypes-based loading of Zig shared libraries compiled from
the beerus runtime, offering an alternative to the Odin backend.
"""
import ctypes
import os
import subprocess


def _build_zig_lib(zig_source: str, output: str) -> str:
    """Compile a Zig source file to a shared library."""
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", output)
    if not os.path.exists(lib_path):
        subprocess.run([
            "zig", "build-lib", zig_source,
            "-dynamic", "-OReleaseFast",
            f"-femit-bin={os.path.abspath(lib_path)}",
        ], check=True)
    return lib_path


def load_library(name: str) -> ctypes.CDLL:
    """Load a beerus shared library by name."""
    bench_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks")
    lib_path = os.path.join(bench_dir, f"{name}_zig.dylib")
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Zig library not found: {lib_path}\n"
            f"Build it first: zig build-lib benchmarks/{name}.zig -dynamic -OReleaseFast "
            f"-femit-bin=benchmarks/{name}_zig.dylib"
        )
    return ctypes.CDLL(lib_path)


__all__ = ["load_library", "_build_zig_lib"]
