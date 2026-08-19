"""Mojo module loader - builds and imports Mojo modules at runtime."""
import importlib
import os
import subprocess
import sys
from pathlib import Path


class MojoModule:
    """Wrapper for a Mojo module loaded via mojo.importer."""

    def __init__(self, module_name: str, mojo_source_path: Path, build_dir: Path):
        self.module_name = module_name
        self.mojo_source_path = mojo_source_path
        self.build_dir = build_dir
        self._lib_path = build_dir / f"{module_name}.so"
        self._module = None

    def _build(self):
        """Compile the Mojo source to a shared library."""
        if not self._lib_path.exists() or (
            self.mojo_source_path.exists()
            and self.mojo_source_path.stat().st_mtime > self._lib_path.stat().st_mtime
        ):
            print(f"  Building Mojo module: {self.mojo_source_path.name}")
            cmd = [
                "mojo", "build",
                str(self.mojo_source_path),
                "--emit", "shared-lib",
                "-o", str(self._lib_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Mojo build failed:\n{result.stderr}"
                )
            if not self._lib_path.exists():
                raise RuntimeError(f"Mojo build produced no output at {self._lib_path}")

    def _load(self):
        """Import the Mojo module from the pre-built shared library."""
        import mojo.importer

        # Load the pre-compiled .so directly
        lib_path_str = str(self._lib_path)
        spec = importlib.util.spec_from_file_location(
            self.module_name, lib_path_str
        )
        self._module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self._module)
        return self._module

    def __getattr__(self, name):
        if self._module is None:
            self._build()
            self._load()
        return getattr(self._module, name)

    def has_function(self, func_name: str) -> bool:
        if self._module is None:
            self._build()
            self._load()
        return hasattr(self._module, func_name)

    def call(self, func_name: str, *args):
        if self._module is None:
            self._build()
            self._load()
        func = getattr(self._module, func_name)
        return func(*args)
