import ctypes
from pathlib import Path

from .loader import SharedLibraryLoader


class TranspiledModule:
    def __init__(self, lib_path: Path):
        self._loader = SharedLibraryLoader()
        self._lib = self._loader.load(lib_path)

    def call(self, func_name: str, *args):
        func = getattr(self._lib, func_name)
        return func(*args)

    def has_function(self, func_name: str) -> bool:
        try:
            getattr(self._lib, func_name)
            return True
        except AttributeError:
            return False
