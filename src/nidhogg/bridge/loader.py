import ctypes
from pathlib import Path


class SharedLibraryLoader:
    def __init__(self):
        self._loaded: dict[Path, ctypes.CDLL] = {}

    def load(self, lib_path: Path) -> ctypes.CDLL:
        if lib_path in self._loaded:
            return self._loaded[lib_path]
        lib = ctypes.CDLL(str(lib_path))
        self._loaded[lib_path] = lib
        return lib

    def get_function(self, lib: ctypes.CDLL, name: str, argtypes, restype):
        func = getattr(lib, name)
        func.argtypes = argtypes
        func.restype = restype
        return func
