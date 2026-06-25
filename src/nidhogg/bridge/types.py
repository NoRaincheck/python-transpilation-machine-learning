from dataclasses import dataclass

import numpy as np


@dataclass
class NdArray:
    data: np.ndarray
    shape: tuple[int, ...]
    dtype: str

    @classmethod
    def from_numpy(cls, arr: np.ndarray) -> "NdArray":
        dtype_map = {
            np.float32: "f32",
            np.float64: "f64",
            np.int32: "i32",
            np.int64: "i64",
            np.bool_: "b8",
        }
        dtype_str = dtype_map.get(arr.dtype, "f32")
        arr = arr.astype(np.float32) if dtype_str == "f32" else arr
        return cls(data=arr, shape=arr.shape, dtype=dtype_str)

    def to_flat(self) -> tuple[np.ndarray, np.ndarray]:
        flat = np.ascontiguousarray(self.data.ravel(), dtype=np.float32)
        shape = np.array(self.shape, dtype=np.int32)
        return flat, shape
