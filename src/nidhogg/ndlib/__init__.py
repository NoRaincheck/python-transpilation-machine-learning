from ..bridge.types import NdArray


def array(data) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.array(data, dtype=np.float32))


def zeros(shape: tuple[int, ...]) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.zeros(shape, dtype=np.float32))


def ones(shape: tuple[int, ...]) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.ones(shape, dtype=np.float32))


def matmul(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.matmul(a.data, b.data))


def dot(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.dot(a.data, b.data))


def maximum(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.maximum(a.data, b.data))
