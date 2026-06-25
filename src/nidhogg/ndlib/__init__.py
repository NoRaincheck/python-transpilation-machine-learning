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


def minimum(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.minimum(a.data, b.data))


def add(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.add(a.data, b.data))


def subtract(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.subtract(a.data, b.data))


def multiply(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.multiply(a.data, b.data))


def divide(a: NdArray, b: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.divide(a.data, b.data))


def transpose(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.transpose(a.data))


def reshape(a: NdArray, shape: tuple[int, ...]) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.reshape(a.data, shape))


def flatten(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(a.data.flatten())


def concatenate(arrays: list[NdArray]) -> NdArray:
    import numpy as np

    data_list = [a.data for a in arrays]
    return NdArray.from_numpy(np.concatenate(data_list))


def vstack(arrays: list[NdArray]) -> NdArray:
    import numpy as np

    data_list = [a.data for a in arrays]
    return NdArray.from_numpy(np.vstack(data_list))


def hstack(arrays: list[NdArray]) -> NdArray:
    import numpy as np

    data_list = [a.data for a in arrays]
    return NdArray.from_numpy(np.hstack(data_list))


def sum(a: NdArray) -> float:
    import numpy as np

    return float(np.sum(a.data))


def mean(a: NdArray) -> float:
    import numpy as np

    return float(np.mean(a.data))


def var(a: NdArray) -> float:
    import numpy as np

    return float(np.var(a.data))


def std(a: NdArray) -> float:
    import numpy as np

    return float(np.std(a.data))


def argmax(a: NdArray) -> int:
    import numpy as np

    return int(np.argmax(a.data))


def argmin(a: NdArray) -> int:
    import numpy as np

    return int(np.argmin(a.data))


def abs(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.abs(a.data))


def sqrt(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.sqrt(a.data))


def exp(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.exp(a.data))


def log(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.log(a.data))


def clip(a: NdArray, lo: float, hi: float) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.clip(a.data, lo, hi))


def where(cond: NdArray, x: NdArray, y: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.where(cond.data, x.data, y.data))


def sort(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.sort(a.data))


def argsort(a: NdArray) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.argsort(a.data).astype(np.float32))


def linspace(start: float, stop: float, num: int) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.linspace(start, stop, num).astype(np.float32))


def arange(start: float, stop: float, step: float) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.arange(start, stop, step).astype(np.float32))


def random_uniform(n: int) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.random.uniform(0.0, 1.0, n).astype(np.float32))


def random_normal(n: int) -> NdArray:
    import numpy as np

    return NdArray.from_numpy(np.random.normal(0.0, 1.0, n).astype(np.float32))
