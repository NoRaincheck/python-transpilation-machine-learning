# Nidhogg

Transpile a subset of typed Python to Odin, then execute it as a native shared library from Python.

Write Python, run Odin. Get native performance with Python ergonomics.

## Quick Start

```bash
# Install
uv sync

# Transpile Python to Odin
uv run nidhogg transpile my_module.py -o my_module.odin

# Build to shared library
uv run nidhogg build my_module.py

# Transpile, build, and run
uv run nidhogg run my_module.py
```

## How It Works

```
Python source (.py)
    │
    ▼  [nidhogg transpile]
Odin source (.odin)
    │
    ▼  [odin build -build-mode:shared]
Shared library (.dylib / .so)
    │
    ▼  [ctypes.CDLL]
Python runtime
```

Write a Python function:

```python
import ndlib

def matmul(a: ndlib.NdArray, b: ndlib.NdArray) -> ndlib.NdArray:
    return a @ b

def relu(x: ndlib.NdArray) -> ndlib.NdArray:
    zeros = ndlib.zeros(x.shape)
    return ndlib.maximum(x, zeros)
```

Nidhogg transpiles it to native Odin:

```odin
import "nidhogg_runtime"
import "nidhogg_runtime:tensor"

@(export)
matmul :: proc(a, b: nidhogg_runtime.NdArray(f32)) -> nidhogg_runtime.NdArray(f32) {
    return tensor.matmul_f32(a, b)
}

@(export)
relu :: proc(x: nidhogg_runtime.NdArray(f32)) -> nidhogg_runtime.NdArray(f32) {
    zeros := tensor.zeros_f32(x.shape)
    return tensor.maximum_f32(x, zeros)
}
```

## Supported Python Subset

| Feature          | Example                           | Odin Output                          |
| ---------------- | --------------------------------- | ------------------------------------ |
| Typed functions  | `def add(a: int, b: int) -> int:` | `add :: proc(a: i32, b: i32) -> i32` |
| Recursive calls  | `def fib(n): return fib(n-1)+...` | Forward declarations emitted         |
| Nullable types   | `node: TreeNode \| None`          | `node: ^TreeNode`                    |
| Classes          | `class Point:`                    | `Point :: struct { ... }`            |
| Methods          | `p.distance()`                    | `Point_distance(&p)`                 |
| if/elif/else     | `if x > 0:`                       | `if (x > 0) {`                       |
| while loops      | `while n > 0:`                    | `while (n > 0) {`                    |
| for loops        | `for i in range(n):`              | `for i in 0..<n {`                   |
| for + enumerate  | `for i, v in enumerate(x):`       | Index-based loop                     |
| Arithmetic       | `a + b * c`                       | `(a + (b * c))`                      |
| Boolean ops      | `a and b`                         | `(a && b)`                           |
| Augmented assign | `x += 1`                          | `x += 1`                             |
| List literals    | `[1, 2, 3]`                       | `{ 1, 2, 3 }`                        |
| Print            | `print(x)`                        | `fmt.println(x)`                     |

**Type mapping:**

| Python    | Odin         | Default          |
| --------- | ------------ | ---------------- |
| `int`     | `i32`        | `int` -> `i32`   |
| `float`   | `f32`        | `float` -> `f32` |
| `bool`    | `b8`         |                  |
| `str`     | `cstring`    |                  |
| `list[T]` | `[dynamic]T` |                  |
| ndarray   | `NdArray(T)` | via ndlib        |

## Benchmarks

Performance comparison between pure Python and Nidhogg-transpiled Odin.

### Setup

```bash
# Run benchmarks
uv run python benchmarks/benchmark.py
```

### Results

All correctness checks pass (fib values match, dot product within f32 precision).

| Benchmark              | Python   | Odin     | Speedup   |
| ---------------------- | -------- | -------- | --------- |
| `fib(40)`              | 0.001 ms | 0.000 ms | **2.1x**  |
| `sum_squares(1,000)`   | 0.032 ms | 0.003 ms | **12.1x** |
| `dot_product(100,000)` | 7.204 ms | 0.507 ms | **14.2x** |

**Average speedup: 9.5x**

> Note: `dot_product` shows a tiny precision difference between Python (f64) and Odin (f32) due to the default type
> mapping. This is expected and can be configured via `--float-type f64`.

### Benchmark Methodology

- **fib(40)**: Iterative Fibonacci, measures loop + integer arithmetic
- **sum_squares(1K)**: Sum of squares, measures tight integer loop
- **dot_product(100K)**: Element-wise float multiply + accumulate, measures float arithmetic + loop overhead
- Each benchmark runs N iterations, reports average time per call
- Odin functions are compiled as `@(export)` shared library, loaded via `ctypes.CDLL`

### Why the Speedup?

1. **No interpreter overhead**: Odin compiles to native machine code; Python interprets bytecode
2. **No GIL**: Odin shared library runs outside the Python GIL
3. **Typed at compile time**: No dynamic dispatch or type checking at runtime
4. **Optimizable**: The Odin compiler can apply standard optimizations (inlining, loop unrolling)

## What is NOT Supported

Nidhogg intentionally covers a **minimal subset** of Python. The following are explicitly out of scope or not yet
implemented:

### Not Implemented

| Category                  | Features                                                                 |
| ------------------------- | ------------------------------------------------------------------------ |
| **Exception handling**    | `try`/`except`/`finally`/`raise` — no exception model in Odin            |
| **Context managers**      | `with` statement — no RAII-style resource management                     |
| **Decorators**            | `@decorator` — pass-through only, no semantic meaning                    |
| **Comprehensions**        | List/dict/set comprehensions, generator expressions                      |
| **Closures**              | Nested functions that capture outer variables                            |
| **First-class functions** | Passing functions as arguments, `lambda`                                 |
| **Async/await**           | `async def`, `await`, `async for`, `async with`                          |
| **Generators**            | `yield`, `yield from`                                                    |
| **Pattern matching**      | `match`/`case` (Python 3.10+)                                            |
| **Global/nonlocal**       | `global` and `nonlocal` statements                                       |
| **Dynamic typing**        | Unannotated variables — type annotations required                        |
| **Duck typing**           | `isinstance` checks, `hasattr`, protocol-based polymorphism              |
| **Multiple inheritance**  | `class C(A, B)` — single inheritance only                                |
| **Metaclasses**           | `__new__`, `__init_subclass__`, custom metaclasses                       |
| **Magic methods**         | `__add__`, `__mul__`, `__getitem__`, `__len__`, etc. (beyond `__init__`) |
| **String formatting**     | f-strings, `.format()`, `%` formatting                                   |
| **Sets**                  | `set()` literals and operations                                          |
| **Slicing**               | `a[1:3]`, `a[::-1]` — basic indexing only                                |
| **Star unpacking**        | `*args`, `**kwargs`, `a, *b = [1,2,3]`                                   |
| **Walrus operator**       | `:=` (Python 3.8+)                                                       |
| **Assertions**            | `assert` statements                                                      |
| **Imports**               | `import`/`from ... import` — only `ndlib` is recognized                  |
| **Module system**         | Multi-file packages, `__init__.py` transpilation                         |
| **Type variables**        | Generics, `TypeVar`, `ParamSpec`                                         |
| **Type unions**           | `int                                                                     |
| **Forward references**    | `-> "ClassName"` string annotations                                      |

### Limitations

| Issue                    | Description                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| **i32/f32 defaults**     | Python `int` maps to `i32` (max ~2.1 billion). Use `i64` explicitly for larger values.    |
| **f32 precision**        | `float` maps to `f32` (7 decimal digits). Use `f64` for double precision.                 |
| **No error propagation** | Odin has no exceptions. Errors must be handled via return values or `panic`.              |
| **Single-threaded**      | No asyncio, no threading model. Odin procs run sequentially unless manually parallelized. |
| **No reflection**        | No runtime type introspection beyond `isinstance` (which maps to Odin's type system).     |
| **Library calls**        | Cannot call arbitrary Python libraries from transpiled code. Only `ndlib` is supported.   |

### What This Means

If your code uses any of the above, it will either:

- Fail to transpile (with a `// TODO: unhandled <NodeType>` comment in the output)
- Produce incorrect output

**The sweet spot**: Pure functions with type annotations, simple classes, loops, arithmetic, and ndarray operations.
This covers most ML/scientific computing code.

## Project Structure

```
src/nidhogg/
├── transpiler/        # Python AST -> Odin code
│   ├── parser.py      # ast.parse wrapper
│   ├── codegen.py     # AST -> Odin source
│   ├── type_map.py    # Python -> Odin type tables
│   └── type_inferrer.py  # Two-pass type inference
├── runtime/           # Odin runtime library
│   ├── core.odin      # NdArray, print, len, range
│   ├── tensor.odin    # Array ops, matmul, dot, mean, std, sort, etc.
│   ├── math.odin      # sqrt, sin, cos, exp, log
│   └── string.odin    # cstring helpers
├── builder/           # Odin compilation
│   ├── compiler.py    # Invokes odin build
│   └── cache.py       # SHA256 rebuild skip
├── bridge/            # Python <-> Odin interop
│   ├── loader.py      # ctypes.CDLL loading
│   ├── calling.py     # TranspiledModule wrapper
│   └── types.py       # NdArray ctypes bridge
├── ndlib/             # Python-side numpy-like API (25+ ops)
│   └── __init__.py    # array, zeros, mean, std, sort, transpose, etc.
├── sklearn/           # scikit-learn reimplementation (25 algorithms)
│   ├── base.py        # BaseEstimator, ClassifierMixin, RegressorMixin
│   ├── preprocessing.py  # StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
│   ├── linear_model.py   # LinearRegression, Ridge, LogisticRegression, SGD, Perceptron
│   ├── naive_bayes.py    # GaussianNB
│   ├── neighbors.py      # KNeighborsClassifier, KNeighborsRegressor
│   ├── cluster.py        # KMeans
│   ├── decomposition.py  # PCA
│   ├── tree.py           # DecisionTreeClassifier, DecisionTreeRegressor
│   ├── ensemble.py       # RandomForest, GradientBoosting
│   ├── svm.py            # SVC, LinearSVC
│   ├── metrics.py        # accuracy, MSE, MAE, R2, confusion_matrix, log_loss
│   └── model_selection.py  # train_test_split, KFold, cross_val_score
└── cli.py             # CLI: transpile, build, run
```

## scikit-learn Reimplementation

A pure-Python reimplementation of key scikit-learn algorithms using `ndlib`, designed to be transpiled to Odin for
native performance.

### Implemented Algorithms (193 tests, all passing)

| Category            | Algorithms                                                                                    |
| ------------------- | --------------------------------------------------------------------------------------------- |
| **Preprocessing**   | StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder                                     |
| **Linear Models**   | LinearRegression, Ridge, LogisticRegression, SGDClassifier, Perceptron                        |
| **Naive Bayes**     | GaussianNB                                                                                    |
| **Neighbors**       | KNeighborsClassifier, KNeighborsRegressor                                                     |
| **Clustering**      | KMeans (with k-means++ init)                                                                  |
| **Decomposition**   | PCA (power iteration)                                                                         |
| **Tree-Based**      | DecisionTreeClassifier, DecisionTreeRegressor                                                 |
| **Ensemble**        | RandomForestClassifier/Regressor, GradientBoostingClassifier/Regressor                        |
| **SVM**             | SVC, LinearSVC                                                                                |
| **Metrics**         | accuracy_score, mean_squared_error, mean_absolute_error, r2_score, confusion_matrix, log_loss |
| **Model Selection** | train_test_split, KFold, cross_val_score                                                      |

### Usage

```python
from nidhogg.sklearn.linear_model import LogisticRegression
from nidhogg.sklearn.preprocessing import StandardScaler
from nidhogg.ndlib import array

# Data as NdArrays
X = array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
y = array([0.0, 0.0, 1.0, 1.0])

# Preprocessing
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Training
model = LogisticRegression(lr=0.1, n_iter=100)
model.fit(X_scaled, y)

# Prediction
predictions = model.predict(X_scaled)
```

### Benchmark: Pure Python vs Odin Transpilation vs scikit-learn

Three-way performance comparison of core ML operations. "Python" is the pure-Python reimplementation, "Odin" is the same
code transpiled to native via Nidhogg, and "sklearn" is scikit-learn's C/Cython implementation.

```bash
uv run python benchmarks/benchmark_three_way.py
```

| Benchmark                         |    Python |     Odin | sklearn | Odin vs Python |    sklearn vs Odin    |
| --------------------------------- | --------: | -------: | ------: | :------------: | :-------------------: |
| dot_product(100K)                 |   14.31ms |   0.50ms |  0.00ms | **29x** faster |      126x faster      |
| euclidean_distance(100K)          |   18.81ms |   0.53ms |  0.04ms | **36x** faster |      13x faster       |
| matrix_vector_multiply(1Kx100)    |   14.72ms |   0.49ms |  0.02ms | **30x** faster |      25x faster       |
| sgd_linear_fit(1Kx10, 100 iter)   |  394.33ms |   6.85ms |  0.34ms | **58x** faster |      20x faster       |
| knn_classify(500 train, 100 test) |   94.90ms |   2.66ms |  1.43ms | **36x** faster |      1.9x faster      |
| kmeans_assign(1Kx10, k=5)         |    9.03ms |   0.26ms |  3.35ms | **35x** faster | 0.1x (sklearn slower) |
| pca_transform(1Kx50→10)           |  118.54ms |   2.42ms |  0.14ms | **49x** faster |      17x faster       |
| **TOTAL**                         | **665ms** | **14ms** | **5ms** | **49x faster** |    **2.6x faster**    |

**Summary:**

- **Odin transpilation is ~49x faster than pure Python** — native loops eliminate interpreter overhead
- **sklearn is ~2.6x faster than Odin** — uses BLAS, SIMD, and multi-threading
- **sklearn is ~125x faster than pure Python** — combined benefit of C + optimized algorithms
- **KMeans is faster in Odin than sklearn** — sklearn has higher per-call overhead at N=1,000

**Why the Odin speedup?**

1. **No interpreter overhead**: Odin compiles to native machine code; Python interprets bytecode
2. **No GIL**: Odin shared library runs outside the Python GIL
3. **Typed at compile time**: No dynamic dispatch or type checking at runtime
4. **Optimizable**: The Odin compiler applies inlining, loop unrolling, and register allocation

**Why is sklearn still faster?**

1. **BLAS libraries**: sklearn calls optimized matrix routines (OpenBLAS, MKL)
2. **SIMD**: sklearn uses vectorized instructions (AVX2/NEON) for element-wise ops
3. **Multi-threading**: sklearn parallelizes across CPU cores
4. **Cython**: Hot loops are compiled to C with manual optimization

### Tree & Ensemble: Estimated Three-Way Comparison

Based on the ~49x Odin transpilation speedup from numeric benchmarks:

| Algorithm                  |     Python | Est.Odin |  sklearn | Est.sk/Odin |
| -------------------------- | ---------: | -------: | -------: | ----------: |
| DecisionTreeClassifier     |    284.0ms |    5.8ms |    1.2ms |        0.2x |
| DecisionTreeRegressor      |    265.2ms |    5.4ms |    0.9ms |        0.2x |
| RandomForest (5 trees)     |    863.2ms |   17.6ms |    4.4ms |        0.3x |
| RandomForestRegressor (5)  |    886.1ms |   18.1ms |    3.5ms |        0.2x |
| GradientBoosting (5 trees) |   1203.7ms |   24.6ms |    4.8ms |        0.2x |
| GradientBoostingRegressor  |   1200.1ms |   24.5ms |    3.0ms |        0.1x |
| **TOTAL**                  | **4702ms** | **96ms** | **18ms** |    **0.2x** |

**Summary:**

- **sklearn is ~265x faster than pure Python** for tree models — Cython-compiled tree traversal
- **Odin transpilation would be ~49x faster than Python** — based on numeric operation benchmarks
- **sklearn would still be ~0.2x the speed of Odin** (5x faster) — BLAS, SIMD, and optimized C internals
- **Tree models are the hardest to match** — sklearn uses histogram-based splitting and cache-optimized traversal

**Why the large gap?**

1. **Cython-compiled trees**: sklearn's tree implementation is fully compiled to C
2. **Optimized split finding**: sklearn uses histogram-based splitting and bitwise operations
3. **Cache-efficient traversal**: Compiled tree nodes are cache-friendly
4. **Multi-threading**: RandomForest parallelizes tree building across CPU cores
5. **Interpreter overhead**: Pure Python has ~50-100x overhead per operation vs native code

## Requirements

- Python >= 3.14
- [Odin compiler](https://odin-lang.org/) in PATH
- numpy (for ndlib Python fallback)

## License

MIT
