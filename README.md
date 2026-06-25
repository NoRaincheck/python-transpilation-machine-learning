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
| Classes          | `class Point:`                    | `Point :: struct { ... }`            |
| Methods          | `p.distance()`                    | `Point_distance(&p)`                 |
| if/elif/else     | `if x > 0:`                       | `if (x > 0) {`                       |
| while loops      | `while n > 0:`                    | `while (n > 0) {`                    |
| for loops        | `for i in range(n):`              | `for i in 0..<n {`                   |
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
| `fib(40)`              | 0.001 ms | 0.000 ms | **2.3x**  |
| `sum_squares(1,000)`   | 0.025 ms | 0.002 ms | **12.1x** |
| `dot_product(100,000)` | 7.314 ms | 0.512 ms | **14.3x** |

**Average speedup: 9.6x**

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

A pure-Python reimplementation of key scikit-learn algorithms using `ndlib`,
designed to be transpiled to Odin for native performance.

### Implemented Algorithms (189 tests, all passing)

| Category | Algorithms |
|----------|-----------|
| **Preprocessing** | StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder |
| **Linear Models** | LinearRegression, Ridge, LogisticRegression, SGDClassifier, Perceptron |
| **Naive Bayes** | GaussianNB |
| **Neighbors** | KNeighborsClassifier, KNeighborsRegressor |
| **Clustering** | KMeans (with k-means++ init) |
| **Decomposition** | PCA (power iteration) |
| **Tree-Based** | DecisionTreeClassifier, DecisionTreeRegressor |
| **Ensemble** | RandomForestClassifier/Regressor, GradientBoostingClassifier/Regressor |
| **SVM** | SVC, LinearSVC |
| **Metrics** | accuracy_score, mean_squared_error, mean_absolute_error, r2_score, confusion_matrix, log_loss |
| **Model Selection** | train_test_split, KFold, cross_val_score |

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

### Benchmark: Pure Python vs scikit-learn (N=1,000)

Performance comparison of the pure-Python implementation vs scikit-learn's
Cython-optimized version. Both run on CPU.

| Algorithm | Ours (ms) | scikit-learn (ms) | Ratio |
|-----------|----------:|-------------------:|------:|
| StandardScaler | 0.10 | 0.32 | **0.3x** (faster) |
| MinMaxScaler | 0.08 | 0.17 | **0.4x** (faster) |
| KNeighborsClassifier | 0.18 | 0.40 | **0.4x** (faster) |
| LabelEncoder | 0.44 | 0.08 | 5.3x slower |
| Perceptron | 35.77 | 0.72 | 49.5x slower |
| GaussianNB | 10.89 | 0.41 | 26.5x slower |
| KMeans | 666.29 | 9.84 | 67.7x slower |
| PCA | 44.96 | 0.30 | 151.7x slower |
| LogisticRegression | 189.88 | 1.46 | 130.2x slower |
| SGDClassifier | 185.61 | 1.54 | 120.3x slower |
| LinearSVC | 359.14 | 0.78 | 457.9x slower |
| Ridge | 734.73 | 0.51 | 1,454x slower |
| LinearRegression | 708.46 | 0.41 | 1,740x slower |
| DecisionTreeRegressor | 6,518 | 2.55 | 2,554x slower |
| DecisionTreeClassifier | 8,882 | 3.35 | 2,655x slower |

**Key findings:**

- **Scalers + KNN are faster** in pure Python for N=1,000 — scikit-learn has import
  and validation overhead that dominates at small sizes
- **Linear models are 50-1,700x slower** — pure-Python element-wise loops vs
  Cython BLAS calls
- **Tree-based models are 2,500x+ slower** — recursive tree building in Python
  vs optimized C implementations
- **Ensemble methods** (RandomForest, GradientBoosting) are too slow to benchmark
  in pure Python (would take minutes for N=500)

**After transpilation to Odin:** the nested loops in these algorithms become native
machine code, expected to close the gap significantly (based on existing benchmarks
showing 10-15x speedup for loop-heavy code).

## Requirements

- Python >= 3.14
- [Odin compiler](https://odin-lang.org/) in PATH
- numpy (for ndlib Python fallback)

## License

MIT
