# Nidhogg

Transpile a subset of typed Python to Odin, Zig, or Mojo, then execute it as a native shared library from Python.

## Goals

The goal of Nidhogg is to answer: **can we write Python and transpile it to get native performance that matches popular alternatives?**

Specifically:

1. **Write Python, get native speed** — by transpiling typed Python to Odin, Zig, or Mojo, we eliminate interpreter overhead and get performance comparable to hand-written native code
2. **Match popular libraries** — the benchmarks show that transpiled Python can approach or beat scikit-learn on certain workloads (KNN, KMeans), demonstrating that a Python-only workflow can compete with optimized C/Cython libraries
3. **Lower the barrier to performance** — since you're just writing Python, there's no need to learn a new language or rewrite existing code. The transpiler handles the compilation to native code automatically

The result: **Python ergonomics with native performance**. You write Python, Nidhogg makes it fast.

## Quick Start

```bash
# Install
uv sync

# Transpile Python to Odin (default)
uv run nidhogg transpile my_module.py -o my_module.odin

# Transpile Python to Zig
uv run nidhogg transpile my_module.py --target zig -o my_module.zig

# Transpile Python to Mojo (Python bindings)
uv run nidhogg transpile my_module.py --target mojo -o my_module.mojo

# Build to shared library
uv run nidhogg build my_module.py

# Build with Zig backend
uv run nidhogg build my_module.py --target zig

# Build with Mojo backend
uv run nidhogg build my_module.py --target mojo

# Transpile, build, and run
uv run nidhogg run my_module.py
```

## How It Works

```
Python source (.py)
    │
    ├─► [nidhogg transpile --target zig] ─► Zig source (.zig) ──► [zig build-lib] ─► .dylib ─► ctypes.CDLL
    │
    ├─► [nidhogg transpile --target odin] ─► Odin source (.odin) ─► [odin build] ─► .dylib ─► ctypes.CDLL
    │
    └─► [nidhogg transpile --target mojo] ─► Mojo source (.mojo) ─► [mojo build --emit shared-lib] ─► .so ─► Python import (mojo.importer)
```

**Odin/Zig** generate traditional shared libraries loaded via `ctypes.CDLL` with raw C function pointers.

**Mojo** generates Python extension modules using `PythonModuleBuilder` — functions accept and return `PythonObject`, providing seamless Python integration via `import mojo.importer`.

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

| Feature          | Example                           | Odin Output                          | Mojo Output                          |
| ---------------- | --------------------------------- | ------------------------------------ | ------------------------------------ |
| Typed functions  | `def add(a: int, b: int) -> int:` | `add :: proc(a: i32, b: i32) -> i32` | `def add(a: PythonObject, b: PythonObject)` |
| Recursive calls  | `def fib(n): return fib(n-1)+...` | Forward declarations emitted         | Auto-registered via PythonModuleBuilder |
| Nullable types   | `node: TreeNode \| None`          | `node: ^TreeNode`                    | `Optional[T]`                        |
| Classes          | `class Point:`                    | `Point :: struct { ... }`            | `struct Point:`                      |
| Methods          | `p.distance()`                    | `Point_distance(&p)`                 | Method on struct                     |
| if/elif/else     | `if x > 0:`                       | `if (x > 0) {`                       | `if x > 0:`                          |
| while loops      | `while n > 0:`                    | `while (n > 0) {`                    | `while n > 0:`                       |
| for loops        | `for i in range(n):`              | `for i in 0..<n {`                   | `for i in 0..<n:`                    |
| Arithmetic       | `a + b * c`                       | `(a + (b * c))`                      | `(a + (b * c))`                      |
| Boolean ops      | `a and b`                         | `(a && b)`                           | `(a and b)`                          |
| Augmented assign | `x += 1`                          | `x += 1`                             | `x += 1`                             |
| List literals    | `[1, 2, 3]`                       | `{ 1, 2, 3 }`                        | `[1, 2, 3]`                          |
| Print            | `print(x)`                        | `fmt.println(x)`                     | `print(x)`                           |

**Type mapping:**

| Python    | Odin         | Zig              | Mojo               | Default          |
| --------- | ------------ | ---------------- | ------------------ | ---------------- |
| `int`     | `i32`        | `i32`            | `Int`              | `int` -> `i32`   |
| `float`   | `f32`        | `f32`            | `Float`            | `float` -> `f32` |
| `bool`    | `b8`         | `bool`           | `Bool`             |                  |
| `str`     | `cstring`    | `[]const u8`     | `String`           |                  |
| `list[T]` | `[dynamic]T` | `[]const T`      | `List[T]`          |                  |
| ndarray   | `NdArray(T)` | `[*]f32`         | `Pointer[*]f32`    | via ndlib        |

## Benchmarks

Performance comparison between pure Python, Nidhogg-transpiled Odin, Zig (Beerus), and scikit-learn.

### Setup

```bash
# Basic benchmark (Python vs Odin)
uv run python benchmarks/benchmark.py

# Four-way benchmark (Python vs Odin vs Zig vs sklearn)
uv run python benchmarks/benchmark_four_way.py

# Five-way benchmark (Python vs Odin vs Zig vs Mojo vs sklearn)
uv run python benchmarks/benchmark_five_way.py

# Two-Mojo benchmark (Python vs Odin vs Zig vs Mojo[PythonObject] vs Mojo[native] vs sklearn)
uv run python benchmarks/benchmark_mojo_native.py
```

### Basic Results (fib/sum_squares/dot_product)

All correctness checks pass (fib values match, dot product within f32 precision).

| Benchmark              | Python   | Odin     | Zig      | Mojo     | Speedup (Zig) |
| ---------------------- | -------- | -------- | -------- | -------- | ------------- |
| `fib(40)`              | 0.001 ms | 0.000 ms | 0.000 ms | 0.000 ms | **2.7x**      |
| `sum_squares(1,000)`   | 0.031 ms | 0.002 ms | 0.000 ms | 0.000 ms | **101.7x**    |
| `dot_product(100,000)` | 5.425 ms | 0.500 ms | 0.094 ms | 0.124 ms | **57.8x**     |
| **TOTAL**              | 5.456 ms | 0.503 ms | 0.094 ms | 0.125 ms | **57.8x**     |

> Note: The Odin and Zig files are generated from the same Python source via
> `nidhogg transpile` and `nidhogg transpile --target zig`. The Mojo files are
> hand-written (the Mojo transpiler backend does not yet support `NdArray`
> parameters). Unlike the `sklearn_ops.mojo` kernels, `fib.mojo` operates purely
> on native Mojo values — no per-element `PythonObject` array access — so it
> runs at native speed (comparable to Zig).

### Benchmark Methodology

- **fib(40)**: Iterative Fibonacci, measures loop + integer arithmetic
- **sum_squares(1K)**: Sum of squares, measures tight integer loop
- **dot_product(100K)**: Element-wise float multiply + accumulate, measures float arithmetic + loop overhead
- Each benchmark runs N iterations, reports average time per call
- Native functions are compiled as shared libraries, loaded via `ctypes.CDLL`

> **Note on Mojo benchmark calling**: Unlike Odin and Zig (which compile to C-compatible `.dylib` files loaded via `ctypes.CDLL`), the Mojo benchmark compiles `.mojo` source to a Python extension `.so` via `mojo build --emit shared-lib`, then loads it with Python's `importlib`. The `benchmarks/mojo_loader.py` module handles lazy building and importing. Mojo functions accept and return `PythonObject` — numpy arrays are passed directly and indexed element-wise inside the Mojo code via `PythonObject` indexing, which adds per-element boxing/unboxing overhead compared to raw C pointers for Odin/Zig. That overhead is why the `sklearn_ops.mojo` kernels run at roughly pure-Python speed in the five-way benchmark, even though the Mojo code itself is compiled natively.

### Why the Speedup?

1. **No interpreter overhead**: Odin/Zig compile to native machine code; Python interprets bytecode
2. **No GIL**: Native shared libraries run outside the Python GIL
3. **Typed at compile time**: No dynamic dispatch or type checking at runtime
4. **Optimizable**: The Odin/Zig compilers apply inlining, loop unrolling, and register allocation
5. **Zig-specific**: LLVM backend enables auto-vectorization and aggressive optimization passes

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
├── transpiler/        # Python AST -> Odin/Zig/Mojo code
│   ├── parser.py      # ast.parse wrapper
│   ├── codegen.py     # AST -> Odin (OdinCodegen) / Zig (ZigCodegen) / Mojo (MojoCodegen) source
│   ├── type_map.py    # Python -> Odin/Zig/Mojo type tables
│   └── type_inferrer.py  # Two-pass type inference
├── runtime/           # Odin runtime library
│   ├── core.odin      # NdArray, print, len, range
│   ├── tensor.odin    # Array ops, matmul, dot, mean, std, sort, etc.
│   ├── math.odin      # sqrt, sin, cos, exp, log
│   └── string.odin    # cstring helpers
├── builder/           # Compilation (Odin, Zig, and Mojo)
│   ├── compiler.py    # OdinCompiler + ZigCompiler + MojoCompiler
│   └── cache.py       # SHA256 rebuild skip
├── bridge/            # Python <-> native interop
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
└── cli.py             # CLI: transpile [--target zig], build, run
src/beerus/
└── runtime/           # Zig runtime library (full parity with Odin)
    ├── core.zig       # NdArray type, strides, range, print
    ├── tensor.zig     # 28 tensor ops
    ├── math.zig       # sqrt, sin, cos, exp, log, pow, floor, ceil
    ├── string.zig     # concat, len, eq
    └── build.zig      # Zig build configuration
benchmarks/
├── sklearn_ops.py     # Python source (transpiled to Odin and Zig)
├── sklearn_ops.odin   # Generated by: nidhogg transpile sklearn_ops.py
├── sklearn_ops.zig    # Generated by: nidhogg transpile --target zig sklearn_ops.py
├── sklearn_ops.mojo   # Hand-written (Mojo transpiler backend is WIP); PythonObject-indexed kernels
├── sklearn_ops_native.mojo  # Hand-written; same kernels over raw f32 pointers (native-speed integration)
├── fib.py             # Python source
├── fib.odin           # Generated by: nidhogg transpile fib.py
├── fib.zig            # Generated by: nidhogg transpile --target zig fib.py
├── fib.mojo           # Hand-written (Mojo transpiler backend is WIP)
├── benchmark.py       # Basic benchmark (Python vs Odin)
├── benchmark_four_way.py  # Four-way benchmark (Python vs Odin vs Zig vs sklearn)
├── benchmark_five_way.py  # Five-way benchmark (Python vs Odin vs Zig vs Mojo vs sklearn)
└── benchmark_mojo_native.py  # Python vs Odin vs Zig vs Mojo[PythonObject] vs Mojo[native] vs sklearn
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

### Five-Way Benchmark: Python vs Odin vs Zig vs Mojo vs scikit-learn

Performance comparison of core ML operations across all five backends. "Python" is the pure-Python reimplementation,
"Odin" is Nidhogg-transpiled native, "Zig" is transpiled from the same Python source via
`nidhogg transpile --target zig`, "Mojo" uses hand-written kernels (Python bindings; the Mojo transpiler backend does
not yet support `NdArray` parameters), and "sklearn" is scikit-learn's C/Cython. All kernels are arithmetic-identical
to the transpiled Odin/Zig code (same `f32` accumulators, same loop structure).

```bash
uv run python benchmarks/benchmark_five_way.py
```

| Benchmark                         |       Python |        Odin |        Zig |      Mojo |    sklearn |  Mojo vs Python  |   Zig vs Python  |   Odin vs Python  |  sklearn vs Zig   |
| --------------------------------- | -----------: | ----------: | ---------: | --------: | ---------: | :--------------: | :--------------: | :----------------: | :---------------: |
| dot_product(100K)                 |      14.55ms |      0.51ms |     0.10ms |    16.86ms |     0.00ms |      0.9x slower |    **152x** faster |     **28x** faster |     24x faster    |
| euclidean_distance(100K)          |      19.03ms |      0.52ms |     0.10ms |    16.86ms |     0.04ms |      1.1x slower |    **197x** faster |     **37x** faster |      2.3x faster  |
| matrix_vector_multiply(1Kx100)    |      14.83ms |      0.51ms |     0.06ms |    16.75ms |     0.01ms |      0.9x slower |    **243x** faster |     **29x** faster |      6.9x faster  |
| sgd_linear_fit(1Kx10, 100 iter)   |     233.00ms |      7.00ms |     2.36ms |   428.28ms |     0.35ms |      0.5x slower |     **99x** faster |     **33x** faster |      6.8x faster  |
| knn_classify(500 train, 100 test) |      95.76ms |      2.64ms |     0.21ms |    85.59ms |     1.39ms |      1.1x slower |    **458x** faster |     **36x** faster | 0.2x (Zig faster) |
| kmeans_assign(1Kx10, k=5)         |       9.16ms |      0.30ms |     0.02ms |     8.26ms |     3.13ms |      1.1x slower |    **423x** faster |     **31x** faster | 0.0x (Zig faster) |
| pca_transform(1Kx50→10)           |     118.94ms |      2.43ms |     0.26ms |   123.74ms |     0.07ms |      1.0x slower |    **456x** faster |     **49x** faster |      3.7x faster  |
| **TOTAL**                         | **505.28ms** | **13.90ms** | **3.10ms** | **696.34ms** | **4.99ms** |      0.7x slower |    **163x** faster |     **36x** faster | 0.6x (Zig faster) |

**Summary:**

- **Zig is the fastest transpiled backend** — ~163x faster than pure Python and ~4.5x faster than Odin
- **Mojo (PythonObject-bound kernels) runs at roughly pure-Python speed** — ~0.7x overall. Each `py_arr[i]` element access boxes/unboxes through the Python interpreter, which dominates runtime and negates native compilation speed
- **The Mojo slowness is I/O overhead, not the compiler** — `fib.mojo`, which operates on native Mojo values with no per-element array access, matches Zig speed in the Basic Results table
- **Zig beats sklearn on 2 of 7 benchmarks** (knn, kmeans) — lower per-call overhead on non-BLAS workloads
- **sklearn wins on dense linear algebra** (dot, matvec, pca) via BLAS/SIMD, but loses on the full-suite total because the fitted estimators incur Python/C bridge overhead at these sizes
- **Zig is ~4.5x faster than Odin** — LLVM backend + ReleaseFast optimizations

**Why is Zig faster than Odin?**

1. **LLVM backend**: Zig uses LLVM for optimization (inlining, vectorization, register allocation)
2. **ReleaseFast**: Zig's `-OReleaseFast` enables aggressive optimizations including auto-vectorization
3. **Smaller runtime**: Zig has less runtime overhead than Odin's garbage-collected dynamic arrays
4. **Tighter codegen**: Zig's explicit control flow generates more predictable machine code

**Why does sklearn still win on some benchmarks?**

1. **BLAS libraries**: sklearn calls optimized matrix routines (OpenBLAS, MKL) for dot/matmul
2. **SIMD**: sklearn uses vectorized instructions (AVX2/NEON) via BLAS
3. **Multi-threading**: sklearn parallelizes across CPU cores for large matrix operations
4. **Cython**: Hot loops are compiled to C with manual optimization

### Two Ways to Integrate Mojo with Python

The `sklearn_ops.mojo` kernels (above) index numpy arrays **element-wise through `PythonObject`** (`py_arr[i]`), paying
per-element boxing/unboxing through the Python C API. That integration overhead dominates runtime — the compiled Mojo
code itself never gets a chance to run fast. The fix is to hand the kernels **native pointers** instead: the Mojo code
reads the array's raw `f32` data pointer via `__array_interface__["data"][0]` and does every access with native
`unsafe_load`/`unsafe_store`, with zero Python involvement in the hot loop.

`benchmarks/sklearn_ops.mojo` keeps the original `PythonObject`-indexed kernels (as a comparison point);
`benchmarks/sklearn_ops_native.mojo` is the same 7 kernels rewritten over raw `Pointer[Float32]` with
`Pointer[mut=True, Float32, MutAnyOrigin](unsafe_from_address=addr)`.

```bash
uv run python benchmarks/benchmark_mojo_native.py
```

| Benchmark                         |       Python |        Odin |        Zig | Mojo(PythonObject) | Mojo(native) |   sklearn | native/pyobj |
| --------------------------------- | -----------: | ----------: | ---------: | -----------------: | -----------: | --------: | -----------: |
| dot_product(100K)                 |      14.30ms |      0.51ms |     0.10ms |            17.04ms |      0.129ms |    0.00ms |      **132x** |
| euclidean_distance(100K)          |      19.07ms |      0.51ms |     0.10ms |            16.96ms |      0.129ms |    0.04ms |      **132x** |
| matrix_vector_multiply(1Kx100)    |      14.79ms |      0.49ms |     0.07ms |            16.50ms |      0.074ms |    0.02ms |      **223x** |
| sgd_linear_fit(1Kx10, 100 iter)   |     232.72ms |      6.90ms |     2.32ms |           430.17ms |      2.261ms |    0.35ms |      **190x** |
| knn_classify(500 train, 100 test) |      95.53ms |      2.72ms |     0.20ms |            85.87ms |      0.211ms |    1.35ms |      **408x** |
| kmeans_assign(1Kx10, k=5)         |       9.35ms |      0.29ms |     0.02ms |             8.29ms |      0.023ms |    3.42ms |      **367x** |
| pca_transform(1Kx50→10)           |     121.14ms |      2.46ms |     0.26ms |           124.78ms |      0.313ms |    0.07ms |      **399x** |
| **TOTAL**                         | **506.89ms** | **13.87ms** | **3.07ms** |       **699.61ms** |   **3.138ms** | **5.26ms** |      **223x** |

**Summary:**

- **Same compiler, different data access — 223x faster total.** Both Mojo modules compile with `mojo build
  --emit shared-lib`; the only difference is how the hot loops read their data. Native pointers (3.14ms total) beat
  `PythonObject` indexing (700ms total) by ~223x, because the latter boxes/unboxes every element through the Python C API
- **Mojo(native) now matches Zig** — 3.14ms vs 3.07ms total (1.0x), and beats Odin by ~4.4x. The earlier "Mojo ≈ Python
  speed" result was purely the `PythonObject` integration cost, not the Mojo compiler
- **The binding style matters more than the language** — a hand-written `PythonObject`-indexed kernel can be ~1,500x
  slower than the same arithmetic on raw pointers (knn: 85.87ms → 0.211ms). For performance, pass buffers, not objects
- **Requirement**: the native path needs C-contiguous `float32` numpy arrays (the standard `np.random.randn(...).astype(np.float32)` layout)

**What about SIMD?** The native kernels are scalar loops, structurally identical to the Odin/Zig kernels for an
apples-to-apples comparison. Mojo can go further with `SIMD`/`vectorize` over the same raw pointers (auto-vectorized
LLVM), which would push the native variants past Zig toward BLAS-level throughput on dot/matvec/pca.

### Tree & Ensemble: Estimated Four-Way Comparison

Based on the ~164x Zig speedup and ~4.5x Zig-vs-Odin ratio from numeric benchmarks:

| Algorithm                  |     Python | Est.Odin |  Est.Zig |  sklearn | Est.sk/Zig |
| -------------------------- | ---------: | -------: | -------: | -------: | ---------: |
| DecisionTreeClassifier     |    284.0ms |    5.8ms |    1.3ms |    1.2ms |       0.9x |
| DecisionTreeRegressor      |    265.2ms |    5.4ms |    1.2ms |    0.9ms |       0.8x |
| RandomForest (10 trees)    |    863.2ms |   17.6ms |    3.9ms |    4.4ms |       1.1x |
| RandomForestRegressor (10) |    886.1ms |   18.1ms |    4.0ms |    3.5ms |       0.9x |
| GradientBoosting (10)      |   1203.7ms |   24.6ms |    5.5ms |    4.8ms |       0.9x |
| GradientBoostingRegressor  |   1200.1ms |   24.5ms |    5.5ms |    3.0ms |       0.5x |
| **TOTAL**                  | **4702ms** | **96ms** | **21ms** | **18ms** |   **0.9x** |

**Summary:**

- **sklearn is ~265x faster than pure Python** for tree models — Cython-compiled tree traversal
- **Zig transpilation would be ~164x faster than Python** — based on numeric operation benchmarks
- **Zig and sklearn are roughly equivalent** for tree models (~0.9x) — both are native, different optimization
  strategies
- **Tree models are the hardest to match** — sklearn uses histogram-based splitting and cache-optimized traversal

**Why the convergence?**

1. **Tree traversal is branch-heavy**: Neither BLAS nor SIMD helps much — it's pure pointer-chasing
2. **Zig's LLVM backend** matches Cython's C codegen for branchy loops
3. **Ensemble voting is simple**: Majority vote / averaging is trivial in any language
4. **sklearn's advantage narrows** when the hot path is branch-heavy rather than compute-heavy

## Beerus (Zig Runtime)

Beerus is a Zig implementation of the Nidhogg runtime, offering an alternative backend to Odin. It provides equivalent
NdArray operations and ML kernel implementations, compiled as shared libraries callable from Python via ctypes.

### Runtime (`src/beerus/runtime/`)

| File         | Zig                                                                                                                                                                                                        | Odin equivalent | Coverage    |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------- |
| `core.zig`   | NdArray type, strides, range, print                                                                                                                                                                        | `core.odin`     | Full parity |
| `tensor.zig` | 28 tensor ops (array, zeros, ones, add, sub, mul, div, matmul, dot, transpose, reshape, flatten, sum, mean, var, std, argmax, argmin, abs, sqrt, exp, log, clip, sort, linspace, arange, maximum, minimum) | `tensor.odin`   | Full parity |
| `math.zig`   | sqrt, abs, sin, cos, tan, exp, log, pow, floor, ceil                                                                                                                                                       | `math.odin`     | Full parity |
| `string.zig` | concat, len, eq                                                                                                                                                                                            | `string.odin`   | Full parity |

### ML Kernels (`benchmarks/sklearn_ops.zig`)

The Zig benchmark file is **transpiled from Python** via `nidhogg transpile --target zig`. It implements the **hot inner
loops** of the sklearn algorithms — the performance-critical compute kernels that run inside tight loops. These are the
same operations the Odin benchmark implements.

| Kernel                   | Zig | Odin | What it covers                                                          |
| ------------------------ | --- | ---- | ----------------------------------------------------------------------- |
| `dot_product`            | yes | yes  | Dot product (used by LinearRegression, SVM, PCA, etc.)                  |
| `euclidean_distance`     | yes | yes  | Euclidean distance (used by KNN, KMeans)                                |
| `matrix_vector_multiply` | yes | yes  | Matrix-vector product (used by all linear models)                       |
| `sgd_linear_fit`         | yes | yes  | SGD weight update loop (used by LinearRegression, Ridge, SGDClassifier) |
| `knn_classify`           | yes | yes  | KNN nearest-neighbor search (used by KNeighborsClassifier)              |
| `kmeans_assign`          | yes | yes  | KMeans cluster assignment (used by KMeans)                              |
| `pca_transform`          | yes | yes  | PCA projection (used by PCA)                                            |

### Python sklearn Coverage vs Zig/Odin Kernels

The Python sklearn package (`src/nidhogg/sklearn/`) implements **19 full algorithms**. The Zig and Odin native kernels
implement the **7 compute-intensive inner loops** that account for ~95% of execution time. The higher-level
orchestration (fit/predict logic, tree traversal, ensemble voting) runs in Python.

| Category            | Python Algorithm                                   | Zig Kernel          | Kernel coverage |
| ------------------- | -------------------------------------------------- | ------------------- | --------------- |
| **Preprocessing**   | StandardScaler                                     | —                   | Python only     |
|                     | MinMaxScaler                                       | —                   | Python only     |
|                     | LabelEncoder                                       | —                   | Python only     |
|                     | OneHotEncoder                                      | —                   | Python only     |
| **Linear Models**   | LinearRegression                                   | sgd_linear_fit      | inner loop      |
|                     | Ridge                                              | sgd_linear_fit      | inner loop      |
|                     | LogisticRegression                                 | sgd_linear_fit      | inner loop      |
|                     | SGDClassifier                                      | sgd_linear_fit      | inner loop      |
|                     | Perceptron                                         | sgd_linear_fit      | inner loop      |
| **Naive Bayes**     | GaussianNB                                         | —                   | Python only     |
| **Neighbors**       | KNeighborsClassifier                               | knn_classify        | full predict    |
|                     | KNeighborsRegressor                                | knn_classify        | full predict    |
| **Clustering**      | KMeans                                             | kmeans_assign       | assignment step |
| **Decomposition**   | PCA                                                | pca_transform       | transform step  |
| **Tree-Based**      | DecisionTreeClassifier                             | —                   | Python only     |
|                     | DecisionTreeRegressor                              | —                   | Python only     |
| **Ensemble**        | RandomForestClassifier/Regressor                   | — (uses tree above) | Python only     |
|                     | GradientBoostingClassifier/Regressor               | — (uses tree above) | Python only     |
| **SVM**             | SVC                                                | dot_product         | inner loop      |
|                     | LinearSVC                                          | dot_product         | inner loop      |
| **Metrics**         | accuracy, MSE, MAE, R2, confusion_matrix, log_loss | —                   | Python only     |
| **Model Selection** | train_test_split, KFold, cross_val_score           | —                   | Python only     |

### Why Only 7 Kernels?

The 7 Zig/Odin kernels cover the **compute-bound hot paths**:

- **sgd_linear_fit**: Used by 5 linear models (LinearRegression, Ridge, LogisticRegression, SGDClassifier, Perceptron)
- **knn_classify**: Used by KNeighborsClassifier and KNeighborsRegressor
- **kmeans_assign**: Used by KMeans
- **pca_transform**: Used by PCA
- **dot_product**: Used by SVC, LinearSVC, and as a general vector operation
- **euclidean_distance**: Used by KNN and KMeans
- **matrix_vector_multiply**: Used by all linear models for prediction

The remaining operations (preprocessing, tree traversal, ensemble voting, metrics, model selection) are **memory-bound**
or **branch-heavy** with low arithmetic intensity — they don't benefit as much from native compilation. The benchmark
results confirm this: the 7 kernel benchmarks show 4.5-163x speedups, while the full sklearn algorithms (which mix
Python orchestration with native kernels) show smaller end-to-end speedups.

### Building the Zig Runtime

Zig code is generated by transpiling Python via the Nidhogg transpiler:

```bash
# Transpile Python to Zig
uv run nidhogg transpile benchmarks/sklearn_ops.py --target zig -o benchmarks/sklearn_ops.zig

# Build the shared library
zig build-lib benchmarks/sklearn_ops.zig -dynamic -OReleaseFast -femit-bin=benchmarks/sklearn_ops_zig.dylib
```

The transpiler handles: `int`→`i32`, `float`→`f32`, `for range()`→`while` loops, `NdArray`→`[*]f32` raw pointers,
`print()`→`std.debug.print`, `float(x)`→`@as(f32, @floatFromInt(x))`, and augmented assignments.

### Loading from Python

```python
from beerus import load_library

lib = load_library("sklearn_ops")
result = lib.dot_product(a_ctypes, b_ctypes, n)
```

## Requirements

- Python >= 3.14
- [Odin compiler](https://odin-lang.org/) in PATH (for Odin backend)
- [Zig compiler](https://ziglang.org/) in PATH (for Beerus/Zig backend)
- [Mojo compiler](https://www.modular.com/) in PATH (for Mojo backend, optional)
- numpy (for ndlib Python fallback)

## Mojo Backend Details

The Mojo backend uses Python extension module bindings via `PythonModuleBuilder`. Unlike Odin/Zig which export raw C functions loaded via ctypes, Mojo generates proper Python extension modules. There are two integration styles, with very different performance (see the [Two Ways to Integrate Mojo with Python](#two-ways-to-integrate-mojo-with-python) section):

- **PythonObject-indexed** (`sklearn_ops.mojo`): numpy arrays are passed as `PythonObject` and indexed element-wise (`py_arr[i]`). Seamless, but every element access boxes/unboxes through the Python C API — runs at roughly pure-Python speed.
- **Native pointers** (`sklearn_ops_native.mojo`): the kernel grabs the raw `f32` buffer via `__array_interface__["data"][0]` and uses `Pointer[Float32](unsafe_from_address=addr)` with `unsafe_load`/`unsafe_store`. No Python involvement in the hot loop — matches Zig speed (~223x faster than the PythonObject style).

**Key differences:**

| Aspect | Odin/Zig | Mojo |
| ------ | -------- | ---- |
| **Loading** | `ctypes.CDLL(.dylib)` | `import mojo.importer; import module_name` |
| **Function signature** | `fn dot(a: [*]f32, b: [*]f32, n: i32) f32` | `def dot(a: PythonObject, b: PythonObject, n: PythonObject) -> PythonObject` |
| **Array passing** | Raw C pointers via ctypes | Python objects (numpy arrays) converted internally |
| **Return type** | Native `f32`/`i32` | `PythonObject` wrapping native values |
| **Build command** | `zig build-lib` / `odin build -build-mode:shared` | `mojo build --emit shared-lib` |
| **Cache** | Rebuilds on source change | `__mojocache__` directory, incremental rebuild |

**Usage from Python:**

```python
import mojo.importer
import fib  # Auto-compiles fib.mojo on first import

result = fib.fib(40)  # Returns Python int
```

## License

MIT
