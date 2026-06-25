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
│   ├── tensor.odin    # Array ops, matmul, dot
│   ├── math.odin      # sqrt, sin, cos, exp, log
│   └── string.odin    # cstring helpers
├── builder/           # Odin compilation
│   ├── compiler.py    # Invokes odin build
│   └── cache.py       # SHA256 rebuild skip
├── bridge/            # Python <-> Odin interop
│   ├── loader.py      # ctypes.CDLL loading
│   ├── calling.py     # TranspiledModule wrapper
│   └── types.py       # NdArray ctypes bridge
├── ndlib/             # Python-side numpy-like API
│   ├── ndarray.py     # NdArray class
│   └── ops.py         # array, zeros, matmul, dot
└── cli.py             # CLI: transpile, build, run
```

## Requirements

- Python >= 3.14
- [Odin compiler](https://odin-lang.org/) in PATH
- numpy (for ndlib Python fallback)

## License

MIT
