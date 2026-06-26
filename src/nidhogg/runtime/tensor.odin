package nidhogg_runtime

import "core:fmt"

_compute_strides :: proc(shape: [dynamic]int) -> [dynamic]int {
	ndim := len(shape)
	if ndim == 0 {
		return {}
	}
	strides := make([dynamic]int, ndim)
	strides[ndim - 1] = 1
	for i := ndim - 2; i >= 0; i -= 1 {
		strides[i] = strides[i + 1] * shape[i + 1]
	}
	return strides
}

array_f32 :: proc(data: [dynamic]f32) -> NdArray(f32) {
	shape := make([dynamic]int)
	append(&shape, int(len(data)))
	strides := _compute_strides(shape)
	return NdArray(f32) {
		data    = data,
		shape   = shape,
		strides = strides,
		ndim    = 1,
	}
}

array_2d_f32 :: proc(data: [2][dynamic]f32) -> NdArray(f32) {
	rows := len(data)
	cols := len(data[0])
	flat := make([dynamic]f32, 0, rows * cols)
	for row in data {
		for val in row {
			append(&flat, val)
		}
	}
	shape := make([dynamic]int)
	append(&shape, int(rows))
	append(&shape, int(cols))
	strides := _compute_strides(shape)
	return NdArray(f32) {
		data    = flat,
		shape   = shape,
		strides = strides,
		ndim    = 2,
	}
}

zeros_f32 :: proc(shape: [dynamic]int) -> NdArray(f32) {
	total: int = 1
	for s in shape {
		total *= s
	}
	data := make([dynamic]f32, total)
	for i in 0 ..< total {
		data[i] = 0.0
	}
	strides := _compute_strides(shape)
	return NdArray(f32) {
		data    = data,
		shape   = shape,
		strides = strides,
		ndim    = len(shape),
	}
}

ones_f32 :: proc(shape: [dynamic]int) -> NdArray(f32) {
	total: int = 1
	for s in shape {
		total *= s
	}
	data := make([dynamic]f32, total)
	for i in 0 ..< total {
		data[i] = 1.0
	}
	strides := _compute_strides(shape)
	return NdArray(f32) {
		data    = data,
		shape   = shape,
		strides = strides,
		ndim    = len(shape),
	}
}

add_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = a.data[i] + b.data[i]
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

sub_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = a.data[i] - b.data[i]
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

mul_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = a.data[i] * b.data[i]
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

div_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = a.data[i] / b.data[i]
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

maximum_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = max_f32(a.data[i], b.data[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

minimum_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = min_f32(a.data[i], b.data[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

matmul_f32 :: proc(a, b: NdArray(f32)) -> NdArray(f32) {
	M := a.shape[0]
	K := a.shape[1]
	N := b.shape[1]

	result_data := make([dynamic]f32, M * N)

	for i in 0 ..< M {
		for j in 0 ..< N {
			sum: f32 = 0.0
			for k in 0 ..< K {
				sum += a.data[i * K + k] * b.data[k * N + j]
			}
			result_data[i * N + j] = sum
		}
	}

	shape := make([dynamic]int)
	append(&shape, int(M))
	append(&shape, int(N))
	strides := _compute_strides(shape)

	return NdArray(f32) {
		data    = result_data,
		shape   = shape,
		strides = strides,
		ndim    = 2,
	}
}

dot_f32 :: proc(a, b: NdArray(f32)) -> f32 {
	n := len(a.data)
	sum: f32 = 0.0
	for i in 0 ..< n {
		sum += a.data[i] * b.data[i]
	}
	return sum
}

transpose_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	if a.ndim == 1 {
		return a
	}
	if a.ndim == 2 {
		rows := a.shape[0]
		cols := a.shape[1]
		result_data := make([dynamic]f32, rows * cols)
		for i in 0 ..< rows {
			for j in 0 ..< cols {
				result_data[j * rows + i] = a.data[i * cols + j]
			}
		}
		shape := make([dynamic]int)
		append(&shape, int(cols))
		append(&shape, int(rows))
		strides := _compute_strides(shape)
		return NdArray(f32) {
			data    = result_data,
			shape   = shape,
			strides = strides,
			ndim    = 2,
		}
	}
	return a
}

reshape_f32 :: proc(a: NdArray(f32), new_shape: [dynamic]int) -> NdArray(f32) {
	return NdArray(f32) {
		data    = a.data,
		shape   = new_shape,
		strides = _compute_strides(new_shape),
		ndim    = len(new_shape),
	}
}

flatten_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	shape := make([dynamic]int)
	append(&shape, int(len(a.data)))
	strides := _compute_strides(shape)
	return NdArray(f32) {
		data    = a.data,
		shape   = shape,
		strides = strides,
		ndim    = 1,
	}
}

sum_f32 :: proc(a: NdArray(f32)) -> f32 {
	total: f32 = 0.0
	for val in a.data {
		total += val
	}
	return total
}

mean_f32 :: proc(a: NdArray(f32)) -> f32 {
	n := f32(len(a.data))
	if n == 0 {
		return 0.0
	}
	return sum_f32(a) / n
}

var_f32 :: proc(a: NdArray(f32)) -> f32 {
	n := f32(len(a.data))
	if n <= 1 {
		return 0.0
	}
	m := mean_f32(a)
	total: f32 = 0.0
	for val in a.data {
		d := val - m
		total += d * d
	}
	return total / n
}

std_f32 :: proc(a: NdArray(f32)) -> f32 {
	return sqrt(var_f32(a))
}

argmax_f32 :: proc(a: NdArray(f32)) -> i32 {
	if len(a.data) == 0 {
		return 0
	}
	best_idx: i32 = 0
	best_val := a.data[0]
	for i in 1 ..< len(a.data) {
		if a.data[i] > best_val {
			best_val = a.data[i]
			best_idx = i32(i)
		}
	}
	return best_idx
}

argmin_f32 :: proc(a: NdArray(f32)) -> i32 {
	if len(a.data) == 0 {
		return 0
	}
	best_idx: i32 = 0
	best_val := a.data[0]
	for i in 1 ..< len(a.data) {
		if a.data[i] < best_val {
			best_val = a.data[i]
			best_idx = i32(i)
		}
	}
	return best_idx
}

abs_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = abs_f32_scalar(a.data[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

abs_f32_scalar :: proc(x: f32) -> f32 {
	return x >= 0 ? x : -x
}

sqrt_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = sqrt(a.data[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

exp_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = exp(a.data[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

log_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = log(a.data[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

clip_f32 :: proc(a: NdArray(f32), lo, hi: f32) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		v := a.data[i]
		result[i] = v < lo ? lo : (v > hi ? hi : v)
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

where_f32 :: proc(cond: NdArray(f32), x, y: NdArray(f32)) -> NdArray(f32) {
	n := len(cond.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = cond.data[i] != 0 ? x.data[i] : y.data[i]
	}
	return NdArray(f32) {
		data    = result,
		shape   = cond.shape,
		strides = _compute_strides(cond.shape),
		ndim    = cond.ndim,
	}
}

sort_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = a.data[i]
	}
	for i in 0 ..< n {
		for j in i + 1 ..< n {
			if result[i] > result[j] {
				tmp := result[i]
				result[i] = result[j]
				result[j] = tmp
			}
		}
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

argsort_f32 :: proc(a: NdArray(f32)) -> NdArray(f32) {
	n := len(a.data)
	indices := make([dynamic]i32, n)
	for i in 0 ..< n {
		indices[i] = i32(i)
	}
	for i in 0 ..< n {
		for j in i + 1 ..< n {
			if a.data[indices[i]] > a.data[indices[j]] {
				tmp := indices[i]
				indices[i] = indices[j]
				indices[j] = tmp
			}
		}
	}
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = f32(indices[i])
	}
	return NdArray(f32) {
		data    = result,
		shape   = a.shape,
		strides = _compute_strides(a.shape),
		ndim    = a.ndim,
	}
}

linspace_f32 :: proc(start, stop: f32, num: i32) -> NdArray(f32) {
	result := make([dynamic]f32, num)
	if num <= 1 {
		if num == 1 {
			result[0] = start
		}
		shape := make([dynamic]int)
		append(&shape, int(num))
		return NdArray(f32) {
			data    = result,
			shape   = shape,
			strides = _compute_strides(shape),
			ndim    = 1,
		}
	}
	step := (stop - start) / f32(num - 1)
	for i in 0 ..< num {
		result[i] = start + step * f32(i)
	}
	shape := make([dynamic]int)
	append(&shape, int(num))
	return NdArray(f32) {
		data    = result,
		shape   = shape,
		strides = _compute_strides(shape),
		ndim    = 1,
	}
}

arange_f32 :: proc(start, stop, step: f32) -> NdArray(f32) {
	result := make([dynamic]f32, 0)
	v := start
	for v < stop {
		append(&result, v)
		v += step
	}
	shape := make([dynamic]int)
	append(&shape, int(len(result)))
	return NdArray(f32) {
		data    = result,
		shape   = shape,
		strides = _compute_strides(shape),
		ndim    = 1,
	}
}

random_uniform_f32 :: proc(n: i32) -> NdArray(f32) {
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = f32(i) / f32(n)
	}
	shape := make([dynamic]int)
	append(&shape, int(n))
	return NdArray(f32) {
		data    = result,
		shape   = shape,
		strides = _compute_strides(shape),
		ndim    = 1,
	}
}

random_normal_f32 :: proc(n: i32) -> NdArray(f32) {
	result := make([dynamic]f32, n)
	for i in 0 ..< n {
		result[i] = 0.0
	}
	shape := make([dynamic]int)
	append(&shape, int(n))
	return NdArray(f32) {
		data    = result,
		shape   = shape,
		strides = _compute_strides(shape),
		ndim    = 1,
	}
}
