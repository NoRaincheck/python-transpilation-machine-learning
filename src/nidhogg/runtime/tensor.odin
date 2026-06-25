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
	append(&shape, len(data))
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
	append(&shape, rows)
	append(&shape, cols)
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
	append(&shape, M)
	append(&shape, N)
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
