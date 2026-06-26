package nidhogg_runtime

import "core:fmt"

NdArray :: struct($T: typeid) {
	data:    [dynamic]T,
	shape:   [dynamic]int,
	strides: [dynamic]int,
	ndim:    i32,
}

NdArrayFlat :: struct {
	data_ptr:    rawptr,
	shape_ptr:   [^]i32,
	strides_ptr: [^]i32,
	ndim:        i32,
	dtype:       i32,
}

Dtype :: enum {
	FLOAT32,
	FLOAT64,
	INT32,
	INT64,
	BOOL,
}

print :: proc(args: ..any) {
	for arg, i in args {
		if i > 0 {
			fmt.print(" ")
		}
		_print_any(arg)
	}
	fmt.println()
}

_print_any :: proc(v: any) {
	switch x in v {
	case i32:
		fmt.print(x)
	case f32:
		fmt.print(x)
	case b8:
		fmt.print(x)
	case cstring:
		fmt.print(x)
	case string:
		fmt.print(x)
	case NdArray(f32):
		_print_ndarray_f32(x)
	case NdArray(i32):
		_print_ndarray_i32(x)
	}
}

_print_ndarray_f32 :: proc(a: NdArray(f32)) {
	fmt.print("[")
	for val, i in a.data {
		if i > 0 {
			fmt.print(", ")
		}
		fmt.print(val)
	}
	fmt.print("]")
}

_print_ndarray_i32 :: proc(a: NdArray(i32)) {
	fmt.print("[")
	for val, i in a.data {
		if i > 0 {
			fmt.print(", ")
		}
		fmt.print(val)
	}
	fmt.print("]")
}

len :: proc(x: any) -> i32 {
	switch v in x {
	case [dynamic]f32:
		return len(v)
	case [dynamic]i32:
		return len(v)
	case [dynamic]b8:
		return len(v)
	case string:
		return len(v)
	case cstring:
		return len(v)
	case NdArray(f32):
		return len(v.data)
	case NdArray(i32):
		return len(v.data)
	}
	return 0
}

range_int :: proc(n: i32) -> [dynamic]i32 {
	result := make([dynamic]i32, 0, n)
	for i in 0 ..< n {
		append(&result, i)
	}
	return result
}

range_start_end :: proc(start, end: i32) -> [dynamic]i32 {
	result := make([dynamic]i32, 0, end - start)
	for i in start ..< end {
		append(&result, i)
	}
	return result
}

isinstance :: proc(x: any, $T: typeid) -> bool {
	switch v in x {
	case T:
		return true
	}
	return false
}

max_f32 :: proc(a, b: f32) -> f32 {
	return a > b ? a : b
}

min_f32 :: proc(a, b: f32) -> f32 {
	return a < b ? a : b
}

sum_list_f32 :: proc(arr: [dynamic]f32) -> f32 {
	total: f32 = 0
	for v in arr {
		total += v
	}
	return total
}

sum_list_i32 :: proc(arr: [dynamic]i32) -> i32 {
	total: i32 = 0
	for v in arr {
		total += v
	}
	return total
}
