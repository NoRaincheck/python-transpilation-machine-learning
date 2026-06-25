package nidhogg_runtime

import "core:math"

sqrt :: proc(x: f32) -> f32 {
	return f32(math.sqrt(f64(x)))
}

abs_f32 :: proc(x: f32) -> f32 {
	return x >= 0 ? x : -x
}

abs_i32 :: proc(x: i32) -> i32 {
	return x >= 0 ? x : -x
}

sin :: proc(x: f32) -> f32 {
	return f32(math.sin(f64(x)))
}

cos :: proc(x: f32) -> f32 {
	return f32(math.cos(f64(x)))
}

tan :: proc(x: f32) -> f32 {
	return f32(math.tan(f64(x)))
}

exp :: proc(x: f32) -> f32 {
	return f32(math.exp(f64(x)))
}

log :: proc(x: f32) -> f32 {
	return f32(math.log(f64(x)))
}

log2 :: proc(x: f32) -> f32 {
	return f32(math.log2(f64(x)))
}

log10 :: proc(x: f32) -> f32 {
	return f32(math.log10(f64(x)))
}

pow :: proc(base, exp: f32) -> f32 {
	return f32(math.pow(f64(base), f64(exp)))
}

floor :: proc(x: f32) -> f32 {
	return f32(math.floor(f64(x)))
}

ceil :: proc(x: f32) -> f32 {
	return f32(math.ceil(f64(x)))
}
