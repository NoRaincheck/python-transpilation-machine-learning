package nidhogg_runtime

import "core:fmt"

str_concat :: proc(a, b: cstring) -> string {
	return fmt.tprintf("%s%s", a, b)
}

str_len :: proc(s: cstring) -> i32 {
	return i32(len(s))
}

str_eq :: proc(a, b: cstring) -> bool {
	return string(a) == string(b)
}
