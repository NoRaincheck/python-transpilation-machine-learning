package nidhogg_runtime

import "core:strings"
import "core:fmt"

str_concat :: proc(a, b: cstring) -> string {
	return fmt.tprintf("%s%s", a, b)
}

str_len :: proc(s: cstring) -> int {
	return strings.len(s)
}

str_eq :: proc(a, b: cstring) -> bool {
	return strings.compare(a, b) == 0
}
