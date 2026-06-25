package fib

import "core:fmt"

@(export)
fib :: proc(n: i32) -> i32 {
    if (n <= 1) {
        return n
    }
    a : i32 = 0
    b : i32 = 1
    for i in 2..<(n + 1) {
        temp : i32 = (a + b)
        a = b
        b = temp
    }
    return b
}

@(export)
sum_squares :: proc(n: i32) -> i32 {
    total : i32 = 0
    for i in 0..<n {
        total += (i * i)
    }
    return total
}

@(export)
dot_product :: proc(n: i32) -> f32 {
    sum : f32 = 0.0
    for i in 0..<n {
        x : f32 = (0.001 * f32(i))
        y : f32 = (0.002 * f32(i))
        sum += (x * y)
    }
    return sum
}

main :: proc() {
    result := fib(40)
    fmt.println(result)
    total := sum_squares(1000)
    fmt.println(total)
    dp := dot_product(100000)
    fmt.println(dp)
}
