def fib(n: int) -> int:
    if n <= 1:
        return n
    a: int = 0
    b: int = 1
    for i in range(2, n + 1):
        temp: int = a + b
        a = b
        b = temp
    return b

def sum_squares(n: int) -> int:
    total: int = 0
    for i in range(n):
        total += i * i
    return total

def dot_product(n: int) -> float:
    sum: float = 0.0
    for i in range(n):
        x: float = 0.001 * float(i)
        y: float = 0.002 * float(i)
        sum += x * y
    return sum

def main() -> None:
    result = fib(40)
    print(result)
    total = sum_squares(1_000)
    print(total)
    dp = dot_product(100_000)
    print(dp)
