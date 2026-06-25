import ndlib

def main() -> None:
    a = ndlib.array([1.0, 2.0, 3.0])
    b = ndlib.array([4.0, 5.0, 6.0])
    c = a + b
    print(c)
