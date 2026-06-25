class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance(self) -> float:
        return (self.x * self.x + self.y * self.y)

def main() -> None:
    p = Point(3.0, 4.0)
    d = p.distance()
    print(d)
