from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Transform:
    """Map pixel edges through EXIF, clockwise correction, and downscaling."""

    original: tuple[int, int]
    working: tuple[int, int]
    exif: int = 1
    rotation: int = 0

    def __post_init__(self):
        if not 1 <= self.exif <= 8 or self.rotation not in (0, 90, 180, 270):
            raise ValueError("Invalid orientation")
        if min(*self.original, *self.working) <= 0:
            raise ValueError("Empty frame")

    def forward(self, x, y):
        w, h = self.original
        mapped = (
            (x, y),
            (w - x, y),
            (w - x, h - y),
            (x, h - y),
            (y, x),
            (h - y, x),
            (h - y, w - x),
            (y, w - x),
        )
        x, y = mapped[self.exif - 1]
        if self.exif >= 5:
            w, h = h, w
        x, y = {0: (x, y), 90: (h - y, x), 180: (w - x, h - y), 270: (y, w - x)}[self.rotation]
        if self.rotation in (90, 270):
            w, h = h, w
        return x * self.working[0] / w, y * self.working[1] / h

    def inverse(self, x, y):
        origin = self.forward(0, 0)
        u = self.forward(1, 0)
        v = self.forward(0, 1)
        a, b = u[0] - origin[0], v[0] - origin[0]
        c, d = u[1] - origin[1], v[1] - origin[1]
        x, y = x - origin[0], y - origin[1]
        det = a * d - b * c
        return (d * x - b * y) / det, (-c * x + a * y) / det

    def box(self, box, inverse=False, origin=(0, 0)):
        x, y, w, h = box
        ox, oy = origin
        if w < 0 or h < 0:
            raise ValueError("Invalid rectangle")
        points = []
        for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
            points.append(self.inverse(px + ox, py + oy) if inverse else self.forward(px, py))
        xs, ys = zip(*points)
        if not inverse:
            xs, ys = [p - ox for p in xs], [p - oy for p in ys]
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def clip_box(box, size):
    x, y, w, h = box
    if w < 0 or h < 0:
        raise ValueError("Invalid rectangle")
    x0, x1 = (min(size[0], max(0, t)) for t in (x, x + w))
    y0, y1 = (min(size[1], max(0, t)) for t in (y, y + h))
    return x0, y0, x1 - x0, y1 - y0
