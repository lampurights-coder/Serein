from serein.settings import paths
import ctypes as C
import numpy as np
from PIL import Image, ImageOps

lib = C.CDLL(str(paths.library))
p, z = C.c_void_p, C.c_size_t
lib.intersection.argtypes = [p, p, z, z, z, z]
lib.intersection.restype = z
lib.shade.argtypes = [p, p, z]
lib.shade.restype = None
lib.jpeg.argtypes = [C.c_char_p, z, p, C.c_int, C.c_int]
lib.jpeg.restype = C.c_bool


def overlap(a, b):
    if a.size == 0:
        return 0
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.dtype != np.bool_
        or b.dtype != np.bool_
        or a.strides[1] != 1
        or b.strides[1] != 1
        or min(a.strides[0], b.strides[0]) < 1
    ):
        return int(np.count_nonzero(a & b))
    return lib.intersection(
        a.ctypes.data, b.ctypes.data, a.shape[1], a.shape[0], a.strides[0], b.strides[0]
    )


def shade(img, mask):
    rgb = np.array(img, dtype=np.uint8, order="C", copy=True)
    assert rgb.shape == (*mask.shape, 3) and mask.dtype == np.uint8 and mask.flags.c_contiguous
    lib.shade(rgb.ctypes.data, mask.ctypes.data, mask.size)
    return rgb


def decode(src, data):
    if src.format == "JPEG" and src.mode == "RGB" and src.getexif().get(274, 1) == 1:
        rgb = np.empty((src.height, src.width, 3), np.uint8)
        if lib.jpeg(data, len(data), rgb.ctypes.data, src.width, src.height):
            return Image.fromarray(rgb)
    return ImageOps.exif_transpose(src).convert("RGB")
