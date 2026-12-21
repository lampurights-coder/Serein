import json
from pathlib import Path

import numpy as np

SHAPE = (64, 96)


def rectangle(x, y, width, height):
    mask = np.zeros(SHAPE, dtype=bool)
    mask[y:y + height, x:x + width] = True
    return mask


def two_doors():
    parts = [('SAM', 'front door', .97, rectangle(4, 4, 42, 52)),
             ('YOLO', 'rear door', .91, rectangle(46, 4, 44, 52))]
    return parts, rectangle(39, 20, 10, 1)


def separate_marks():
    return rectangle(20, 30, 3, 1) | rectangle(39, 30, 2, 1)


def panel_cases():
    return {'open hood': rectangle(10, 3, 42, 16),
            'missing headlight': rectangle(62, 20, 12, 7)}


def sample_answers():
    return json.loads((Path(__file__).parent / 'contracts/luna-response.example.json').read_text())
