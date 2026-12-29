from pathlib import Path
import sys, time, statistics
import numpy as np
import torch
from PIL import Image

sys.path[:0] = ["/bindings/parts-api", "/repository/serein/1"]
import cv2
from swin_runtime import prepare
from gpu_resize import yolo_input, swin_input, canvas_for

torch.set_num_threads(6)
cv2.setNumThreads(1)
canvases = [(800, 1088), (800, 1216), (1216, 800), (1088, 800), (768, 1344)]
photos = [Image.open(p).convert("RGB") for p in sorted(Path("/photos").glob("*.jpg"))]
assert len(photos) == 12
rng = np.random.default_rng(44)
sizes = [
    (16, 16),
    (512, 512),
    (640, 480),
    (1280, 960),
    (1280, 720),
    (1280, 1280),
    (2048, 2048),
    (1501, 617),
    (333, 999),
    (163, 809),
    (281, 1807),
    (2047, 257),
    (65, 91),
    (117, 98),
    (639, 641),
    (641, 639),
    (1440, 1920),
    (345, 1020),
    (2048, 256),
    (256, 2048),
]
sizes.extend([(int(w), int(h)) for w, h in rng.integers(257, 2049, (70, 2))])
extra = [Image.fromarray(rng.integers(0, 256, (h, w, 3), np.uint8)) for w, h in sizes]
dev = torch.empty((1, 3, 640, 640), device="cuda")
frame = np.empty((640, 640, 3), np.uint8)
original = torch.empty_like(dev)


def old_yolo(im):
    w, h = im.size
    s = 640 / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    x, y = (640 - nw) // 2, (640 - nh) // 2
    frame.fill(114)
    frame[y : y + nh, x : x + nw] = cv2.resize(
        np.asarray(im), (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    original[0].copy_(torch.from_numpy(frame).permute(2, 0, 1)).div_(255.0)
    return s, x, y


def upload(im):
    return torch.from_numpy(np.array(im)).to("cuda")


def previous(im, canvas):
    old_yolo(im)
    return prepare(im, canvas)


def custom(im, canvas):
    x = upload(im)
    yolo_input(x, dev)
    return swin_input(upload(im), im, canvas)


@torch.inference_mode()
def main():
    fails = [0, 0]
    for i, im in enumerate(photos + extra):
        canvas = canvas_for(im, canvases)
        x = upload(im)
        assert old_yolo(im) == yolo_input(x, dev)
        a, b = prepare(im, canvas)
        c, d = swin_input(x, im, canvas)
        assert b == d
        for j, (u, v) in enumerate(((original, dev), (a, c))):
            if not torch.equal(u, v):
                fails[j] += 1
                if fails[j] <= 5:
                    print(
                        "Mismatch",
                        i,
                        im.size,
                        "YS"[j],
                        (u != v).sum().item(),
                        (u - v).abs().max().item(),
                        flush=True,
                    )
    print("frames", len(extra) + len(photos), "failures YOLO/Swin", fails, flush=True)
    t = [[], []]
    for i in range(6):
        for im in photos:
            canvas = canvas_for(im, canvases)
            for ix in (i % 2, 1 - i % 2):
                torch.cuda.synchronize()
                start = time.perf_counter()
                [previous, custom][ix](im, canvas)
                torch.cuda.synchronize()
                if i:
                    t[ix].append((time.perf_counter() - start) * 1000)
    print(
        "paired preprocessing with uploads, median/mean",
        [(len(ts), statistics.median(ts), statistics.mean(ts)) for ts in t],
    )
    assert not any(fails)


main()
