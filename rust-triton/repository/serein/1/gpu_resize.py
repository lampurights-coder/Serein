"""Thin bindings to the two CUDA preprocessors. Tensor lifetimes stay on the caller's stream."""

import ctypes as C
import torch
import torch.nn.functional as F
import numpy as np
from swin_runtime import decode
from swin_runtime import dimensions

lib = C.CDLL("/usr/local/lib/libserein_resize.so")
ptr = C.c_void_p
integer = C.c_int
lib.yolo_rgb.argtypes = [ptr, integer, integer, integer, integer, ptr, ptr]
lib.swin_rgb.argtypes = [ptr] + [integer] * 6 + [ptr] * 4
lib.swin_rgb.restype = lib.yolo_rgb.restype = integer


def shape(x):
    if not (
        x.is_contiguous()
        and x.is_cuda
        and x.dtype == torch.uint8
        and x.ndim == 3
        and x.shape[2] == 3
        and x.device.index == torch.cuda.current_device()
    ):
        raise ValueError("Expected contiguous CUDA HWC RGB bytes")
    return x.shape[:2]


def yolo_input(x, out):
    h, w = shape(x)
    if not (
        out.is_contiguous()
        and out.device == x.device
        and out.dtype == torch.float32
        and out.shape == (1, 3, 640, 640)
    ):
        raise ValueError("Invalid YOLO binding")
    scale = 640 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    error = lib.yolo_rgb(
        x.data_ptr(),
        w,
        h,
        nw,
        nh,
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if error:
        raise RuntimeError(f"YOLO CUDA preprocessing failed ({error})")
    return scale, (640 - nw) // 2, (640 - nh) // 2


def canvas_for(im, engines):
    h, w = dimensions(im)

    def distance(shape):
        scale = min(1, shape[0] / h, shape[1] / w)
        return 1 - scale * scale * w * h / (shape[0] * shape[1]) + 0.2 * (1 - scale)

    return min(engines, key=distance)


def swin_input(x, im, canvas):
    ih, iw = shape(x)
    H, W = canvas
    if im.size != (iw, ih) or not (0 < H <= 1344 and 0 < W <= 1344):
        raise ValueError("Invalid Swin image or canvas")
    h, w = dimensions(im)
    if h > H or w > W:
        scale = min(H / h, W / w)
        h, w = max(1, round(h * scale)), max(1, round(w * scale))
    table = x.new_empty((h + w, 48))
    tmp = x.new_empty((ih, w, 3))
    out = torch.empty((1, 3, H, W), dtype=torch.float32, device=x.device)
    err = lib.swin_rgb(
        x.data_ptr(),
        iw,
        ih,
        w,
        h,
        W,
        H,
        table.data_ptr(),
        tmp.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"Swin CUDA preprocessing failed ({err})")
    return out, (h, w)


def enqueue_swin(net, rgb, image, threshold):
    canvas = canvas_for(image, net.engines)
    net.last_canvas = canvas
    prepared, crop = swin_input(rgb, image, canvas)
    raw = net.engines[canvas]({"image": prepared})
    return lambda: decode(raw, canvas, crop, image.size, threshold)


def swin_predict(net, rgb, image, threshold):
    return enqueue_swin(net, rgb, image, threshold)()


def yolo_predict(self, rgb, threshold):
    h, w = rgb.shape[:2]
    scale, x, y = yolo_input(rgb, self.tensor)
    # The resident YOLO wrapper has no postprocess entry point. Preserve its
    # top-k, coordinate clipping, pixel-center and mask decoding operations.
    out = self.engine({"images": self.tensor})
    # One-to-one detections, equivalent to Segment26.get_topk_index.
    probs = out["logits"][0].float().T.sigmoid()
    best = probs.amax(dim=1).topk(300).indices
    scores, flat = probs[best].reshape(-1).topk(300)
    keep = scores > threshold
    flat = flat[keep]
    if not flat.numel():
        return []
    classes = flat % len(self.names)
    indices = best[flat // len(self.names)]
    boxes = out["boxes"][0].T[indices].float()
    boxes[:, 0::2].sub_(x).div_(scale).clamp_(0, w)
    boxes[:, 1::2].sub_(y).div_(scale).clamp_(0, h)
    proto = out["proto"][0].float()
    c, ph, pw = proto.shape
    coeff = out["coeff"][0].T[indices].float()
    logits = (coeff @ proto.reshape(c, -1)).reshape(-1, ph, pw)
    ratio = min(ph / h, pw / w)
    pad_x = (pw - round(w * ratio)) / 2
    pad_y = (ph - round(h * ratio)) / 2
    logits = logits[
        :,
        round(pad_y - 0.1) : ph - round(pad_y + 0.1),
        round(pad_x - 0.1) : pw - round(pad_x + 0.1),
    ]
    cols = torch.arange(w, device="cuda")[None, None, :]
    rows = torch.arange(h, device="cuda")[None, :, None]
    step = max(1, 32000000 // (h * w))
    batches = []
    for offset in range(0, len(boxes), step):
        m = (
            F.interpolate(
                logits[None, offset : offset + step],
                (h, w),
                mode="bilinear",
                align_corners=False,
            )[0]
            > 0
        )
        l, t, r, b = boxes[offset : offset + step, :, None, None].unbind(1)
        m &= (cols >= l) & (cols < r)
        m &= (rows >= t) & (rows < b)
        batches.append(m.cpu().numpy())
    masks = batches[0] if len(batches) == 1 else np.concatenate(batches)
    return [
        ("YOLO", self.names[i], p, mask)
        for i, p, mask in zip(classes.tolist(), scores[keep].tolist(), masks)
        if mask.any()
    ]
