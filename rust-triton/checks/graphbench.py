from pathlib import Path
import time, sys, statistics, hashlib
from PIL import Image
import torch
import numpy as np

sys.path[:0] = ["/bindings/optimized", "/bindings/parts-api", "/bindings/fusion"]
from yolo_runtime import Yolo
from swin_runtime import SwinDamage

torch.set_num_threads(6)

sys.path.insert(0, "/repository/serein/1")
from replay import FixedGraph
from gpu_resize import yolo_predict, swin_predict


def result_hash(out):
    h = hashlib.sha256()
    if isinstance(out, dict):
        for name, (_, scores, masks) in out.items():
            h.update(name.encode())
            h.update(scores.numpy().tobytes())
            h.update(masks.numpy().tobytes())
    else:
        for _, name, score, mask in out:
            h.update((name + str(score)).encode())
            h.update(mask.tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main():
    imgs = [Image.open(p).convert("RGB") for p in sorted(Path("/photos").glob("*.jpg"))]
    assert len(imgs) == 12
    for kind in ["yolo", "swin"]:
        yolo = kind == "yolo"
        net = (
            Yolo("selective")
            if yolo
            else SwinDamage(
                Path("/bindings/swin"),
                [(800, 1088), (800, 1216), (1216, 800), (1088, 800), (768, 1344)],
            )
        )
        old = net.engine if yolo else net.engines
        graph = (
            FixedGraph(old, net.tensor)
            if yolo
            else {k: FixedGraph(eng) for k, eng in old.items()}
        )
        timings = [[], [], []]
        for i in range(7):
            for im in imgs:
                hashes = []
                for which in ((i + j) % 3 for j in range(3)):
                    setattr(
                        net, "engine" if yolo else "engines", graph if which else old
                    )
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    if which == 2:
                        x = torch.from_numpy(np.array(im)).to("cuda")
                        out = (
                            yolo_predict(net, x, 0.30)
                            if yolo
                            else swin_predict(net, x, im, 0.165)
                        )
                    else:
                        out = net.predict(im, 0.30 if yolo else 0.165)
                    torch.cuda.synchronize()
                    if i > 0:
                        timings[which].append((time.perf_counter() - t) * 1000)
                    hashes.append(result_hash(out))
                assert len(set(hashes)) == 1, kind
        print(
            kind,
            len(timings[0]),
            "sets equal (median and mean in ms), original, graph, graph + kernel",
            [
                (round(statistics.median(t), 3), round(statistics.mean(t), 3))
                for t in timings
            ],
            flush=True,
        )


main()
