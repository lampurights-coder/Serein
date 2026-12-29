"""Capture only constant-shape TensorRT work. The owning instance is serialized."""

import torch


class FixedGraph:
    """Keep the engine, its bindings, and capture storage alive together."""

    @torch.inference_mode()
    def __init__(self, engine, fixed=None):
        self.engine = engine
        ((self.name, (shape, dtype)),) = engine.inputs.items()
        self.x = (
            fixed
            if fixed is not None
            else torch.zeros(shape, dtype=dtype, device="cuda")
        )
        bindings = {self.name: self.x}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                engine(bindings)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.result = engine(bindings)
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, inputs):
        x = inputs[self.name]
        if (
            x.shape != self.x.shape
            or x.dtype != self.x.dtype
            or x.device != self.x.device
        ):
            raise ValueError("Incorrect graph input binding")
        if x.data_ptr() != self.x.data_ptr():
            self.x.copy_(x)
        self.graph.replay()
        return self.result
