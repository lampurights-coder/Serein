"""NVML sampling includes TensorRT allocations missed by torch.cuda counters."""

import ctypes as c
import os
import threading

lib = c.CDLL("libnvidia-ml.so.1")


def check(r):
    if r:
        raise RuntimeError("NVML %d" % r)


check(lib.nvmlInit_v2())
device = c.c_void_p()
check(lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(device)))


class Proc(c.Structure):
    _fields_ = [
        ("pid", c.c_uint),
        ("used", c.c_ulonglong),
        ("gpu_id", c.c_uint),
        ("instance_id", c.c_uint),
    ]


def read():
    mem = (c.c_ulonglong * 3)()
    check(lib.nvmlDeviceGetMemoryInfo(device, c.byref(mem)))
    ps = (Proc * 128)()
    n = c.c_uint(len(ps))
    ok = lib.nvmlDeviceGetComputeRunningProcesses_v3(device, c.byref(n), ps)
    own = next((p.used for p in ps[: n.value] if p.pid == os.getpid()), None) if ok == 0 else None
    power = c.c_uint()
    energy = c.c_ulonglong()
    util = (c.c_uint * 2)()
    lib.nvmlDeviceGetUtilizationRates(device, c.byref(util))
    lib.nvmlDeviceGetPowerUsage(device, c.byref(power))
    er = lib.nvmlDeviceGetTotalEnergyConsumption(device, c.byref(energy))
    return dict(
        device_bytes=mem[2],
        free_bytes=mem[1],
        total_bytes=mem[0],
        process_bytes=own,
        power_w=power.value / 1000,
        energy_mj=None if er else energy.value,
        util_pct=util[0],
    )


class Peak:
    def __init__(self):
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.first = read()
        self.samples = [self.first]

    def run(self):
        while not self.done.wait(0.01):
            self.samples.append(read())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        self.samples.append(read())

    def result(self):
        e0 = self.first["energy_mj"]
        e1 = self.samples[-1]["energy_mj"]
        return dict(
            peak_process_bytes=max(
                (r["process_bytes"] for r in self.samples if r["process_bytes"] is not None),
                default=None,
            ),
            peak_device_bytes=max(r["device_bytes"] for r in self.samples),
            samples=len(self.samples),
            energy_j=(e1 - e0) / 1000 if e0 is not None and e1 is not None and e1 >= e0 else None,
        )
