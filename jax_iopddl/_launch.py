"""Measure short dependent kernel intervals on the current GPU in a child process."""

import ctypes as c
import json
import statistics

# A single dependent increment. Capturing the launches avoids host dispatch
# gaps. Use the driver API so no additional Python CUDA framework is required.
PTX = b"""
.version 7.0
.target sm_60
.address_size 64
.visible .entry bump(.param .u64 p) {
.reg .u64 ptr;
.reg .u32 val;
ld.param.u64 ptr,[p];
ld.global.u32 val,[ptr];
add.u32 val,val,1;
st.global.u32 [ptr],val;
ret;
}
"""


def measure():
    driver = c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, "cu" + name)(*args)
        if status:
            raise RuntimeError(f"CUDA {name} returned {status}")

    def handle(name, *args):
        obj = c.c_void_p()
        call(name, c.byref(obj), *args)
        return obj

    call("Init", 0)
    context = handle("DevicePrimaryCtxRetain", 0)
    call("CtxSetCurrent", context)
    stream = handle("StreamCreate", 1)
    module = handle("ModuleLoadData", PTX)
    kernel = handle("ModuleGetFunction", module, b"bump")
    data = handle("MemAlloc_v2", c.c_size_t(4))
    call("MemsetD32_v2", data, 0, c.c_size_t(1))
    params = (c.c_void_p * 1)(c.addressof(data))
    start, stop = handle("EventCreate", 0), handle("EventCreate", 0)
    samples = {}
    for count in (64, 256, 512):
        call("StreamBeginCapture_v2", stream, 0)
        for _ in range(count):
            call("LaunchKernel", kernel, 1, 1, 1, 1, 1, 1, 0, stream, params, None)
        graph = c.c_void_p()
        call("StreamEndCapture", stream, c.byref(graph))
        exe = handle("GraphInstantiateWithFlags", graph, c.c_uint64(0))
        values = []
        for i in range(30):
            call("EventRecord", start, stream)
            call("GraphLaunch", exe, stream)
            call("EventRecord", stop, stream)
            call("EventSynchronize", stop)
            ms = c.c_float()
            call("EventElapsedTime", c.byref(ms), start, stop)
            if i >= 5:
                values.append(ms.value * 1e6)
        samples[count] = values
        call("GraphExecDestroy", exe)
        call("GraphDestroy", graph)
    times = {n: statistics.median(v) for n, v in samples.items()}
    slope = statistics.median(
        (times[b] - times[a]) / (b - a) for a in times for b in times if b > a
    )
    if slope <= 0:
        raise ValueError("Invalid kernel timing slope")
    return {
        "device_kernel_launch_nanoseconds": slope,
        "device_kernel_launch_sample": {
            "method": "CUDA graph slope",
            "samples_ns": samples,
        },
    }


if __name__ == "__main__":
    print(json.dumps(measure()))
