"""Launch the same profiler in a new process using blocking CUDA host waits."""

import ctypes as ct
import sys


def setup():
    # Set only our own device 0 primary context and only if it is not yet active.
    driver = ct.CDLL("libcuda.so.1")
    flags, active = ct.c_uint(), ct.c_int()

    def check(rc):
        if rc != 0:
            raise RuntimeError("CUDA driver error " + str(rc))

    check(driver.cuInit(0))

    def state():
        check(driver.cuDevicePrimaryCtxGetState(0, ct.byref(flags), ct.byref(active)))
        return flags.value, active.value

    base, was_active = state()
    if was_active:
        raise RuntimeError("Start in a clean process before torch.cuda initialization")
    # CU_CTX_SCHED_BLOCKING_SYNC=4. Keep unrelated flags unchanged.
    check(driver.cuDevicePrimaryCtxSetFlags_v2(0, (base & ~7) | 4))
    return driver, state


if __name__ == "__main__":
    lib, state = setup()
    import profile_clicks as p
    import torch

    torch.cuda.init()
    torch.empty(
        1, device="cuda"
    )  # Force primary context creation before checking the active flag.
    current, active = state()
    if not active or (current & 7) != 4:
        raise RuntimeError("blocking wait not set")
    print("primary context flags", current, flush=True)
    sys.argv.append("--blocking-subset")
    p.main()
