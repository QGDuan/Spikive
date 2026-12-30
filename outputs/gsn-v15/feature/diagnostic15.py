"""Separate read-only follow-ups. No teacher or geometry is fitted here.
Restrict R15 to an isolated tensor which is thrown away after projecting."""

from field15 import evaluate, stamp
from data15 import FIELDS, SCENES
from probes15 import M
import gc
from render9_backend import overlay
import time
import torch


def watch():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        1.8 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fn = overlay()
    tasks = [(s, t, v) for s in SCENES for t in FIELDS for v in ("U14", "U15", "R15")]
    while tasks:
        pending = []
        for sc, t, v in tasks:
            hybrid = v != "R15"
            dest = M / f"hybrid/{sc}_{t}_{v}.csv" if hybrid else stamp(sc, t, v)
            if dest.exists():
                continue
            if not stamp(sc, t, "U15" if not hybrid else v).exists():
                pending.append((sc, t, v))
                continue
            evaluate(fn, sc, t, v, hybrid=hybrid)
            gc.collect()
            torch.cuda.empty_cache()
        tasks = pending
        if tasks:
            time.sleep(5)
    print("all secondary checks complete")


if __name__ == "__main__":
    watch()
