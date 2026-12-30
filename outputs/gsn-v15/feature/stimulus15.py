"""Exact V12 single positive-prompt protocol. Teacher-specific responses are
generated from the 15 train views only. No cross-model image or label dependency."""

import os
import sys
import hashlib
from pathlib import Path
import numpy as np

src = Path(os.environ["OUT15"]) / "gsn-v12/code/own12.py"
p = src.read_text()
# Reorder scenes to match the densification queue and enforce shared GPU budget.
assert p.count("torch.cuda.set_per_process_memory_fraction(.37)") == 1
p = p.replace(
    "torch.cuda.set_per_process_memory_fraction(.37)",
    "torch.cuda.set_per_process_memory_fraction(6.3*1024**3/torch.cuda.get_device_properties(0).total_memory)",
)
p = p.replace("for sc,d in plan.items():", "for sc in selection:\n        d=plan[sc]")
assert not os.getenv("MULTI12")
selection = "scan97 scan24 room bonsai lounge horse garden truck".split()
namespace = {"__name__": "__main__", "selection": selection}
exec(compile(p, str(src), "exec"), namespace)
from table6 import write, read  # noqa: E402

t = sys.argv[1]
rows = []
proof = {
    (r["scene"], int(r["view"])): r
    for r in read(Path("metrics") / f"{t}_train_test.csv")
    if r["subset"] == "train"
}
for sc in selection:
    for v in namespace["plan"][sc]["train"]:
        q = Path(os.environ["FBASE"]) / "stim" / t / sc / f"{v}.npz"
        with np.load(q) as z:
            r = proof[sc, v]
            assert z["rgb"].item() == r["rgb"]
            assert len(z["xy"]) == len(z["quality"]) == len(z["signal"])
            rows.append(
                dict(
                    teacher=t,
                    scene=sc,
                    view=v,
                    h=r["height"],
                    w=r["width"],
                    image=r["rgb"],
                    encoder=z["encoder"].item(),
                    n=len(z["quality"]),
                    quality=hashlib.sha256(z["quality"]).hexdigest(),
                    responses=hashlib.sha256(z["signal"]).hexdigest(),
                )
            )
    (q.parent / "READY").write_text("15")
assert len(rows) == 120
write(Path("metrics") / f"{t}_stim.csv", rows)
