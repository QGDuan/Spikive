"""Load the read-only training observations or rebuild them from the stored
geometry after scratch cleanup. The trained U15 features never affect rays."""

from pathlib import Path
import functools
import json
import os
import numpy as np
from data15 import Z, ply, sha
from lift15 import build, rays

kernel = functools.lru_cache(maxsize=1)(build)


def observations(sc, t, rebuild=False):
    checks = json.loads((Z / f"metrics/{sc}_{t}_lift.json").read_text())
    file = Path(os.environ["FBASE"]).parent / f"root/rays/{sc}_{t}.npz"
    if file.is_file() and not rebuild:
        with np.load(file) as inp:
            args = dict(inp)
    else:
        _, x = ply(Z / f"ply/{sc}/{t}.ply")
        args = rays(sc, x, kernel())
    assert {k: sha(a) for k, a in args.items()} == checks["sha"]
    return args


if __name__ == "__main__":
    import sys

    a = observations(*sys.argv[1:3], rebuild=True)
    print("restored training observations", a["peak"].shape)
