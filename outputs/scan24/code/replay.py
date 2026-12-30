"""Run a real DTU query without PyTorch, FHGS, raw images, or CUDA."""

import argparse
import json
from pathlib import Path

import numpy as np

from pulse import Network


def query(folder, x, y, view, hops, source=None):
    name = source or (
        "dtu24.npz" if (folder / "dtu24.npz").exists() else "network_1000.npz"
    )
    net = Network.load(folder / name)
    ids = np.load(folder / f"{view}.png.npz", allow_pickle=False)["ids"]
    if not (0 <= y < len(ids) and 0 <= x < ids.shape[1]) or ids[y, x] < 0:
        raise ValueError("no Gaussian at this pixel")
    seed = int(ids[y, x])
    waves, reads = net.click(seed, hops)
    return dict(
        model=name,
        view=view,
        x=x,
        y=y,
        seed=seed,
        activated=sum(map(len, waves)),
        reads=reads,
        waves=waves,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--view", default="0023", choices=["0023", "0043"])
    parser.add_argument("--xy", nargs=2, type=int, default=(610, 235))
    parser.add_argument("--hops", type=int, default=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    ans = query(args.folder, *args.xy, args.view, args.hops, args.model)
    if args.out:
        args.out.write_text(json.dumps(ans, indent=2))
    print(
        "seed", ans["seed"], "activated", ans["activated"], "edges read", ans["reads"]
    )
    print("new spikes per tick", list(map(len, ans["waves"])))
