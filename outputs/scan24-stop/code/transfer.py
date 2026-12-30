"""Freeze scan24 hyperparameters. Estimate new local edges using only the new scene observations."""

import json
import sys
from pathlib import Path

import numpy as np

from dtu_scene import config, inputs, prepare
from evidence import array_hash, collect
from more_sfm import SPECS
from observations import generate
from teacher import main as proposals

PAIRS = {
    "south": [71, 76],
    "dtu15": [23, 43],
    "kitchen": [221, 226],
    "dtu23": [23, 43],
    "train": [118, 123],
    "scan97": [23, 43],
}


def extract(r):
    key = r.name
    c = config(r / "config.json")
    if (r / "data" / "knn.npz").exists():
        return
    scene, f, views = inputs(c)
    available = [int(Path(v[0]).stem) for v in views]
    pair = PAIRS[key]
    assert set(pair).issubset(available), available
    remain = [v for v in available if v not in pair]
    train = [
        remain[i]
        for i in np.rint(np.linspace(0, len(remain) - 1, min(27, len(remain)))).astype(
            int
        )
    ]
    print(key, len(f), available, pair, train, flush=True)
    assert not set(pair) & set(train)
    c["gsn"]["examples"] = []
    prev = r / "contacts"
    if not (prev / "graph.npz").exists():
        prepare(c, prev)
    generate(r / "obs", c, train, pair)
    proposals(r / "masks", c, train)
    collect(r / "obs", r / "masks", prev, r / "data", train)
    z = np.load(prev / "graph.npz")
    meta = dict(
        name=key,
        dataset=SPECS[key][0],
        images=SPECS[key][2] - SPECS[key][1],
        available=available,
        pair=pair,
        train=train,
        n=len(f),
        edges=len(z["src"]),
        sha256_before=array_hash(f),
        sha256_after=array_hash(inputs(c)[1]),
    )
    assert meta["sha256_before"] == meta["sha256_after"]
    (r / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("EXTRACT OK", key, flush=True)


if __name__ == "__main__":
    extract(Path(sys.argv[1]).resolve())
