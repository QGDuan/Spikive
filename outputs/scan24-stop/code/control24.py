"""Match the new scenes' training length, using scan24's original SfM and original 27 training masks."""

import json
import sys
from pathlib import Path

from cross import test
from dtu_scene import config, inputs, prepare
from evidence import array_hash, collect
from more_train import make_trainer
from observations import generate
from teacher import VIEWS

HERE = Path(__file__).resolve().parent


def main(r, masks, params):
    r = r.resolve()
    r.mkdir(exist_ok=True, parents=True)
    c = config(HERE / "dtu24.json")
    c["model"] = str(r / "gs_model/gs_1500.ply")
    c["gsn"]["examples"] = []
    (r / "config.json").write_text(json.dumps(c, default=str, indent=2))
    if not Path(c["model"]).exists():
        t = make_trainer(c, r, 1500, prepared=True)
        try:
            t.run()
        finally:
            t.cleanup()
    xyz, f, views = inputs(c)
    prev = r / "contacts"
    if not (prev / "graph.npz").exists():
        prepare(c, prev)
    pair = [23, 43]
    generate(r / "obs", c, VIEWS, pair)
    collect(r / "obs", masks, prev, r / "data", VIEWS)
    z = __import__("numpy").load(prev / "graph.npz")
    meta = dict(
        name=r.name,
        dataset="dtu_dataset/scan24",
        images=49,
        available=list(range(49)),
        pair=pair,
        train=VIEWS,
        n=len(f),
        edges=len(z["src"]),
        sha256_before=array_hash(f),
        sha256_after=array_hash(inputs(c)[1]),
    )
    (r / "meta.json").write_text(json.dumps(meta, indent=2))
    test(r, r / "result", json.loads(params.read_text()))


if __name__ == "__main__":
    main(*(Path(v) for v in sys.argv[1:]))
