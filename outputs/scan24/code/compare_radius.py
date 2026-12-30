"""Match the number of rounds and separately examine the effect of increasing KNN reach."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from cuda_check import from_ply, graph_controls, mkcam
from dtu_scene import config, inputs
from pulse import Network


@torch.no_grad()
def main(c, d):
    scene, _, views = inputs(c)
    from core.renderer import render

    task = json.loads(Path(__file__).with_name("targets.json").read_text())
    cam = mkcam(c["workspace"], next(x for x in views if x[0] == "0043.png"))
    m = from_ply(c["workspace"] / c["model"], 3)
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    net = Network.load(d / "dtu24.npz")
    direct, knn, _ = graph_controls(d, net)
    methods = {
        "KNN": knn,
        "rays": direct,
        "no_memory": Network(net.row, net.dst, net.W, net.Bn, 0.0),
        "trained": net,
    }
    ids = np.load(d / "0023.png.npz")["ids"]
    hops = np.array([4, 8, 12, 16, 24, 32])
    out = {}
    for name, circuit in methods.items():
        masks = []
        for obj in task["targets"]:
            mask = np.zeros((cam.image_height, cam.image_width), "u1")
            cv2.fillPoly(mask, [np.array(obj[2], dtype=np.int32)], 1)
            masks.append(mask.astype(bool))
        values = []
        sizes = []
        for mask, clicks in zip(masks, task["clicks"]):
            for x, y in clicks:
                waves, _ = circuit.click(int(ids[y, x]), int(hops[-1]))
                at = np.full(len(net.Bn), 255, "u1")
                for i, wave in enumerate(waves):
                    at[wave] = i
                colors = (at[:, None] <= hops[None, :]).astype("f4")
                sizes.append(colors.sum(0).astype(int).tolist())
                arr = []
                for start in [0, 3]:
                    shows = (
                        render(
                            cam,
                            m,
                            pipe,
                            bg,
                            override_color=torch.as_tensor(
                                colors[:, start : start + 3].copy(), device="cuda"
                            ),
                        )["render"]
                        .cpu()
                        .numpy()
                        >= 0.5
                    )
                    arr.extend(
                        [
                            float((sel & mask).sum() / (sel | mask).sum())
                            for sel in shows
                        ]
                    )
                values.append(arr)
        out[name] = {"hops": hops.tolist(), "iou": values, "sizes": sizes}
        print(
            name,
            np.round(np.mean(values, 0), 4),
            "median selected",
            np.median(sizes, 0),
            flush=True,
        )
    (d / "radius.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(config(sys.argv[1]), Path(sys.argv[2]))
