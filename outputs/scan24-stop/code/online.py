"""Training-time streaming estimator for the explicit gate.
Per edge store two floating annotator counts during training. Free them on deployment.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from benchmark import Judge, describe
from fit import Evidence, gates


class Votes:
    def __init__(self, prior):
        self.prior = prior
        self.same = torch.zeros_like(prior)
        self.different = torch.zeros_like(prior)

    @torch.no_grad()
    def update(self, src, dst, label, visible):
        w = torch.minimum(visible[src], visible[dst])
        a, b = label[src], label[dst]
        same = (a == b) & (a > 0)
        neg = (a != b) & (a > 0) & (b > 0)
        ambiguous = (a > 0) ^ (b > 0)
        self.same.add_(w * same)
        self.different.add_(w * (neg.float() + 0.5 * ambiguous))

    def score(self):
        return (self.same + self.prior) / (self.same + self.different + 1.0)


def run(obs, data, out):
    ev = Evidence(data, "ray")
    q = np.load(data / "observations.npz")

    def to(v):
        return torch.as_tensor(v, device="cuda")

    src, dst = to(ev.pre), to(ev.net.dst.astype("i8"))
    votes = Votes(0.25 * to(ev.q))
    ticks = [1, 4, 8, 12, 16, 20, 24, 27]
    scenes = [Judge(obs, i, j, "test") for i, j in [(23, 43), (25, 42)]]
    threshold = json.loads((out / "frozen.json").read_text())["ray_safe"]
    records = []
    for t, (v, ids, conf) in enumerate(zip(q["views"], q["labels"], q["conf"]), 1):
        votes.update(src, dst, to(ids), to(conf))
        if t not in ticks:
            continue
        pred = votes.score().cpu().numpy()
        net = gates(ev.net, pred >= threshold)
        rows = []
        for judge in scenes:
            rows.extend(judge.check(net)[1])
        d = describe(rows, rows)
        print(
            t, round(d["IoU"], 4), d["clean75"], d["leaks"], d["singleton"], flush=True
        )
        records.append(dict(step=t, camera=int(v), open_edges=int(net.W.sum()), **d))
    b = ev.score("votes")
    final = dict(
        max_score_error=float(np.max(np.abs(pred - b))),
        different_gates=int(np.sum((pred >= threshold) != (b >= threshold))),
    )
    print(final, flush=True)
    (out / "online.json").write_text(
        json.dumps(
            dict(
                views=q["views"].tolist(),
                threshold=threshold,
                progress=records,
                comparison=final,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(*(Path(a) for a in sys.argv[1:]))
