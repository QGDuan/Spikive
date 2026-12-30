"""Paired view stability, excluding out-of-frame prompts. No prediction selection."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
K = ["scene", "idx", "name", "size", "teacher", "q"]
MATCH = K + ["view", "geom", "seed", "tx", "ty", "inside", "matched", "strict", "ref_sha"]
METRICS = ["source_iou", "iou", "absolute_gap", "worse_view", "minimum_all_views"]


def intervals(values):
    # Resample differences by physical object. Teacher, clicks and view pairs stay together.
    rng = np.random.default_rng(2019)
    return np.quantile(rng.choice(values, (10000, len(values))).mean(1), [.025, .975])


def per_object(frame):
    assert not frame.duplicated(K + ["method", "view"]).any()
    assert frame.groupby(K + ["method"])["ids"].nunique().eq(1).all()
    track = frame.groupby(K + ["method"])[METRICS[:-1]].mean()
    # The source mask is constant within a click. Take the minimum over ALL cameras.
    track["minimum_all_views"] = frame.groupby(K + ["method"]).worse_view.min()
    return (track.groupby(level=K[:-1]+["method"]).mean()
            .groupby(level=K[:-2]+["method"]).mean())


def main():
    data = pd.read_csv(ROOT / "clicks.csv.gz", encoding="utf-8-sig")
    old, new = (data[data.method == method] for method in ("U18", "U19"))
    assert len(old) == len(new) == 1060
    pd.testing.assert_frame_equal(*[r[MATCH].sort_values(K+["view"]).reset_index(drop=True)
                                    for r in (old, new)])
    data = pd.concat([old, new])
    ref = pd.read_csv(ROOT / "miou.csv", encoding="utf-8-sig")
    ref = ref[ref.teacher == "all"].set_index(["filter", "size", "method"])
    summaries, details = [], []
    for scope in ("inside", "strict"):
        valid = data[data[scope] == 1]
        assert np.allclose(valid.worse_view, np.minimum(valid.iou, valid.source_iou))
        assert np.allclose(valid.absolute_gap, np.abs(valid.iou - valid.source_iou))
        obj = per_object(valid)
        details.append(obj.reset_index().assign(scope=scope))
        for size in ("all", "large", "small", "dtu"):
            group = obj if size == "all" else obj.xs(size, level="size")
            for metric in METRICS:
                both = group[metric].unstack("method")
                assert not both.isna().any().any()
                if metric != "minimum_all_views":
                    for method in ("U18", "U19"):
                        expected = ref.loc[(scope, size, method), metric]
                        assert abs(both[method].mean() - expected) < 1e-9
                delta = both.U19 - both.U18
                lo, hi = intervals(delta.to_numpy())
                summaries.append(dict(scope=scope, size=size, metric=metric, objects=len(both),
                                      U18=both.U18.mean(), U19=both.U19.mean(), delta=delta.mean(),
                                      lo=lo, hi=hi))
    table = pd.DataFrame(summaries)
    for name, frame in [("consistency.csv", table), ("per_object.csv", pd.concat(details))]:
        target = ROOT / name
        if "--write" in sys.argv:
            frame.to_csv(target, index=False, encoding="utf-8-sig")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(target), frame.reset_index(drop=True),
                                          atol=1e-10, rtol=1e-10)
    print(table[table["size"].eq("all")].to_string(index=False))


if __name__ == "__main__":
    main()
