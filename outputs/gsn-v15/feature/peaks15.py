"""Rebuild held-camera peak contributions from immutable per-model geometry."""

import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from repick15 import (
    ROOT,
    TEACHERS,
    TMP,
    V,
    Z,
    cam,
    dtu_scene,
    expand,
    field,
    load_field,
    np,
    picks,
    queries,
    read,
    sha,
)

out = Path(os.environ["FBASE"]) / "peaks"


def jobkey(sc, t, ver):
    return f"{sc}_{t}_{ver}"


def source(sc, t, ver):
    return {"U15": Z / "ply", "X15": TMP.parent / "root/fixed", "U14": V / "ply"}[ver] / sc / f"{t}.json"


def peaks(sc, t, v, ver):
    return out / ver / f"{sc}_{t}_{v}.npz"


def one(job):
    sc, t, ver = job
    name = jobkey(*job)
    expected = {int(a["view"]): a for a in read(ROOT / f"proof/{name}.csv")}
    assert set(expected) == {r["view"] for r in expand(queries(sc))}
    m, b = load_field(*job)
    for r in expected.values():
        assert r["ply_sha"] == m["ply_sha"] and r["feature_sha"] == m["feature_sha"]
    if ver != "U14":
        geo = field(b)
        import ctypes

        f = ctypes.CDLL(str((out / "hits.so").resolve())).render
        f.restype = ctypes.c_longlong
        f.argtypes = (
            [ctypes.c_void_p] * 2
            + [ctypes.c_int] * 4
            + [ctypes.c_double] * 4
            + [ctypes.c_void_p] * 3
            + [ctypes.c_longlong]
        )
    for v, r in expected.items():
        dst = peaks(sc, t, v, ver)
        if dst.exists():
            with np.load(dst) as a:
                assert sha(a["ids"]) == r["id_sha"]
            continue
        if ver == "U14":
            ids = picks(sc, str(v), ver + "_" + t, None, None, V)
        else:
            ids = dtu_scene.render(f, geo, cam(sc, v), 1, False)[0]
        ids = np.ascontiguousarray(ids, dtype="<i4")
        assert sha(ids) == r["id_sha"], (job, v)
        with dst.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, ids=ids)
        dst.with_suffix(".part").replace(dst)
    print("matched", name, len(expected), flush=True)
    return True


def main():
    for ver in ["U14", "X15", "U15"]:
        (out / ver).mkdir(parents=True, exist_ok=True)
    dtu_scene.build(out)
    todo = [
        (sc, t, ver)
        for sc in "scan97 scan24 room bonsai lounge horse garden truck".split()
        for t in TEACHERS
        for ver in ("U14", "X15", "U15")
    ]
    with ProcessPoolExecutor(2) as pool:
        while todo:
            ready = [
                j for j in todo if source(*j).exists() and (ROOT / f"proof/{jobkey(*j)}.csv").exists()
            ]
            if ready:
                assert all(pool.map(one, ready))
                todo = [j for j in todo if j not in ready]
            else:
                time.sleep(4)


if __name__ == "__main__":
    main()
