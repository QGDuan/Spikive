"""Compile local binary rules to sparse graphs. Optional SCC index preserves exact reachability."""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from binary import Graph
from native import Fast, FastGraph
from pulse import Network


def condense(g):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    adj = csr_matrix((np.ones(len(g.dst), "u1"), g.dst, g.row), shape=(g.n, g.n))
    n, ids = connected_components(adj, directed=True, connection="strong")
    i = np.repeat(ids, np.diff(g.row))
    j = ids[g.dst]
    diff = i != j
    k = np.unique(i[diff].astype("i8") * n + j[diff])
    s, d = np.divmod(k, n)
    dag = Graph(np.cumsum(np.r_[0, np.bincount(s, minlength=n)]), d)
    ptr = np.cumsum(np.r_[0, np.bincount(ids)], dtype="i4")
    return ids, dag, ptr, np.argsort(ids, kind="stable").astype("i4")


class Index:
    def __init__(self, ids, dag, ptr, nodes):
        self.ids, self.dag, self.ptr, self.nodes = ids, dag, ptr, nodes

    def save(self, path):
        np.savez_compressed(
            path,
            ids=self.ids,
            row=self.dag.row,
            dst=self.dag.dst,
            ptr=self.ptr,
            nodes=self.nodes,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(a["ids"], Graph(a["row"], a["dst"]), a["ptr"], a["nodes"])

    def query(self, s):
        if not 0 <= s < len(self.ids):
            raise ValueError("invalid seed")
        parts = self.dag.click(self.ids[s])[0]
        return np.concatenate(
            [self.nodes[self.ptr[i] : self.ptr[i + 1]] for i in parts.tolist()]
        )


def compare(rows, click_fn):
    from collections import defaultdict

    active = defaultdict(list)
    for q in rows:
        hit = click_fn(int(q["seed"]))
        assert len(hit) == int(q["count"])
        active[int(q["window"])].append(set(hit.tolist()))
    same = [
        len(a & b) / len(a | b)
        for z in active.values()
        for a, b in itertools.combinations(z, 2)
    ]
    possible = {i: set.union(*sets) for i, sets in active.items()}
    mixed = {
        f"{j}-{i}": len(a & b)
        for (j, a), (i, b) in itertools.combinations(possible.items(), 2)
        if a & b
    }
    return dict(
        pairs=len(same),
        min_same=float(np.min(same)),
        mean_same=float(np.mean(same)),
        different_pairs=120,
        overlapping_unions=mixed,
    )


def build(obs, out):
    pool = list(csv.DictReader(open(out / "clicks.csv")))
    pool.extend(
        q for q in csv.DictReader(open(out / "stress.csv")) if q["split"] == "main"
    )
    meta = {}
    (out / "deploy").mkdir(exist_ok=True)
    for src in [23, 25]:
        np.savez_compressed(
            out / "deploy" / f"pick{src}.npz",
            ids=np.load(obs / f"pick{src}.npz")["ids"],
        )
    for name in [
        "ray_safe",
        "knn_safe",
        "ray_views",
        "knn_views",
        "fixed12",
        "ray_votes",
        "knn_votes",
        "ray_safe_BW",
        "knn_safe_BW",
        "ray_views_BW",
        "ray_safe_W",
    ]:
        rows = [q for q in pool if q["method"] == name]
        assert len(rows) == 160
        model = Network.load(out / "models" / f"{name}.npz")
        fast = Fast(model)
        data = dict(
            nodes=len(model.Bn),
            edges=len(model.W),
            storage=int(
                sum(a.nbytes for a in (model.W, model.Bn, model.row, model.dst))
            ),
        )
        if name.endswith(("_W", "_BW")):
            for q in rows:
                s = int(q["seed"])
                ids, w, reads = fast.click(s)
                waves, r = model.click(s, None)
                assert (
                    r == reads
                    and np.array_equal(np.concatenate(waves), ids)
                    and np.array_equal(np.cumsum(list(map(len, waves))), w)
                )

            def click(s):
                return fast.click(s)[0]
        else:
            g = Graph.compile(model)
            file = out / "deploy" / f"{name}.npz"
            g.save(file)
            graph = Graph.load(file)
            compiled = FastGraph(graph)
            ix = Index(*condense(graph))
            if name in ("knn_safe", "ray_safe"):
                p = out / "deploy" / f"{name}_index.npz"
                ix.save(p)
                ix = Index.load(p)
            data.update(
                pass_edges=len(g.dst),
                dead=int((np.diff(g.row) == 0).sum()),
                csr=g.row.nbytes + g.dst.nbytes,
                scc=len(ix.ptr) - 1,
                dag_arcs=len(ix.dag.dst),
                compressed_bytes=file.stat().st_size,
            )
            for q in rows:
                s = int(q["seed"])
                ids, w, reads = compiled.click(s)
                x, b, r = graph.click(s)
                a, e, _ = fast.click(s)
                assert r == reads and np.array_equal(x, ids) and np.array_equal(w, b)
                # The zero currents in the dense graph affect queue ordering within a tick.
                assert np.array_equal(w, e)
                assert all(
                    np.array_equal(np.sort(a[i:j]), np.sort(ids[i:j]))
                    for i, j in zip([0] + w.tolist(), w)
                )
                assert np.array_equal(np.sort(ids), np.sort(ix.query(s)))

            def click(s):
                return compiled.click(s)[0]

            data.update(
                seed_components=len(set(int(ix.ids[int(q["seed"])]) for q in rows))
            )
        data.update(verified=len(rows), agreement=compare(rows, click))
        print(name, data, flush=True)
        meta[name] = data
    (out / "consistency.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    build(*(Path(a) for a in sys.argv[1:]))
