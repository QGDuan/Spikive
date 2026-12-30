"""Periodically learn from the current geometry in the ordinary GaussianTrainer loop."""

import ctypes as ct
import json
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from dtu_scene import build, render
from gsn import GSN, label
from pulse import Network
from rays import merge, pairs, select_by_source


def partition(folder, net, hops):
    fn = ct.CDLL(str((folder / "hits.so").resolve())).partition
    fn.argtypes = [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_double, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    n = len(net.Bn)
    y = np.full(n, -1, "i4")
    arrays = [
        np.ascontiguousarray(x, dtype=k)
        for x, k in zip((net.row, net.dst, net.W, net.Bn), ("i4", "i4", "f4", "f4"))
    ]
    groups = fn(n, *(x.ctypes.data for x in arrays), net.decay, hops, y.ctypes.data)
    size = np.bincount(y[y >= 0])
    assert len(size) == groups
    return y, dict(
        groups=int(groups),
        nontrivial=int((size >= 2).sum()),
        grouped_nodes=int(size[size >= 2].sum()),
        unobserved=int((y < 0).sum()),
        largest=int(size.max(initial=0)),
    )


def snapshot(model):
    xyz = model.get_xyz.detach().cpu().numpy()
    q = model.get_rotation.detach().cpu().numpy()
    sc = model.get_scaling.detach().cpu().numpy()
    axes = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()[:, :, :2] * sc[:, None, :]
    op = model.get_opacity.detach().flatten().cpu().numpy()
    return xyz, axes, op


def as_view(cam):
    w, h = int(cam.image_width), int(cam.image_height)
    k = np.array(
        [w / (2 * np.tan(cam.FoVx / 2)), h / (2 * np.tan(cam.FoVy / 2)), w / 2, h / 2]
    )
    return (cam.image_name, w, h, k, np.asarray(cam.R).T, np.asarray(cam.T))


def new_graph(fun, scene, cams, stride, p):
    n = len(scene[0])
    obs = []
    vis = []
    for cam in cams:
        im, _, hits = render(fun, scene, as_view(cam), stride)
        k, h = pairs(
            hits["pix"], hits["id"].astype("i8"), hits["a"].astype("f8"), n, p["span"]
        )
        obs.append((k, h))
        vis.append(im)
    key, h = merge(*(np.concatenate(z) for z in zip(*obs)))
    s, d = np.divmod(key, n)
    valid = (np.linalg.norm(scene[0][s] - scene[0][d], axis=1) > 1e-8) & (s != d)
    s, d, h = s[valid], d[valid], h[valid]
    s, d, h = select_by_source(np.r_[s, d], np.r_[d, s], np.r_[h, h], p["out_degree"])
    return s, d, np.sqrt(h), vis


class Observer:
    def __init__(self, t, c, out, end):
        self.out = out
        self.p = c["gsn"]
        self.cfg = c["joint"]
        self.end = end
        self.steps = list(range(self.cfg["start"], end + 1, self.cfg["interval"]))
        if not self.steps:
            raise ValueError("end before joint start")
        if self.steps[-1] != end:
            self.steps.append(end)
        self.rng = np.random.default_rng(self.p["random_seed"])
        self.cams = {cam.image_name: cam for cam in t.cameras.ready_cameras("train")}
        self.calc = t.loss_computer
        self.check = t.checkpoints
        self.fun = build(out)
        self.prev = None
        self.keys = np.empty(0, np.int64)
        self.residual = np.empty(0, np.float32)
        (out / "clusters").mkdir(exist_ok=True)
        (out / "history.jsonl").write_text("")
        self.current = None
        self.restart = 0
        self.origin = t.gaussians.get_semantic.detach().cpu().numpy().copy()
        assert not t.gaussians.get_semantic.requires_grad
        assert np.isfinite(self.origin).all()
        # The PLY stores the positive threshold. The circuit stores its additive negative.
        with torch.no_grad():
            t.gaussians.get_snn_thresholds.fill_(self.cfg["threshold"])

    def __call__(self, pkg, cam, it):
        losses = self.calc(pkg, cam, it)
        if it in self.steps:
            self.current = cam
            self.loss = {
                k: float(losses[k].detach())
                for k in ("rgb", "feature_cf", "feature_gt", "total")
            }
            if not np.isfinite(list(self.loss.values())).all():
                raise FloatingPointError(str(it))
        return losses

    @torch.no_grad()
    def save(self, model, it):
        begin = time.perf_counter()
        p = self.p
        n = model.num_points
        # Changing Parameter objects signals a re-index, even if pruning & splitting cancel in count.
        changed = self.prev is not model.get_xyz
        stable = hasattr(model, "stable_id")
        if changed and not stable:
            self.keys = np.empty(0, np.int64)
            self.residual = np.empty(0, np.float32)
        self.restart += int(changed and self.prev is not None)
        self.prev = model.get_xyz
        cams = [
            self.cams[k]
            for k in dict.fromkeys([*self.cfg["anchors"], self.current.image_name])
        ]
        scene = snapshot(model)
        s, d, g, vis = new_graph(self.fun, scene, cams, self.cfg["stride"], p)
        proj_secs = time.perf_counter() - begin
        x = [torch.as_tensor(a, device=model.get_xyz.device) for a in (s, d, g)]
        assert not model.get_semantic.requires_grad and model.get_semantic.grad is None
        if self.cfg["mix"] > 0:
            m = GSN(model.get_xyz, model.get_semantic, *x, degree=3, decay=p["decay"])
            m.B.copy_(model.get_snn_sh_weights)
            # One discrete observation per joint tick.
            m.observe_directions(
                torch.arange(len(m.s), device=model.get_xyz.device), lr=1.0
            )
            model.get_snn_sh_weights.copy_(m.B)
            net = m.compile_graph(self.cfg["mix"])
            net.Bn[:] = -model.get_snn_thresholds.flatten().cpu().numpy()
            s, d = m.s.cpu().numpy(), m.d.cpu().numpy()
            f, valid = m.f.cpu().numpy(), m.valid.cpu().numpy()
        else:
            # No SH tensor per edge and no trainable direction parameters.
            ft = model.get_semantic
            keep = torch.isfinite(ft).all(1) & (ft.norm(dim=1) > 1.0e-8)
            fn = torch.nn.functional.normalize(ft, dim=1)
            si, di, gi = x
            good = keep[si] & keep[di]
            si, di, gi = si[good], di[good], gi[good]
            idx = torch.argsort(si * n + di)
            si, di, gi = si[idx], di[idx], gi[idx]
            base_w = gi * (2 * label((fn[si] * fn[di]).sum(1)) - 1)
            s, d = si.cpu().numpy(), di.cpu().numpy()
            row = np.cumsum(np.r_[0, np.bincount(s, minlength=n)], dtype="i4")
            net = Network(
                row,
                d.astype("i4"),
                base_w.cpu().numpy(),
                -model.get_snn_thresholds.flatten().cpu().numpy(),
                p["decay"],
            )
            f, valid = fn.cpu().numpy(), keep.cpu().numpy()
        if stable:
            u = model.stable_id.cpu().numpy()
            assert len(u) == n and np.all(u[1:] > u[:-1]) and model.next_id < 2**31
            key = (u[s] << 32) | u[d]
        else:
            key = s * n + d
        assert np.all(key[1:] > key[:-1])
        base = net.W.copy()
        carried = 0
        if len(self.keys):
            idx = np.searchsorted(self.keys, key)
            hit = (idx < len(self.keys)) & (
                self.keys[np.minimum(idx, len(self.keys) - 1)] == key
            )
            carried = int(hit.sum())
            net.W[hit] += self.residual[idx[hit]]
            np.clip(net.W, -1, 1, out=net.W)
        f.setflags(write=False)
        seeds = np.unique(np.concatenate([v.ravel() for v in vis]))
        seeds = seeds[seeds >= 0]
        seeds = seeds[valid[seeds]]
        samples = self.rng.choice(
            seeds, min(len(seeds), self.cfg["samples_per_update"]), replace=False
        )
        for seed in samples:
            net.observe(int(seed), f, hops=p["hops"])
        model.get_snn_thresholds[:, 0].copy_(
            torch.as_tensor(-net.Bn, device=model.get_xyz.device)
        )
        self.keys = key
        self.residual = net.W - base
        fit_secs = time.perf_counter() - begin - proj_secs
        y, stats = partition(self.out, net, p["hops"])
        path = self.out / "clusters" / f"{it:06d}.npz"
        extra = {"stable_id": u} if stable else {}
        np.savez(path, label=y, anchor_ids=vis[0], samples=samples, **extra)
        timing = time.perf_counter() - begin
        stats.update(
            it=it,
            n=n,
            arcs=len(key),
            reset=changed and not stable,
            topology_changed=changed,
            remaps=self.restart,
            carried=carried,
            active_M=int((model.get_snn_sh_weights.norm(dim=1) > 0).sum()),
            trained_bias=int((np.abs(net.Bn + self.cfg["threshold"]) > 1e-6).sum()),
            teacher_grad=False,
            cameras=[c.image_name for c in cams],
            n_prompts=len(samples),
            sample_s=proj_secs,
            learning_s=fit_secs,
            update_s=timing,
            **self.loss,
        )
        with (self.out / "history.jsonl").open("a") as out:
            out.write(json.dumps(stats) + "\n")
        if it in self.cfg["snapshots"] or it == self.end:
            net.save(self.out / f"network_{it}.npz")
            self.check.save(model, it)
            print("GSN", json.dumps(stats), flush=True)
        if it == self.end:
            orig = (
                np.ascontiguousarray(self.origin)
                .view(np.dtype((np.void, self.origin.shape[1] * 4)))
                .ravel()
            )
            curr = (
                np.ascontiguousarray(model.get_semantic.cpu().numpy())
                .view(orig.dtype)
                .ravel()
            )
            valid = np.isin(curr, orig, kind="sort")
            print(
                "Final features identical to a frozen input",
                int(valid.sum()),
                "/",
                n,
                flush=True,
            )
            assert valid.all()


def attach(t, c, out, end):
    obs = Observer(t, c, out, end)
    t.loss_computer = obs
    t.checkpoints = obs
    t.save_iterations = set(obs.steps)
    return obs
