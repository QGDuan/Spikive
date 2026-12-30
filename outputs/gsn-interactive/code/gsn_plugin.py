"""Optional snapshot-based GSN decoding in the GaussianNeurons Viser viewer.

Instantiate GSNViewer.from_config instead of TrainingViewer.from_config.
Existing TrainingViewer code, optimizer and GPU state remain unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.viewer.training_viewer import TrainingViewer


class Snapshot:
    MODES = ('gsn', 'gsn_check', 'matched', 'matched_check', 'knn', 'features',
             'gsn_snn', 'pulse', 'near_pulse', 'bank')

    def __init__(self, file: str | Path, mode: str = 'pulse', scale: int = 1):
        if mode not in self.MODES or scale not in range(3):
            raise ValueError('unknown GSN decoder or scale')
        self.mode, self.scale = mode, scale
        with np.load(file, allow_pickle=False) as arr:
            self.xyz = arr['xyz']
            if self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or not np.isfinite(self.xyz).all():
                raise ValueError('malformed snapshot positions')
            n = len(self.xyz)
            if mode == 'bank':
                ptr, ids = arr['bank_ptr'], arr['bank_ids']
                self.groups = [ids[a:b] for a,b in zip(ptr, ptr[1:])]
                stats = arr['bank_stats']
                self.rank = stats[:, 0]*stats[:, 1]*np.minimum(1., stats[:, 2])
                return
            self.row = arr[mode+'_row']
            self.dst = arr[mode+'_dst']
            if (self.row.shape != (n+1,) or self.row[0] or self.row[-1] != len(self.dst)
                or (np.diff(self.row)<0).any() or (self.dst<0).any() or (self.dst>=n).any()):
                raise ValueError('malformed CSR')
            self.W = arr.get(mode+'_W')
            self.B = arr.get(mode+'_Bn')
            if self.W is not None and (self.W.shape != self.dst.shape or self.B.shape != (n,)):
                raise ValueError('bad synapse shape')
            self.decay = .85 if mode == 'gsn_snn' else 0.

    def candidates(self, seed):
        ok = []
        for i,g in enumerate(self.groups):
            j = int(np.searchsorted(g, seed))
            if j < len(g) and g[j] == seed:
                ok.append(i)
        ok.sort(key=lambda i:-self.rank[i])
        if not ok:
            return [None]*3
        base = self.groups[ok[0]]
        layers = [None, base, None]
        for i in ok[1:]:
            if self.rank[i] < .47*self.rank[ok[0]]:
                break
            ids = self.groups[i]
            ratio = len(ids)/len(base)
            k = 0 if ratio < .79 else 2 if ratio > 1.26 else 1
            if layers[k] is None and len(np.intersect1d(ids,base,assume_unique=True)) >= .77*min(len(ids),len(base)):
                layers[k] = ids
        return layers

    def decode(self, seed: int):
        if not 0 <= seed < len(self.xyz):
            raise IndexError('snapshot seed out of range')
        if self.mode == 'bank':
            group = self.candidates(seed)[self.scale]
            return [] if group is None else [seed, *group[group != seed].tolist()]
        seen = {seed}
        result = [seed]
        left, mem = 0, {}
        t = 0
        while left < len(result):
            t += 1
            end = len(result)
            inputs = {}
            for j in result[left:end]:
                for e in range(self.row[j], self.row[j+1]):
                    i = int(self.dst[e])
                    if i in seen:
                        continue
                    if self.W is None:
                        result.append(i)
                        seen.add(i)
                    else:
                        inputs[i] = inputs.get(i, 0.) + float(self.W[e])
            for i, curr in inputs.items():
                prev, value = mem.get(i, (0,0.))
                voltage = curr + value*self.decay**(t-prev)
                if voltage + float(self.B[i]) >= 0:
                    seen.add(i)
                    result.append(i)
                else:
                    mem[i] = t, voltage
            left = end
        return result

    def matches(self, payload):
        ids = np.asarray(payload.indices)
        return bool(ids.ndim == 1 and ids.size and ids.min() >= 0 and ids.max() < len(self.xyz)
                    and np.array_equal(self.xyz[ids], payload.centers))


class GSNViewer(TrainingViewer):
    def __init__(self, cfg: dict):
        super().__init__({'enable_picking': True, **cfg})
        self.decoder = Snapshot(cfg['gsn_snapshot'], cfg.get('gsn_mode','pulse'), cfg.get('gsn_scale',1))

    def _handle_scene_click(self, event):
        self._sync_gui_to_adapter()
        if not self.picking_enabled:
            return
        payload = self._last_payload
        if payload is None or not self.decoder.matches(payload):
            self.clear_selection()
            self._set_selection_text('GSN snapshot mismatch. Reload the matching geometry.')
            return
        hit = self.pick_gaussians_from_ray(event.ray_origin, event.ray_direction, k=1)
        if hit is None or self._last_payload is not payload:
            self.clear_selection()
            return
        ids = self.decoder.decode(int(hit['gaussian_indices'][0]))
        if not ids or self._last_payload is not payload:
            self.clear_selection()
            self._set_selection_text('No stable candidate at this scale, or snapshot changed')
            return
        s = self.selection
        s.selected_indices = ids
        s.selected_positions = self.decoder.xyz[ids]
        s.last_query_point = s.selected_positions[0]
        s.last_ray_origin = np.asarray(event.ray_origin, dtype=np.float32)
        s.last_ray_direction = np.asarray(event.ray_direction, dtype=np.float32)
        s.last_ray_distance = float(hit['ray_distances'][0])
        self._set_selection_text(self._selection_text())
        self._publish_selection_overlay()
