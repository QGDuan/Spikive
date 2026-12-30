"""Keep an external, monotonically increasing point identity through clone, split and prune."""

import torch
from core.model import GaussianModel


class TrackedGaussians(GaussianModel):
    def init_from_pointcloud(self, pcd):
        super().init_from_pointcloud(pcd)
        self.next_id = self.num_points
        self.register_buffer(
            "stable_id", torch.arange(self.next_id, device=self.get_xyz.device)
        )

    def densification_postfix(self, *args, **kw):
        old = self.num_points
        super().densification_postfix(*args, **kw)
        count = self.num_points - old
        fresh = torch.arange(
            self.next_id, self.next_id + count, device=self.stable_id.device
        )
        self.stable_id = torch.cat((self.stable_id, fresh))
        self.next_id += count
        assert self.num_points == len(self.stable_id)

    def prune_points(self, mask):
        super().prune_points(mask)
        self.stable_id = self.stable_id[~mask]
        assert self.num_points == len(self.stable_id)
