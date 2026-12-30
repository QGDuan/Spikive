"""A view for inference only. Do not prune or renumber the trainable field.

For the audited native kernel power <= 0, so alpha <= opacity. Below the
kernel's own strict cut-off there is no possible per-pixel contribution.
Full logical vertices and their signals remain available to the decoder.
"""
from dataclasses import dataclass
import torch
from core.model import GaussianModel

@dataclass(frozen=True)
class OpticalView:
    field: GaussianModel
    rows: torch.Tensor
    uid: torch.Tensor

    def gather(self,logical):
        """Index an already decoded logical selection onto the rendering rows."""
        return logical[self.uid]

@torch.no_grad()
def optical_view(model,uid):
    """Create once after loading a fixed field, reuse until any physical update."""
    n=model.num_points
    if n<1 or uid.shape!=(n,) or uid.dtype!=torch.long or uid.device!=model._xyz.device:
        raise ValueError('nonempty field and one integer source index per row required')
    if model._opacity.dtype!=torch.float32:
        raise ValueError('validated for float32 renderer only')
    if not model._opacity.isfinite().all():
        raise ValueError('nonfinite opacity')
    rows=torch.where(model.get_opacity[:,0]>=1./255.)[0]
    if rows.numel()==0:
        # The native rasterizer expects at least one row. Keep one invisible row.
        rows=uid.new_zeros(1)
    m=GaussianModel(model.max_sh_degree,model.semantic_dim,device=model._xyz.device)
    m.active_sh_degree=model.active_sh_degree
    for k in ('_xyz','_scaling','_rotation','_opacity','_features_dc','_features_rest',
              '_snn_sh_weights','_snn_thresholds'):
        setattr(m,k,torch.nn.Parameter(getattr(model,k)[rows].contiguous(),requires_grad=False))
    m._semantic=model._semantic[rows].contiguous()
    m.eval()
    return OpticalView(m,rows,uid[rows])
