"""Compare the instrumented *actual* rasterizer to an independent ordered-ray reference.

Run with python -m unittest discover -s tests -p test_fhgs_loss.py after
rebuilding libs/non_diff_mechanism in place. No trained models required.
"""
from types import SimpleNamespace
import unittest
import torch


def _ray(scales=(.28, .37, .43), order=(0, 1, 2), zero_target=False, tiles=1):
    from core import renderer
    from utils.math import getProjectionMatrix
    from unittest.mock import patch
    n = len(scales)
    side = 15 if tiles == 1 else 16 * tiles
    fov = 1.5707963267948966
    # One stack on each tile. Each centre ray has G=1 at every layer.
    anchors = [7 + 16 * i for i in range(tiles)]
    ij = torch.cartesian_prod(torch.tensor(anchors), torch.tensor(anchors))
    xy = ((ij[:, [1, 0]].float() + .5) * (2 / side) - 1).repeat_interleave(n, dim=0)
    z = (torch.arange(n).float() + 1).repeat(len(ij))[:, None]
    xyz = torch.cat((xy * z, z), dim=1).cuda()
    p = torch.tensor(scales, device='cuda').repeat(len(ij))[:, None].requires_grad_()
    sem = torch.zeros((len(xyz), 32), device='cuda')
    vec = torch.tensor([[2., 0., 0.], [0., 3., 0.], [.4, .5, .3], [0., 0., 0.]], device='cuda')
    indices = torch.tensor(order).repeat(len(ij), 1)
    if tiles > 1:
        indices = (indices + torch.arange(len(ij))[:, None]) % 3
    sem[:, :3] = vec[indices.flatten().cuda()]
    gt = torch.zeros((32, side, side), device='cuda')
    if not zero_target:
        gt[0] = 1
    camera = SimpleNamespace(FoVx=fov, FoVy=fov, image_height=side, image_width=side,
        world_view_transform=torch.eye(4, device='cuda'),
        full_proj_transform=getProjectionMatrix(.2, 100., fov, fov).T.contiguous().cuda(),
        camera_center=torch.zeros(3, device='cuda'), semantic=gt)
    m = SimpleNamespace(get_xyz=xyz, active_sh_degree=0, get_opacity=p,
        get_scaling=torch.full_like(xyz[:, :2], .04 / tiles).contiguous(),
        get_rotation=torch.tensor([[1., 0., 0., 0.]],device='cuda').repeat(len(xyz),1),
        get_semantic=sem, get_snn_sh_weights=xyz.new_zeros((len(xyz),16)),
        get_snn_thresholds=torch.zeros_like(p))
    captured = {}
    orig = renderer.GaussianRasterizer.forward

    def record(*args, **kwargs):
        o = orig(*args, **kwargs)
        captured['map'] = o[2]
        return o

    color = xyz.new_full(xyz.shape, .5)
    with patch.object(renderer.GaussianRasterizer, 'forward', record):
        pkg = renderer.render(camera, m, SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.),
                              xyz.new_zeros(3), override_color=color)
    y, x = ij.T.cuda()
    observed = {k: captured['map'][c, y, x] for k, c in [('cf', 7), ('mass', 8), ('gt', 9)]}
    observed['alpha'] = pkg['rend_alpha'][0, y, x]
    observed['red'] = pkg['render'][0, y, x]
    observed['renderer_cf'] = pkg['rend_fcf_dist'][0, y, x]
    observed['renderer_gt'] = pkg['rend_fgt_dist'][0, y, x]
    a = p.double().view(-1, n).clamp(max=.99)
    weights = a * torch.cat((torch.ones_like(a[:, :1]), (1 - a).cumprod(1)[:, :-1]), 1)
    f = torch.nn.functional.normalize(sem.double().view(-1,n,32), dim=2)
    valid = f.norm(dim=2) > 0
    d = 2 * torch.sigmoid(100 * (.85 - f[:, :, 0])) * valid * (not zero_target)
    pairs = (1 - f @ f.transpose(1, 2)).tril(-1)
    cf = ((d * weights)[:, :, None] * pairs * (weights * valid)[:, None, :]).sum((1, 2))
    total = weights.sum(1)
    ext = (d * weights).sum(1)
    reference = dict(cf=cf, mass=total, gt=ext, alpha=total, red=total * .5, renderer_cf=cf, renderer_gt=ext)
    return p, observed, reference


@unittest.skipUnless(torch.cuda.is_available(), 'FHGS CUDA kernel required')
class FHGSChannels(unittest.TestCase):
    def setUp(self):
        from utils import get_device, set_device
        self.addCleanup(set_device, get_device())
        set_device('cuda')

    def _check(self, **kwargs):
        p, measured, expected = _ray(**kwargs)
        for key, value in measured.items():
            with self.subTest(channel=key):
                torch.testing.assert_close(value, expected[key].float(), rtol=2.e-5, atol=3.e-6)
                grad = torch.autograd.grad(value.sum(), p, retain_graph=True)[0]
                target = torch.autograd.grad(expected[key].sum(), p, retain_graph=True)[0]
                torch.testing.assert_close(grad, target, rtol=3.e-5, atol=3.e-6)

    def test_ordered_layers(self):
        self._check()
        self._check(scales=(.33,.45), order=(1,0))
        self._check(scales=(.33,.45), order=(0,1))

    def test_invalid_features(self):
        self._check(order=(3,1,2))
        self._check(order=(0,3,2))
        self._check(zero_target=True)

    def test_saturated_semantic_channels(self):
        # RGB and alpha retain the rasterizer's customary straight-through
        # estimator at the 0.99 cap. Check the feature derivatives separately.
        p, measured, expected = _ray(scales=(.995, .25, .35))
        for key in ('renderer_cf', 'renderer_gt', 'mass'):
            actual = torch.autograd.grad(measured[key].sum(), p, retain_graph=True)[0]
            target = torch.autograd.grad(expected[key].sum(), p, retain_graph=True)[0]
            torch.testing.assert_close(actual, target, rtol=3.e-5, atol=3.e-6)

    def test_independent_tiles(self):
        self._check(tiles=8)


if __name__ == '__main__':
    unittest.main()
