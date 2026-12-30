"""Run with the V4 env.sh, using either 'cpu' or 'cuda' as the optional argument."""
import csv
from pathlib import Path
import sys, tempfile
from types import SimpleNamespace as NS

import torch
from uncertainty_density import UncertaintyDensity, install, _axes


def verify(device):
    dtype = torch.float32
    def t(x):
        return torch.tensor(x, dtype=dtype, device=device)
    xyz = t([[0,0,1]]*4)
    f = t([[1,0,0]]*4)
    f0 = f.clone()
    scale = t([[.2,.2]]*2+[[.05,.05]]*2)
    scores = t([[1.03],[.90],[1.03],[.90]])
    g = NS(get_xyz=xyz, get_semantic=f, get_rotation=t([[1,0,0,0]]*4),
           get_scaling=scale, xyz_gradient_accum=scores.clone(), denom=t([[1.]]*4),
           percent_dense=.1, densify_and_prune=lambda *args:'native')
    tr = NS(gaussians=g, densification=NS(densify_from_iter=0, densify_until_iter=100),
            loss_computer=lambda *args:'base')
    cam = NS(full_proj_transform=t([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,0,0]]),
             image_width=81,image_height=81)
    image = torch.ones((1,81,81),device=device)
    teacher = torch.cat([image, image*0, image*0])
    teacher[:,40,40] = t([0.,1.,0.])
    pkg = dict(visibility_filter=torch.ones((4,),device=device,dtype=torch.bool),
               surf_depth=image, rend_alpha=image, semantic=teacher)
    dx, dy = _axes(g)
    assert torch.allclose(dx[:,0],scale[:,0]) and torch.allclose(dy[:,1],scale[:,1])
    rng0 = torch.cuda.get_rng_state() if device=='cuda' else torch.get_rng_state()
    ctl = UncertaintyDensity(tr)
    # Explicit pairwise sum on unequal camera weights must recover the
    # constant-memory estimator, including cross-view sign handling.
    rows = (t([1,.4,.3,.2,0]),t([.9,.6,.3,.1,.2]),t([.3,.7,.8,.3,.1]))
    weights = (.95,.88,.3)
    for row,wgt in zip(rows,weights):
        ctl.accumulate(row[:,None],t([wgt]))
    cross = sum(4*weights[i]*weights[j]*((a-a.mean())*(b-b.mean())).mean()
                for i,a in enumerate(rows) for j,b in enumerate(rows) if i!=j)
    edge, _, conflict, _ = ctl.uncertainty()
    m=sum(weights)
    assert torch.allclose(edge,cross/(m*(m+1)*(1+conflict)))
    ctl.clear()
    p = t([[1,1,1,1],[1,0,0,0],[1,0,0,0],[1,0,0,0],[1,0,0,0]])
    q = t([1,1,1,1])
    ctl.accumulate(p,q)
    assert not ctl.uncertainty()[0].any()
    x = p.clone()
    x[:,2] = 1-p[:,2]
    for _ in range(3):
        ctl.accumulate(x,q)
    edge, spatial, disagreement, pairs = ctl.uncertainty()
    assert edge[0]==0 and edge[1] > edge[2] and disagreement[2]>0 and torch.all(pairs==12.)
    assert torch.allclose(edge[[1,3]], t([.384,.384]))
    ctl.allocate(g,1.,1.)
    assert torch.equal(g.xyz_gradient_accum[:,0],t([0,1.25,0,1.25]))
    assert ctl.summary()['promoted_splits']==1 and ctl.summary()['promoted_clones']==1
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'record.csv'
        ctl = install(tr,path,stride=1)
        for j in range(1,7):
            cam.image_name=str(j//2)
            assert tr.loss_computer(pkg,cam,j)=='base'
        assert len(ctl.used)==4 and torch.all(ctl.views==4)
        assert torch.all(ctl.uncertainty()[0]>.35)
        assert g.densify_and_prune(1.,.05,1.,None)=='native'
        assert not ctl.used and ctl.mass is None
        assert len(list(csv.DictReader(path.open())))==1
        pkg['surf_depth'] = .5*image
        tr.loss_computer(pkg,cam,7)
        assert not ctl.mass.any()
        g.densify_and_prune(1.e12,.05,1.,None)
        assert ctl.rows[-1]['budget']==ctl.rows[-1]['selected']==0
    rng1 = torch.cuda.get_rng_state() if device=='cuda' else torch.get_rng_state()
    assert torch.equal(rng0,rng1)
    assert torch.equal(f.view(torch.int32),f0.view(torch.int32)) and not f.requires_grad
    print('uncertainty',device,'OK',ctl.summary())

@torch.no_grad()
def verify_native():
    """Use the corrected FHGS model's actual clone, split and pruning methods."""
    root = Path(__file__).resolve().parents[3]/'work/interactive/corrected'
    sys.path[:0] = [str(root),str(root/'libs')]
    from core.model import GaussianModel
    from utils.math import build_rotation
    g = GaussianModel(device=torch.device('cuda'))
    f = torch.eye(4,32,device=g.device)
    t = lambda x: torch.tensor(x,dtype=torch.float32,device=g.device)
    z = lambda *shape: torch.zeros(*shape,device=g.device)
    g.densification_postfix(z(4,3),z(4,1,3),z(4,15,3),z(4,1),
        t([[.2,.1]]*2+[[.05,.04]]*2).log(),t([[2,3,4,-2]]*4),f)
    g.setup_optimizer({'percent_dense':.1},1.)
    g.denom.fill_(1)
    g.xyz_gradient_accum.copy_(t([[1.03],[.90],[1.03],[.90]]))
    axes=torch.stack(_axes(g),2)
    assert torch.allclose(axes,build_rotation(g._rotation)[:,:,:2]*g.get_scaling[:,None,:])
    tr = NS(gaussians=g,densification=NS(),loss_computer=None)
    ctl = install(tr)
    p = t([[1,1,1,1],[1,0,1,0],[1,0,1,0],[1,0,1,0],[1,0,1,0]])
    for _ in range(4):
        ctl.accumulate(p,t([1,1,1,1]))
    g.densify_and_prune(1.,.05,1.,None)
    expected=f[[0,2,3,3,1,1]]
    assert not g.get_semantic.requires_grad
    assert torch.equal(g.get_semantic.view(torch.int32),expected.view(torch.int32))
    assert ctl.summary()['promoted_splits']==1 and ctl.summary()['promoted_clones']==1
    print('corrected FHGS split and clone OK',ctl.summary())

if __name__=='__main__':
    device = sys.argv[1] if len(sys.argv)>1 else 'cpu'
    verify(device)
    if device=='cuda':
        verify_native()
