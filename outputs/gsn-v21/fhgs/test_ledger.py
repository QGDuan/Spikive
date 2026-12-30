"""Executable integration tests against core/model.py. No changes to the project."""
from pathlib import Path
import tempfile,copy
import unittest
import torch
import numpy as np
from utils.config import set_device
from utils.math import BasicPointCloud
from core.model import GaussianModel
from lineage import protect_last
from checkpoint21 import TrackedField

def field(n=9):
    device=torch.device('cpu')
    set_device(device)
    a=np.arange(n,dtype='f4')
    p=np.broadcast_to(a[:,None],(n,3)).copy()/n
    src=BasicPointCloud(p,p,np.zeros_like(p),semantics=np.arange(n*32,dtype='f4').reshape(n,32),
                        livo_confidences=a+.5,livo_source_flags=(a*7).astype('i8'))
    model=GaussianModel(3,32,device=device)
    model.init_from_pointcloud(src)
    with torch.no_grad():
        model._scaling[::2].fill_(np.log(.005))
        model._scaling[1::2].fill_(np.log(.05))
        model._snn_sh_weights[:,0]=torch.from_numpy(a)
        model._snn_thresholds[:,0]=torch.from_numpy(a)*.01
    model.setup_optimizer({},1.)
    # Make sure Adam state and parameter rows stay aligned through dimension changes.
    sum(p.square().sum()*0 for p in model.parameters()).backward()
    model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)
    return model

def cycle(m):
    g=torch.ones(m.num_points,1)
    m.densify_and_clone(g,.5,1.)
    m.densify_and_split(g,.5,1.)

class CoreTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(143)

    def test_minimal_protection(self):
        for n in range(1,101):
            x=torch.cat([torch.arange(n),torch.randint(n,(3*n,))])
            x=x[torch.randperm(len(x))]
            p=torch.randint(4,(len(x),)).float()
            remove=torch.rand(len(x))<.84
            expected=remove.clone()
            for i in range(n):
                rows=torch.where(x==i)[0]
                if remove[rows].all():
                    expected[rows[torch.argmax(p[rows])]]=False
            self.assertTrue(torch.equal(protect_last(x,remove,p,n),expected))

    def assert_current(self,m,l):
        l.validate()
        self.assertEqual(len(l.serial),m.num_points)
        self.assertEqual(len(l.serial.unique()),m.num_points)
        self.assertTrue(torch.equal(m.livo_source_flags,l.uid*7))
        self.assertTrue(torch.equal(m.livo_confidences,l.uid+.5))
        self.assertTrue(torch.equal(m._snn_sh_weights[:,0],l.uid.float()))
        self.assertTrue(torch.equal(m._snn_thresholds[:,0],l.uid.float()*.01))
        for g in m.optimizer.param_groups:
            p=g['params'][0]
            self.assertEqual(p.shape[0],m.num_points)
            self.assertEqual(m.optimizer.state[p]['exp_avg'].shape,p.shape)
        self.assertFalse(m._semantic.requires_grad)
        self.assertIsNone(m._semantic.grad)

    def test_native_births_pruning_and_resume(self):
        m=field()
        l=TrackedField(m,'scene','sam1')
        cycle(m)
        self.assertEqual(m.num_points,18)
        self.assertEqual(len(l.parent),22)
        self.assert_current(m,l)
        # Native split children replace odd parents. Clone + split once more.
        cycle(m)
        self.assertEqual(m.num_points,36)
        m.prune_points(l.serial%2==0)
        self.assert_current(m,l)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ids.npz'
            sha=l.save(p)
            # Restore the Gaussian tensors and optimizer separately.
            copy_m=field(m.num_points)
            copy_m.load_state_dict(m.state_dict())
            copy_m.livo_confidences=m.livo_confidences.clone()
            copy_m.livo_source_flags=m.livo_source_flags.clone()
            copy_m.optimizer.load_state_dict(copy.deepcopy(m.optimizer.state_dict()))
            with self.assertRaisesRegex(ValueError,'owner'):
                TrackedField.resume(copy_m,'scene','sam2',p,sha)
            with self.assertRaisesRegex(ValueError,'owner'):
                TrackedField.resume(copy_m,'else','sam1',p,sha)
            with self.assertRaisesRegex(ValueError,'archive'):
                TrackedField.resume(copy_m,'scene','sam1',p,'wrong')
            before=copy_m._semantic.clone()
            copy_m._semantic[0,0]+=1
            with self.assertRaisesRegex(ValueError,'physical'):
                TrackedField.resume(copy_m,'scene','sam1',p,sha)
            copy_m._semantic.copy_(before)
            b=TrackedField.resume(copy_m,'scene','sam1',p,sha)
            self.assertTrue(torch.equal(b.uid,l.uid) and torch.equal(b.parent,l.parent))
            self.assertTrue(torch.equal(b.serial,l.serial))
            self.assert_current(copy_m,b)
            cycle(copy_m)
            self.assert_current(copy_m,b)
            copy_m.prune_points(torch.ones_like(b.uid,dtype=torch.bool))
            self.assertEqual(copy_m.num_points,b.n)
            self.assert_current(copy_m,b)

    def test_foreign_updates_are_rejected(self):
        m=field()
        l=TrackedField(m,'scene','dinov3')
        with self.assertRaises(RuntimeError):
            m.update_semantics([1],torch.zeros(1,32))
        with self.assertRaises(RuntimeError):
            m.add_points(torch.zeros(1,3),torch.zeros(1,3))
        with self.assertRaises(RuntimeError):
            TrackedField(m,'scene','radio')
        self.assert_current(m,l)
        m._semantic[0,0]+=1
        with self.assertRaises(AssertionError):
            l.validate()

if __name__=='__main__':
    unittest.main(verbosity=2)
