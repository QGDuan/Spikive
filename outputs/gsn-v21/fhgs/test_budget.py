"""The optical limiter is per-UID, one-sided and preserves sibling ratios."""
import unittest
import torch
from budget import FamilyBudget
from test_ledger import field
from checkpoint21 import TrackedField

class Bundle:
    def __init__(self,p,area):
        self._opacity=torch.as_tensor(p,dtype=torch.float32).logit()[:,None]
        self._scaling=torch.as_tensor(area,dtype=torch.float32).log()[:,None].expand(-1,2)*.5

    @property
    def get_opacity(self):
        return self._opacity.sigmoid()

class BudgetTest(unittest.TestCase):
    def test_limits_exactly_the_violating_groups(self):
        base=Bundle([.8,.7,.5],[1.,1.,1.])
        b=FamilyBudget(base)
        x=Bundle([.4,.6,.5,.7,.1,.2],[.25,.25,3.,2.,.6,.5])
        uid=torch.arange(3).repeat_interleave(2)
        before=x.get_opacity[:,0]
        logits=x._opacity.detach().clone()
        evidence=b.project(x,uid,True)
        self.assertEqual(evidence['active'],2)
        self.assertEqual(evidence['area_limited'],1)
        expected=before*torch.tensor([.8,.7/(.5*3+.7*2),1.])[uid]
        torch.testing.assert_close(x.get_opacity[:,0],expected)
        self.assertTrue(torch.equal(logits[-2:],x._opacity[-2:]))
        torch.testing.assert_close(x.get_opacity[::2,0]/x.get_opacity[1::2,0],before[::2]/before[1::2])
        fitted=x.get_opacity.clone()
        b.project(x,uid)
        torch.testing.assert_close(x.get_opacity,fitted)

    def test_repeated_physical_cloning(self):
        m=field()
        l=TrackedField(m,'qa','sam1')
        budget=FamilyBudget(m)
        before=m._xyz.clone()
        with torch.no_grad():
            for _ in range(9):
                m.densify_and_clone(torch.ones(m.num_points,1),.5,1.)
                budget.project(m,l.uid,True)
        l.validate()
        self.assertTrue(torch.equal(m._xyz,before[l.uid]))
        a,b=budget.grouped(m,l.uid,m.get_opacity[:,0])
        torch.testing.assert_close(a,budget.alpha,rtol=1e-4,atol=1e-6)
        torch.testing.assert_close(b,budget.alpha,rtol=1e-4,atol=1e-6)

    def test_sparse_and_underweight_families_are_not_filled(self):
        torch.manual_seed(115)
        for n in [1,3,19,71]:
            uid=torch.cat([torch.arange(n),torch.randint(n,(3*n,))])
            original=Bundle(.1+torch.rand(n)*.8,torch.rand(n)+.01)
            m=Bundle(.05+torch.rand(len(uid))*.8,torch.rand(len(uid))+.01)
            budget=FamilyBudget(original)
            p=m.get_opacity[:,0]
            a,b=budget.grouped(m,uid,p)
            factor=(budget.alpha/torch.maximum(a,b)).clamp_max(1)
            budget.project(m,uid,True)
            torch.testing.assert_close(m.get_opacity[:,0],p*factor[uid])
            self.assertTrue((m.get_opacity[:,0]<=p+1.e-6).all())

if __name__=='__main__':
    unittest.main(verbosity=2)
