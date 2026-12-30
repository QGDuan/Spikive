"""CPU-only regression tests for semantic selection and paired IoU accounting."""
from types import SimpleNamespace as Record
import unittest
import torch
from semantic_density import SemanticDensity
from semantic_effects import decompose


def setup(n=2):
    feature=torch.zeros(n,32)
    feature[:,0]=1.
    g=Record(get_xyz=torch.zeros(n,3),get_semantic=feature,
             get_scaling=torch.ones(n,2),percent_dense=.01,
             xyz_gradient_accum=torch.zeros(n,1),denom=torch.ones(n,1))
    trainer=Record(gaussians=g,densification=Record(densify_from_iter=0,densify_until_iter=100))
    return g,trainer


def frame(n=2):
    h=w=9
    teacher=torch.zeros(32,h,w)
    teacher[1]=1.
    teacher[0,4,4]=1.
    teacher[1,4,4]=0.
    return dict(visibility_filter=torch.ones(n,dtype=torch.bool),
                rend_alpha=torch.ones(1,h,w),surf_depth=torch.ones(1,h,w),
                radii=torch.full((n,),6),semantic=teacher,
                rend_fgt_dist=torch.zeros(1,h,w),rend_fcf_dist=torch.zeros(1,h,w))


def camera(name):
    return Record(image_width=9,image_height=9,image_name=name,full_proj_transform=torch.eye(4))


class TestDensification(unittest.TestCase):
    def test_visibility_and_repeat_cameras(self):
        g,t=setup();s=SemanticDensity(t);p=frame()
        g.get_xyz[1,0]=2.
        s.observe(g,p,camera('a'),5);s.observe(g,p,camera('a'),10)
        self.assertEqual(s.views.tolist(),[1.,0.])
        s.observe(g,p,camera('b'),15)
        self.assertEqual(s.views.tolist(),[2.,0.])
        self.assertEqual(s.span.tolist(),[1.,0.])
        p['rend_alpha'].fill_(.05);s.observe(g,p,camera('c'),20)
        p['rend_alpha'].fill_(1.);p['surf_depth'].fill_(.7);s.observe(g,p,camera('d'),25)
        p['surf_depth'].fill_(1.);p['semantic'].zero_();s.observe(g,p,camera('e'),30)
        self.assertEqual(s.views.tolist(),[2.,0.])
        g.xyz_gradient_accum[:,0]=torch.tensor([.9,1.05])
        backup=g.get_semantic.clone()
        s.allocate(g,1.,5.)
        self.assertEqual(s.rows[-1]['promoted'],1)
        self.assertEqual((g.xyz_gradient_accum>=1).reshape(-1).tolist(),[True,False])
        self.assertTrue(torch.equal(g.get_semantic,backup))
        self.assertFalse(s.used)
        self.assertIsNone(s.mass)

    def test_one_camera_has_no_bonus(self):
        g,t=setup();s=SemanticDensity(t)
        s.observe(g,frame(),camera('a'),5)
        g.xyz_gradient_accum[:,0]=torch.tensor([.94,1.01])
        s.allocate(g,1.,5.)
        self.assertEqual(s.rows[0]['promoted'],0)
        self.assertEqual(s.rows[0]['supported'],0)

    def test_paused_growth(self):
        g,t=setup();s=SemanticDensity(t)
        for i in [5,10]:s.observe(g,frame(),camera(str(i)),i)
        g.xyz_gradient_accum.fill_(1.)
        s.allocate(g,1.e12,5.)
        self.assertEqual(s.rows[-1]['budget'],0)
        self.assertEqual(s.rows[-1]['selected'],0)
        self.assertEqual(s.rows[-1]['priority_accepted'],0.)

    def test_spare_budget_under_duplicate_pressure(self):
        g,t=setup(300);s=SemanticDensity(t)
        g.get_scaling[:100,0]=80.
        g.xyz_gradient_accum[:100]=1.1
        g.xyz_gradient_accum[140]=.85
        s.mass=torch.ones(300)*4
        s.span=torch.zeros(300);s.span[140]=4
        s.views=torch.ones(300)*4
        s.allocate(g,1.,4.)
        row=s.rows[-1]
        self.assertEqual([row[k] for k in ('old_thin','new_thin','budget','selected')],[100,0,100,1])
        self.assertEqual(row['promoted'],1)
        self.assertEqual(row['demoted'],100)

    def test_full_vector_fallback(self):
        g,t=setup()
        g.get_semantic[1,31]=.125
        s=SemanticDensity(t)
        self.assertFalse(s.fast)
        s.observe(g,frame(),camera('a'),5)
        s.allocate(g,1.,5.)
        self.assertEqual(s.rows[0]['unique_semantic'],2)

    def test_trainable_features_rejected(self):
        g,t=setup();g.get_semantic.requires_grad_()
        self.assertRaises(ValueError,SemanticDensity,t)


class TestProjection(unittest.TestCase):
    def test_symmetric_accounting(self):
        def obs(empty,miss,spill):
            return dict(src=1,x=2,y=3,source='True',name='test',size='large',step=100,
                        gt_px=100,px=100-empty-miss+spill,fp=spill,fn=empty+miss,
                        coverage=1-empty/100.,iou=(100-empty-miss)/(100+spill))
        a,b=obs(10,20,35),obs(2,7,40)
        forward=decompose(a,b);reverse=decompose(b,a)
        for k in ('delta_iou','coverage_effect','signal_effect','spill_effect'):
            self.assertAlmostEqual(forward[k],-reverse[k])
        self.assertGreater(forward['coverage_effect'],0)
        self.assertGreater(forward['signal_effect'],0)
        self.assertLess(forward['spill_effect'],0)
        self.assertAlmostEqual(decompose(obs(100,0,0),obs(0,0,0))['coverage_effect'],1.)


if __name__=='__main__':unittest.main()
