"""CPU-only checks. No camera, weights, masks or external dataset required."""
import pathlib, sys, unittest
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'outputs/spikive-01-direct/code'))
from train import Cell, current, kernel, synapse, objective, recurrence

class CellTest(unittest.TestCase):
    def test_null_and_gradients(self):
        torch.manual_seed(42)
        n=13
        x=torch.randn(n,35)
        idx=torch.arange(n)
        adj=(idx[:,None]+torch.arange(1,13)[None,:])%n
        net=Cell()
        a=net(x)
        logits=current(x,x,a,a)
        self.assertFalse(logits.any())
        raw,edge=synapse(x,adj,a,kernel(x,adj))
        self.assertFalse(edge.any() or raw.any())
        y=torch.eye(n)
        loss=objective(logits,y,torch.ones_like(y,dtype=torch.bool))
        loss.backward()
        grad=net.out.weight.grad
        self.assertTrue(grad[:16].abs().sum()>0 and grad[16:].abs().sum()>0)
        self.assertIsNone(x.grad)
        blind=torch.zeros_like(y,dtype=torch.bool)
        self.assertEqual(objective(logits,y,blind).item(),0.)

    def test_leak(self):
        n=13
        x=torch.zeros(n,35);x[:,0]=torch.arange(n)
        adj=(torch.arange(n)[:,None]+torch.arange(1,13)[None,:])%n
        b=torch.zeros(n,3);b[1:4,1]=torch.tensor([1.,-.55,-.3])
        q=torch.zeros(n,16)
        edge=torch.zeros(n,12);edge[0,1]=edge[0,2]=edge[3,11]=1
        src=torch.tensor([0])
        for raw,expected in [(0.,[1,2,3]),(-100.,[1,3])]:
            mem=torch.tensor([raw,.5413248546])
            out=recurrence(x,(q,q,b),adj,edge,src,mem)
            self.assertEqual(torch.where(out[0]>0)[0].tolist(),expected)

if __name__=='__main__':
    unittest.main()
