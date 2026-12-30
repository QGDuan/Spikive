"""Input-isolation tests for matched activation curves, zero support and masked views."""
from project import *
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(300*2**20/torch.cuda.get_device_properties(0).total_memory)
torch.backends.cuda.matmul.allow_tf32=False
def check():
    torch.manual_seed(17)
    x=F.normalize(torch.randn(256,15,32,device='cuda'),dim=-1)
    xyz=torch.randn(256,3,device='cuda')
    cam=torch.randn(15,3,device='cuda')
    p=torch.rand(256,15,device='cuda');b=(255*torch.rand_like(p)).round()
    p[0]=b[0]=0
    p[1,1:]=b[1,1:]=0
    p[2,2:]=b[2,2:]=0
    x[2,0]=-x[2,1]
    for h in range(15):
        result,count=build(x,p,b,xyz,cam,h)
        assert torch.isfinite(result).all() and torch.isfinite(count).all()
        assert not result[0].any()and not count[0].any()
        if h!=0:
            torch.testing.assert_close(result[1],x[1,0].expand_as(result[1]))
        xx=x.clone();pp=p.clone();bb=b.clone()
        xx[:,h].fill_(float('nan'));pp[:,h].fill_(float('nan'));bb[:,h].fill_(float('nan'))
        result1,count1=build(xx,pp,bb,xyz,cam,h)
        assert torch.equal(result,result1) and torch.equal(count,count1)
        new=cam.clone();new[h]*=-2
        changed,_=build(x,p,b,xyz,new,h)
        assert torch.equal(result[:,:-1],changed[:,:-1])
        assert not torch.equal(result[:,-1],changed[:,-1])
    assert abs(((1+C)*.5)**GAMMA-.5)<1e-14
    assert abs(1/(1+(1-C)/(1-C))-.5)<1e-14
    print('15 masked camera mutations, angular dependence, empty cells, single observations and antipodes verified.')
if __name__=='__main__':check()
