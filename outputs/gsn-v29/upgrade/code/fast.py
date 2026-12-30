from reconstruct import *
import diff_surfel_rasterization as raster
def fast(m,setting):
    r=raster.GaussianRasterizer(raster_settings=raster.GaussianRasterizationSettings(**setting._asdict()))
    y,_,aux=r(means3D=m.xyz,means2D=m.dummy,shs=torch.cat((m.dc,m.rest),dim=1),
          opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=F.normalize(m.quat,dim=1))
    return y,aux[1]
if __name__=='__main__':
    m=Scene(U/'fields/Barn/sam2.ply')
    p,c=read_plan('Barn')
    cfg=setting(c[0],3)
    def check(fn):
        for u in [m.dc,m.rest,m.op,m.quat,m.radius]:u.grad=None
        y,a=fn(m,cfg)
        (y-.55).abs().mean().backward()
        return [y.detach(),a.detach()]+[v.grad.detach() for v in [m.dc,m.rest,m.op,m.quat,m.radius]]
    x=check(Scene.render);y=check(fast)
    for a,b in zip(x,y):
        print(a.shape,float((a-b).abs().max()),float((a-b).norm()/a.norm()))
    for fn in [Scene.render,fast]:
        torch.cuda.synchronize();tt=time.monotonic()
        for i in range(60):check(fn)
        torch.cuda.synchronize()
        print(fn,(time.monotonic()-tt)/60)
