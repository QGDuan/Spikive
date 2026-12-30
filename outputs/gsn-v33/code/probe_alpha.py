from reobserve import *
s='stump';d=A/'accurate'/s
c=read(d/'input.json')['cameras']['10093']
w,h=c['size'];m=op.Scene(d/'sam2.ply')
cfg=rs(c); colors=torch.ones_like(m.xyz,requires_grad=True)
y,_,aux=raster.GaussianRasterizer(raster_settings=cfg)(means3D=m.xyz,means2D=m.dummy,colors_precomp=colors,opacities=m.op.detach().sigmoid(),scales=m.radius.detach().exp(),rotations=F.normalize(m.quat.detach(),dim=1))
print(w,h,float(y[0].double().sum()),float(aux[1].double().sum()),float((y[0]-aux[1]).abs().mean()))
for size in [1,2,4,8]:
 total=0.
 for row in range(size):
  for col in range(size):
   grad=torch.zeros_like(y)
   grad[:,row::size,col::size]=moments(w,h)[:,row::size,col::size]
   q=torch.autograd.grad(y,colors,grad_outputs=grad,retain_graph=True)[0]
   total=total+q.double()
 print(size, float(total[:,0].sum()),float(total[:,0].max()),float(total[:,0].sum()/aux[1].double().sum()-1))
