from rgb import *
import paired_eval as p
@torch.no_grad()
def test(s,ids=None):
 cand=[H/'current'/('d_'+s),L/'rgb'/('d_'+s)]
 for root in cand:
  if not (root/'sam2.json').exists():continue
  m=op.Scene(root/'sam2.ply');cam=p.get(s)
  for v in ids or sorted(p.groups(s))[:2]:
   d=cam[v];c=d['new'];w,h=c['size'];x=p.photo(d);gt=op.image(x);valid,warp=p.grid(d)
   row=[]
   for k in [1.,.5,1.5,2.,1920/w]:
    w1,h1=round(w*k),round(h*k);K=[a*b for a,b in zip(c['K'],[w1/w,h1/h]*2)]
    y,a=b.fast(m,op.setting(dict(c,K=K,size=[w1,h1]),3))
    y=F.interpolate(y[None],(h,w),mode='bilinear',antialias=True,align_corners=False)[0]if k!=1 else y
    y=warp(y).clamp(0,1)
    row.append([round(k,2),round(float(-10*torch.log10((y-gt).square()[:,valid].mean())),2),round(float(a.mean()),3)])
   print(s,root.parent.name,v,row)
if __name__=='__main__':
 b.settings();torch.cuda.set_per_process_memory_fraction(.17)
 for s in sys.argv[1:] or ['room','Horse']:test(s)

