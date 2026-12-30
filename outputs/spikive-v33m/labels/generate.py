"""Training-only teacher labels from independent positive prompts at optical peak addresses."""
from common import *
import torch as t, inspect
from core.gsn_features.sam_family import SAM2
def deny(event,args):
 if event=='open' and isinstance(args[0],str) and any(x in args[0].lower() for x in ('/judge/','/timejudge/','/references/','/masks/','/masked-main/','/gsn-v14/','/predictions/','/confirm/','/references.csv','/stim/')):
  raise PermissionError(args[0])
def atomic_npz(dst,**data):
 tmp=dst.with_suffix('.partial')
 with tmp.open('wb')as f:np.savez(f,**data)
 tmp.replace(dst)
@t.inference_mode()
def scene(s,plan,pred,info):
 start=time.monotonic();t.cuda.reset_peak_memory_stats()
 cfg=read(T/f'learn/models/{s}.json')
 seeds=np.array([c['seed']for c in cfg['trace']['starts']],np.int32)
 K=len(seeds);assert K==len(set(seeds))==32
 with np.load(address(s),allow_pickle=False)as z:
  vs=z['views'];xy=z['xy'];peaks=z['peak']
 assert vs.tolist()==[c['view']for c in plan] and len(vs)==15
 valid=peaks>0;assert np.isfinite(peaks).all() and (peaks>=0).all()
 n=valid.shape[1]
 # Regenerate the complete V33 physical address table, including the explicit unknowns.
 tab=np.full((n,15),-1,np.int32)
 for i,c in enumerate(plan):
  ok=valid[i];raw=xy[i,ok].astype('f8')+.5;size=np.array(c['size'])
  u,v=np.floor(raw*(64/size) if s.startswith('d_') else raw*64/size).astype('i4').T
  assert min(u.min(),v.min())>=0 and max(u.max(),v.max())<64
  tab[ok,i]=4096*i+64*v+u
 grid=sha(tab);assert grid==cfg['source'].get('grid',cfg['source'].get('obs')),(s,grid)
 del tab,peaks
 yes=t.zeros((K,4,n),device='cuda',dtype=t.uint8);den=t.zeros((K,n),device='cuda',dtype=t.uint8)
 order=np.full((K,15,3),-1,np.int8);rank=np.full((K,15),-1,np.int8)
 logs=[];photos=[]
 out=L/'obs'/s;out.mkdir(parents=True,exist_ok=True)
 for v,c in enumerate(plan):
  if not c['allow']:continue
  view=c['view'];w,h=c['size'];im=rgb(c['source'])
  assert sha(im)==c['rgb'] and im.shape==(h,w,3)
  src=np.flatnonzero(valid[v,seeds]);ok=valid[v]
  assert (xy[v,ok]>=0).all()and (xy[v,ok]<[w,h]).all()
  pix=t.as_tensor((xy[v,:,1].astype('i8')*w+xy[v,:,0]).clip(0,h*w-1),device='cuda');vis=t.as_tensor(ok,device='cuda')
  preds=[]
  if len(src):pred.set_image(im)
  for j,q in enumerate(src):
   i=int(q);seed=int(seeds[i]);x,y=map(int,xy[v,seed])
   coords=np.array([[x,y]],'f4');labels=np.ones(1,'i4')
   m0,xx,ll,b=pred._prep_prompts(coords,labels,None,None,True)
   masks,scores,lo=pred._predict(xx,ll,b,m0,True,False)
   ma=masks[0];score=scores[0].cpu().numpy()
   assert ma.shape==(3,h,w) and ma.dtype==t.bool and np.isfinite(score).all() and t.isfinite(lo).all()
   if j==0:
    ref,rscore,_=pred.predict(point_coords=coords,point_labels=labels,multimask_output=True,normalize_coords=True)
    assert np.array_equal(ref,ma.cpu().numpy()) and np.array_equal(rscore,score)
   area=ma.sum(dim=(1,2)).cpu().numpy()
   ids=area.argsort(kind='stable');top=int(score.argmax());idx=list(ids)+[top]
   order[i,v]=ids;rank[i,v]=idx.index(top)
   accepted=ma.reshape(3,-1)[:,pix]&vis
   yes[i]+=accepted[idx].byte();den[i]+=vis.byte()
   hit=ma[:,y,x].cpu().numpy()
   pack=np.packbits(ma.cpu().numpy().reshape(3,-1),axis=1)
   preds.append(pack)
   logs.append(dict(scene=s,source_index=i,seed=seed,slot=v,view=view,x=x,y=y,rank=int(rank[i,v]),token=top,packed=sha(pack),**{f'area_{k}':int(area[a])for k,a in enumerate(idx)},**{f'hit_{k}':int(hit[a])for k,a in enumerate(idx)},**{f'score_{k}':float(score[a])for k,a in enumerate(idx)}))
  if len(src):pred.reset_predictor()
  atomic_npz(out/f'{view}.npz',masks=np.asarray(preds,dtype='u1'),rows=src,size=c['size'])
  photos.append(dict(view=view,prompts=len(src),sha=hd(out/f'{view}.npz'),rgb=c['rgb']))
 y=yes.cpu().numpy();d=den.cpu().numpy()
 assert (y<=d[:,None,:]).all()
 assert np.array_equal(d[np.arange(K),seeds],(rank>=0).sum(1))
 # A missed positive is recorded unchanged as the teacher's actual output.
 dst=L/f'{s}.npz';partial=L/f'{s}.pending'
 atomic_npz(partial,seeds=seeds,yes=y,den=d,rank=rank,order=order,views=vs)
 writecsv(f'{s}.csv',logs)
 sm=dict(scene=s,sources=K,grid=grid,token=cfg['source']['token'],address=hd(address(s)),photos=photos,prompts=len(logs),supervised=int((d>0).sum()),cells=d.size,blind=int((d.max(1)==0).sum()),labels=hd(partial),time=time.monotonic()-start,MiB=t.cuda.max_memory_reserved()//2**20,hits=[sum(r[f'hit_{j}'] for r in logs)for j in range(4)],**info)
 write(f'{s}.json',sm)
 partial.replace(dst)
 print(s,len(logs),sm['hits'],sm['blind'],round(sm['time'],2),sm['MiB'],flush=True)
@t.inference_mode()
def main():
 sys.addaudithook(deny)
 t.cuda.set_per_process_memory_fraction(6400*2**20/t.cuda.get_device_properties(0).total_memory)
 t.set_num_threads(1);sam=SAM2('cuda');pred=sam.predictor
 assert not sam.model.training and not any(p.requires_grad for p in sam.model.parameters())
 checkpoint=hd(sam.checkpoint);assert checkpoint=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
 info=dict(weights=checkpoint,predictor=hd(inspect.getfile(type(pred))),implementation=hd(__file__),plan=hd('plan.json'))
 plan=read('plan.json')['scenes']
 for s in sys.argv[1:]or plan:
  if (L/f'{s}.npz').is_file():
   previous=read(f'{s}.json')
   assert previous['labels']==hd(L/f'{s}.npz') and all(previous[k]==v for k,v in info.items())
   continue
  scene(s,plan[s],pred,info);t.cuda.empty_cache()
if __name__=='__main__':main()
