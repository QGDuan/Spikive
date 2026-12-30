"""Channel sensitivity diagnostic only, no parameter writes to the encoder or propagation path."""
from pathlib import Path
import sys,hashlib,numpy as np,os,time,json
here=Path(__file__).resolve().parent
src=here.parent
sys.path.insert(0,str(src/'labels'))
from common import address,read,sha,hd,rgb,T,D,L,write
import torch as t
from core.gsn_features.sam_family import SAM2
data=L.parent/'channels';data.mkdir(exist_ok=True)
plan=read(src/'labels/plan.json')['scenes']
def guard(ev,args):
 if ev=='open' and isinstance(args[0],str) and any(w in args[0]for w in ('/judge/','/timejudge/','/references/','/predictions/','/matched/','/gsn-v14/')):raise PermissionError(args[0])
def target(s,c,k,xy,rows,idx,ranks,order,observed):
 v=c['view'];w,h=c['size']
 with np.load(L/f'obs/{s}/{v}.npz') as z:
    good=z['rows'];bits=z['masks']
 lab=np.zeros(len(rows),'f4')
 if len(good)==0:return lab
 choose=order[good,k,ranks[good,k]]
 votes=bits[np.arange(len(good)),choose]
 lut=np.full(32,-1,'i4');lut[good]=np.arange(len(good))
 j=lut[rows[observed]];assert (j>=0).all()
 ij=xy[k,idx[observed]].astype('i8')
 px=ij[:,0]+w*ij[:,1]
 lab[observed]=(votes[j,px>>3]>>(7-(px&7)))&1
 return lab
def metric(x):
 xc=x-x.mean(0)
 cov=xc.T@xc/len(x)
 lam=t.linalg.eigvalsh(cov).clamp_min(0)
 p=lam.flip(0)/lam.sum()
 return [float(1/p.square().sum()),float(t.exp(-t.xlogy(p,p).sum())),int((p.cumsum(0)<.95).sum())+1,float(p[0])]
@t.inference_mode()
def run(s,sam,cap):
 file=data/(s+'.npz')
 if file.exists():return
 tic=time.monotonic()
 cfg=read(T/f'learn/models/{s}.json')
 training=cfg['trace']['starts']
 with np.load(L.parent/f'prefix/{s}.npz') as z:
    idx,row=z['idx'],z['source_index']
 seed=np.array([r['seed']for r in training])[row];group=np.array([r['group']for r in training])[row]
 with np.load(address(s))as a:xy,valid=a['xy'],a['peak']>0
 with np.load(L/f'{s}.npz')as a:rank,order=a['rank'],a['order']
 n=len(row)
 count=np.zeros((2,n),'i4');labels=np.zeros((2,n),'f4')
 vals={};audit=[]
 for k,c in enumerate(plan[s]):
    if not c['allow']:continue
    v=c['view'];w,h=c['size'];im=rgb(c['source']);assert sha(im)==c['rgb']
    ok=valid[k,idx]&valid[k,seed]
    isinput=(group&(1<<k))!=0
    taught=target(s,c,k,xy,row,idx,rank,order,ok)
    for m,eligible in enumerate((isinput,~isinput)):
        count[m]+=ok&eligible;labels[m]+=taught*eligible
    obs=ok&isinput
    ix=np.flatnonzero(obs)
    cap.clear()
    sam.predictor.set_image(im)
    raw=D/'gsn-v35/free'/('extra' if s.startswith('d_')else '')/f'layers/{s}/V43_{v}.npy'
    x=np.load(raw,allow_pickle=False)
    prior=read(T.parent/f'gsn-v35/free/metrics/extraLayers/{s}.json')['inputs'][str(v)]['V43'] if s.startswith('d_')else read(T.parent/f'gsn-v35/free/metrics/layers/{s}_{v}.json')['sha']['V43']
    assert sha(x)==prior
    fresh=cap['V43'].cpu().numpy();error=float(np.abs(fresh-x).max())
    assert np.array_equal(fresh,x),(s,v,error)
    assert list(cap['V43'].shape)==[64,64,576]
    r=metric(cap['V43'].reshape(4096,576))
    audit.append(dict(view=v,max_abs=error,prior=prior,stats=r,n=len(ix)))
    for tag,z in cap.items():
        g=z.shape[0];assert z.shape[1]==g
        def lookup(d):
            coord=xy[k,d[ix]].astype('f8')+.5
            scale=np.asarray([w,h])
            scaled=coord*(g/scale) if s.startswith('d_') else coord*g/scale
            a,b=t.as_tensor(np.floor(scaled).astype('i8'),device='cuda').T
            return z[b,a]
        a=lookup(seed);b=lookup(idx)
        if tag not in vals:vals[tag]=np.zeros((n,z.shape[-1]),'f4')
        vals[tag][ix]+=(a-b).square().cpu().numpy()
        if tag=='V43':
            if 'cos' not in vals:vals['cos']=np.zeros((n,1),'f4')
            vals['cos'][ix,0]+=t.nn.functional.cosine_similarity(a,b).cpu().numpy()
    sam.predictor.reset_predictor()
 common=(count[0]>0)&(count[1]>0)
 with np.load(L/f'{s}.npz') as z:
    assert np.array_equal(count.sum(0),z['den'][row,idx])
    assert np.array_equal(labels.sum(0),z['yes'][row,3,idx])
 rec=dict(n=n,pairs=int(common.sum()),images=audit,shapes={k:list(v.shape)for k,v in vals.items()},s=time.monotonic()-tic,code=hd(__file__))
 write(here/f'{s}.json',rec)
 with file.with_suffix('.partial').open('wb')as fp:np.savez(fp,**{k:x/count[0,:,None].clip(1).astype('f4') for k,x in vals.items()},count=count,label=labels,row=row)
 file.with_suffix('.partial').replace(file)
 print(s,int(common.sum()),len(audit),round(rec['s'],2),t.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
 sys.addaudithook(guard)
 t.cuda.set_per_process_memory_fraction(6*1024**3/t.cuda.get_device_properties(0).total_memory)
 t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False;t.set_float32_matmul_precision('highest')
 model=SAM2('cuda');cap={}
 assert hd(model.checkpoint)==read(src/'labels/d_kitchen.json')['weights']
 for j in [23,33,43]:
    m=model.model.image_encoder.trunk.blocks[j].attn
    print('heads',j,m.num_heads,flush=True)
    m.qkv.register_forward_hook(lambda mod,args,z,j=j:cap.update({f'V{j}':z[0,:,:,1152:].contiguous()}))
 def fpn_hook(mod,args,out):
    for z in out['backbone_fpn']:
        cap['P'+str(z.shape[-1])]=z[0].permute(1,2,0).contiguous()
 model.model.image_encoder.register_forward_hook(fpn_hook)
 for s in sys.argv[1:] or plan:run(s,model,cap)
