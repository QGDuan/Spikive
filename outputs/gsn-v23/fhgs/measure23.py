"""Fresh per-view V22/V23 intervention study. Only this program loads held-out pixels."""
from fit20 import (setup,load_views,live_render,torch,np,sha,job,SCENES,FIELDS,MIB,
                   read,dump,D,cameras,_C)
from utils.training import _ssim
from frames21 import model,visible
from archive23 import J,R,MODES,original
from color23 import ARMS,cold,jobs,signature
from head23 import load_head,correct
from variation22 import exact
from seal23 import seal
from unittest.mock import patch
from pathlib import Path
import importlib.util
import argparse,gc,time,json
K=J.parents[1]/'gsn-v22/fhgs'
OUT=J/'measure'
ARMS_ALL=('D19','Geo22','Prior22','Frozen23',*ARMS,'Head23')
def old(s,t,mode,src):
    anchor=K/'horse' if mode!='FrozenShort' and s=='horse' else K
    arm=mode.replace('Frozen','Bound')
    spec=importlib.util.spec_from_file_location('archive22',K/'archive22.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.J=anchor
    h,x,uid,_,info=module.load(s,t,arm,src)
    p=anchor/'measure'/arm/job(s,t)
    cert=json.loads(p.with_suffix('.json').read_text())
    assert sha(p.with_suffix('.csv').read_bytes())==cert['frames']
    assert cert['base']==info['d19'] and cert['field']==info['ply_sha']
    assert cert['u16_index']==info['u16_index']
    rows=read(p.with_suffix('.csv'))
    expected={int(r['view']):r for r in rows if r['split']=='held'}
    assert sorted(expected)==cameras(s)[3]
    return x,uid,info,expected

@torch.no_grad()
def render(m,d,v,dc=None,inspect=False):
    if dc is not None:m._features_dc[:,0].copy_(dc)
    if inspect:
        raw=_C.rasterize_gaussians
        f=[]
        def capture(*args):
            rec=raw(*args)
            f.append(rec[2])
            return rec
        with patch.object(_C,'rasterize_gaussians',capture):
            r=live_render(d.cam[v],m,d.pipe,d.bg)
        assert len(f)==1 and f[0].shape[0]==32
        grid=f[0]
    else:
        r=live_render(d.cam[v],m,d.pipe,d.bg)
        grid=None
    return r['render'].clamp(0,1),r['rend_alpha'],grid

@torch.no_grad()
def stats(x,y,z):
    e=y-x
    w=e.double();a=(z-y).double();p=a.square().mean();b=2.*(a*w).mean()
    u=w.square().mean();v=(w+a).square().mean()
    # Reference error is y-x, so the alignment defined against x-y is -b.
    return torch.stack([p,-b,u,v,(v-u-p-b).abs()])
def image(y):return (y*255.).round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
@torch.no_grad()
def field_scores(d,v,q,base,alp):
    batch=[]
    for a in ARMS_ALL:
        y=q[a]
        err=y-d.gt[v]
        al=alp[a]
        main=torch.stack([-10*torch.log10(err.square().mean()),_ssim(y,d.gt[v],d.window,11,3),
               err.abs().mean(),.5*(err.diff(dim=1).abs().mean()+err.diff(dim=2).abs().mean()),
               al.mean(),(al>=.5).float().mean(),(al==0).float().mean()])
        terms=stats(d.gt[v],q[base[a]],y)
        batch.append(torch.cat((main.double(),terms)))
    numbers=torch.stack(batch).cpu().numpy()
    assert np.isfinite(numbers).all() and float(numbers[:,-1].max())<1.e-12
    result={}
    for arm,vals in zip(ARMS_ALL,numbers):
        result[arm]=dict(arm=arm,reference=base[arm],**dict(zip(
            'psnr ssim mae edge_mae alpha coverage zero power alignment base_mse mse residual'.split(),vals.tolist())))
    return result
@torch.no_grad()
def forwards(m0,m1,m2,colors,head,d,v,held):
    q={};al={};feat_error=None
    q['D19'],al['D19'],f0=render(m0,d,v,inspect=held)
    for k,arm in enumerate(('Geo22','Prior22','Frozen23',*ARMS)):
        other=k<2;anchor='Geo22'if other else 'Frozen23'
        m=m1 if other else m2
        q[arm],al[arm],f=render(m,d,v,colors[arm],held)
        if arm==anchor:
            fbase=f
            if held and not other:feat_error=float((f-f0).norm()/f0.norm().clamp_min(1.e-12))
        else:
            assert torch.equal(al[arm],al[anchor])
            if held:assert torch.equal(f,fbase)
        del f
    del fbase,f0
    al['Head23']=al['Native23']
    q['Head23']=correct(head,q['Native23'][None],al['Native23'][None])[0].clamp(0,1)
    anchor=dict(D19='D19',Geo22='D19',Prior22='Geo22',Frozen23='D19',Self23='Frozen23',
                Mean23='Frozen23',Native23='Frozen23',Head23='Native23')
    return field_scores(d,v,q,anchor,al),q,feat_error

def check_match(same,ref):
    err=max(abs(same[k]-float(ref[k]))for k in ('psnr','ssim','alpha','coverage','mae','edge_mae'))
    assert err<1.e-5,(same,ref,err)
    return err

def run(s,t,mode,stamp,base):
    dest=OUT/mode/job(s,t)
    dest.parent.mkdir(parents=True,exist_ok=True)
    out=dest.with_suffix('.json')
    if out.exists():
        assert json.loads(out.read_text())['lock']==stamp
        return
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    src=original(s,t)
    h,x,ids,roots,meta,dd,info=cold(s,t,mode,src)
    assert info['script']==signature()
    hist,prev,record,prior=old(s,t,mode,src)
    assert record['d19']==meta['d19'] and record['train']==meta['train']==cameras(s)[4]
    train,held=cameras(s)[2:4]
    assert not set(train)&set(held) and train==info['views']
    n=len(src[1])
    assert np.array_equal(x[:,6:9],src[1][ids,6:9])
    head=load_head(s,t,mode,info['arms']['Native23']['sha'])
    a,b,c=map(model,(src[1],hist,x))
    baseline=torch.arange(n,device='cuda')
    uid=torch.tensor(ids,device='cuda',dtype=torch.int32)
    uid64=uid.long()
    colors=dict(Geo22=torch.tensor(src[1][prev,6:9],device='cuda'),Prior22=b._features_dc[:,0].clone(),
                Frozen23=c._features_dc[:,0].clone())
    for k,label in enumerate(ARMS):
        colors[label]=torch.tensor(x[:,6:9]+dd[k][ids],device='cuda')
    difference=dict(v22_rows=len(prev),rows=len(ids),uid_count=n,
      moved_physical_rows=int(np.sum(ids!=prev))if len(ids)==len(prev)else -1,
      births_common=len(set(ids[n:])&set(prev[n:])),births_new=len(set(ids[n:])-set(prev[n:])),
      births_removed=len(set(prev[n:])-set(ids[n:])))
    del x,dd,hist,roots,src
    rows=[];optical=[];maxerr=0.
    weights=np.zeros(n,dtype=np.float64)
    for test in (False,True):
        d=load_views(s,test)
        for j,v in enumerate(d.held if test else d.train):
            group='held' if test else ('optimized' if v in meta['train']else 'other_train')
            result,q,ferr=forwards(a,b,c,colors,head,d,v,test)
            for arm,vals in result.items():
                rows.append(dict(scene=s,teacher=t,mode=mode,view=v,split=group,**vals))
            if not test:
                assert abs(result['Frozen23']['mse']-info['base'][j])<1.e-8
                for arm in ARMS:
                    assert abs(result[arm]['mse']-info['arms'][arm]['training'][j])<1.e-8
            else:
                maxerr=max(maxerr,check_match(result['D19'],base[s,t,v]),check_match(result['Prior22'],prior[v]))
                mass0=visible(a,d,v,baseline,n)
                mass=visible(c,d,v,uid64,n)
                weights+=mass.cpu().numpy()
                common=torch.minimum(mass0,mass)
                seen=(mass0>0)
                tv,grid=exact(a,c,d,v,uid)
                assert tv['src_alpha']==prior[v]['src_alpha']
                optical.append(dict(scene=s,teacher=t,mode=mode,view=v,feature_relative=ferr,
                    visible_uid_recall=float(((mass>0)&seen).sum()/seen.sum()),
                    shared_mass=float(common.sum()/mass0.sum()),visible_uids=int((mass>0).sum()),
                    old_tv_uid=float(prior[v]['tv_uid']),old_feature_relative=float(prior[v]['relative_feature_error']),
                    old_visible_uid_recall=float(prior[v]['visible_recall']),old_alpha_abs=float(prior[v]['alpha_abs']),**tv))
                if mode=='Frozen30' and j==0:
                    snap=J/'snapshots'/(job(s,t)+'.npz')
                    snap.parent.mkdir(exist_ok=True,parents=True)
                    np.savez_compressed(snap,view=np.array(v),truth=image(d.gt[v]),uid_tv=grid.cpu().half().numpy(),
                       **{k:image(q[k]) for k in ARMS_ALL})
                del grid,mass,mass0,common,seen
            del q,result
        del d
        torch.cuda.empty_cache()
    assert len(rows)==len(ARMS_ALL)*(len(train)+len(held)) and len(optical)==len(held)
    dump(dest.with_suffix('.csv'),rows)
    tvdest=dest.with_suffix('.tv.csv')
    dump(tvdest,optical)
    weights/=weights.sum()
    audit=dict(lock=stamp,mode=mode,scene=s,teacher=t,rows=len(rows),held=len(held),train=len(train),
      peak_mib=torch.cuda.max_memory_reserved()/MIB,seconds=time.monotonic()-start,history_error=maxerr,
      top10=float(np.sort(weights)[-10:].sum()),effective=float(1./(weights@weights)),support=difference,
      tv=sha(tvdest.read_bytes()),measure=sha(dest.with_suffix('.csv').read_bytes()),
      d19=meta['d19'],prior=record['ply_sha'],frozen=meta['ply_sha'],native=info['arms']['Native23']['sha'])
    out.with_suffix('.part').write_text(json.dumps(audit,indent=1));out.with_suffix('.part').replace(out)
    print(s,t,mode,len(rows),'rows',round(audit['seconds'],2),'sec',audit['peak_mib'],'MiB',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES)
    p.add_argument('--limit',type=int,default=3100)
    p.add_argument('--scene',nargs='+',choices=SCENES,default=SCENES)
    p.add_argument('--teacher',nargs='+',choices=FIELDS,default=FIELDS)
    a=p.parse_args()
    group=seal(a.mode)
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(a.limit*MIB/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    old19={(r['scene'],r['teacher'],int(r['view'])):r for r in read(D/'base_frames.csv')
        if r['stage']=='D19' and r['split']=='held'}
    assert len(old19)==172
    for s,t in jobs(a.mode):
        if s in a.scene and t in a.teacher:
            run(s,t,a.mode,group,old19)
            gc.collect();torch.cuda.empty_cache()

