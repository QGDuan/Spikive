"""Independent optical analysis from sealed, losslessly reloaded PLYs. No training."""
from fit20 import setup,load_views,live_render,SCENES,FIELDS,torch,np,sha,read,dump,job,cameras,MIB
from archive22 import J,MODES,load,original,R
from export21 import J as OLD,digest
from frames21 import score,model,visible
from native_frames import displacement,u8
from variation22 import exact
from data15 import ply
import budget_archive,native_archive
import argparse,gc,json,time
CASE=('scan97','sam1')
HISTORY=('Native30','Protected15','Budget15','Projected30','Protected30','Budget30')
E=J/'measure'
def restore(arm,s,t,src):
    h,x,r=src
    if arm=='D19':return model(x),np.arange(len(x),dtype='i4'),digest(h,x)
    if arm in MODES:
        hh,y,uid,_,meta=load(s,t,arm,src)
        assert set(meta['train']).isdisjoint(cameras(s)[3]) and meta['train']==cameras(s)[4]
    else:
        assert arm in HISTORY and (s,t)==CASE
        hh,y,uid=(budget_archive if arm.startswith('Budget') else native_archive).load(arm)
        assert np.array_equal(y[:,61:93].view('u4'),x[uid,61:93].view('u4'))
    return model(y),uid,digest(hh,y)

def snapshot(m,d,v,path,tv=None):
    with torch.no_grad():
        out=live_render(d.cam[v],m,d.pipe,d.bg)
        image=u8(out['render'])
        alpha=u8(out['rend_alpha'].expand(3,-1,-1))[:,:,0]
        if tv is None:tv=torch.zeros_like(out['rend_alpha'][0])
        np.savez(path,photo=u8(d.gt[v]),rgb=image,alpha=alpha,tv=tv.cpu().half().numpy())

def run(arm,s,t):
    out=E/arm
    out.mkdir(exist_ok=True,parents=True)
    tag=job(s,t)
    log=out/(tag+'.json')
    if log.exists():return
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    src=original(s,t)
    n=len(src[1])
    a,ids0,base=restore('D19',s,t,src)
    b,ids,stamp=restore(arm,s,t,src) if arm!='D19' else (a,ids0,base)
    x0=torch.tensor(ids0,device='cuda').long()
    uid=torch.tensor(ids,device='cuda').int()
    ix=uid.long()
    summary=displacement(arm,b,a,ix,n)
    rows=[]
    weights=np.zeros(n,np.float64)
    train=cameras(s)[4]
    hist={(int(r['view']),r['arm']):r for r in read(OLD/'metrics'/(tag+'.csv'))}
    expected={}
    if arm in HISTORY:
        table=OLD.parent/'eval/constraint'/f'partition_{arm}.csv'
        expected={int(r['view']):r for r in read(table) if int(r['held'])}
        assert len(expected)==6
    for held in ([True,False] if arm in ('Bound15','Bound30','D19') else [True]):
        d=load_views(s,held)
        for v in d.held if held else d.train:
            section='held' if held else ('optimized' if v in train else 'other_train')
            values,ref=score(a,d,v,x0,n)
            if held:
                assert v not in train and max(abs(values[k]-float(hist[v,'D19'][k])) for k in ('alpha','coverage','psnr','ssim'))<1.e-5
            met=score(b,d,v,ix,n,ref)[0] if arm!='D19' else values
            del ref
            record=dict(scene=s,teacher=t,arm=arm,view=v,split=section,n=len(ix),**met)
            if held:
                weights+=visible(b,d,v,ix,n).cpu().numpy()
                tvstats,tv=exact(a,b,d,v,uid)
                if arm=='D19':assert tvstats['tv_uid']==0
                if expected:
                    old=expected[v]
                    assert old['uid_sha']==sha(ids) and old['dest_ply']==stamp
                    for k in ('cells_sha','dest_alpha','src_alpha'):assert tvstats[k]==old[k],(arm,v,k)
                    assert max(abs(tvstats[k]-float(old[k])) for k in ('alpha_abs','tv48'))<2.e-6
                assert abs(met['alpha_mae']-tvstats['alpha_abs'])<1.e-5
                record.update(tvstats)
                if v==d.held[0] and (s,t)==CASE:
                    snapshot(b,d,v,R/(arm+'.npz'),tv)
                del tv
            rows.append(record)
        del d
    dump(out/(tag+'.csv'),rows)
    weights/=weights.sum()
    hist=out/(tag+'.csv')
    info=dict(scene=s,teacher=t,arm=arm,base=base,field=stamp,u16_index=sha(ids),frames=sha(hist.read_bytes()),
        support=summary,peak_share=float(weights.max()),top10=float(np.sort(weights)[-10:].sum()),
        effective=1./float(weights@weights),visible=int((weights>0).sum()),peak_mib=torch.cuda.max_memory_reserved()/MIB,
        duration=time.monotonic()-start,program=sha((J/'measure22.py').read_bytes()),
        cuda=sha((J/'variation22.cu').read_bytes()),variation=sha((J/'variation22.py').read_bytes()))
    log.write_text(json.dumps(info,indent=1))
    print(tag,arm,len(rows),round(info['duration'],2),'sec',info['peak_mib'],'MiB',
          'PSNR',round(np.mean([r['psnr'] for r in rows if r['split']=='held']),5),
          'TV%',round(100*np.mean([r['tv_uid'] for r in rows if r['split']=='held']),5),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('history','D19',*MODES,*HISTORY))
    p.add_argument('--limit',type=int,default=3600)
    p.add_argument('--scene',nargs='+',choices=SCENES,default=SCENES)
    p.add_argument('--teacher',nargs='+',choices=FIELDS,default=FIELDS)
    args=p.parse_args()
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(args.limit*MIB/torch.cuda.get_device_properties(0).total_memory)
    for arm in ('D19',*HISTORY) if args.mode=='history' else [args.mode]:
        fields=[(s,t) for s in args.scene for t in args.teacher] if arm=='BoundShort' else [CASE]
        for s,t in fields:
            run(arm,s,t)
            gc.collect()
            torch.cuda.empty_cache()
