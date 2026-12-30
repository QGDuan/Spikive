"""Evaluate the sealed corrections using the actual exported PLY. No model selection."""
from field18 import *
from pack18 import ARMS,read_model,check_lock,stamp,write
from export18 import materialize
import tempfile,contextlib,io,warnings
def report_held(m,d,sc,t,arm,n,rows):
    # The shared V15 evaluator normally prints a train mean; this process has zero train views.
    with warnings.catch_warnings(),contextlib.redirect_stdout(io.StringIO()):
        warnings.filterwarnings('ignore','Mean of empty slice')
        warnings.filterwarnings('ignore','invalid value encountered in divide')
        measure(m,d,sc,t,arm,n,rows)
    vals=[q for q in rows if q['stage']==arm]
    print(sc,t,arm,len(vals),np.mean([q['psnr']for q in vals]),np.mean([q['ssim']for q in vals]))
def export_measure(sc,t,d):
    src=R.parent/f'ply/{sc}/{t}.ply'
    key=job(sc,t)
    h,x=ply(src)
    y0,a,r=read_model(sc,t,h,x)
    assert not set(d.held)&set(r['train']) and not d.train
    rows=[];audit=[]
    which=d.held[len(d.held)//2]
    old=from_ply(src,3)
    old._features_dc[:,0].copy_(torch.tensor(y0[:,6:9],device='cuda'))
    old._features_rest[:,:3].copy_(torch.tensor(y0[:,9:54].reshape(len(x),3,15).transpose(0,2,1)[:,:3],device='cuda'))
    report_held(old,d,sc,t,'R17_repeat',0,rows)
    before=[r for r in read(HERE.parents[1]/f"gsn-v17/rgb/metrics/{key}.csv") if r["stage"]=="R17"]
    mismatch=max(abs(float(u['psnr'])-float(v['psnr']))for u,v in zip(rows,before)if int(u['view'])==int(v['view']))
    assert [int(b['view'])for b in before if b['split']=='hold']==d.held
    assert mismatch<1e-3,(key,mismatch)
    for arm in ARMS:
        with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:
            dest,info=materialize(sc,t,src,Path(tmp),arm,(y0,a,r))
            m=from_ply(dest,3)
            assert torch.equal(old._semantic,m._semantic)
            assert all(torch.equal(getattr(m,k),getattr(old,k))for k in ('_xyz','_scaling','_rotation','_opacity','_snn_sh_weights','_snn_thresholds'))
            assert torch.equal(m._features_rest,old._features_rest)
            report_held(m,d,sc,t,arm,1,rows)
            audit.append(dict(scene=sc,teacher=t,arm=arm,views=len(d.held),n=len(x),source=r['source'],
              exported=info['ply_sha'],feature_sha=info['feature_sha'],parent_sha=info['parent_sha'],
              invariant=True,from_export=True,abs_max_repeat_error_db=mismatch))
            if t=='sam1' and arm=='R18':
                with torch.no_grad():
                    imgs=[d.gt[which],rgb(d,old,which).clamp(0,1),rgb(d,m,which).clamp(0,1)]
                    np.savez(R/f'{sc}.npz',image=torch.stack(imgs).permute(0,2,3,1).contiguous().cpu().numpy(),view=which)
            del m
    for tail in rows[len(d.held):]:
        b=next(a for a in rows if a['stage']=='R17_repeat' and tail['view']==a['view'])
        assert b['coverage']==tail['coverage'] and b['alpha']==tail['alpha']
    dump(HERE/f'metrics/{key}.csv',rows)
    return audit

if __name__=='__main__':
    lock=check_lock()
    print('LOCK VERIFIED',lock['sealed'],stamp())
    driver=session();audit=[]
    for sc in SCENES:
        d=load_views(sc,holdout=True)
        for t in FIELDS:
            audit.extend(export_measure(sc,t,d));gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert len(audit)==96 and sum(x['views']for x in audit)==516
    dump(HERE/'metrics/export_audit.csv',audit)
    assert check_lock()==lock
    print('finished',stamp())
