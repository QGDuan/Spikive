"""Blind to labels. Audit fixed U20/U21 memberships only on the historical scan97 turntable."""
from fit20 import setup,torch,np,load_views,sha,live_render,read,dump,MIB
from measure22 import CASE,E,J,OLD,restore,original,exact
from pathlib import Path
import argparse
import pandas as pd
D=OLD.parent/'eval/native'
OPTIONS=('Protected30','Bound15','Bound30')
METHODS=('U20','U21')
MARGIN=2.e-5

def labels(n):
    by={}
    for method in METHODS:
        p=D/(method+'_U16.npz')
        with np.load(p,allow_pickle=False) as z:
            u=np.unpackbits(z['original'],axis=1,count=n)
        assert u.shape==(3,n)
        old=read(p.with_suffix('.csv'))
        index={(int(r['q']),int(r['view'])):r for r in old}
        assert len(index)==27
        for (q,v),r in index.items():
            assert int(u[q].sum())==int(r['selected']) and u[q,int(r['seed'])]==1
        by[method]=(u,index)
    return by

def draw(m,bits,ix,d,v):
    col=torch.tensor(bits[:,ix].T.copy(),device='cuda',dtype=torch.float32)
    out=live_render(d.cam[v],m,d.pipe,d.bg,override_color=col)
    return out['render'],out['rend_alpha'][0]

@torch.no_grad()
def run(arm):
    s,t=CASE
    base=original(s,t)
    n=len(base[1])
    source,ids,_=restore('D19',s,t,base)
    field,ix,stamp=restore(arm,s,t,base)
    ixt=torch.tensor(ix,device='cuda').int()
    table=labels(n)
    views=sorted({v for q,v in table[METHODS[0]][1]})
    rows=[]
    for held in [True,False]:
        d=load_views(s,held)
        for v in views:
            if v not in d.gt:continue
            stat,tv=exact(source,field,d,v,ixt)
            for method,(bits,old) in table.items():
                left,al=draw(source,bits,ids,d,v)
                right,ar=draw(field,bits,ix,d,v)
                assert sha(al.cpu().numpy())==stat['src_alpha'] and sha(ar.cpu().numpy())==stat['dest_alpha']
                assert (left<=al+MARGIN).all() and (right<=ar+MARGIN).all()
                for q in range(3):
                    r=old[q,v]
                    assert held==bool(int(r['held']))
                    orig=left[q].cpu().numpy()
                    assert stat['src_alpha']==r['alpha_sha'] and sha(np.packbits(orig>=.5))==r['mask_sha']
                    assert abs(orig.sum(dtype='f8')-float(r['mass']))<1.e-8
                    p,w=left[q],right[q]
                    after=sha(np.packbits(w.cpu().numpy()>=.5))
                    if arm=='Protected30':
                        control=[r0 for r0 in read(D/(method+'_Protected30.csv')) if int(r0['view'])==v and int(r0['q'])==q][0]
                        assert after==control['mask_sha'] and stat['dest_alpha']==control['alpha_sha']
                    difference=(p-w).abs()
                    assert (difference<=tv+MARGIN).all()
                    certain=(p-.5).abs()>tv+MARGIN
                    source_mask=p>=.5
                    target=w>=.5
                    flip=target!=source_mask
                    assert not (certain&flip).any()
                    stable=source_mask & certain
                    possible=source_mask | ~certain
                    lower=float(stable.sum().double()/possible.sum().clamp_min(1))
                    overlap=float((source_mask&target).sum().double()/(source_mask|target).sum().clamp_min(1))
                    assert lower<=overlap
                    rows.append(dict(arm=arm,method=method,view=v,q=q,held=int(held),source=int(r['source']),
                        original=int(r['original']),strict=int(r['strict']),inside=int(r['inside']),
                        pixels=p.numel(),foreground=int(source_mask.sum()),certified=int(certain.sum()),
                        flips=int(flip.sum()),lost=int((flip&source_mask).sum()),gained=int((flip&target).sum()),
                        flip_fraction=float(flip.double().mean()),certified_fraction=float(certain.double().mean()),
                        overlap_with_source=overlap,overlap_lower=lower,violations=int((certain&flip).sum()),
                        max_score_gap=float(difference.max()),max_violation=float((difference-tv).clamp_min(0).max()),
                        mean_score_gap=float(difference.double().mean()),tv=stat['tv_uid'],
                        src_mask=r['mask_sha'],mask_sha=after,src_alpha=stat['src_alpha'],dest_alpha=stat['dest_alpha'],
                        membership_sha=sha(bits[q]),field=stamp))
                del left,right,al,ar
            del tv
        del d
    assert len(rows)==54
    dest=E/'certificate'
    dump(dest/(arm+'.csv'),rows)
    data=pd.DataFrame(rows)
    print(arm,data[data.held==1].groupby('method')[['certified_fraction','flip_fraction','overlap_lower','overlap_with_source','violations']].mean().to_string(),flush=True)
def summary():
    frames=[]
    for arm in OPTIONS:
        z=pd.read_csv(E/f'certificate/{arm}.csv')
        assert len(z)==54 and not z.duplicated(['q','method','view']).any()
        assert z.violations.sum()==0 and z.max_violation.max()<MARGIN
        assert (z.overlap_with_source>=z.overlap_lower).all()
        assert (z.certified+z.flips<=z.pixels).all()
        assert (z.lost+z.gained==z.flips).all()
        frames.append(z)
    x=pd.concat(frames,ignore_index=True)
    for k in ('src_mask','src_alpha','membership_sha'):
        assert x.groupby(['method','view','q'])[k].nunique().eq(1).all()
    tab=[]
    for key,z in x.groupby(['method','arm']):
        for scope,rows in [('held',z[z.held==1]),('all',z)]:
            assert len(rows)==(18 if scope=='held' else 27)
            met=rows[['flip_fraction','certified_fraction','overlap_lower','overlap_with_source','mean_score_gap']].mean()
            tab.append(dict(scope=scope,method=key[0],arm=key[1],frames=len(rows),pixels=int(rows.pixels.sum()),
                unknown=int((rows.pixels-rows.certified).sum()),flips=int(rows.flips.sum()),max_violation=rows.max_violation.max(),
                violations=int(rows.violations.sum()),**met.to_dict()))
    dump(J/'tables'/'certificate.csv',tab)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=(*OPTIONS,'summary'))
    a=p.parse_args()
    if a.mode=='summary':summary()
    else:
        driver=setup()
        torch.cuda.set_per_process_memory_fraction(1850*MIB/torch.cuda.get_device_properties(0).total_memory)
        run(a.mode)
