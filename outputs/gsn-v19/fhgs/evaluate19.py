"""Read only sealed models. Render full held images and fixed training diagnostics."""
from fit19 import (D, R, OUT, ARMS, THRESH, SCENES, FIELDS, inputs, setup, grids, restored, load, target, load_views,
                   read, dump, sha, digest, job, _ssim, torch, np, json, Path, time)
from unittest.mock import patch
import sys

def verify():
    lock=json.loads((D/'lock.json').read_text())
    assert lock['source']==inputs() and lock['main']=='vector2'
    assert lock['arms']=={k:list(v)for k,v in ARMS.items()} and lock['threshold']==THRESH
    for sc in SCENES:
        for t in FIELDS:
            name=job(sc,t)
            p=D/f'metrics/{name}.json'
            assert lock['run'][name]==[digest(p),digest(p.with_suffix('.csv'))]

def observe(render,m,d,v,feature):
    import fhgs19
    observed={}
    raster=fhgs19._C.rasterize_gaussians
    def save(*args):
        raw=raster(*args)
        observed['sf']=raw[2]
        return raw
    gt=d.gt[v]
    cam=d.cam[v]
    if feature is None:
        o=render(cam,m,d.pipe,d.bg)
    else:
        guide=target(feature,gt)
        cam._semantic_cuda_cache=guide
        with patch.object(fhgs19._C,'rasterize_gaussians',save):
            o=render(cam,m,d.pipe,d.bg)
        cam._semantic_cuda_cache=cam._semantic_cpu
    y=o['render'].clamp(0,1)
    e=y-gt
    al=o['rend_alpha'][0]
    M=o['valid_mass'][0]
    values=[-10*torch.log10(e.square().mean()),_ssim(y,gt,d.window,11,3),e.abs().mean(),
        .5*(e.diff(dim=1).abs().mean()+e.diff(dim=2).abs().mean()),al.mean(),(al>=.5).float().mean(),
        (al==0).float().mean(),M.mean()]
    if feature is not None:
        sf=observed['sf']
        target_norm=guide.norm(dim=0)
        valid=target_norm>0
        size=valid.sum().clamp_min(1)
        truth=guide/target_norm.clamp_min(1e-12)[None]
        length=sf.norm(dim=0)
        pred=sf/length.clamp_min(1e-12)[None]
        cos=(pred*truth).sum(0)
        mu=sf/M.clamp_min(1e-12)[None]
        mse=(mu-truth).square().sum(0)
        # These checks use the actual saved vectors and a different implementation
        # of the identity used in the loss. Invalid pixels are kept separate.
        gt_check=(M-(sf*truth).sum(0))*valid-o['rend_fgt_dist'][0]
        cf_check=.5*(M.square()-length.square())*valid-o['rend_fcf_dist'][0]
        values.extend([(cos*valid).sum()/size, (mse*valid).sum()/size,
            ((M>0)&valid).sum()/size, (cos*M).sum()/size, valid.float().mean(),
            gt_check.abs().max(),cf_check.abs().max()])
    return torch.stack(values)

@torch.no_grad()
def evaluate(sc,t,d,render,train):
    tag=job(sc,t)
    key='fit' if train else 'held'
    meta=json.loads((D/f'metrics/{tag}.json').read_text())
    m,info=restored(sc,t)
    assert meta['feature']==info['feature_sha'] and meta['r18']==info['results']['R18']['ply_sha']
    base=m._opacity.detach().clone()
    assert sha(base.cpu().numpy())==meta['initial']
    fields,refs=grids(sc,t,train)
    if train:
        views=meta['views']
        assert not d.held and set(views)==set(fields)<=set(d.train)
        actions=['keep']
    else:
        views=d.held
        assert not d.train and set(fields)<=set(views) and not set(views)&set(meta['views'])
        actions=['keep','new','all']
    states={r['arm']:r for r in meta['states']}
    labels='psnr ssim mae edge_mae alpha coverage zero valid_mass cosine vector_mse support mass_cos valid_target check_gt check_cf'.split()
    rows=[]
    with np.load(R/f'model/{tag}.npz') as payload:
        for arm in ['R18',*ARMS]:
            if arm=='R18':
                z=base
            else:
                raw=payload[arm]
                assert sha(raw)==meta['final'][arm]
                z=torch.tensor(raw,device='cuda')
            low=z.sigmoid()<THRESH
            new=low&(base.sigmoid()>=THRESH)
            if arm!='R18':
                assert int(new.sum())==states[arm]['crossings'] and int(low.sum())==states[arm]['final_low']
            # Zero opacity is below the kernel's 1/255 cutoff for every pixel.
            # Reuse the same PLY/IDs for all arms, including the interventions.
            for action in actions:
                remove={'keep':torch.zeros_like(low),'new':new,'all':low}[action]
                m._opacity.copy_(z.masked_fill(remove,-100.))
                n=int(remove.sum())
                for v in views:
                    stat=observe(render,m,d,v,fields.get(v))
                    rows.append((dict(scene=sc,teacher=t,arm=arm,split=key,prune=action,removed=n,
                          view=v,grid=refs.get(v,'')),stat))
    assert info['feature_sha']==sha(m._semantic.cpu().numpy())
    records=[]
    for row,stat in rows:
        terms=stat.cpu().tolist()
        assert np.isfinite(terms).all() and len(terms) in (8,15)
        if len(terms)==15:
            assert max(terms[-2:])<2e-5,(tag,row,terms)
        row.update(dict.fromkeys(labels,''))
        row.update(dict(zip(labels,terms)))
        records.append(row)
    if not train:
        historical={int(r['view']):r for r in read(OUT/f'gsn-v18/rgb/metrics/{tag}.csv')if r['stage']=='R18'}
        assert set(historical)==set(views)
        for row in records:
            if row['arm']=='R18' and row['prune']=='keep':
                for k in labels[:6]:
                    assert abs(row[k]-float(historical[row['view']][k]))<1.e-5,(tag,row,k)
    return records

def main(key):
    assert key in ('fit','held')
    verify()
    driver=setup()
    switch,render=load()
    switch(2)
    split=key=='fit'
    dest=D/key
    dest.mkdir(exist_ok=True)
    rows=[]
    for sc in SCENES:
        d=load_views(sc,holdout=not split)
        for t in FIELDS:
            start=time.monotonic()
            p=dest/(job(sc,t)+'.csv')
            if not p.exists():
                records=evaluate(sc,t,d,render,split)
                dump(p,records)
            rows.extend(read(p))
            print(key,sc,t,len(rows),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()/2**20,flush=True)
        del d
        torch.cuda.empty_cache()
    assert len(rows)==(5280 if split else 5676)
    dump(D/(key+'.csv'),rows)
if __name__=='__main__':
    main(sys.argv[1])
