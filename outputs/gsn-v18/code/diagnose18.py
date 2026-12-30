"""Post-lock, post-decode causal accounting. Labels are used only to score fixed outputs."""
from run18 import *
from collections import defaultdict
labels=['possible','rejected','insufficient','same','cross','terminal','seed','invalid','silent_ceiling','uncovered']
def oracle(group,total,fg,area,minlength):
    # For any choice of a subset of groups, the maximum IoU is obtained at
    # a prefix sorted by foreground purity. The sort uses GT and is *only* a diagnostic.
    tp=np.bincount(group,weights=fg,minlength=minlength)
    n=np.bincount(group,weights=total,minlength=minlength)
    tp[0]=n[0]=0
    ix=np.argsort(-tp/np.maximum(n,1))
    return float(np.max(np.cumsum(tp[ix])/(area+np.cumsum((n-tp)[ix]))))
def compute(sc,t,methods):
    name=job(sc,t);tic=time.monotonic()
    path=Z/f'metrics/proof/{name}_U16.json'
    for tag in methods:
        file=Z/f'metrics/proof/{name}_{tag}.json'
        while True:
            if file.is_file():
                try:meta(file);break
                except json.JSONDecodeError:pass
            time.sleep(.5)
    q=meta(E/f'blind/in/{name}_U16')
    items=[r for r in read(Z/'eval/query18.csv') if r['scene']==sc]
    out=[];rank=[]
    with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:
        d=Path(tmp);rec=build(sc,t,'U16',methods,d,None);n=rec['n']
        (d/'meta.json').write_text(json.dumps(dict(rec,rows=q['rows'],diagnose=True)))
        subprocess.run(['node','--v8-pool-size=1',Z/'code/probe18.cjs',d],check=True)
        parent=np.fromfile(d/'parent','<i4');old=np.fromfile(d/'codes','<u2')
        codes=np.fromfile(d/'groupspread.codes','<u2')
        W=np.fromfile(d/'groupspread.W','u1').reshape(2048,2048)
        st={};trace={}
        for k in methods:
            ref=meta(Z/f'metrics/proof/{name}_{k}')['trace']['rec']
            trace[k]=ref
            assert len(items)==len(ref) and [r['sha']for r in ref]==json.loads((d/(k+'.checks')).read_bytes())
            a=st[k]=np.memmap(d/(k+'.states'),'u1','r',shape=(len(ref),n))
            if k in ('U16','U17','U18'):
                path=E/f'contacts/{name}_{k}.npy';path.parent.mkdir(exist_ok=True)
                with path.with_suffix('.tmp').open('wb')as w:np.save(w,np.packbits((a>=1)&(a<=6),axis=1))
                path.with_suffix('.tmp').replace(path)
            with np.load(E/f'blind/out/{name}_{k}.npz')as ledger:
                v=ledger['ids'];o=ledger['offsets']
            for i,r in enumerate(ref):
                row=a[i]
                hist=np.bincount(row,minlength=9)
                assert hist[1:6].tolist()==[r.get(v,0)for v in ('stop','wait','same','cross','terminal')]
                sel=v[o[i]:o[i+1]]
                mask=(row>=3)&(row<=6)
                assert mask[parent[sel]].all() and len(sel)==int(mask.sum())+r.get('aliases',0)
                assert int(mask[parent[n:]].sum())==r.get('aliases',0)
        score=np.memmap(d/'U16.scores','<u2','r',shape=(len(items),n))
        new=np.load(Z/f'learn/models/{name}.npz')['codes']
        long=np.load(Z/f'learn/long/{name}.npz')['codes']
        maps={};data={}
        for i,(r0,r)in enumerate(zip(q['rows'],items,strict=True)):
            view=int(r['src']);idx=int(r['idx']);missing=r0['seed']<0
            assert i==int(r['q'])and view==r0['src']and (r0['x'],r0['y'])==(int(r['x']),int(r['y']))
            details={k:r[k]for k in ('scene','name','idx','size','click','x','y','src')};details.update(teacher=t,q=i)
            if view not in maps:
                ids=np.load(E/f'maps/{name}_U16_{view}.npy',mmap_mode='r')
                ids=np.where(ids<0,-1,parent[ids])
                maps[view]=(ids,np.bincount(ids[ids>=0],minlength=n))
            ids,h=maps[view]
            if (idx,view) not in data:
                with np.load(RUN/f'rbf/evaluation/{sc}_{idx}_{view}.npz')as file:gt=file['gt'].astype(bool)
                z=ids[gt];area=int(gt.sum());g=np.bincount(z[z>=0],minlength=n)
                active=np.flatnonzero(h>0)
                def cap(a):return oracle(a[active],h[active],g[active],area,2048)
                ids_a=np.arange(1,len(active)+1)
                top=oracle(ids_a,h[active],g[active],area,len(active)+1)
                data[idx,view]=(g,area,int((z<0).sum()),active,cap(old),cap(codes),cap(new),cap(long),top)
            g,area,miss,ix,u,v,vo,vl,top=data[idx,view]
            seed=parent[r0['seed']] if not missing else -1;c=codes[seed] if not missing else 0; details.update(seed_missed=int(missing))
            # Threshold sweeps include all tied addresses at a time; no inferred code is fitted on GT.
            def sweep(a,M):
                if missing:return 0.
                valid=ix[codes[ix]!=0]
                tp=np.bincount(a[valid],weights=g[valid],minlength=M)
                fp=np.bincount(a[valid],weights=(h-g)[valid],minlength=M)
                return float((np.cumsum(tp[::-1])/(area+np.cumsum(fp[::-1]))).max())
            rank.append(dict(details,oracle_old=u,oracle_address=v,oracle_new=vo,oracle_long=vl,oracle_mothers=top,rankW=sweep(W[c,codes],256),rankBelief=sweep(score[i],4096),address=int(c)))
            base=st["U17"][i,ix]
            fore=g[ix];back=h[ix]-fore
            silent=(base==0)|(base==8)
            fgc=np.bincount(codes[ix],weights=fore,minlength=2048)
            bgc=np.bincount(codes[ix],weights=back,minlength=2048)
            orig=(base==1)|(base==8);prev=(base>=3)&(base<=6)
            for tag in methods:
                z=st[tag][i,ix]
                now=(z>=3)&(z<=6);closed=(z==1)|(z==8)
                f=np.bincount(z,weights=fore,minlength=9)
                metrics={k:float(val)/area for k,val in zip(labels,[*f,miss])}
                assert abs(sum(metrics.values())-1)<1e-8
                hits=int(f[3:7].sum());fp=int(back[now].sum())
                contact=(z>=1)&(z<=6)
                # Grant perfect knowledge of which contacted neurons to read out.
                # This is a recall ceiling only, without any penalty for false positives.
                true0=(fgc[codes[ix]]>0)&(codes[ix]>0)
                mix0=(bgc[codes[ix]]>0)&(codes[ix]>0)
                def frac(a):return float(fore[a].sum())/area
                # All deltas below have the same denominator: total GT pixels of this click.
                out.append(dict(details,method=tag,area=area,tp=hits,fp=fp,recall=hits/area,iou=hits/(area+fp),
                    oldSilent=frac(silent),noInput=frac((z==0)|(z==8)),touch=frac(contact),notSent=frac(silent&contact),saved=frac(silent&now),
                    lostContact=frac(((base>=1)&(base<=6))&~contact),extraFP=float(back[silent&now].sum())/area,
                    spillSharedAddress=int(back[true0&now].sum()),spillSharedMother=int(back[(fore>0)&now].sum()),
                    missSharedAddress=int(fore[mix0&~now].sum()),missSharedMother=int(fore[(back>0)&~now].sum()),
                    oldClosed=frac(orig),resolution=frac(orig&now),relaxed=frac(orig&~closed),
                    formerlySilent=frac((base==8)&now),formerlyStopped=frac((base==1)&now),
                    newClosed=frac(~orig&closed),lost=frac(prev&~now),added=frac(~prev&now),
                    spillIn=float(back[(~prev)&now].sum())/area,spillOut=float(back[prev&~now].sum())/area,**metrics))
    print(name,len(items)*len(methods),round(time.monotonic()-tic,1))
    return out,rank
def aggregate(rows,rank,methods):
    summaries=[];bounds=[]
    for size in ['all','large','small','dtu',*FIELDS,*SCENES]:
        member=lambda x:size in ('all',x['size'],x['teacher'],x['scene'])
        for k in methods:
            group=[r for r in rows if r['method']==k and member(r)]
            avg={x:np.mean([r[x]for r in group])for x in list(group[0])[list(group[0]).index('recall'):]}
            closed=avg['silent_ceiling']+avg['rejected']
            summaries.append(dict(group=size,method=k,count=len(group),closed=closed,miss_ratio=closed/(1-avg['recall']),restored_of_fixed=avg['resolution']/avg['oldClosed'],**avg))
        batch=[r for r in rank if member(r)]
        bounds.append(dict(group=size,**{k:np.mean([r[k]for r in batch])for k in ['oracle_old','oracle_address','oracle_new','oracle_long','oracle_mothers','rankW','rankBelief']}))
    dump(Z/'metrics/ceiling.csv',summaries);dump(Z/'metrics/bounds.csv',bounds)
if __name__=='__main__':
    methods=meta(Z/'metrics/lock')['methods'];rows=[];ranks=[]
    with ThreadPoolExecutor(int(os.getenv('PROBE_JOBS',5)))as pool:
        for out,rank in pool.map(lambda v:compute(*v,methods),[(s,t)for t in ('sam1','dinov3','radio','sam2')for s in SCENES]):
            rows.extend(out);ranks.extend(rank)
    dump(Z/'metrics/ceiling-clicks.csv',rows);dump(Z/'metrics/bounds-clicks.csv',ranks)
    aggregate(rows,ranks,methods)
