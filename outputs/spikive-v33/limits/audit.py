"""Process 2. Audit static ticks and final set hashes before evaluating new optical projections."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import numpy as np,sys,hashlib,json,csv,os
from pathlib import Path
from collections import defaultdict
L=Path(__file__).resolve().parent;V=L.parent;O=V.parent;S='d_kitchen'
def read(p):return json.loads(p.read_bytes())
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def digest(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def write(p,data):
 with p.open('w')as h:
    w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def verify():
 for line in (L/'capture.sha256').read_text().splitlines():
    code,name=line.split('  ');assert sha(L/name)==code
 meta=read(L/'capture.json')
 assert meta['file']==sha(L/'sealed.npz')and meta['model']==sha(V/f'runtime/{S}.json')
 assert meta['lock']==sha(V/'lock.json')and len(meta['rows'])==36
 n=meta['n'];bank=np.load(L/'sealed.npz',allow_pickle=False)
 controls=[];prefixes={};known={};maprow={}
 for panel,home,pred in [('main',V/'judge',V/'predictions'),('confirm',V/'judge/confirm',V/'confirm')]:
    lock=read(home/'predictions_lock.json')['checksums']
    for ext in ['json','npz']:assert sha(pred/f'{S}.{ext}')==lock[f'{S}.{ext}']
    with np.load(pred/f'{S}.npz',allow_pickle=False) as pack:
        z={a:pack[a] for a in ('V33','V33Part','V33Middle','V33Whole')if a in pack}
    events={(a['method'],a['q']):a for a in read(pred/f'{S}.json')['events']}
    for r in meta['rows']:
        if r['panel']!=panel:continue
        key=r['key'];q=r['q'];level=r['level']
        ids=bank[key+'_ids'];ticks=bank[key+'_ticks']
        assert digest(ids)==r['final_sha']and digest(ticks)==r['clock_sha']
        assert ids[0]==r['seed'] and ticks[0]==0 and r['count']==len(ids)
        assert (np.diff(ticks)>=0).all()and np.array_equal(np.unique(ticks),np.arange(r['last']+1))
        mem=np.zeros(n,dtype='u1')
        for tick in range(r['last']+1):
            mem[ids[ticks==tick]]=1
            prefixes[panel,q,level,tick]=np.packbits(mem)
        final=prefixes[panel,q,level,r['last']]
        known[panel,q,level]=r
        baseline='V33'+level.title()
        checks=[baseline]if baseline in z else []
        if level==r['auto']:checks+=['V33']
        for arm in checks:
            event=events[arm,q]
            assert np.array_equal(z[arm][q],final) and event['sha']==digest(ids)and event['seed']==r['seed']
            assert event['depth']==r['last']
            controls.append(dict(panel=panel,i=q,seed=r['seed'],level=level,arm=arm,n=len(ids),last=int(ticks[-1]),sha=event['sha'],member=digest(final),prediction=lock[f'{S}.npz']))
        if baseline in z:maprow[panel,q,baseline]=level
        if level==r['auto']:maprow[panel,q,'V33']=level
 assert len(controls)==36 and sum(a['arm']=='V33'for a in controls)==12
 write(L/'matched.csv',controls)
 print(len(prefixes),'prefixes and',len(controls),'matched final set hashes',flush=True)
 return n,known,prefixes,maprow
def project():
 n,known,prefixes,maprow=verify()
 sys.path.insert(0,str(O/'gsn-v32/judge'))
 import score
 torch=score.torch
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(3600*2**20/torch.cuda.get_device_properties(0).total_memory)
 with torch.inference_mode():
    path=Path((_sp_data + '/spikive-v31/color/d_kitchen/sam2.ply'))
    props=read(path.with_suffix('.json'));plysha=sha(path)
    assert plysha==props['ply_sha']and props['n']==n and props['teacher']=='sam2' and props['frozen']
    net=score.from_ply(path,3);cols=torch.zeros((n,3),device='cuda')
    pipe=score.SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda')
    seen=np.packbits(np.ones(n,dtype='u1'))
    measurements=[];checks=[];curves=[]
    for panel,home in [('main',V/'judge'),('confirm',V/'judge/confirm')]:
        assert sha(Path(score.__file__))==read(home/'replay.json')['projection']
        assert sha(home/'cameras.json')==read(home/'lock.json')['files']['cameras.json']
        cameras={a['view']:a for a in read(home/'cameras.json')[S]}
        refs=read(home/'reference_lock.json')
        assert refs['enrollment']==sha(home/'lock.json')
        for f in ('images.csv','references.csv'):assert sha(home/f)==refs['files'][f]
        images={int(a['view']):a for a in rows(home/'images.csv')if a['scene']==S}
        expected={(int(a['i']),int(a['view']),a['arm']):a for a in rows(home/'eval'/f'{S}.csv') if a['path']=='current'and(panel,int(a['i']),a['arm'])in maprow}
        by_view=defaultdict(dict)
        for a in rows(home/'references.csv'):
            i=int(a['i']);v=int(a['view'])
            if a['scene']!=S or(panel,i,'part')not in known:continue
            assert '小罐盖·'in a['name']or'小罐身·'in a['name']
            assert i not in by_view[v];by_view[v][i]=a
        for v,entries in sorted(by_view.items()):
            cam=cameras[v];w,h=cam['size'];pixels=w*h
            assert not cam['trained'] and cam['sha256']==images[v]['image_sha']==sha(Path(cam['source']))
            path=home/f'references/{S}_{v}.npz'
            assert sha(path)==images[v]['pack']
            orders={k:a for k,a in prefixes.items()if k[0]==panel and k[1]in entries}
            out=score.project(cam,net,pipe,bg,cols,dict(orders,coverage=seen))
            cov=out.pop('coverage')
            with np.load(path,allow_pickle=False)as packed:
                for i,a in entries.items():
                    k=int(a['k']);assert k==int(np.argmax([float(a['quality_'+str(j)])for j in range(3)]))
                    ref=packed[a['x']+'_'+a['y']][k];assert digest(ref)==a['ref']
                    target=np.unpackbits(ref,count=pixels).astype(bool)
                    assert int(target.sum())==int(a['area'])
                    for key,p in out.items():
                        if key[1]!=i:continue
                        _,_,level,tick=key;r=known[panel,i,level]
                        pred=np.unpackbits(p,count=pixels).astype(bool)
                        tp=int((pred&target).sum());fp=int(pred.sum())-tp;fn=int(target.sum())-tp
                        sig=digest(p);val=tp/max(1,tp+fp+fn)
                        curves.append(dict(panel=panel,i=i,q=a['q'],seed=r['seed'],scope='cap'if'罐盖'in a['name']else'body',source_view=int(a['src']),view=v,source=int(a['source']),strict=int(a['strict']),level=level,auto=r['auto'],tick=tick,last=r['last'],final=int(tick==r['last']),n=int(np.unpackbits(prefixes[key],count=n).sum()),tp=tp,fp=fp,fn=fn,iou=val,recall=tp/max(1,tp+fn),precision=tp/max(1,tp+fp),mask=sig,ref=a['ref']))
                        if tick!=r['last']:continue
                        for (pname,idx,arm),mapped in maprow.items():
                            if pname!=panel or i!=idx or mapped!=level:continue
                            m=expected[i,v,arm]
                            assert m['member']==digest(prefixes[key]) and m['mask']==sig and m['ref']==a['ref'] and m['visible']==digest(cov)and plysha==m['ply_sha'],(m,curves[-1])
                            assert abs(float(m['iou'])-val)<1.e-12
                            checks.append(dict(panel=panel,i=i,view=v,level=level,arm=arm,mask=sig,member=m['member'],iou=val))
            print(panel,v,len(entries),len(out),len(curves),len(checks),torch.cuda.max_memory_reserved()//2**20,flush=True)
        assert len(expected)==sum(a['panel']==panel for a in checks)
    write(L/'views.csv',curves);write(L/'agreement.csv',checks)
    print('complete',len(curves),len(checks),flush=True)
if __name__=='__main__':
 if '--cpu'in sys.argv:verify()
 else:project()

