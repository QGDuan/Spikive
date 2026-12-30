"""Standalone test-time check from only V11 static arrays, prompted ID sets, and the text table.
Run after s11_cases.py. Ground truth is read only after the scores have been frozen.
"""
from pathlib import Path
import numpy as np,sys,hashlib,os,csv,json,zlib,itertools
root=Path(__file__).resolve().parents[1]
ray=root/'ray';log=root/'metrics'
models=['sam1','sam2','dinov3','radio']
def digest(x):return hashlib.sha256(x).hexdigest()
def save(path,rows):
    with (log/path).open('w',newline='',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
def inflate(p,d):
    b=b''.join((p/n).read_bytes()for n in d['parts'])
    assert digest(b)==d['sha']
    x=zlib.decompress(b)
    assert len(x)==d['raw']
    return x
def arrays(d,*names):
    raw=inflate(ray/'data10',d)
    for n in names:
        off,dt,length,transpose=d['map'][n]
        w=np.dtype(dt).itemsize
        b=np.frombuffer(raw,'u1',w*length,off)
        if transpose:b=b.reshape(w,length).T.copy()
        yield b.view(dt).ravel()
def decoder(d,order):
    assert set(d['map'])=={'readout','books','codes'}
    books,codes,module=arrays(d,'books','codes','readout')
    assert len(module)==244228 and digest(module)==d['mlpSha']
    n=len(order);assert n==d['n']
    code=codes.reshape(-1,n)
    b=books.view('<f2').reshape(-1,256,32).astype('f4')
    assert len(b)==len(code)
    inverse=np.empty(n,'u4');inverse[order]=np.arange(n)
    U=module[:33*160*4].view('<f4').reshape(33,160)
    S=module[33*160*4:(33*160+193)*4].view('<f4')
    W=module[(33*160+193)*4:].view('i1').reshape(193,1152)*S[:,None]
    assert np.isfinite(W).all() and np.isfinite(U).all()
    def pool(ids):
        y=inverse[ids]
        x=np.zeros((len(y),32),'f4')
        for k,v in enumerate(b):x+=v[code[k,y]]
        length=np.linalg.norm(x.astype('f8'),axis=1)
        live=length>0
        if not live.any():return np.zeros(32),0
        unit=(x[live]/length[live,None]).astype('f4')
        return unit.mean(0,dtype='f8').astype('f4'),len(unit)
    def readout(mu,n):
        if not n:return None
        h=np.maximum(0.,U[0]+mu.astype('f8')@U[1:])
        raw=W[0]+mu.astype('f8')@W[1:33]+h@W[33:]
        return raw/np.linalg.norm(raw)
    assert readout(*pool(np.array([],dtype='i4')))is None
    return pool,readout
def audit(tag):
    m=json.loads((ray/'data10/manifest.json').read_text())
    boot=json.loads((ray/'boot11.js').read_text()[12:-1])
    assert m==boot['packs']
    assert set(boot['latent'])=={'vocabulary'}
    text=np.frombuffer(inflate(ray,boot['latent']['vocabulary']),'<f4').reshape(159,1152)
    with np.load(log/f's11_{tag}_id_sets.npz')as archive:
        prompts=sorted({(k.split('-')[0],int(k.split('-')[1]))for k in archive.files})
        scenes=sorted({s for s,_ in prompts})
        assert len(scenes)==8 and len(prompts)==60
        records=[];vec={};scr={};inputs={};heads={};ids={};counter=[]
        for s in scenes:
            order,=arrays(m[s+'-gs'],'order')
            for t in models:
                p=m[s+'-'+t];pool,decode=decoder(p,order)
                heads[s,t]=decode
                for sc,i in prompts:
                    if s!=sc:continue
                    for source in ('own','shared','seed','own_seed'):
                        name=f"{s}-{i}-"+(t if source in ('own','own_seed')else 'sam1')
                        ix=archive[name+('-seed'if source in ('seed','own_seed')else '')]
                        ix=ix[(ix>=0)&(ix<len(order))]
                        x,n=pool(ix)
                        k=(s,i,t,source);z=decode(x,n)
                        vec[k]=z if n else np.zeros(1152)
                        inputs[k]=x
                        scr[k]=text@vec[k]
                        ids[k]=ix
                        records.append(dict(scene=s,idx=i,teacher=t,selection=source,n=len(ix),observed=n,embedding_hash=digest(vec[k].astype('<f4').tobytes()),model_sha=p['mlpSha'],ply_sha=p['plySha']))
        # Input-output pairs are now fixed; labels below only assess them.
        truth={(r['scene'],int(r['idx'])):r for r in csv.DictReader((log/'s11_audit_names.csv').open(encoding='utf-8-sig'))}
        for r in records:
            s,i,t,src=[r[q]for q in ('scene','idx','teacher','selection')]
            k=(s,i,t,src); gt=truth[s,i]
            label=int(gt['label']); rank=np.argsort(-scr[k])+1
            top=int(rank[0])if r['observed'] else 0
            r.update(name=gt['name'],target=label,top1=top,prediction=boot['classes'][str(top)]['zh'],
                     rank=int(np.flatnonzero(rank==label)[0])+1 if label and top else 0,cosine=float(scr[k].max()) if top else '')
            if src=='own'and r['observed']:
                for other in models:
                    h=heads[s,other]
                    score=text@h(inputs[k],r['observed'])
                    counter.append(dict(scene=s,idx=i,teacher=t,head=other,target=label,prediction=int(score.argmax())+1))
        switches=[]
        for (s,i),src in itertools.product(prompts,['own','shared','seed','own_seed']):
            for t1,t2 in itertools.combinations(models,2):
                a=(s,i,t1,src);b=(s,i,t2,src)
                u,v=ids[a],ids[b];n=len(np.union1d(u,v))
                if src in ('shared','seed'):assert np.array_equal(u,v)
                switches.append(dict(scene=s,idx=i,selection=src,A=t1,B=t2,id_jaccard=len(np.intersect1d(u,v))/max(1,n),
                         embedding_cosine=float(vec[a]@vec[b]),equal_vector=np.array_equal(vec[a],vec[b]),
                         both_valid=bool(np.any(vec[a])and np.any(vec[b])),same_top1=scr[a].argmax()==scr[b].argmax()))
    saves='s11_'+tag+'_bundle_'
    save(saves+'predictions.csv',records);save(saves+'pairs.csv',switches);save(saves+'mismatch.csv',counter)
    assert len({r['model_sha']for r in records})==32 and len({r['ply_sha']for r in records})==32
    for mode in ('own','shared','seed','own_seed'):
        rows=[r for r in switches if r['selection']==mode and r['both_valid']]
        print(tag,mode,len(rows),'identical',sum(r['equal_vector']for r in rows),'top1 agrees',sum(r['same_top1']for r in rows),'mean cosine',np.mean([r['embedding_cosine']for r in rows]))
    for t in models:
        hits=[r for r in records if r['teacher']==t and r['selection']=='own'and r['target']]
        wrong=[r for r in counter if r['teacher']==t and r['head']!=t and r['target']]
        print(tag,t,len(hits),sum(r['rank']==1 for r in hits),sum(0<r['rank']<=3 for r in hits),'vs wrong',sum(r['prediction']==r['target']for r in wrong),len(wrong))
if __name__=='__main__':
    for tag in sys.argv[1:]:audit(tag)
