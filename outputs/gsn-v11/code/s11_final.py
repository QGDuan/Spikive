"""Check packaged U0 release heads against all independent JS queries and the retained label audit.
The class list is only used in the post-hoc evaluation. Run s11_cases.py before the first archive replay.
"""
from s11_data import *
from s11_eval import score,summary,native,words,labels,all_queries
from s11_mlp import munpack
from s11_ablate import mlp
from s11_up import source_up
import subprocess,tempfile
def student(t):
    return R/'models'/dict(sam1='semup',sam2='semmlp',dinov3='semmlp',radio='semradio')[t]
def full(s,t):
    if t=='sam1':return source_up(s)[0]
    return field(s,t,False)
def arrays11(s,t):
    m=manifest(17)[f'{s}-{t}']
    assert m['levels']==17 and set(m['map'])=={'books','codes','readout'}
    q=read(R/f'ply/{s}/{t}.json')
    d=read(student(t)/'index.json')[s+'-'+t]
    assert q['feature_sha']==m['featureSha']==d['featureSha'] and q['ply_sha']==m['plySha']==d['plySha']
    book,code,head=unpack(s,t,'books','codes','readout',revision=17)
    assert sha(head)==m['mlpSha']==d['sha']
    assert head.tobytes()==(student(t)/f'{s}-{t}.bin').read_bytes()
    assert len(book)==17*256*32 and len(code)==17*q['n']
    return book.view('<f2').reshape(17,256,32).astype('f4'),code.reshape(17,-1),munpack(head.tobytes())
def projection(t,s):
    folder=student(t)
    name=f'{s}-{t}.bin'
    lin=M if t in ('sam2','dinov3')else folder/'affine'
    key=f'{s}-sam1u.bin'if t=='sam1'else name
    return {
      'local_affine':unroll((lin/name).read_bytes()),
      'local_affine_tangent':unroll((folder/'linear'/name).read_bytes()),
      'matched_linear':unroll((R/'models/semmatched'/name).read_bytes()),
      'local_mlp':munpack((folder/'raw'/name).read_bytes()),
      'release':munpack((folder/name).read_bytes()),
      'held_affine':unroll((R/'models/semcross/linear'/key).read_bytes()),
      'held_mlp':munpack((R/'models/semcross'/key).read_bytes()),
    }
def get_mu(count,ids,book,code,inv):
    x=np.zeros((len(ids),32),'f4')
    i=inv[ids]
    for cb,level in zip(book,code):x+=cb[level[i]]
    l=np.linalg.norm(x.astype('f8'),axis=1)
    live=l>0
    if not live.any():return np.zeros(32),0
    y=(x[live]/l[live,None]).astype('f4').mean(0,dtype='f8').astype('f4')
    return y.astype('f8'),int(live.sum())
def heads(s,t,tag,i,seed,ids,n,mu,proj,ref):
    results=[]
    for label,d in proj.items():
        v=mlp(mu,d)if isinstance(d,tuple)else d[0]+mu@d[1:]
        z=unit(v)if n else np.zeros(1152)
        results.append(score(s,t,'own',tag,label,i,seed,ids,n,z,np.zeros(1152)))
    if t=='radio':
        z,c=native(ref,ids)
        results.append(score(s,t,'own',tag,'native',i,seed,ids,c,z,np.zeros(1152)))
    return results
def run(tag,native_tag,all_points):
    folder=Path(os.environ.get('P11_IDS',LOG/'p11_ids'))
    archive=LOG/f's11_{tag}_id_sets.npz';src=LOG/f's11_{native_tag}_id_sets.npz'
    with tempfile.TemporaryDirectory(dir=T)as td,np.load(archive)as selected,np.load(src)as full_ids:
        temp=Path(td);requests=[];inspect={};checks=[];rows=[]
        for s in SC:
            qq=[z for z in all_queries()if z['scene']==s]
            for t in ('sam1','sam2','dinov3','radio'):
                key=s+'-'+t;chosen=[];ref={};offsets=[0]
                if all_points:
                    path=folder/f'{s}_{t}_{tag}.npz'
                    with np.load(path)as ids:
                        off=ids['offsets'];data=ids['ids']
                    assert len(qq)+1==len(off)
                for j,q in enumerate(qq):
                    center=q['direction']=='A'and int(q['click'])==0
                    if not (center or all_points):continue
                    idx=int(q['idx'])
                    saved=f'{s}-{idx}-{t}'
                    points=data[off[j]:off[j+1]] if all_points else selected[saved]
                    if center:
                        assert np.array_equal(points,selected[saved]);ref[len(chosen)]=(idx,saved)
                    chosen.append(points);offsets.append(offsets[-1]+len(points))
                np.concatenate(chosen).astype('<u4').tofile(temp/(key+'.ids'))
                requests.append(dict(scene=s,t=t,offsets=offsets));inspect[key]=ref
        (temp/'groups.json').write_text(json.dumps(requests))
        subprocess.run(['node',str(R/'code/s11_runtime.cjs'),str(temp)],check=True)
        for s in SC:
            order,=unpack(s,'gs','order',revision=17)
            inv=np.empty(len(order),'u4');inv[order]=np.arange(len(order))
            for t in [*TE,'radio']:
                key=s+'-'+t
                book,code,U=arrays11(s,t)
                proj=projection(t,s)
                rr=radio(s,True)if t=='radio'else None
                src=full(s,t)
                logs=read(temp/(key+'.json'))
                vec=np.fromfile(temp/(key+'.vec'),'<f4').reshape(-1,1152)
                means=np.fromfile(temp/(key+'.mu'),'<f4').reshape(-1,32)
                offsets=next(q['offsets']for q in requests if q['scene']==s and q['t']==t)
                data=np.fromfile(temp/(key+'.ids'),'<u4')
                assert len(logs)==len(vec)==len(means)==len(offsets)-1
                for j,r in enumerate(logs):
                    ids=data[offsets[j]:offsets[j+1]]
                    mu,n=get_mu(len(order),ids,book,code,inv)
                    z=unit(mlp(mu,U)) if n else np.zeros(1152)
                    err=float(abs(z-vec[j]).max());input_err=float(abs(mu-means[j]).max())
                    assert n==r['seen'] and err<2.e-6 and input_err<2.e-6
                    cos=words@z
                    top=1+np.argsort(-cos)[:5]if n else []
                    c=cos[np.asarray(top,dtype='i4')-1]
                    delta=float(abs(c-r['cos']).max())if len(c)else 0.
                    assert (not n or top[0]==r['top'][0]) and delta<2.e-6
                    checks.append(dict(scene=s,teacher=t,click=j,n=len(ids),observed=n,seen=int(n>0),ms=r['ms'],pool_ms=r['pool'],vector_delta=err,mean_delta=input_err,top5=list(top)==r['top'],cosine_delta=delta))
                    if j in inspect[key]:
                        i,k=inspect[key][j];seed=int(selected[k+'-seed'][0])
                        rows.extend(heads(s,t,tag,i,seed,ids,n,mu,proj,rr))
                        ix=full_ids[k];orig=src[ix];orig=orig[np.any(orig,1)]
                        m=orig.mean(0,dtype='f8') if len(orig)else np.zeros(32)
                        rows.extend(heads(s,t,native_tag,i,int(full_ids[k+'-seed'][0]),ix,len(orig),m,proj,rr))
    stats=summary(rows)
    for r in stats:r.pop('removed_context')
    for r in rows:r.pop('alt_rank')
    csvout(tag+'_official',rows);csvout(tag+'_official_summary',stats)
    csvout(tag+'_js'if all_points else tag+'_center_js',checks)
    for t in (*TE,'radio'):
        a=[r for r in stats if r['teacher']==t and r['scene']=='all'and r['graph']==tag]
        b=[r for r in stats if r['teacher']==t and r['scene']=='without_scan24'and r['graph']==tag]
        print(t,' '.join(f"{x['method']}={x['top1']}/{x['top3']}/{y['top1']}"for x,y in zip(a,b)),flush=True)
    print('js',len(checks),sum(q['top5']for q in checks),'max',max(q['vector_delta']for q in checks),'ms',np.percentile([q['ms']for q in checks],[50,95]),flush=True)
if __name__=='__main__':
    variant='twice' if '--twice'in sys.argv else 'symmetric'
    run('W11'+variant,'U0'+variant,'--all'in sys.argv)
