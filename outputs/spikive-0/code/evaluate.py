"""Run locked click panels. No metrics or reference masks are loaded here."""
from base import *
import subprocess,concurrent.futures,csv
arms=['V0.1','V0.1-M','Init','Direct']
lists={k:read(N/f'judge/seeds/{k}.json') for k in ['main','confirm','clock']}
def predictions(s):
 file=N/f'runtime/{s}.json'
 if not file.exists():subprocess.run(['node','--expose-gc',N/'code/predict.cjs',s],check=True)
 data=read(file)
 assert data['worker']==hs(S/'worker29.js')
 row=data['rows'];base=read(raw(s)/'base.json')
 assert data['base']==base and len(row)==5*sum(len(q[s]) for q in lists.values())
 for arm,b in zip(['V0.1','V0.1-M','Direct'],['U','M','C']):
    m=read(N/f'fit/{b}/{s}.json')
    a=data['arms'][arm];assert m['W']==a['W'] and m['codes']==a['codes']
    if b!='C':assert a['packet']==read(N/f'net/{b}/{s}.json')['sha']
 for batch,q in lists.items():
    banks={};n=base['n']
    for arm in arms:
        mat=np.fromfile(E/f'results/{s}/{batch}.{arm}.bin','u1').reshape(len(q[s]),(n+7)//8)
        subset=[r for r in row if r['batch']==batch and r['arm']==arm]
        assert len(subset)==len(mat)
        for i,(r,bits) in enumerate(zip(subset,mat)):
            assert (r['scene'],r['seed'],r['i'],r['member'])==(s,q[s][i],i,sha(bits))
            u=np.unpackbits(bits);assert not u[n:].any() and u.sum()==r['selected'] and u[q[s][i]]
        banks[arm]=mat
    path=N/f'predictions/{batch}/{s}.npz';path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():np.savez_compressed(path,**banks)
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)==set(banks) and all(np.array_equal(z[k],v) for k,v in banks.items())
 return row
def seal(name,paths):
 p=N/f'qa/{name}.sha256';p.parent.mkdir(exist_ok=True)
 files=sorted(paths);body=''.join(hs(k)+'  '+os.path.relpath(k,N)+'\n' for k in files)
 if p.is_file():assert body==p.read_text()
 else:p.write_text(body)
 subprocess.run(['sha256sum','--quiet','-c',p],check=True,cwd=N)
 print('verified',name,len(files),flush=True)
if __name__=='__main__':
 os.chdir(N);started=set();workers=[]
 with concurrent.futures.ThreadPoolExecutor(4)as pool:
    for wait in range(240):
        due=[s for s in scenes if s not in started and all((N/f'fit/{x}/{s}.json').is_file() for x in 'UMC')]
        if due:
            subprocess.run([sys.executable,'-B',N/'code/pack.py','prepare'],check=True)
            for s in due:workers.append(pool.submit(predictions,s));started.add(s)
        if len(started)==len(scenes):break
        assert len(sys.argv)>1 and sys.argv[1]=='--watch'
        for t in workers:
            if t.done():t.result()
        time.sleep(5)
    assert len(started)==28
    subprocess.run([sys.executable,'-B',N/'code/pack.py','final'],check=True)
    rows=[r for t in workers for r in t.result()]
 assert len(rows)==465*5
 with open('runtime.csv','w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 seal('decoders',[S/'worker29.js',S/'joint01.js',*[N/'code'/p for p in ['predict.cjs','joint.py','observe.py','clean.py','traces.cjs','base.py','worker.py','pack.py','evaluate.py']],*N.glob('fit/[UMC]/*.json'),*N.glob('net/[UM]/*.json'),*N.glob('runtime/*.json'),N/'runtime.csv'])
 assert len(list(N.glob('predictions/*/*.npz')))==84
 seal('predictions',list(N.glob('predictions/*/*.npz')))
