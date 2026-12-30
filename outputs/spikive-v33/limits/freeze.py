"""Process 1, original predictions. Only the two pre-registered seed lists may be read from judge."""
from pathlib import Path
import os,sys,json,hashlib,numpy as np
L=Path(__file__).resolve().parent;V=L.parent;S='d_kitchen'
dest=L/'sealed.npz';index=L/'capture.json'
assert not dest.exists()and not index.exists()
groups=dict(main=(V/'judge/new-seeds.json',[0,1,2,3,9,10]),confirm=(V/'judge/confirm/new-seeds.json',list(range(6))))
def guard(event,args):
 if event!='open'or not isinstance(args[0],str):return
 p=Path(args[0]).absolute()
 if args[2]&(os.O_WRONLY|os.O_RDWR):
    if '/outputs/'in str(p)and not p.is_relative_to(L):raise PermissionError(p)
 elif p.is_relative_to(V)and not p.is_relative_to(L):
    part=p.relative_to(V).parts[0]
    if part not in ('runtime','lock.json','code')and p!=V/'learn/readout.json'and p not in [f for f,_ in groups.values()]:raise PermissionError(p)
 elif any(a in str(p)for a in ('/judge/','/references/','/masks/','/predictions/')):raise PermissionError(p)
sys.addaudithook(guard)
sys.path.insert(0,str(V/'code'))
from decoder import Decoder,names,hd,read,t,cpu,describe,sha
@t.inference_mode()
def capture():
 t.set_num_threads(1)
 t.cuda.set_per_process_memory_fraction(3600*2**20/t.cuda.get_device_properties(0).total_memory)
 t.backends.cuda.matmul.allow_tf32=False
 path=V/f'runtime/{S}.json';cfg=read(path);lock=read(V/'lock.json')
 assert hd(path)==lock['runtime'][S]
 for k in ('decoder.py','tri.py','readout.py','brain.py','sense.py','event33.so','event32.so'):
    assert hd(V/f'code/{k}')==lock['code']['code/'+k]
 f=Decoder(S,cfg);bank={};rows=[]
 for panel,(seedfile,indices)in groups.items():
    seeds=read(seedfile)[S]
    for q in indices:
        seed=seeds[q];heads,d=f.branches(seed,'V33')
        sel=f.choose(seed,'V33',(heads,d,describe(f.ctx,seed,d,heads)),report=False)
        chosen=sel['hierarchy']['selected']
        for level,out in zip(names,heads):
            key=f'{panel}_{q}_{level}'
            ids=out['ids'];ticks=out['ticks']
            assert ids[0]==seed and ticks[0]==0 and np.all(np.diff(ticks)>=0)and len(np.unique(ids))==len(ids)
            for k in ('ids','ticks','needs'):bank[key+'_'+k]=out[k]
            rows.append(dict(panel=panel,q=q,seed=int(seed),level=level,key=key,final_sha=sha(ids),clock_sha=sha(ticks),count=len(ids),last=int(ticks[-1]),auto=chosen))
        print(panel,q,seed,chosen,[int(o['ticks'][-1]) for o in heads],flush=True)
 assert sha(cpu(f.e.token))==cfg['source']['token']
 with dest.open('xb')as h:np.savez_compressed(h,**bank)
 info=dict(file=hd(dest),model=hd(path),lock=hd(V/'lock.json'),scene=S,n=f.n,program=hd(Path(__file__)),rows=rows,peak=t.cuda.max_memory_reserved()//2**20)
 with index.open('x')as h:json.dump(info,h,indent=2)
 (L/'capture.sha256').write_text(''.join(hd(p)+'  '+p.name+'\n'for p in (index,dest,Path(__file__))))
 print(len(rows),info['peak'],hd(index),flush=True)
if __name__=='__main__':capture()

