"""Archive-based re-pick, all pulse hash checks, and 904 aligned center masks.
No dependency on training grids. Use code/env8.sh and launch with a single BLAS thread.
"""
import csv,base64,zlib,io,json,sys,time,tempfile,gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import export8 as E
import eval6 as ev
import page8 as page
import click8 as cli
import reliability8 as rel

def collect(sc,teacher):
    h,a=E.restore(sc,teacher)
    z=cli.decoder(sc,teacher,a)
    cli.verify(sc,teacher,h,a,z)
    qs=[q for q in ev.tasks(sc)if q['click']==0 and q['direction']=='A']
    points=[tuple(q[col] for col in ('src','x','y')) for q in qs]
    seeds=cli.pick_maps(sc,a,points)
    out={}
    for mode in range(2):
        if mode:
            rel.bind(z,teacher)
            z.learned=True
            cli.verify(sc,teacher,h,a,z)
        for q,k in zip(qs,points):
            ids,r=cli.infer(z,seeds[k])
            cpu=time.thread_time_ns();start=time.perf_counter_ns()
            for _ in range(5):actual=z.clicks([seeds[k]],'joint',1,mode=11 if mode else 1)[0]
            wall=time.perf_counter_ns()-start;cpu=time.thread_time_ns()-cpu
            assert np.array_equal(ids,actual)
            r.update(cpu=round(100*cpu/wall,2),decode_ms=round(wall/5e6,4))
            out[q['idx'],mode]=(ids,r)
    z.prompts=None
    return out,a

def render(sc,S,dir,bench):
    import torch
    from geo_eval8 import install
    qs=ev.tasks(sc)
    ev._prepare(sc,dir,qs)
    R=S.Renderer(dir)
    with ThreadPoolExecutor(max_workers=2)as pool:
        out=list(pool.map(lambda name:collect(sc,name),E.ARMS[1:]))
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
    cases={};times=[];mask={}
    for i,t in enumerate(E.ARMS[1:]):
        data,a=out[i]
        install(R.m,dict(xyz=a[:,:3].copy(),scale=a[:,55:57].copy(),quat=a[:,57:61].copy(),dc=a[:,6:9].copy().reshape(-1,1,3)))
        for idx,(_,_,_,views)in enumerate(labels):
            if (idx,0)not in data:continue
            R.rgb.zero_()
            for mode in range(2):
                ids,r=data[idx,mode]
                R.rgb[torch.as_tensor(ids,device='cuda',dtype=torch.long),mode]=1.
                times.append(dict(scene=sc,idx=idx,teacher=t,method=mode,**r))
            for v,(gt,neg)in views.items():
                f=R.render(R.camera(v),R.m,R.pipe,R.bg,override_color=R.rgb)
                mm=(f['render'][:2]>=.5).cpu().numpy()
                key=f'{sc}_{idx}_{v}'
                if key not in mask:
                    mask[key]=[gt]
                    cases[key]=[]
                reference=bench[sc,idx,v,t]
                for mode in range(2):
                    suff='' if mode else '0'
                    x=mm[mode];r=data[idx,mode][1]
                    fp=int((x&~gt).sum());fn=int((gt&~x).sum());bad=int((x&neg).sum())if neg is not None else None
                    assert (fp,fn)==tuple(int(reference[k+suff])for k in ('fp','fn'))
                    if bad is not None:assert bad==int(reference['bleed'+suff])
                    assert r['n']==int(reference['n'+str(mode)]) and r['seed']==int(reference['picked'])
                    cases[key].append([fp,fn,bad,r['n'],r['layers'],r['decode_ms'],r['cpu'],r['seed']])
                    mask[key].append(x)
                del f
            R.cam.clear()
    for key,arrays in mask.items():
        with np.load(E.V6/f'eval/masks/{key}.npz')as reference:
            assert np.array_equal(reference['gt'],arrays[0])
            if sc.startswith('scan'):arrays.append(reference['negative'].astype(bool))
        packed=page.pack([np.ascontiguousarray(x,bool)for x in arrays])
        cases[key].append(base64.b64encode(zlib.compress(packed,9)).decode())
    return cases,times

def main():
    import torch
    S=ev._runtime()
    torch.cuda.set_per_process_memory_fraction(1500*2**20/torch.cuda.get_device_properties(0).total_memory)
    bench={(r['scene'],int(r['idx']),int(r['view']),r['method']):r for r in ev.read_csv(E.ROOT/'metrics/reliability8_views.csv')if r['direction']=='A' and int(r['click'])==0}
    times=[];allcases={}
    rel.core();cli.fast8.library();cli.b.j.native()
    with torch.no_grad():
        for sc in sys.argv[1:]or E.SCENES:
            with tempfile.TemporaryDirectory()as tmp:
                cases,perf=render(sc,S,Path(tmp),bench)
            gc.collect();torch.cuda.empty_cache()
            times.extend(perf);allcases.update(cases)
            print('saved',sc,len(cases),len(perf),flush=True)
    if len(allcases)==113 and len(times)==480:
        target=E.ROOT/'web/assets/delivery8.js'
        target.write_text('window.DELIVERY8='+json.dumps(allcases,separators=(',',':'))+';\n')
        E.write_csv(E.ROOT/'metrics/paired8.csv',times)
        print('final',target.stat().st_size,torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':main()
