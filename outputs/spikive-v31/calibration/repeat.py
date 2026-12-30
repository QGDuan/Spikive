"""Post-lock signal reproducibility on the 896 existing physical training queries. No fitting, masks or scoring."""
from candidate import *
import csv
@t.inference_mode()
def check(s):
    path=C0/f'models/{s}.json'
    assert hd(path)==read(C0/'freeze.json')['models'][s]
    conf=read(path)
    e=scene(s)
    assert e.lock==conf['source']
    left,right=Conditional(e,A),Conditional(e,H)
    records=[]
    for episode in conf['trace']['seeds']:
        k=episode['seed']
        row=dict(scene=s,id=k,sub=episode['sub'],rows=episode['rows'])
        for suffix,ctx in [('a',left),('h',right)]:
            val,c,z=ctx.inputs(k)
            valid=ctx.visible&(ctx.i!=k)&(val>-2.)
            r=val[valid].mean()
            d=ctx.wide[k]
            actual=(val-c)/ctx.sd+ctx.delta[k]
            expected=(val-.5*(d+r+ctx.sd))/ctx.sd
            diff=(expected[valid]-actual[valid]).abs().max()
            assert diff<1.e-5
            for name,x in [('D',d),('R',r),('Z',z),('offset',ctx.delta[k]),('err',diff)]:
                row[name+suffix]=float(x)
        row['input_z']=row['Za'] if episode['sub']==A else row['Zh']
        row['target_shift']=row['offseth'] if episode['sub']==A else row['offseta']
        records.append(row)
    # Check the exact cross-split alignment of the training target and the scale variable.
    z=np.repeat([r['input_z'] for r in records],[r['rows'] for r in records])
    delta=np.repeat([r['target_shift'] for r in records],[r['rows'] for r in records])
    assert abs(z.std(ddof=1)-conf['contrast_std'])<1.e-7
    assert abs(delta.mean()-conf['offset'])<1.e-7
    print(s,len(records),t.cuda.max_memory_reserved()//2**20,flush=True)
    return records
if __name__=='__main__':
    setup()
    t.cuda.set_per_process_memory_fraction(3300*2**20/t.cuda.get_device_properties(0).total_memory)
    full=[]
    for s in all_scenes:
        full.extend(check(s))
        t.cuda.empty_cache()
    assert len(full)==896
    with (C0/'reproducibility.csv').open('w')as h:
        w=csv.DictWriter(h,fieldnames=list(full[0]));w.writeheader();w.writerows(full)
