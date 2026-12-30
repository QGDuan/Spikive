"""Distinguish geometry, selection and spill by target. Keeps DTU's projection protocol."""
from audit5 import *
from score_diagnostics import factorize
import shutil
def generate(final=False):
    controls=json.loads((M/'uniform5_manifest.json').read_text())['scenes']
    summary=[];delta=[];web={};count=0
    for trial in ('relief','retain'):
        d=defaultdict(dict);rows=[]
        for sc in SCENES:
            f=M/f'{trial}5_{sc}.csv'
            if not f.exists():continue
            before=controls[sc]['arm'];a='uniform'if before=='uniform' else 'shared'
            z0=read(M/f'{a}5_{sc}.csv');z1=read(f)
            append(d,'uniform',[dict(z,arm='uniform')for z in z0])
            append(d,trial,[dict(z,arm=trial)for z in z1])
            cas=OUT/'evidence/shared_masks'/trial
            cas.mkdir(exist_ok=True,parents=True)
            for file in (TMP/'shared_masks'/trial).glob(sc+'_*.npz'):
                cp=cas/file.name
                if not cp.exists() or digest(file)!=digest(cp):shutil.copyfile(file,cp)
        old,new=d['uniform.shared'],d[trial+'.shared']
        assert old.keys()==new.keys()
        if final:assert len(old)==(761 if trial=='relief' else 310)
        for q,z in new.items():
            prev=old[q]
            assert all(z[t]==prev[t]for t in ('gt_px','x','y','src','source','name','size','view'))
            if z['direction']=='A'and z['click']=='0' and (z['source']=='True' or z['size']=='dtu'):
                row=dict(arm=trial,scene=z['scene'],idx=int(z['idx']),size=z['size'],name=z['name'],view=int(z['view']),before=float(prev['iou']),after=float(z['iou']),
                         delta=float(z['iou'])-float(prev['iou']),c0=float(prev['coverage']),c1=float(z['coverage']),**factorize(prev,z))
                rows.append(row)
        delta+=rows
        group=[]
        for g in ('all','small','large','five','B','reverse','omit_room','omit_room_lounge',*SCENES):
            qs=[q for q,z in new.items() if g in groups(z) or ('all'in groups(z)and ((g=='omit_room'and z['scene']!='room')or (g=='omit_room_lounge'and z['scene']not in ('room','lounge'))))]
            if not qs:continue
            dif=[factorize(old[q],new[q])for q in qs]
            effect={k:float(np.mean([s[k] for s in dif]))for k in dif[0]}
            r=pair(g,'uniform.shared',trial+'.shared',qs,d)
            assert abs(r['delta']-sum(effect.values()))<1e-8
            row=dict(arm=trial,**r,**effect)
            for k in ('precision','recall','coverage','nohit','bleed'):
                a,b=(desc([v[q]for q in qs])[k]for v in (old,new))
                row[k+'_before']=a;row[k+'_after']=b
            group.append(row);summary.append(row)
        web[trial]=dict(rows=rows,group=group)
        print(trial,'completed',len({r['scene']for r in rows}),len(rows),'target views')
    output('transfer5',summary);output('transfer5_targets',delta)
    raw=json.dumps(web,separators=(',',':'),allow_nan=False,default=lambda x:x.item(),ensure_ascii=False)
    (OUT/'transfer5.js').write_text('window.effects='+raw+';')
if __name__=='__main__':generate('--final'in sys.argv)
