"""Audit paired pulse evidence and bench the same production implementation before and after warm-up."""
from p11receipt import *
def audit(stage='final'):
    traces=[];summary=[];changes=[]
    selected=['U0symmetric','W11symmetric','U0twice','W11twice'] if stage=='final'else ['U0symmetric','W11symmetric']
    for tag in selected:
        files=sorted((tmp/'release').glob(f'*_{tag}.json'));assert len(files)==32
        for f in files:
            h=json.loads(f.read_text())
            record=h['proof']
            key=f"{record['sc']}_{record['teacher']}"
            meta=json.loads(((root if record['teacher']=='sam1'else root.parent/'gsn-v10')/f"ply/{record['sc']}/{record['teacher']}.json").read_text())
            assert record['fieldPly']==meta['ply_sha']
            with np.load(m/'p11_ids'/f.name.replace('.json','.npz')) as q:
                assert digest(q['ids'])==record['result'] and (q['seeds']==np.array(h['rows'])[:,0]).all()
            if 'direction'not in record:record.update(direction='directed',edges=12*record['n'],addedEdges=0)
            traces.append(dict(**record,ordered=True,blocked=True,waves=True,warm=True))
        def rnd(x):return round(float(x),6)
        for teacher in ['mean','sam1','sam2','dinov3','radio']:
            records=[json.loads(f.read_text())for f in files if teacher=='mean'or '_'+teacher+'_' in f.name]
            for phase in ['build','mixed','warm','first']:
                values=[]
                for h in records:
                    if phase=='build':values.append([h['proof']['buildMs'],0])
                    elif phase=='warm':values.extend(h['times'])
                    elif phase=='first':values.append(h['rows'][0][2:4])
                    else:values.extend(row[2:4]for row in h['rows'])
                x=np.array(values)
                summary.append(dict(tag=tag,teacher=teacher,phase=phase,n=len(x),median_ms=rnd(np.median(x[:,0])),p95_ms=rnd(np.percentile(x[:,0],95)),mean_ms=rnd(x[:,0].mean()),median_cpu_ms=''if phase=='build'else rnd(np.median(x[:,1]))))
        x=read(m/f'p11_{tag}_views.csv')
        for suffix in (['Flat','Shuffle','Same','Narrow']if tag.endswith('symmetric')else ['Flat','Shuffle','Same','Narrow','Local']):
            if stage!='final':continue
            ref=read(m/f'p11_{tag}{suffix}_views.csv')
            assert len(ref)==len(x)==3044
            for a,b in zip(x,ref):
                assert all(a[k]==b[k]for k in ['teacher','scene','direction','idx','click','src','view','picked','x','y','source'])
            delta=np.array([float(a['iou'])-float(b['iou'])for a,b in zip(x,ref)])
            changes.append(dict(tag=tag,ablation=suffix,clicks=1608,order_changed=sum(a['sha256']!=b['sha256']for a,b in zip(x,ref)if a['source']=='True'),projections=len(x),iou_changed=int(np.sum(delta!=0)),mean_abs_change=abs(delta).mean(),max_abs_change=abs(delta).max()))
    save(m/'p11_release.csv',traces);save(m/'p11_runtime.csv',summary)
    if changes:save(m/'p11_effect.csv',changes)
    methods=['Z','F5fixed','F8fixed','F5adaptive','F8adaptive','fixed','adaptive','F5twice','F8twice','twice','U0fixed','U0adaptive','U0twice','W11fixed','W11adaptive','W11twice']
    methods+=['U0symmetric','W11symmetric','U0reverse','W11reverse']
    if stage=='final':
        methods+=['symmetric','F5symmetric','F8symmetric']
        methods.extend(t+c for t in selected for c in ['Flat','Shuffle','Same','Narrow','Local'] if c!='Local'or t.endswith('twice'))
    data=[]
    for tag in methods:
        data.extend(r for r in read(m/f'p11_{tag}.csv')if r['group']in ['all','small','large','B','five','horse','garden','scan24','scan97','plate','handle'])
    save(m/'p11_summary.csv',data)
    for r in summary:
        if r['teacher']=='mean':print(r)
    for t in selected:
        print(t,[(r['group'],round(float(r['iou'])*100,3))for r in data if r['teacher']=='mean'and r['method']==t])
if __name__=='__main__':audit(*sys.argv[1:])
