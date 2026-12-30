"""One global architecture decision. Never consult any V32 evaluation group here."""
from pathlib import Path
import csv,json
T=Path(__file__).resolve().parents[1]
rows=[];candidates={}
for d in ('amplitude','reserveC'):
    src=T/d;cfg=json.loads((src/'config.json').read_bytes())
    metrics={(r['arm'],r['label']):r for r in csv.DictReader((src/'summary.csv').open())}
    for k,item in cfg.items():
        v=lambda group,name:float(metrics[k,group][name])
        g=lambda group,name:float(metrics['V31C',group][name])
        valid=v('large','recall')>=g('large','recall') and v('all','iou')>=g('all','iou')and v('small','iou')>=g('small','iou')and v('small','precision')>=g('small','precision')
        r=dict(run=d,name=k,valid=valid,iou=v('all','iou'),large=v('large','recall'),small=v('small','iou'),precision=v('small','precision'))
        rows.append(r)
        if valid:candidates[k]=(r,item[1])
best,m=max(candidates.values(),key=lambda u:u[0]['iou'])
config={'V32C':['V32',m], 'V32C_LocalOff':['V32',dict(m,scale=0,share=None)],'V32C_NoCross':['NoCross',m],'V32C_Uncentered':['V32',dict(m,balance=False)]}
f=T/'refine';f.mkdir(exist_ok=True)
for n,data in [('choice',dict(chosen=best,development=rows)),('config',config)]:
 p=f/(n+'.json');b=json.dumps(data,indent=1)
 if p.exists():assert p.read_text()==b
 else:p.write_text(b)
print(best,m)

