from pathlib import Path
import numpy as np,csv,sys
D=Path(__file__).resolve().parents[1]
def load(n):
    with open(n,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,a):
    with open(n,'w',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,list(a[0]));wr.writeheader();wr.writerows(a)
def analyze():
    d=load(D/'metrics/spatial.csv');a=[]
    key=lambda z:(z['scene'],z['idx'],z['click'],z['view'])
    pulse={key(t):t for t in d if t['method']=='pulse'}
    withsh={key(t):t for t in d if t['method']=='L2'}
    tables={}
    for k,v in withsh.items():
        sc=v['scene'];f=D/'models'/f'{sc}_trust.npy'
        if not f.exists():continue
        if sc not in tables:tables[sc]=np.load(f)
        s=int(v['seed']);score=tables[sc][s]/255 if s>=0 else 0.
        t=dict(v if score>=.7 else pulse[k])
        t.update(method='check',ms='',trust=score,used=int(score>=.7));a.append(t)
    if a:save(D/'metrics/check.csv',a)
    d+=a
    out=[]
    methods=list(dict.fromkeys(r['method'] for r in d))
    print('group',*methods)
    for group in ['small','large','all','five','B','scan97','scan24','圆桌面','右前灯','盆景花盆']:
        z=[t for t in d if (t['scene']==group if group.startswith('scan') else t['size']!='dtu' and (group in [t['size'],t['name'],'five','B','all']) and (t['click']=='0' or group=='five') and (t['source']=='True')==(group!='B'))]
        if not z:continue
        nums=[]
        for method in methods:
            v=[u for u in z if u['method']==method]
            if not v:continue
            info={m:np.mean([float(t[m]) for t in v]) for m in ['iou','precision','recall']}
            out.append(dict(group=group,method=method,n=len(v),**info,bleed=sum(int(t['bleed']) for t in v if t['bleed']),sh_used=sum(int(t.get('used',0)) for t in v) if method=='check' else ''))
            nums.append(round(float(info['iou']),4))
        print(group,*nums)
    if a:save(D/'metrics/spatial-summary.csv',out)
    if len(a)==len(pulse):assert len(a)==421
if __name__=='__main__':analyze()
