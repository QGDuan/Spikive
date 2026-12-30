from learn_gate import *
def stats():
    f=load('benchmark.csv')
    key=lambda x:(x['scene'],x['idx'],x['click'])
    X=[r for r in f if r['direction']=='A']
    methods=['pulse','pulse_gate','global']
    maps=[{key(r):r for r in X if r['method']==m} for m in methods]
    o=[]
    for z in load('learned.csv'):
        l,h,g=[t[key(z)] for t in maps]
        q=float(z['prob'])
        a,b,c,v,u=map(float,[l[i] for i in ['local','global_n','inside','views','mean']])
        block=(b>3*a and 16*b>N[l['scene']] or a==1 and u<.75 or v<3)
        w=g if q>=.5 and not block else l
        m=g if q>=.5 and not block else h
        for key2,t in [('learned',w),('merged',m)]:
            o.append(dict(scene=z['scene'],idx=z['idx'],click=z['click'],size=z['size'],method=key2,prob=q,use_global=t['hash']==g['hash'],iou=t['iou'],cross=t['cross'],precision=t['precision'],recall=t['recall']))
    with open(ROOT/'metrics/out_of_fold.csv','w',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,list(o[0]));wr.writeheader();wr.writerows(o)
    for m in ['learned','merged']:
        for part in ['all','small','large']:
            t=[r for r in o if part in ('all',r['size']) and r['method']==m]
            print(m,part,*[round(np.mean([float(r['iou']) for r in t if r['click']=='0' or x]),4) for x in [False,True]])
    for test in ['unseen','reverse','dtu']:
        data=load(test+'.csv')
        a=[r for r in data if r['method'] in ['ray_gate','pulse_gate']]
        b=[r for r in load(test+'_learned.csv') if r['method']=='safe']
        assert len(a)==len(b)
        for i,j in zip(a,b):assert i['seed']==j['seed']
        c=[j if j['global_used']=='True' else i for i,j in zip(a,b)]
        print(test,np.mean([float(x['iou']) for x in c]),sum(int(x['bleed']) for x in c))
if __name__=='__main__':stats()
